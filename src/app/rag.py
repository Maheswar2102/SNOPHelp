from dataclasses import dataclass
import json
from collections import OrderedDict
import re
from threading import Lock
import time
from typing import List

from langchain_core.prompts import ChatPromptTemplate
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from app.config import chroma_path, extractive_store_path, settings


SYSTEM_PROMPT = """You are a help-document assistant.
Answer only from the provided context.
If the answer is not available in context, say exactly: Not found in document.
Keep responses concise and accurate.
"""

CONVERSATIONAL_SYSTEM_PROMPT = """You are a friendly assistant in a PDF help chat app.
For casual prompts (greetings, capability questions, courtesy), reply naturally and briefly.
Do not claim to use sources/citations for these replies.
"""


class RagConfigurationError(Exception):
    pass


class RagKnowledgeBaseEmptyError(Exception):
    pass


class RagAuthenticationError(Exception):
    pass


@dataclass
class Citation:
    source: str
    page: int | None


@dataclass
class AnswerResult:
    answer: str
    citations: List[Citation]


@dataclass
class _CacheEntry:
    value: AnswerResult
    expires_at: float


def _build_prompt() -> ChatPromptTemplate:
    # Build the grounded prompt template used for document-question answering.
    return ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            (
                "human",
                "Conversation history:\n{history}\n\nQuestion: {question}\n\nContext:\n{context}\n\nProvide the final answer.",
            ),
        ]
    )


def _format_context(docs) -> str:
    # Convert retrieved documents into a single context string for the LLM.
    # Each block preserves source/page metadata so answers can be cited.
    blocks = []
    for idx, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page")
        blocks.append(
            f"[{idx}] Source: {source}, Page: {page}\n{doc.page_content.strip()}"
        )
    return "\n\n".join(blocks)


def _collect_citations(docs) -> List[Citation]:
    # Extract unique (source, page) pairs from retrieved LangChain documents.
    seen = set()
    citations: List[Citation] = []
    for doc in docs:
        source = str(doc.metadata.get("source", "unknown"))
        page = doc.metadata.get("page")
        key = (source, page)
        if key in seen:
            continue
        seen.add(key)
        citations.append(Citation(source=source, page=page))
    return citations


def _collect_citations_from_chunks(chunks: list[dict]) -> List[Citation]:
    # Extract unique (source, page) pairs from extractive-mode JSON chunks.
    seen = set()
    citations: List[Citation] = []
    for chunk in chunks:
        source = str(chunk.get("source", "unknown"))
        page = chunk.get("page")
        key = (source, page)
        if key in seen:
            continue
        seen.add(key)
        citations.append(Citation(source=source, page=page))
    return citations


def _format_history(history: list[tuple[str, str]]) -> str:
    if not history:
        return "(no prior turns)"

    blocks = []
    for idx, (question, answer) in enumerate(history, start=1):
        blocks.append(f"Turn {idx} - User: {question}\nTurn {idx} - Assistant: {answer}")
    return "\n\n".join(blocks)


class RagService:
    _answer_cache: OrderedDict[str, _CacheEntry] = OrderedDict()
    _cache_lock = Lock()

    def __init__(self, collection_name: str = "help-docs"):
        # Step 1: Decide which runtime mode we are in (llm or extractive).
        self._mode = settings.normalized_rag_mode()
        self._extractive_chunks: list[dict] = []

        if self._mode == "extractive":
            # In extractive mode we do not initialize embeddings/LLM.
            self._load_extractive_chunks()
            return

        # Step 2: Build LLM-mode dependencies (embeddings, vectorstore, retriever, chat model).
        default_headers = settings.openrouter_headers() or None

        self._embeddings = OpenAIEmbeddings(
            openai_api_key=settings.resolved_embedding_api_key(),
            model=settings.embedding_model,
            openai_api_base=settings.embedding_base_url,
            default_headers=default_headers,
        )
        self._vectorstore = Chroma(
            persist_directory=str(chroma_path()),
            embedding_function=self._embeddings,
            collection_name=collection_name,
        )
        candidate_k = max(settings.top_k, settings.retrieval_k)
        self._retriever = self._vectorstore.as_retriever(
            search_kwargs={"k": candidate_k}
        )
        self._llm = ChatOpenAI(
            openai_api_key=settings.resolved_llm_api_key(),
            model_name=settings.chat_model,
            openai_api_base=settings.llm_base_url,
            default_headers=default_headers,
            temperature=0,
        )
        self._prompt = _build_prompt()

    def _load_extractive_chunks(self) -> None:
        # Load precomputed chunks from JSON store used by keyless extractive mode.
        store_path = extractive_store_path()
        if not store_path.exists():
            self._extractive_chunks = []
            return

        payload = json.loads(store_path.read_text(encoding="utf-8"))
        self._extractive_chunks = payload.get("chunks", [])

    @staticmethod
    def _tokenize(text: str) -> set[str]:
        return set(re.findall(r"[a-z0-9]+", text.lower()))

    @staticmethod
    def _score_overlap(question_tokens: set[str], text: str) -> float:
        # Lexical score used for extractive ranking and hybrid reranking.
        if not question_tokens:
            return 0.0

        text_tokens = RagService._tokenize(text)
        if not text_tokens:
            return 0.0

        overlap = len(question_tokens.intersection(text_tokens))
        if overlap == 0:
            return 0.0

        # Blend absolute overlap and normalized overlap for stable ranking.
        return overlap + overlap / len(question_tokens)

    @staticmethod
    def _extractive_answer(top_chunks: list[dict]) -> str:
        snippets = []
        for idx, chunk in enumerate(top_chunks[:3], start=1):
            text = str(chunk.get("text", "")).strip()
            if not text:
                continue
            snippets.append(f"[{idx}] {text[:600]}")

        if not snippets:
            return "Not found in document."

        return "\n\n".join(snippets)

    def _ensure_knowledge_base_ready(self) -> None:
        # Guard clause to ensure data exists before answering document questions.
        if self._mode == "extractive":
            if not self._extractive_chunks:
                raise RagKnowledgeBaseEmptyError(
                    "No PDF data has been ingested yet for extractive mode. Add your PDF and run ingest first."
                )
            return

        collection = getattr(self._vectorstore, "_collection", None)
        count = collection.count() if collection is not None else 0
        if count == 0:
            raise RagKnowledgeBaseEmptyError(
                "No PDF data has been ingested yet. Add your PDF and run the ingest step first."
            )

    @staticmethod
    def _raise_friendly_error(exc: Exception) -> None:
        # Normalize provider/library exceptions into user-friendly API errors.
        message = str(exc)
        lowered = message.lower()

        if "set a real" in lowered or "set llm_api_key" in lowered or "set embedding_api_key" in lowered:
            raise RagConfigurationError(message) from exc

        if "401" in lowered or "authentication" in lowered or "missing authentication header" in lowered:
            raise RagAuthenticationError(
                "Invalid or missing API key. Update LLM_API_KEY and EMBEDDING_API_KEY in .env."
            ) from exc

        raise exc

    @staticmethod
    def _is_conversational_query(question: str) -> bool:
        # Detect small-talk/capability prompts that should bypass document retrieval.
        normalized = RagService._normalize_question(question)
        conversational_patterns = (
            r"^(hi|hello|hey|hola)\b",
            r"^how are you\b",
            r"^who are you\b",
            r"^what can you do\b",
            r"^help\b",
            r"^thanks?\b",
            r"^thank you\b",
            r"^good (morning|afternoon|evening)\b",
        )
        return any(re.search(pattern, normalized) for pattern in conversational_patterns)

    @staticmethod
    def _conversational_response_fallback(question: str) -> str:
        normalized = RagService._normalize_question(question)

        if "how are you" in normalized:
            return (
                "I am doing well. I can help you find answers from your ingested PDF "
                "and provide source citations with page numbers."
            )

        if "what can you do" in normalized or normalized == "help":
            return (
                "I can answer questions grounded in your ingested PDF, summarize relevant sections, "
                "and include citations (source and page). Try asking about a feature, workflow, or setting."
            )

        if "who are you" in normalized:
            return "I am your PDF help assistant. I answer using the ingested document and cite sources."

        if "thank" in normalized:
            return "You are welcome. Ask any question from your PDF and I will help."

        return (
            "Hello. I can help with questions from your ingested PDF and provide citations. "
            "Ask me what you want to find in the document."
        )

    def _conversational_response_with_llm(self, question: str) -> str:
        # In llm mode we answer casual prompts directly via the chat model, without RAG chunks.
        response = self._llm.invoke(
            [
                ("system", CONVERSATIONAL_SYSTEM_PROMPT),
                ("human", question),
            ]
        )
        text = str(response.content).strip()
        if not text:
            return self._conversational_response_fallback(question)
        return text

    @staticmethod
    def _looks_like_followup(question: str) -> bool:
        normalized = RagService._normalize_question(question)
        if len(normalized.split()) <= 6:
            return True

        followup_markers = (
            "what about",
            "and what",
            "and how",
            "this",
            "that",
            "it",
            "those",
            "these",
            "same",
            "also",
        )
        return any(marker in normalized for marker in followup_markers)

    def _resolve_followup_question(self, question: str, history: list[tuple[str, str]]) -> str:
        if not history:
            return question

        if not self._looks_like_followup(question):
            return question

        last_question, _ = history[-1]
        return f"Previous question: {last_question}\nFollow-up question: {question}"

    def _cache_key(self, question: str, history: list[tuple[str, str]]) -> str:
        base = self._normalize_question(question)
        if not history:
            return base

        # Include a compact history fingerprint so follow-up answers don't collide with single-turn cache.
        last_question = self._normalize_question(history[-1][0])
        return f"{base}||h:{last_question}"

    def ask(self, question: str, history: list[tuple[str, str]] | None = None) -> AnswerResult:
        history = history or []

        # Step 0: Build a cache key that includes recent context for follow-up turns.
        cache_key = self._cache_key(question, history)

        # Step 1: Return from cache when available.
        if settings.cache_enabled:
            cached = self._cache_get(cache_key)
            if cached is not None:
                return cached

        # Step 2: Handle casual prompts (greetings/help/thanks) outside the RAG pipeline.
        if self._is_conversational_query(question):
            if self._mode == "llm":
                try:
                    answer = self._conversational_response_with_llm(question)
                except Exception as exc:
                    self._raise_friendly_error(exc)
            else:
                answer = self._conversational_response_fallback(question)

            result = AnswerResult(
                answer=answer,
                citations=[],
            )
            if settings.cache_enabled:
                self._cache_set(cache_key, result)
            return result

        # Step 3: For document questions, verify the knowledge base exists.
        self._ensure_knowledge_base_ready()

        if self._mode == "extractive":
            # Step 4A: Extractive mode ranks local chunks by lexical overlap only.
            question_tokens = self._tokenize(question)
            ranked = sorted(
                self._extractive_chunks,
                key=lambda chunk: self._score_overlap(question_tokens, str(chunk.get("text", ""))),
                reverse=True,
            )
            top_chunks = [
                chunk for chunk in ranked[: settings.top_k]
                if self._score_overlap(question_tokens, str(chunk.get("text", ""))) > 0
            ]
            if not top_chunks:
                return AnswerResult(answer="Not found in document.", citations=[])

            result = AnswerResult(
                answer=self._extractive_answer(top_chunks),
                citations=_collect_citations_from_chunks(top_chunks),
            )
            if settings.cache_enabled:
                self._cache_set(cache_key, result)
            return result

        resolved_question = self._resolve_followup_question(question, history)

        try:
            # Step 4B: LLM mode first retrieves semantically similar chunks from vector DB.
            dense_docs = self._retriever.invoke(resolved_question)
        except Exception as exc:
            self._raise_friendly_error(exc)

        # Step 5: Re-rank retrieved chunks lexically to improve precision for exact terms.
        docs = self._hybrid_rerank(resolved_question, dense_docs)

        if not docs:
            return AnswerResult(answer="Not found in document.", citations=[])

        # Step 6: Build grounded prompt using retrieved context and call chat model.
        context = _format_context(docs)
        messages = self._prompt.format_messages(
            question=question,
            history=_format_history(history),
            context=context,
        )
        try:
            response = self._llm.invoke(messages)
        except Exception as exc:
            self._raise_friendly_error(exc)

        answer = str(response.content).strip()

        if not answer:
            answer = "Not found in document."

        # Step 7: Return final answer with deduplicated citations and cache it.
        result = AnswerResult(answer=answer, citations=_collect_citations(docs))
        if settings.cache_enabled:
            self._cache_set(cache_key, result)
        return result

    @staticmethod
    def _normalize_question(question: str) -> str:
        return re.sub(r"\s+", " ", question.strip().lower())

    def _hybrid_rerank(self, question: str, docs) -> list:
        # Combine dense retrieval candidates with lexical scoring for better relevance.
        if not docs:
            return []

        question_tokens = self._tokenize(question)
        lexical_scored = [
            (doc, self._score_overlap(question_tokens, doc.page_content or ""))
            for doc in docs
        ]

        lexical_scored.sort(key=lambda item: item[1], reverse=True)

        target_k = max(1, settings.top_k)
        reranked = [doc for doc, _ in lexical_scored[:target_k]]

        if len(reranked) < target_k:
            seen = {id(doc) for doc in reranked}
            for doc in docs:
                if id(doc) in seen:
                    continue
                reranked.append(doc)
                seen.add(id(doc))
                if len(reranked) >= target_k:
                    break

        return reranked

    @classmethod
    def _cache_get(cls, key: str) -> AnswerResult | None:
        # LRU+TTL cache read: evict expired entries and refresh recent ones.
        with cls._cache_lock:
            entry = cls._answer_cache.get(key)
            if entry is None:
                return None

            if entry.expires_at <= time.time():
                cls._answer_cache.pop(key, None)
                return None

            cls._answer_cache.move_to_end(key)
            return entry.value

    @classmethod
    def _cache_set(cls, key: str, value: AnswerResult) -> None:
        # LRU+TTL cache write with bounded size.
        with cls._cache_lock:
            ttl = max(1, settings.cache_ttl_seconds)
            cls._answer_cache[key] = _CacheEntry(
                value=value,
                expires_at=time.time() + ttl,
            )
            cls._answer_cache.move_to_end(key)

            limit = max(1, settings.cache_size)
            while len(cls._answer_cache) > limit:
                cls._answer_cache.popitem(last=False)
