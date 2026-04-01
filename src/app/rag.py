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
If the answer is not available in context, respond that it is outside your documentation scope.
By default, keep answers brief (2-4 sentences, plain language).
Provide longer, step-by-step, or technical detail only when the user explicitly asks for more detail.
Keep responses accurate.
"""

OUT_OF_SCOPE_MESSAGE = (
    "That appears to be outside my documentation scope. "
    "My knowledge is limited to the available SNOP Cloud Studio help content."
)

CONVERSATIONAL_SYSTEM_PROMPT = """You are a friendly assistant in the SNOP Cloud Studio help app.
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
    _cache_version = "v2"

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
    def _sanitize_text(text: str) -> str:
        compact = re.sub(r"\[\d+\]", " ", text)
        compact = re.sub(r"\s+", " ", compact).strip()
        compact = re.sub(r"\s+([,.;:!?])", r"\1", compact)
        return compact

    @staticmethod
    def _is_clean_sentence(sentence: str) -> bool:
        if not sentence:
            return False
        if len(sentence) < 45:
            return False
        if len(sentence.split()) < 7:
            return False
        if re.match(r"^[^A-Za-z]+", sentence):
            return False
        if re.search(r"\b\d+\.$", sentence):
            return False
        return True

    @staticmethod
    def _extractive_answer(top_chunks: list[dict], question: str | None = None) -> str:
        question_tokens = RagService._tokenize(question or "")
        candidates: list[tuple[float, str]] = []
        seen_sentences = set()

        for chunk in top_chunks:
            raw_text = str(chunk.get("text", "")).strip()
            if not raw_text:
                continue

            cleaned = RagService._sanitize_text(raw_text)
            sentence_parts = [
                RagService._sanitize_text(s)
                for s in re.split(r"(?<=[.!?])\s+", cleaned)
                if s.strip()
            ]

            for sentence in sentence_parts:
                normalized = sentence.lower()
                if normalized in seen_sentences:
                    continue
                if not RagService._is_clean_sentence(sentence):
                    continue

                seen_sentences.add(normalized)
                score = RagService._score_overlap(question_tokens, sentence)
                score += min(len(sentence), 220) / 1000.0
                candidates.append((score, sentence))

        if not candidates:
            return OUT_OF_SCOPE_MESSAGE

        candidates.sort(key=lambda item: item[0], reverse=True)
        snippets = [sentence for _, sentence in candidates[:3]]
        return "\n".join(f"- {snippet}" for snippet in snippets)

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
            r"^(yo|howdy)\b",
            r"^how are you\b",
            r"^are (you|u) there\b",
            r"^who are you\b",
            r"^what can you do\b",
            r"^(can|could) you (help|assist)\b",
            r"^what('?s| is) up\b",
            r"^help\b",
            r"^thanks?\b",
            r"^thank you\b",
            r"^(ok|okay|cool|nice|great)\b",
            r"^good (job|work)\b",
            r"^(bye|goodbye|see you)\b",
            r"^good (morning|afternoon|evening)\b",
        )
        return any(re.search(pattern, normalized) for pattern in conversational_patterns)

    @staticmethod
    def _conversational_response_fallback(question: str) -> str:
        normalized = RagService._normalize_question(question)

        if re.search(r"^are (you|u) there\b", normalized):
            return (
                "Yes, I am here. I can help you with SNOP Cloud Studio help documentation "
                "and provide source citations with page numbers."
            )

        if "how are you" in normalized:
            return (
                "I am doing well. I can help you find answers from SNOP Cloud Studio help documentation "
                "and provide source citations with page numbers."
            )

        if "what can you do" in normalized or normalized == "help":
            return (
                "I can answer questions grounded in SNOP Cloud Studio help documentation, summarize relevant sections, "
                "and include citations (source and page). Try asking about a feature, workflow, or setting."
            )

        if "who are you" in normalized:
            return "I am your SNOP Cloud Studio help assistant. I answer using the documentation context and cite sources."

        if re.search(r"^(can|could) you (help|assist)\b", normalized):
            return (
                "Yes. Ask your question and I will answer from SNOP Cloud Studio help documentation with citations "
                "when document evidence is available."
            )

        if "thank" in normalized:
            return "You are welcome. Ask any SNOP Cloud Studio help question and I will help."

        if re.search(r"^(bye|goodbye|see you)\b", normalized):
            return "Goodbye. I am here whenever you need help with SNOP Cloud Studio documentation."

        return (
            "Hello. I can help with SNOP Cloud Studio help documentation and provide citations. "
            "Ask me what you want to find in the documentation."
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
        # Use explicit follow-up cues only; short standalone queries should stay independent.
        followup_markers = (
            "what about",
            "and what",
            "and how",
            "and when",
            "and where",
            "and why",
            "also",
            "same",
            "in that case",
            "for that",
        )
        if any(marker in normalized for marker in followup_markers):
            return True

        # Pronoun-led short questions are often true follow-ups.
        pronoun_starts = (
            "it ",
            "this ",
            "that ",
            "these ",
            "those ",
            "they ",
            "them ",
            "its ",
        )
        if normalized.startswith(pronoun_starts):
            return True

        # Mid-sentence pronoun references (for example: "how is it linked...") are also follow-ups.
        return bool(re.search(r"\b(it|this|that|these|those|they|them|its)\b", normalized))

    @staticmethod
    def _extract_subject_from_question(question: str) -> str | None:
        normalized = RagService._normalize_question(question)
        patterns = (
            r"^what is ([a-z0-9\- ]{2,60})",
            r"^what are ([a-z0-9\- ]{2,60})",
            r"^define ([a-z0-9\- ]{2,60})",
            r"^explain ([a-z0-9\- ]{2,60})",
        )
        for pattern in patterns:
            match = re.search(pattern, normalized)
            if not match:
                continue
            subject = re.sub(r"\b(in snop cloud studio|in cloud studio)\b", "", match.group(1)).strip()
            subject = re.sub(r"[^a-z0-9\- ]", "", subject).strip()
            if len(subject) >= 2:
                return subject
        return None

    @staticmethod
    def _rewrite_coreference_question(question: str, subject: str | None) -> str:
        if not subject:
            return question
        rewritten = re.sub(
            r"\b(it|this|that|these|those|they|them|its)\b",
            subject,
            question,
            flags=re.IGNORECASE,
        )
        return re.sub(r"\s+", " ", rewritten).strip()

    def _resolve_followup_question(self, question: str, history: list[tuple[str, str]]) -> str:
        if not history:
            return question

        if not self._looks_like_followup(question):
            return question

        last_question, _ = history[-1]
        last_subject = self._extract_subject_from_question(last_question)
        rewritten_question = self._rewrite_coreference_question(question, last_subject)
        return f"Previous question: {last_question}\nFollow-up question: {rewritten_question}"

    def _cache_key(
        self,
        question: str,
        history: list[tuple[str, str]],
        response_style: str | None = None,
    ) -> str:
        base = self._normalize_question(question)
        style_key = (response_style or "auto").strip().lower() or "auto"
        if not history:
            return f"{self._cache_version}::{base}||s:{style_key}"

        # Include a compact history fingerprint so follow-up answers don't collide with single-turn cache.
        last_question = self._normalize_question(history[-1][0])
        return f"{self._cache_version}::{base}||h:{last_question}||s:{style_key}"

    @staticmethod
    def _wants_detailed_answer(question: str) -> bool:
        normalized = RagService._normalize_question(question)
        detailed_markers = (
            "in detail",
            "detailed",
            "step by step",
            "step-by-step",
            "explain more",
            "more detail",
            "elaborate",
            "deep dive",
            "technical details",
            "full explanation",
            "expand",
        )
        return any(marker in normalized for marker in detailed_markers)

    @staticmethod
    def _summarize_brief(answer: str) -> str:
        text = answer.strip()
        if not text:
            return text

        # Preserve code blocks as-is.
        if "```" in text:
            return text

        if "\n-" in text or "\n1." in text:
            lines = [line.strip() for line in text.splitlines() if line.strip()]
            if len(lines) <= 5 and len(text) <= 420:
                return text
            return "\n".join(lines[:4])

        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
        if len(sentences) <= 4:
            return text

        brief = " ".join(sentences[:3]).strip()
        if not re.search(r"[.!?]$", brief):
            brief += "."
        return brief

    @staticmethod
    def _looks_out_of_scope_answer(answer: str) -> bool:
        normalized = RagService._normalize_question(answer)
        refusal_markers = (
            "outside the scope",
            "outside my documentation scope",
            "does not contain information",
            "not contain information",
            "not available in context",
            "out of scope",
            "knowledge is limited",
        )
        return any(marker in normalized for marker in refusal_markers)

    def ask(
        self,
        question: str,
        history: list[tuple[str, str]] | None = None,
        response_style: str | None = None,
    ) -> AnswerResult:
        history = history or []
        style = (response_style or "").strip().lower()
        if style == "detailed":
            wants_detailed_answer = True
        elif style == "quick":
            wants_detailed_answer = False
        else:
            wants_detailed_answer = self._wants_detailed_answer(question)

        # Step 0: Build a cache key that includes recent context for follow-up turns.
        cache_key = self._cache_key(question, history, response_style=style or None)

        # Step 1: Return from cache when available.
        if settings.cache_enabled:
            cached = self._cache_get(cache_key)
            if cached is not None:
                return cached

        # Step 2: Handle casual prompts (greetings/help/thanks) outside the RAG pipeline.
        if self._is_conversational_query(question):
            # Keep conversational replies fast and resilient without depending on external retrieval.
            answer = self._conversational_response_fallback(question)
            if not wants_detailed_answer:
                answer = self._summarize_brief(answer)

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
                return AnswerResult(answer=OUT_OF_SCOPE_MESSAGE, citations=[])

            result = AnswerResult(
                answer=self._extractive_answer(top_chunks, question),
                citations=_collect_citations_from_chunks(top_chunks),
            )
            if not wants_detailed_answer:
                result.answer = self._summarize_brief(result.answer)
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
            return AnswerResult(answer=OUT_OF_SCOPE_MESSAGE, citations=[])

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

        if not answer or self._looks_out_of_scope_answer(answer):
            # If retrieval produced context but LLM still declines, return grounded snippets instead.
            fallback_chunks = [
                {"text": doc.page_content or ""}
                for doc in docs
                if (doc.page_content or "").strip()
            ]
            answer = self._extractive_answer(fallback_chunks, question)

        if not answer:
            answer = OUT_OF_SCOPE_MESSAGE

        if not wants_detailed_answer:
            answer = self._summarize_brief(answer)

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
