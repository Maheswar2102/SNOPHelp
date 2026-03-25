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
    return ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            (
                "human",
                "Question: {question}\n\nContext:\n{context}\n\nProvide the final answer.",
            ),
        ]
    )


def _format_context(docs) -> str:
    blocks = []
    for idx, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page")
        blocks.append(
            f"[{idx}] Source: {source}, Page: {page}\n{doc.page_content.strip()}"
        )
    return "\n\n".join(blocks)


def _collect_citations(docs) -> List[Citation]:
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


class RagService:
    _answer_cache: OrderedDict[str, _CacheEntry] = OrderedDict()
    _cache_lock = Lock()

    def __init__(self, collection_name: str = "help-docs"):
        self._mode = settings.normalized_rag_mode()
        self._extractive_chunks: list[dict] = []

        if self._mode == "extractive":
            self._load_extractive_chunks()
            return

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
        message = str(exc)
        lowered = message.lower()

        if "set a real" in lowered or "set llm_api_key" in lowered or "set embedding_api_key" in lowered:
            raise RagConfigurationError(message) from exc

        if "401" in lowered or "authentication" in lowered or "missing authentication header" in lowered:
            raise RagAuthenticationError(
                "Invalid or missing API key. Update LLM_API_KEY and EMBEDDING_API_KEY in .env."
            ) from exc

        raise exc

    def ask(self, question: str) -> AnswerResult:
        normalized_question = self._normalize_question(question)
        if settings.cache_enabled:
            cached = self._cache_get(normalized_question)
            if cached is not None:
                return cached

        self._ensure_knowledge_base_ready()

        if self._mode == "extractive":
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
                self._cache_set(normalized_question, result)
            return result

        try:
            dense_docs = self._retriever.invoke(question)
        except Exception as exc:
            self._raise_friendly_error(exc)

        docs = self._hybrid_rerank(question, dense_docs)

        if not docs:
            return AnswerResult(answer="Not found in document.", citations=[])

        context = _format_context(docs)
        messages = self._prompt.format_messages(question=question, context=context)
        try:
            response = self._llm.invoke(messages)
        except Exception as exc:
            self._raise_friendly_error(exc)

        answer = str(response.content).strip()

        if not answer:
            answer = "Not found in document."

        result = AnswerResult(answer=answer, citations=_collect_citations(docs))
        if settings.cache_enabled:
            self._cache_set(normalized_question, result)
        return result

    @staticmethod
    def _normalize_question(question: str) -> str:
        return re.sub(r"\s+", " ", question.strip().lower())

    def _hybrid_rerank(self, question: str, docs) -> list:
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
