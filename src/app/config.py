from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # Core mode switch: llm (semantic retrieval + chat model) or extractive (local keyword match).
    rag_mode: str = "llm"

    # Backward-compatible key used as fallback.
    openai_api_key: str | None = None
    llm_api_key: str | None = None
    llm_base_url: str | None = None
    chat_model: str = "gpt-4.1-mini"

    embedding_api_key: str | None = None
    embedding_base_url: str | None = None
    embedding_model: str = "text-embedding-3-large"

    openrouter_site_url: str | None = None
    openrouter_app_name: str | None = None

    local_pdf_path: str = r"C:\Users\maheswar.reddy\Downloads\CSHelp.pdf"
    # Storage and retrieval tuning settings.
    chroma_dir: str = "./data/chroma"
    extractive_store_path: str = "./data/extractive_chunks.json"
    page_image_dir: str = "./data/page_images"
    top_k: int = 6
    retrieval_k: int = 18
    cache_enabled: bool = True
    cache_size: int = 256
    cache_ttl_seconds: int = 600
    conversation_history_turns: int = 6

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @staticmethod
    def _is_placeholder(value: str) -> bool:
        # Defensive check to prevent accidental use of template keys in production calls.
        normalized = value.strip().lower()
        return (
            not normalized
            or normalized.startswith("your_")
            or "openrouter_or_openai_key" in normalized
            or normalized == "changeme"
        )

    def resolved_llm_api_key(self) -> str:
        # Resolve chat key with backward-compatible fallback and placeholder validation.
        key = self.llm_api_key or self.openai_api_key
        if not key:
            raise ValueError("Set LLM_API_KEY or OPENAI_API_KEY in .env")
        if self._is_placeholder(key):
            raise ValueError("Set a real LLM_API_KEY in .env")
        return key

    def resolved_embedding_api_key(self) -> str:
        # Resolve embedding key with cascading fallback chain.
        key = self.embedding_api_key or self.llm_api_key or self.openai_api_key
        if not key:
            raise ValueError(
                "Set EMBEDDING_API_KEY, LLM_API_KEY, or OPENAI_API_KEY in .env"
            )
        if self._is_placeholder(key):
            raise ValueError("Set a real EMBEDDING_API_KEY or LLM_API_KEY in .env")
        return key

    def openrouter_headers(self) -> dict[str, str]:
        # Optional attribution headers for OpenRouter provider requests.
        headers: dict[str, str] = {}
        if self.openrouter_site_url:
            headers["HTTP-Referer"] = self.openrouter_site_url
        if self.openrouter_app_name:
            headers["X-Title"] = self.openrouter_app_name
        return headers

    def normalized_rag_mode(self) -> str:
        # Ensure mode is one of the supported runtime options.
        mode = self.rag_mode.strip().lower()
        if mode not in {"llm", "extractive"}:
            raise ValueError("RAG_MODE must be either 'llm' or 'extractive'")
        return mode


settings = Settings()


def chroma_path() -> Path:
    # Absolute path for persistent vector DB directory.
    return Path(settings.chroma_dir).resolve()


def extractive_store_path() -> Path:
    # Absolute path for extractive-mode JSON chunk store.
    return Path(settings.extractive_store_path).resolve()


def page_image_path() -> Path:
    # Absolute path for generated PDF page images.
    return Path(settings.page_image_dir).resolve()
