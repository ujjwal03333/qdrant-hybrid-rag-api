from __future__ import annotations

from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration, read from env vars prefixed RAG_ (or a .env file)."""

    model_config = SettingsConfigDict(env_prefix="RAG_", env_file=".env", extra="ignore")

    # ":memory:" runs Qdrant in-process (tests, demos); otherwise a URL like http://qdrant:6333
    qdrant_url: str = ":memory:"
    qdrant_api_key: str | None = None
    collection: str = "documents"

    embedder: Literal["hash", "fastembed", "openai"] = "hash"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384

    llm: Literal["extractive", "openai"] = "extractive"
    # Any OpenAI-compatible endpoint: OpenAI, Ollama (/v1), vLLM, LM Studio...
    openai_base_url: str = "http://localhost:11434/v1"
    openai_api_key: str = "not-needed-for-ollama"
    chat_model: str = "llama3.2"

    reranker: Literal["none", "lexical"] = "lexical"
    chunk_size: int = 800
    chunk_overlap: int = 120
    candidates: int = 20
    top_k: int = 4
