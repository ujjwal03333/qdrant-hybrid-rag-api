from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from hybrid_rag.api import create_app
from hybrid_rag.config import Settings
from hybrid_rag.service import RagService, build_service


@pytest.fixture
def settings() -> Settings:
    return Settings(
        qdrant_url=":memory:",
        embedder="hash",
        llm="extractive",
        reranker="lexical",
        chunk_size=400,
        chunk_overlap=40,
        _env_file=None,
    )  # type: ignore[call-arg]


@pytest.fixture
def service(settings: Settings) -> RagService:
    return build_service(settings, client=QdrantClient(location=":memory:"))


@pytest.fixture
def client(service: RagService) -> TestClient:
    with TestClient(create_app(service=service)) as c:
        yield c
