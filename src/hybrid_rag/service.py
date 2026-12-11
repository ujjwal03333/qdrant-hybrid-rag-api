from __future__ import annotations

import io
from dataclasses import dataclass

from qdrant_client import QdrantClient

from .config import Settings
from .embeddings import Embedder, FastEmbedEmbedder, HashEmbedder, OpenAICompatibleEmbedder
from .llm import LLM, ExtractiveLLM, OpenAICompatibleLLM, cited_numbers
from .rerank import LexicalReranker, NoReranker, Reranker
from .store import Hit, QdrantStore, SearchMode
from .text import chunk_text


@dataclass(frozen=True)
class Answer:
    answer: str
    sources: list[Hit]
    invalid_citations: list[int]


class RagService:
    def __init__(self, store: QdrantStore, llm: LLM, reranker: Reranker, settings: Settings):
        self.store = store
        self.llm = llm
        self.reranker = reranker
        self.settings = settings

    def ingest_text(
        self, doc_id: str, text: str, metadata: dict[str, str | int] | None = None
    ) -> int:
        chunks = chunk_text(
            text, doc_id, size=self.settings.chunk_size, overlap=self.settings.chunk_overlap
        )
        if metadata:
            chunks = [type(c)(c.id, c.doc_id, c.index, c.text, dict(metadata)) for c in chunks]
        # Replace any previous version so stale chunks don't linger.
        self.store.delete_document(doc_id)
        return self.store.upsert(chunks)

    def search(
        self,
        query: str,
        *,
        mode: SearchMode = "hybrid",
        top_k: int | None = None,
        rerank: bool = True,
        doc_id: str | None = None,
    ) -> list[Hit]:
        k = top_k or self.settings.top_k
        hits = self.store.search(query, mode=mode, limit=self.settings.candidates, doc_id=doc_id)
        return self.reranker.rerank(query, hits, k) if rerank else hits[:k]

    def ask(
        self,
        question: str,
        *,
        mode: SearchMode = "hybrid",
        top_k: int | None = None,
        doc_id: str | None = None,
    ) -> Answer:
        hits = self.search(question, mode=mode, top_k=top_k, doc_id=doc_id)
        text = self.llm.answer(question, hits)
        invalid = [n for n in cited_numbers(text) if n < 1 or n > len(hits)]
        return Answer(answer=text, sources=hits, invalid_citations=invalid)


def extract_text(filename: str, data: bytes) -> str:
    """Plain text, Markdown, or PDF (text layer only, no OCR)."""
    if filename.lower().endswith(".pdf"):
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        return "\n\n".join(page.extract_text() or "" for page in reader.pages)
    return data.decode("utf-8", errors="replace")


def build_embedder(s: Settings) -> Embedder:
    if s.embedder == "fastembed":
        return FastEmbedEmbedder(s.embedding_model, s.embedding_dim)
    if s.embedder == "openai":
        return OpenAICompatibleEmbedder(
            s.openai_base_url, s.openai_api_key, s.embedding_model, s.embedding_dim
        )
    return HashEmbedder(s.embedding_dim)


def build_service(s: Settings, client: QdrantClient | None = None) -> RagService:
    if client is None:
        client = (
            QdrantClient(location=":memory:")
            if s.qdrant_url == ":memory:"
            else QdrantClient(url=s.qdrant_url, api_key=s.qdrant_api_key)
        )
    store = QdrantStore(client, s.collection, build_embedder(s))
    store.ensure_collection()
    llm: LLM = (
        OpenAICompatibleLLM(s.openai_base_url, s.openai_api_key, s.chat_model)
        if s.llm == "openai"
        else ExtractiveLLM()
    )
    reranker: Reranker = LexicalReranker() if s.reranker == "lexical" else NoReranker()
    return RagService(store, llm, reranker, s)
