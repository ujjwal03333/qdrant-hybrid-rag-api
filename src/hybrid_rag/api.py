from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field

from .config import Settings
from .service import RagService, build_service, extract_text
from .store import Hit, SearchMode

MAX_UPLOAD_BYTES = 20 * 1024 * 1024


class IngestText(BaseModel):
    doc_id: str = Field(min_length=1, max_length=200, pattern=r"^[\w.\-/]+$")
    text: str = Field(min_length=1)
    metadata: dict[str, str | int] = Field(default_factory=dict)


class IngestResult(BaseModel):
    doc_id: str
    chunks: int


class Query(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    mode: SearchMode = "hybrid"
    top_k: int | None = Field(default=None, ge=1, le=20)
    doc_id: str | None = None


class Source(BaseModel):
    n: int
    chunk_id: str
    doc_id: str
    score: float
    text: str


class SearchResult(BaseModel):
    sources: list[Source]


class AskResult(BaseModel):
    answer: str
    sources: list[Source]
    invalid_citations: list[int]


def _sources(hits: list[Hit]) -> list[Source]:
    return [
        Source(
            n=i,
            chunk_id=h.chunk.id,
            doc_id=h.chunk.doc_id,
            score=round(h.score, 6),
            text=h.chunk.text,
        )
        for i, h in enumerate(hits, 1)
    ]


def get_service(request: Request) -> RagService:
    svc: RagService = request.app.state.service
    return svc


# Module level so FastAPI can resolve the (postponed) annotation.
Svc = Annotated[RagService, Depends(get_service)]


def create_app(service: RagService | None = None, settings: Settings | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.service = service or build_service(settings or Settings())
        yield

    app = FastAPI(title="qdrant-hybrid-rag-api", version="0.1.0", lifespan=lifespan)

    @app.get("/health")
    def health(svc: Svc) -> dict[str, str | int]:
        return {"status": "ok", "chunks": svc.store.count()}

    @app.post("/documents", response_model=IngestResult)
    def ingest(body: IngestText, svc: Svc) -> IngestResult:
        return IngestResult(
            doc_id=body.doc_id, chunks=svc.ingest_text(body.doc_id, body.text, body.metadata)
        )

    @app.post("/documents/upload", response_model=IngestResult)
    async def upload(
        svc: Svc, file: Annotated[UploadFile, File()], doc_id: Annotated[str | None, Form()] = None
    ) -> IngestResult:
        name = file.filename or "upload"
        if not name.lower().endswith((".pdf", ".txt", ".md")):
            raise HTTPException(415, "Upload a .pdf, .txt or .md file.")
        data = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "File is larger than 20 MB.")
        try:
            text = extract_text(name, data)
        except Exception as exc:
            raise HTTPException(422, f"Could not read file: {exc}") from exc
        if not text.strip():
            raise HTTPException(422, "No extractable text (scanned PDFs need OCR first).")
        did = doc_id or name
        return IngestResult(doc_id=did, chunks=svc.ingest_text(did, text, {"filename": name}))

    @app.delete("/documents/{doc_id:path}", status_code=204)
    def delete(doc_id: str, svc: Svc) -> None:
        svc.store.delete_document(doc_id)

    @app.post("/search", response_model=SearchResult)
    def search(q: Query, svc: Svc) -> SearchResult:
        hits = svc.search(q.question, mode=q.mode, top_k=q.top_k, doc_id=q.doc_id)
        return SearchResult(sources=_sources(hits))

    @app.post("/ask", response_model=AskResult)
    def ask(q: Query, svc: Svc) -> AskResult:
        try:
            ans = svc.ask(q.question, mode=q.mode, top_k=q.top_k, doc_id=q.doc_id)
        except Exception as exc:  # upstream LLM/embedding failures
            raise HTTPException(502, f"Answer generation failed: {exc}") from exc
        return AskResult(
            answer=ans.answer,
            sources=_sources(ans.sources),
            invalid_citations=ans.invalid_citations,
        )

    return app


app = create_app()
