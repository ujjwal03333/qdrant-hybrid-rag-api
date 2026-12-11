from __future__ import annotations

import uuid
import warnings
from dataclasses import dataclass
from typing import Literal

from qdrant_client import QdrantClient, models

from .embeddings import Embedder
from .sparse import bm25_doc_vector, bm25_query_vector
from .text import Chunk

SearchMode = Literal["dense", "sparse", "hybrid"]
DENSE = "dense"
SPARSE = "bm25"


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


def point_id(chunk_id: str) -> str:
    """Stable UUID per chunk id, so re-ingesting a document overwrites its points."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


class QdrantStore:
    """One collection with a named dense vector and a BM25-style sparse vector.

    Hybrid search runs both as Qdrant prefetches and fuses them server-side with
    reciprocal rank fusion (`FusionQuery(fusion=RRF)`).
    """

    def __init__(self, client: QdrantClient, collection: str, embedder: Embedder) -> None:
        self.client = client
        self.collection = collection
        self.embedder = embedder

    def ensure_collection(self) -> None:
        if self.client.collection_exists(self.collection):
            return
        self.client.create_collection(
            self.collection,
            vectors_config={
                DENSE: models.VectorParams(size=self.embedder.dim, distance=models.Distance.COSINE)
            },
            sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )
        with warnings.catch_warnings():
            # Local (in-process) Qdrant ignores payload indexes and warns; servers use them.
            warnings.simplefilter("ignore", UserWarning)
            self.client.create_payload_index(
                self.collection, "doc_id", models.PayloadSchemaType.KEYWORD
            )

    def upsert(self, chunks: list[Chunk]) -> int:
        if not chunks:
            return 0
        dense = self.embedder.embed_documents([c.text for c in chunks])
        points = []
        for chunk, vec in zip(chunks, dense, strict=True):
            idx, vals = bm25_doc_vector(chunk.text)
            points.append(
                models.PointStruct(
                    id=point_id(chunk.id),
                    vector={DENSE: vec, SPARSE: models.SparseVector(indices=idx, values=vals)},
                    payload={
                        "chunk_id": chunk.id,
                        "doc_id": chunk.doc_id,
                        "index": chunk.index,
                        "text": chunk.text,
                        "metadata": dict(chunk.metadata),
                    },
                )
            )
        self.client.upsert(self.collection, points=points, wait=True)
        return len(points)

    def delete_document(self, doc_id: str) -> None:
        self.client.delete(
            self.collection,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))
                    ]
                )
            ),
            wait=True,
        )

    def count(self) -> int:
        return self.client.count(self.collection, exact=True).count

    def search(
        self, query: str, *, mode: SearchMode = "hybrid", limit: int = 20, doc_id: str | None = None
    ) -> list[Hit]:
        flt = (
            models.Filter(
                must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))]
            )
            if doc_id
            else None
        )
        idx, vals = bm25_query_vector(query)
        sparse_q = models.SparseVector(indices=idx, values=vals)

        if mode == "sparse" and not idx:
            return []
        if mode == "dense" or (mode == "hybrid" and not idx):
            res = self.client.query_points(
                self.collection,
                query=self.embedder.embed_query(query),
                using=DENSE,
                limit=limit,
                query_filter=flt,
                with_payload=True,
            )
        elif mode == "sparse":
            res = self.client.query_points(
                self.collection,
                query=sparse_q,
                using=SPARSE,
                limit=limit,
                query_filter=flt,
                with_payload=True,
            )
        else:
            res = self.client.query_points(
                self.collection,
                prefetch=[
                    models.Prefetch(
                        query=self.embedder.embed_query(query), using=DENSE, limit=limit, filter=flt
                    ),
                    models.Prefetch(query=sparse_q, using=SPARSE, limit=limit, filter=flt),
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=limit,
                with_payload=True,
            )
        return [_to_hit(p) for p in res.points]


def _to_hit(p: models.ScoredPoint) -> Hit:
    pl = p.payload or {}
    chunk = Chunk(
        id=str(pl["chunk_id"]),
        doc_id=str(pl["doc_id"]),
        index=int(pl["index"]),
        text=str(pl["text"]),
        metadata=dict(pl.get("metadata") or {}),
    )
    return Hit(chunk=chunk, score=float(p.score))
