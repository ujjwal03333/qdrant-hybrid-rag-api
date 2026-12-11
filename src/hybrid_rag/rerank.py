from __future__ import annotations

import itertools
from typing import Protocol

from .store import Hit
from .text import tokenize


class Reranker(Protocol):
    def rerank(self, query: str, hits: list[Hit], top_n: int) -> list[Hit]: ...


class NoReranker:
    def rerank(self, query: str, hits: list[Hit], top_n: int) -> list[Hit]:
        return hits[:top_n]


class LexicalReranker:
    """Cheap second pass: query-term coverage plus in-order bigram matches.

    A stand-in for a cross-encoder. Implement `Reranker` to plug in Cohere Rerank,
    a bge-reranker endpoint, or fastembed's cross-encoders.
    """

    def rerank(self, query: str, hits: list[Hit], top_n: int) -> list[Hit]:
        q = tokenize(query)
        if not q:
            return hits[:top_n]
        q_set = set(q)
        bigrams = [f"{a} {b}" for a, b in itertools.pairwise(q)]
        scored = []
        for rank, h in enumerate(hits):
            toks = tokenize(h.chunk.text)
            coverage = len(q_set & set(toks)) / len(q_set)
            joined = f" {' '.join(toks)} "
            bg = sum(f" {b} " in joined for b in bigrams) / len(bigrams) if bigrams else 0.0
            prior = 1 / (rank + 1) / 100  # keep first-stage order on ties
            scored.append(Hit(chunk=h.chunk, score=coverage + 0.5 * bg + prior))
        return sorted(scored, key=lambda h: h.score, reverse=True)[:top_n]
