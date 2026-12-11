from __future__ import annotations

import zlib
from collections import Counter

from .text import tokenize

# 2^31 - 1: sparse indices must fit Qdrant's uint32 index space; collisions are rare
# for small vocabularies and only slightly blur scores.
_INDEX_SPACE = 2_147_483_647


def term_index(term: str) -> int:
    return zlib.crc32(term.encode("utf-8")) % _INDEX_SPACE


def bm25_doc_vector(
    text: str, *, k1: float = 1.2, b: float = 0.75, avg_len: float = 120.0
) -> tuple[list[int], list[float]]:
    """BM25 term-frequency part for a document.

    The IDF part is applied by Qdrant at query time (sparse vector `modifier=IDF`), so the
    document side only stores the saturated, length-normalised term frequency.
    """
    tokens = tokenize(text)
    if not tokens:
        return [], []
    counts = Counter(tokens)
    norm = k1 * (1 - b + b * len(tokens) / avg_len)
    merged: dict[int, float] = {}
    for term, tf in counts.items():
        idx = term_index(term)
        merged[idx] = merged.get(idx, 0.0) + tf * (k1 + 1) / (tf + norm)
    indices = sorted(merged)
    return indices, [merged[i] for i in indices]


def bm25_query_vector(text: str) -> tuple[list[int], list[float]]:
    """Query side: each distinct query term with weight 1 (IDF is added by Qdrant)."""
    indices = sorted({term_index(t) for t in tokenize(text)})
    return indices, [1.0] * len(indices)
