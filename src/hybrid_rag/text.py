from __future__ import annotations

import re
from dataclasses import dataclass, field

_TOKEN = re.compile(r"[^\W_]+", re.UNICODE)
_STOPWORD_TEXT = """
a an and are as at be but by can do does for from has have how i if in into is it its of on
or that the their them then there these they this to was were what when where which who why
will with you your
"""
STOPWORDS = frozenset(_STOPWORD_TEXT.split())


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens without stopwords or 1-character tokens."""
    return [t for t in _TOKEN.findall(text.lower()) if len(t) > 1 and t not in STOPWORDS]


@dataclass(frozen=True)
class Chunk:
    id: str
    doc_id: str
    index: int
    text: str
    metadata: dict[str, str | int] = field(default_factory=dict)


def chunk_text(text: str, doc_id: str, *, size: int = 800, overlap: int = 120) -> list[Chunk]:
    """Pack paragraphs into chunks of at most `size` chars, carrying `overlap` chars forward.

    Paragraphs longer than `size` are hard-split with the same overlap.
    """
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("require size > 0 and 0 <= overlap < size")

    paragraphs: list[str] = []
    for raw in re.split(r"\n\s*\n", text):
        p = raw.strip()
        if not p:
            continue
        if len(p) <= size:
            paragraphs.append(p)
        else:
            step = size - overlap
            paragraphs.extend(p[i : i + size] for i in range(0, len(p), step))

    pieces: list[str] = []
    current = ""
    for p in paragraphs:
        if current and len(current) + len(p) + 2 > size:
            pieces.append(current)
            tail = current[-overlap:] if overlap else ""
            current = f"{tail}\n\n{p}" if tail else p
            if len(current) > size:
                current = p
        else:
            current = f"{current}\n\n{p}" if current else p
    if current:
        pieces.append(current)

    return [Chunk(id=f"{doc_id}#{i}", doc_id=doc_id, index=i, text=t) for i, t in enumerate(pieces)]
