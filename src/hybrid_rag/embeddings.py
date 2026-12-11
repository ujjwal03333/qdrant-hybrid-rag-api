from __future__ import annotations

import math
import zlib
from collections.abc import Sequence
from typing import Protocol

import httpx

from .text import tokenize


class Embedder(Protocol):
    dim: int

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class HashEmbedder:
    """Deterministic offline embedder (hashed words + character trigrams, L2-normalised).

    Not a semantic model. It lets tests and the eval run with no downloads or network.
    """

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def _embed(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for tok in tokenize(text):
            v[zlib.crc32(f"w:{tok}".encode()) % self.dim] += 1.0
            padded = f"#{tok}#"
            for i in range(len(padded) - 2):
                v[zlib.crc32(f"c:{padded[i : i + 3]}".encode()) % self.dim] += 0.3
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class FastEmbedEmbedder:
    """Local ONNX embeddings via fastembed (`pip install .[fastembed]`)."""

    def __init__(self, model: str, dim: int) -> None:
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model_name=model)
        self.dim = dim

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [list(map(float, v)) for v in self._model.embed(list(texts))]

    def embed_query(self, text: str) -> list[float]:
        return [float(x) for x in next(iter(self._model.query_embed(text)))]


class OpenAICompatibleEmbedder:
    """POST {base_url}/embeddings. Works with OpenAI, Ollama (/v1), vLLM and similar."""

    def __init__(
        self, base_url: str, api_key: str, model: str, dim: int, client: httpx.Client | None = None
    ) -> None:
        self.dim = dim
        self._model = model
        self._client = client or httpx.Client(
            base_url=base_url, headers={"Authorization": f"Bearer {api_key}"}, timeout=60
        )

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        resp = self._client.post("/embeddings", json={"model": self._model, "input": list(texts)})
        resp.raise_for_status()
        data = sorted(resp.json()["data"], key=lambda d: d["index"])
        vectors = [d["embedding"] for d in data]
        if len(vectors) != len(texts) or any(len(v) != self.dim for v in vectors):
            raise ValueError("embedding response has the wrong count or dimension")
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]
