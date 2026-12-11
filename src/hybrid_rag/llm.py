from __future__ import annotations

import re
from typing import Protocol

import httpx

from .store import Hit

SYSTEM_PROMPT = (
    "Answer using only the numbered sources. Cite every claim like [1] or [2][3]. "
    "If the sources do not contain the answer, say you don't know. Never cite a number "
    "that is not listed."
)


def format_sources(hits: list[Hit]) -> str:
    return "\n\n".join(
        f"[{i}] ({h.chunk.doc_id}#{h.chunk.index})\n{h.chunk.text}" for i, h in enumerate(hits, 1)
    )


def cited_numbers(answer: str) -> list[int]:
    return sorted({int(n) for n in re.findall(r"\[(\d+)\]", answer)})


class LLM(Protocol):
    def answer(self, question: str, hits: list[Hit]) -> str: ...


class ExtractiveLLM:
    """No-model fallback: returns the best-matching sentence of the top source, cited.

    Keeps the API usable offline and makes tests deterministic.
    """

    def answer(self, question: str, hits: list[Hit]) -> str:
        if not hits:
            return "I don't know: no relevant sources were found."
        from .text import tokenize

        q = set(tokenize(question))
        sentences = re.split(r"(?<=[.!?])\s+", hits[0].chunk.text.strip())
        best = max(sentences, key=lambda s: len(q & set(tokenize(s))))
        return f"{best.strip()} [1]"


class OpenAICompatibleLLM:
    """Chat completions against any OpenAI-compatible server (OpenAI, Ollama /v1, vLLM)."""

    def __init__(
        self, base_url: str, api_key: str, model: str, client: httpx.Client | None = None
    ) -> None:
        self._model = model
        self._client = client or httpx.Client(
            base_url=base_url, headers={"Authorization": f"Bearer {api_key}"}, timeout=120
        )

    def answer(self, question: str, hits: list[Hit]) -> str:
        if not hits:
            return "I don't know: no relevant sources were found."
        resp = self._client.post(
            "/chat/completions",
            json={
                "model": self._model,
                "temperature": 0,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": f"Sources:\n{format_sources(hits)}\n\nQuestion: {question}",
                    },
                ],
            },
        )
        resp.raise_for_status()
        return str(resp.json()["choices"][0]["message"]["content"]).strip()
