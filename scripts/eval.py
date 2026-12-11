"""Retrieval eval: recall@1, recall@3 and MRR per search mode on a labelled fixture.

    python scripts/eval.py                 # offline: in-memory Qdrant + HashEmbedder
    RAG_EMBEDDER=fastembed python scripts/eval.py   # local ONNX model (downloads once)

Each "## " section of eval/corpus/handbook.md is ingested as its own document
(handbook-0 ... handbook-9). The fixture is small and synthetic: treat results as a
pipeline check, not a benchmark.
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from hybrid_rag.config import Settings
from hybrid_rag.service import RagService, build_service

ROOT = Path(__file__).resolve().parent.parent / "eval"


@dataclass(frozen=True)
class Row:
    config: str
    recall_at_1: float
    recall_at_3: float
    mrr: float


def load_fixture(svc: RagService) -> list[dict[str, str]]:
    text = (ROOT / "corpus" / "handbook.md").read_text(encoding="utf-8")
    sections = re.split(r"\n(?=## )", text)[1:]
    for i, section in enumerate(sections):
        svc.ingest_text(f"handbook-{i}", section)
    questions: list[dict[str, str]] = json.loads((ROOT / "questions.json").read_text())
    return questions


def run_eval(settings: Settings | None = None) -> list[Row]:
    svc = build_service(settings or Settings(qdrant_url=":memory:"))
    questions = load_fixture(svc)
    configs = [
        ("dense", "dense", False),
        ("sparse (bm25)", "sparse", False),
        ("hybrid (rrf)", "hybrid", False),
        ("hybrid + rerank", "hybrid", True),
    ]
    rows = []
    for name, mode, rerank in configs:
        hit1 = hit3 = 0
        rr = 0.0
        for q in questions:
            hits = svc.search(q["question"], mode=mode, top_k=10, rerank=rerank)  # type: ignore[arg-type]
            docs = [h.chunk.doc_id for h in hits]
            rank = docs.index(q["expected_doc"]) if q["expected_doc"] in docs else -1
            hit1 += rank == 0
            hit3 += 0 <= rank < 3
            rr += 1 / (rank + 1) if rank >= 0 else 0.0
        n = len(questions)
        rows.append(Row(name, hit1 / n, hit3 / n, rr / n))
    return rows


def main() -> int:
    settings = Settings()
    if settings.qdrant_url != ":memory:":
        settings = settings.model_copy(update={"collection": "eval_fixture"})
    rows = run_eval(settings)
    print(f"embedder={settings.embedder} qdrant={settings.qdrant_url}")
    print(f"{'config':<17} {'recall@1':>8} {'recall@3':>8} {'MRR':>6}")
    for r in rows:
        print(f"{r.config:<17} {r.recall_at_1:>8.2f} {r.recall_at_3:>8.2f} {r.mrr:>6.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
