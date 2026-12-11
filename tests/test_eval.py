import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from eval import run_eval
from hybrid_rag.config import Settings


def test_eval_runs_offline_and_metrics_are_bounded() -> None:
    rows = run_eval(Settings(qdrant_url=":memory:", embedder="hash", _env_file=None))  # type: ignore[call-arg]
    assert [r.config for r in rows] == ["dense", "sparse (bm25)", "hybrid (rrf)", "hybrid + rerank"]
    for r in rows:
        assert 0 <= r.recall_at_1 <= r.recall_at_3 <= 1
        assert 0 <= r.mrr <= 1
