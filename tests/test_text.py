import pytest

from hybrid_rag.sparse import bm25_doc_vector, bm25_query_vector, term_index
from hybrid_rag.text import chunk_text, tokenize


def test_tokenize_drops_stopwords_and_short_tokens() -> None:
    assert tokenize("What is the E4021 error, a?") == ["e4021", "error"]


def test_chunk_text_respects_size_and_ids() -> None:
    text = "\n\n".join(f"Paragraph {i} " * 12 for i in range(8))
    chunks = chunk_text(text, "doc", size=300, overlap=40)
    assert len(chunks) > 1
    assert all(len(c.text) <= 300 for c in chunks)
    assert [c.id for c in chunks] == [f"doc#{i}" for i in range(len(chunks))]


def test_chunk_text_hard_splits_long_paragraph() -> None:
    assert [len(c.text) for c in chunk_text("x" * 1000, "d", size=400, overlap=0)] == [
        400,
        400,
        200,
    ]


@pytest.mark.parametrize(("size", "overlap"), [(0, 0), (10, 10), (10, -1)])
def test_chunk_text_rejects_bad_params(size: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        chunk_text("a", "d", size=size, overlap=overlap)


def test_bm25_vectors_are_sorted_and_saturating() -> None:
    idx, vals = bm25_doc_vector("deploy deploy deploy rollback")
    assert idx == sorted(idx)
    weights = dict(zip(idx, vals, strict=True))
    assert weights[term_index("deploy")] > weights[term_index("rollback")]
    assert weights[term_index("deploy")] < 3 * weights[term_index("rollback")]  # tf saturates


def test_bm25_query_vector_unit_weights_and_empty() -> None:
    idx, vals = bm25_query_vector("rollback rollback deploy")
    assert len(idx) == 2 and vals == [1.0, 1.0]
    assert bm25_query_vector("the of and") == ([], [])
