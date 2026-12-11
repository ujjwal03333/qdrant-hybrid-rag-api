import httpx

from hybrid_rag.embeddings import HashEmbedder, OpenAICompatibleEmbedder
from hybrid_rag.llm import OpenAICompatibleLLM, cited_numbers
from hybrid_rag.service import RagService
from hybrid_rag.store import Hit
from hybrid_rag.text import Chunk

DOCS = {
    "payments": "Error E4021 means the webhook signature was rejected. Rotate the webhook secret.",
    "oncall": "Acknowledge a SEV1 page within five minutes. SEV3 waits for the next business day.",
    "leave": "Employees accrue two vacation days per month.",
}


def _ingest(service: RagService) -> None:
    for doc_id, text in DOCS.items():
        service.ingest_text(doc_id, text)


def test_each_mode_finds_the_right_document(service: RagService) -> None:
    _ingest(service)
    for mode in ("dense", "sparse", "hybrid"):
        hits = service.search("what does E4021 mean", mode=mode, top_k=2)
        assert hits and hits[0].chunk.doc_id == "payments", mode


def test_reingest_replaces_old_chunks(service: RagService) -> None:
    service.ingest_text("doc", "first version about rollbacks")
    service.ingest_text("doc", "second version about deploys")
    assert service.store.count() == 1
    assert "second" in service.search("deploys", top_k=1)[0].chunk.text


def test_doc_filter_and_delete(service: RagService) -> None:
    _ingest(service)
    hits = service.search("days", doc_id="leave", top_k=5)
    assert {h.chunk.doc_id for h in hits} == {"leave"}
    service.store.delete_document("leave")
    assert all(h.chunk.doc_id != "leave" for h in service.search("vacation days", top_k=5))


def test_stopword_only_query_in_sparse_mode_returns_nothing(service: RagService) -> None:
    _ingest(service)
    assert service.search("the of and", mode="sparse") == []


def test_ask_returns_cited_extractive_answer(service: RagService) -> None:
    _ingest(service)
    ans = service.ask("How fast must I acknowledge a SEV1 page?")
    assert "five minutes" in ans.answer and ans.answer.endswith("[1]")
    assert ans.sources[0].chunk.doc_id == "oncall"
    assert ans.invalid_citations == []


def test_ask_flags_invented_citations(service: RagService) -> None:
    _ingest(service)

    class Liar:
        def answer(self, question: str, hits: list[Hit]) -> str:
            return "Made up [1][9]."

    service.llm = Liar()
    assert service.ask("E4021?", top_k=2).invalid_citations == [9]


def test_cited_numbers() -> None:
    assert cited_numbers("a [2] b [1][2] c") == [1, 2]


def test_openai_compatible_llm_sends_sources_and_parses_reply() -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["body"] = request.read().decode()
        return httpx.Response(200, json={"choices": [{"message": {"content": " It is [1]. "}}]})

    client = httpx.Client(base_url="http://fake/v1", transport=httpx.MockTransport(handler))
    llm = OpenAICompatibleLLM("http://fake/v1", "k", "m", client=client)
    hit = Hit(Chunk("d#0", "d", 0, "Some fact."), 1.0)
    assert llm.answer("q?", [hit]) == "It is [1]."
    assert seen["path"] == "/v1/chat/completions"
    assert "[1] (d#0)" in str(seen["body"])


def test_openai_compatible_embedder_validates_dimensions() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.1, 0.2]}]})

    client = httpx.Client(base_url="http://fake/v1", transport=httpx.MockTransport(handler))
    ok = OpenAICompatibleEmbedder("http://fake/v1", "k", "m", dim=2, client=client)
    assert ok.embed_query("x") == [0.1, 0.2]
    bad = OpenAICompatibleEmbedder("http://fake/v1", "k", "m", dim=3, client=client)
    try:
        bad.embed_query("x")
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError")


def test_hash_embedder_is_deterministic_and_normalised() -> None:
    e = HashEmbedder(64)
    v = e.embed_query("hello world")
    assert v == e.embed_documents(["hello world"])[0]
    assert abs(sum(x * x for x in v) - 1) < 1e-9
