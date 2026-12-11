import io

from fastapi.testclient import TestClient
from pypdf import PdfWriter


def test_health(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok", "chunks": 0}


def test_ingest_search_ask_delete(client: TestClient) -> None:
    r = client.post(
        "/documents",
        json={"doc_id": "kb/payments", "text": "E4021 means the webhook signature was rejected."},
    )
    assert r.status_code == 200 and r.json()["chunks"] == 1
    client.post("/documents", json={"doc_id": "kb/leave", "text": "Two vacation days per month."})

    s = client.post("/search", json={"question": "E4021 webhook", "top_k": 1}).json()
    assert s["sources"][0]["doc_id"] == "kb/payments" and s["sources"][0]["n"] == 1

    a = client.post("/ask", json={"question": "What is E4021?"}).json()
    assert a["answer"].endswith("[1]") and a["invalid_citations"] == []

    assert client.delete("/documents/kb/payments").status_code == 204
    s = client.post("/search", json={"question": "E4021 webhook"}).json()
    assert all(src["doc_id"] != "kb/payments" for src in s["sources"])


def test_validation_errors(client: TestClient) -> None:
    assert client.post("/documents", json={"doc_id": "bad id!", "text": "x"}).status_code == 422
    assert client.post("/ask", json={"question": ""}).status_code == 422
    assert client.post("/search", json={"question": "x", "mode": "fuzzy"}).status_code == 422


def test_upload_text_and_reject_unknown_type(client: TestClient) -> None:
    r = client.post(
        "/documents/upload",
        files={"file": ("notes.md", b"# Notes\n\nRotate keys monthly.", "text/markdown")},
    )
    assert r.status_code == 200 and r.json() == {"doc_id": "notes.md", "chunks": 1}
    r = client.post(
        "/documents/upload", files={"file": ("x.exe", b"MZ", "application/octet-stream")}
    )
    assert r.status_code == 415


def test_upload_pdf_without_text_layer_is_422(client: TestClient) -> None:
    buf = io.BytesIO()
    w = PdfWriter()
    w.add_blank_page(width=200, height=200)
    w.write(buf)
    r = client.post(
        "/documents/upload", files={"file": ("scan.pdf", buf.getvalue(), "application/pdf")}
    )
    assert r.status_code == 422


def test_ask_returns_502_when_llm_fails(client: TestClient) -> None:
    class Broken:
        def answer(self, question: str, hits: list[object]) -> str:
            raise RuntimeError("model down")

    client.app.state.service.llm = Broken()  # type: ignore[attr-defined]
    client.post("/documents", json={"doc_id": "d", "text": "some text here"})
    assert client.post("/ask", json={"question": "text?"}).status_code == 502
