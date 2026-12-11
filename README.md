# qdrant-hybrid-rag-api

A FastAPI service for retrieval-augmented generation on Qdrant. It ingests text, Markdown and PDFs, stores a dense embedding and a BM25-style sparse vector for each chunk, runs hybrid search fused inside Qdrant, optionally reranks, and returns answers with numbered citations from a pluggable LLM.

## Architecture

```
POST /documents, /documents/upload
   │  extract text (pypdf for PDFs) → chunk (paragraph packing, overlap)
   ▼
 Qdrant collection "documents"
   ├─ named dense vector "dense"   (cosine; Embedder: hash | fastembed | OpenAI-compatible)
   └─ sparse vector "bm25"         (BM25 term-frequency on write, IDF applied by Qdrant)

POST /search, /ask
   │  query_points(prefetch=[dense top-N, sparse top-N], query=FusionQuery(RRF))
   ▼
 rerank (lexical | none, behind a Reranker protocol)
   ▼
 LLM (extractive offline | any OpenAI-compatible chat API) → answer with [n] citations
   └─ invalid_citations lists any [n] that doesn't match a returned source
```

Design choices:
- **Fusion runs in Qdrant.** Both retrievers are prefetches in one `query_points` call and are merged with reciprocal rank fusion, so there's one round trip and no score calibration in Python.
- **Sparse BM25 without a model.** Documents store saturated, length-normalised term frequencies at stable hashed indices. The collection's sparse vector uses `modifier=IDF`, so Qdrant computes IDF from the live corpus and no vocabulary file is needed.
- **Re-ingest is idempotent.** Point IDs are UUIDv5 of `doc_id#chunk`, and old chunks for a `doc_id` are deleted first, so an edited document never leaves stale chunks behind.
- **Everything external is a protocol.** `Embedder`, `Reranker` and `LLM` are small protocols. Tests use the in-process Qdrant (`:memory:`), a deterministic hash embedder, an extractive "LLM" and `httpx.MockTransport`, so they run with no network.

## Run

Locally (in-memory Qdrant, no model, no keys):

```bash
uv venv && uv pip install -e . pytest ruff mypy
uvicorn hybrid_rag.api:app --reload
curl -X POST localhost:8000/documents -H 'content-type: application/json' \
  -d '{"doc_id":"kb/payments","text":"E4021 means the webhook signature was rejected."}'
curl -X POST localhost:8000/ask -H 'content-type: application/json' -d '{"question":"What is E4021?"}'
```

With Qdrant and a real model (Ollama on the host shown here; any OpenAI-compatible endpoint works):

```bash
ollama pull llama3.2 && ollama pull nomic-embed-text
RAG_LLM=openai RAG_EMBEDDER=openai RAG_EMBEDDING_MODEL=nomic-embed-text RAG_EMBEDDING_DIM=768 \
  docker compose up --build
```

`RAG_EMBEDDER=fastembed` (with `pip install .[fastembed]`) uses a local ONNX model instead. All settings are in `.env.example`.

| Endpoint | |
|---|---|
| `POST /documents` | `{doc_id, text, metadata?}` → chunks written |
| `POST /documents/upload` | multipart `.pdf/.txt/.md`, 20 MB max; 422 for PDFs with no text layer |
| `DELETE /documents/{doc_id}` | remove a document's chunks |
| `POST /search` | `{question, mode: dense\|sparse\|hybrid, top_k?, doc_id?}` → ranked sources |
| `POST /ask` | same body → `{answer, sources, invalid_citations}`; 502 if the LLM call fails |
| `GET /health` | status and chunk count |

## Tests and eval

```bash
pytest -q                     # 25 tests, offline
ruff check . && ruff format --check . && mypy
python scripts/eval.py        # recall@1/3 and MRR per mode on eval/
```

Offline eval (in-memory Qdrant, hash embedder, 18 questions over a 10-section synthetic handbook):

```
config            recall@1 recall@3    MRR
dense                 0.89     0.94  0.919
sparse (bm25)         0.89     0.94  0.917
hybrid (rrf)          0.94     0.94  0.956
hybrid + rerank       0.94     0.94  0.956
```

The hash embedder is lexical, not semantic, and the fixture is tiny and synthetic. These numbers show the pipeline works end to end; they don't measure retrieval quality. Run the eval with `RAG_EMBEDDER=fastembed` or a real embedding endpoint for a meaningful comparison. I haven't published such a run.

## Limitations

- Only tested against Qdrant's in-process local mode. The Docker Compose file and server path are written for Qdrant ≥ 1.10 (sparse IDF modifier) but weren't run on the machine where this was built, because Docker isn't available there.
- The lexical reranker is a placeholder; a cross-encoder would be the real upgrade.
- PDF extraction reads the text layer only, with no OCR or layout/table handling.
- No auth, rate limiting or multi-tenant isolation. Put it behind a gateway before exposing it.
- Sparse indices are CRC32 hashes, so rare collisions slightly blur BM25 scores.
- `/ask` isn't streamed.

## License

MIT. Work on this project was done with help from an AI coding assistant; I reviewed it and the tests run offline.
