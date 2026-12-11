# Changelog

## [0.1.0] - 2026-12-12
### Added
- FastAPI service: ingest (JSON and PDF/TXT/MD upload), delete, search, ask, health.
- Qdrant store with named dense and BM25-style sparse vectors (IDF modifier), hybrid search fused with RRF in Qdrant, `doc_id` filtering, and idempotent re-ingest.
- Pluggable embedders (hash, fastembed, OpenAI-compatible), rerankers (lexical, none) and LLMs (extractive, OpenAI-compatible), with citation validation.
- 25 pytest tests (in-memory Qdrant, MockTransport), ruff and mypy --strict config, and a CI workflow.
- Retrieval eval script and synthetic labelled fixture.
- Dockerfile and docker-compose with Qdrant.
