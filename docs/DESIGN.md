# PCX — Personal Context Server (Design v1)

PCX is a self-hosted, cluster-native Model Context Protocol (MCP) server for a Markdown Personal Knowledge Base (PKB) with hybrid search (BM25 + vector) and policy enforcement.

## Architecture

- **Language & Runtime:** Python 3.12+ (`FastMCP`, `pydantic`, `psycopg`, `pgvector`, `uv`).
- **Pluggable Storage (`DocumentStore`):**
  - v1 ships with `PostgresDocumentStore` (CNPG + `pgvector` HNSW + `tsvector` GIN + `document_links`) and `InMemoryDocumentStore` (unit tests).
  - Source-of-truth choice between pure CNPG+Barman vs Git+CNPG index remains decoupled behind `DocumentStore` and `pcx ingest` / `pcx export`.
- **Pluggable Embeddings (`EmbeddingProvider`):**
  - Default: cluster-local CPU ONNX via `fastembed` (`intfloat/multilingual-e5-small`, 384 dims) — zero external data egress, strong Turkish + English retrieval.
  - Optional: `OpenAICompatibleProvider` for API models (OpenAI, Gemini, OpenRouter) and `FakeEmbeddingProvider` for tests.
- **Policy Enforcement Point (PEP):**
  - Default-deny for `sensitivity: restricted` and restricted prefixes (`People/`, `Health/`, `Finance/`) unless caller `PolicyContext.allow_restricted=True`.
  - Hard write block on read-only prefixes (`Archive/`).
  - Strict path normalization and traversal protection.
  - Safe structured audit logging (never logs note contents or secrets).

## MCP Tools (v1)

1. `search_notes(query, mode="hybrid", prefix?, type?, status?, tag?, top_k=10)`
2. `read_note(path)`
3. `list_notes(prefix?, type?, status?, tag?)`
4. `get_related_notes(path, depth=1)`
5. `append_inbox(content, title?)`
6. `upsert_note(path, body, metadata?)`
7. `update_section(path, heading, content, operation="replace", create_if_missing=False)`

## Roadmap

- **Phase 1 (Current):** Core library, CNPG + pgvector store, local ONNX + API embedding providers, FastMCP server, CLI (`serve`, `ingest`, `export`, `migrate`), unit tests, Dockerfile.
- **Phase 2:** Evaluation harness (`evals/`) with 25-30 real PKB questions comparing BM25 vs Vector vs Hybrid (RRF) vs Reranker.
- **Phase 3:** Zincir k3s GitOps deployment (`ops` repo: CNPG + Barman, OpenBao/ESO, `cluster/auto-registrations/`, Authentik OAuth for external clients).
