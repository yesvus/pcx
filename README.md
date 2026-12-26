# PCX — Personal Context Server

Self-hosted Markdown Personal Knowledge Base (PKB) and hybrid RAG MCP server, designed to run cluster-native on k3s with CloudNativePG (CNPG) and `pgvector`.

## Key Features

- **Hybrid Search:** Combines PostgreSQL full-text search (BM25 / `tsvector` GIN) and dense vector similarity (`pgvector` HNSW) with Reciprocal Rank Fusion (RRF).
- **Pluggable Embeddings:** Defaults to cluster-local CPU ONNX via `fastembed` (`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, 384 dims) for zero data egress across English and Turkish notes, or switch to any OpenAI-compatible API endpoint.
- **Optional Reranker:** Pluggable second-stage cross-encoder reranking (`PCX_RERANKER_PROVIDER=fastembed`, default `none`) using `Xenova/ms-marco-MiniLM-L-6-v2` with lazy model loading and candidate over-fetching.
- **Wikilink Graph Traversal:** Extracts `[[wikilinks]]` and Markdown links to traverse outgoing links and backlinks across notes.
- **Policy Enforcement Point (PEP):** Default-deny access for `sensitivity: restricted` notes and restricted prefixes (`People/`, `Health/`, `Finance/`), read-only guard on `Archive/`, strict path normalization, and metadata-only structured audit logging (never logs note contents or secrets).
- **Partial Section Editing:** `update_section` supports `replace`, `append`, and `prepend` operations on individual Markdown headings without rewriting entire notes.

## Quickstart

```bash
# Start Postgres with pgvector
docker compose up -d postgres

# Install dependencies (add --extra local-embed for FastEmbed ONNX)
uv sync

# Initialize database schema
uv run pcx migrate

# Ingest a Markdown vault
uv run pcx ingest ./path/to/vault

# Run the MCP server (streamable HTTP on :8080, /healthz)
uv run pcx serve

# Export notes back to plain Markdown files
uv run pcx export ./out
```

## MCP Tools

| Tool | Purpose |
| --- | --- |
| `search_notes` | Hybrid (BM25 + vector), BM25-only, or vector-only search with folder, type, status, and tag filters. |
| `read_note` | Read a note by vault-relative path along with frontmatter metadata, outgoing links, and incoming backlinks. |
| `list_notes` | List note summaries filtered by prefix, type, status, or tag. |
| `get_related_notes` | Traverse outgoing `[[wikilinks]]` and incoming backlinks up to the requested depth. |
| `append_inbox` | Capture a quick entry into a timestamped Markdown note under `Inbox/`. |
| `upsert_note` | Create or replace a Markdown note, updating heading-aware chunks, links, and embeddings. |
| `update_section` | Replace, append to, or prepend to a single Markdown heading section in an existing note. |

## Phase 2 Retrieval Evaluation

Reproduce the retrieval benchmark against the bilingual (EN/TR) sample vault with:

```bash
uv run python -m evals.run_eval \
  --vault evals/sample_vault \
  --questions evals/sample_questions.yaml \
  --provider fastembed \
  --top-k 5
```

Verified results with local CPU ONNX embeddings (`fastembed`, `paraphrase-multilingual-MiniLM-L12-v2`):

| Mode | MRR | Notes |
| --- | ---: | --- |
| `bm25` | `0.767` | Lexical baseline; cross-lingual EN↔TR Hit@1 is `0.000`. |
| `vector` | `0.950` | Lifts cross-lingual EN↔TR Hit@1 from `0.000` to `0.833`. |
| `hybrid` | `0.852` | RRF fusion combining lexical precision with multilingual semantic recall. |

## Architecture

See [docs/DESIGN.md](docs/DESIGN.md) for architecture details and design decisions.
