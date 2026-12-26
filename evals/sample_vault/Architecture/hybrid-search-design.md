---
type: architecture
created: 2026-02-06
updated: 2026-03-15
status: active
sensitivity: private
tags: [rag, search, embeddings, architecture]
---

# Hybrid Search Design

Architecture notes for combining lexical BM25 retrieval with dense semantic vector search inside the personal knowledge base.

## Reciprocal Rank Fusion (RRF)

Combine BM25 rank and cosine-similarity vector rank using Reciprocal Rank Fusion with constant `k = 60`:

```text
score(d) = 1 / (60 + rank_bm25(d)) + 1 / (60 + rank_vector(d))
```

RRF avoids brittle score calibration between unbounded BM25 weights and bounded cosine similarities.

## Heading-Aware Chunking

Split Markdown documents along heading boundaries before enforcing a soft character budget (`1200` chars with `150` chars overlap). Preserving the `heading_path` prefix improves precision for multi-section notes.

## Cross-Lingual Embeddings

Use `intfloat/multilingual-e5-small` (384 dimensions) with `query: ` and `passage: ` prefixes so English questions can retrieve Turkish planning notes and Turkish questions can retrieve English engineering docs. Storage tuning is documented in [[postgres-pgvector-tuning]].

#rag #hybrid-search #rrf #embeddings
