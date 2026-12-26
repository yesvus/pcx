---
type: note
created: 2026-01-18
updated: 2026-02-22
status: active
sensitivity: private
tags: [postgres, pgvector, database, performance]
---

# Postgres and pgvector Tuning Guide

Tuning notes for running hybrid full-text and dense vector search on PostgreSQL 16 with `pgvector`.

## HNSW Index Parameters

When building an HNSW index on 384-dimensional cosine vectors:

- `m = 16` balances recall against index memory footprint.
- `ef_construction = 128` produces cleaner graph connectivity during builds at moderate CPU cost.
- `ef_search = 64` is a sensible default at query time; raise it to `100` for high-recall benchmarks.

```sql
CREATE INDEX chunks_embedding_hnsw_idx
ON chunks USING hnsw (embedding vector_cosine_ops)
WITH (m = 16, ef_construction = 128);
```

## Memory and Autovacuum

- Set `maintenance_work_mem = 1GB` during bulk ingestion so HNSW graphs build in RAM.
- Keep `shared_buffers` at 25% of container memory limit.
- Tune `autovacuum_vacuum_scale_factor = 0.05` on high-churn chunk tables to prevent bloat.

## Connection Pooling with PgBouncer

Place PgBouncer in transaction pooling mode in front of Postgres. Keep prepared statements disabled or use PgBouncer 1.21+ protocol-level tracking. Related: [[hybrid-search-design]].

#postgres #pgvector #hnsw #pgbouncer
