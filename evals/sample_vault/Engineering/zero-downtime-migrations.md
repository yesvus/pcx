---
type: note
created: 2026-01-25
updated: 2026-02-14
status: active
sensitivity: private
tags: [postgres, migrations, reliability, backend]
---

# Zero-Downtime Schema Migrations

Guidelines for evolving relational database schemas on live services without taking write locks that stall user requests.

## Expand-and-Contract Pattern

Break incompatible schema changes into four safe deployments:

1. **Expand**: add the new nullable column or table alongside the old structure.
2. **Dual write**: update application code to write both old and new representations.
3. **Backfill**: copy historical rows in throttled batches (e.g., 1,000 rows per transaction with short sleeps).
4. **Contract**: switch reads to the new column, drop legacy reads, and remove the old column in a later release.

## Safe Constraint Validation

Never add a `NOT NULL` or foreign-key constraint directly on a hot table. Instead, add it as `NOT VALID` and validate separately so Postgres only takes a `ShareUpdateExclusiveLock`:

```sql
ALTER TABLE orders
  ADD CONSTRAINT fk_orders_account
  FOREIGN KEY (account_id) REFERENCES accounts(id) NOT VALID;
ALTER TABLE orders VALIDATE CONSTRAINT fk_orders_account;
```

Always set `lock_timeout = '2s'` and `statement_timeout = '15s'` at the start of every migration script. See also [[postgres-pgvector-tuning]].

#migrations #database #reliability
