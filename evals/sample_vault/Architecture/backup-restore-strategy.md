---
type: architecture
created: 2026-02-10
updated: 2026-03-08
status: active
sensitivity: private
tags: [backups, restic, disaster-recovery, infrastructure]
---

# Backup and Restore Strategy

Policy for keeping stateful services recoverable across cloud and home nodes.

## The 3-2-1 Backup Rule

Maintain at least three copies of critical data, across two different media types, with one copy stored off-site in encrypted object storage.

## Encrypted Snapshots with restic

Daily CronJobs run `restic` backups against database dumps and persistent volumes, pushing encrypted repositories to S3-compatible R2 object storage:

- Keep 7 daily, 4 weekly, and 6 monthly snapshots.
- Rotate repository passwords annually and store recovery keys offline.
- Run `restic check --read-data-subset=5%` every Sunday.

## Quarterly Restore Drill Checklist

An untested backup is not a backup. Every quarter:

1. Restore the latest Postgres dump into an isolated namespace.
2. Verify row counts and application health endpoints.
3. Measure RTO (target under 30 minutes) and RPO (target under 24 hours).
4. Record drill duration in the runbook and cross-link [[k3s-upgrade-runbook]].

#backups #restic #disaster-recovery
