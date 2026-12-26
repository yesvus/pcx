---
type: archive
created: 2024-03-12
updated: 2025-01-09
status: archived
sensitivity: private
tags: [archive, ci, jenkins, deprecated]
---

# Legacy Jenkins CI Pipeline Notes (2024)

Archived notes from the retired Jenkins controller before migrating all repositories to GitHub Actions.

## Declarative Pipeline Overview

Builds ran on static Groovy shared library agents with `Jenkinsfile` definitions committed in each repository. Plugin upgrades frequently broke pipeline compatibility and required manual controller restarts.

## Reason for Retirement

- High maintenance overhead keeping Jenkins plugins and JVM agents patched.
- Poor pull-request status feedback compared to native GitHub Actions checks.
- Replaced by ephemeral container runners managed via GitOps.

#archive #jenkins #ci
