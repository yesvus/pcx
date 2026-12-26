---
type: note
created: 2026-02-02
updated: 2026-03-10
status: active
sensitivity: private
tags: [observability, prometheus, alerting, slo]
---

# Observability and Alerting Rules

How the Atlas platform keeps alerts actionable and minimizes on-call noise.

## SLO Burn-Rate Alerts

Instead of paging on transient CPU spikes, alert on multi-window SLO error-budget burn-rate thresholds:

- **Fast burn (page)**: 14.4x burn rate across both 5m and 1h windows (2% budget gone in 1 hour).
- **Slow burn (ticket)**: 3x burn rate across both 6h and 3d windows.

## Prometheus Recording Rules

Precompute expensive error ratios and p99 latency histograms with recording rules so dashboards load quickly and alert evaluations stay under 50ms.

## Alert Fatigue Triage

Every week, review the top five firing alerts:

- Delete alerts that required zero human action over the past 30 days.
- Convert noisy threshold alerts into symptom-based alerts tied to user-facing latency or failure rates.
- Attach a direct runbook link (such as [[k3s-upgrade-runbook]]) to every paging alert annotation.

## Structured Logging with Loki

Emit JSON logs with `trace_id`, `service`, `outcome`, and `latency_ms`. Never log raw payloads, tokens, or personal fields.

#observability #prometheus #slo #loki
