---
type: runbook
created: 2026-01-12
updated: 2026-03-04
status: active
sensitivity: private
tags: [kubernetes, k3s, operations, runbook]
---

# k3s Cluster Upgrade Runbook

Standard procedure for upgrading the fictional Vela k3s cluster across minor versions without dropping traffic.

## Pre-flight Checklist

- Verify all nodes report `Ready` with `kubectl get nodes`.
- Confirm zero firing critical alerts in Alertmanager (see [[observability-alerting-rules]]).
- Check disk headroom on `/var/lib/rancher/k3s` (at least 15 GB free per server node).

## etcd Snapshot Backup

Take a named snapshot before touching any control-plane binary and ship it off-cluster via [[backup-restore-strategy]]:

```bash
k3s etcd-snapshot save --name pre-upgrade-v1-31
```

Confirm the snapshot checksum matches the copy uploaded to object storage.

## Canary Node Drain and Upgrade

1. Cordon and drain one worker node: `kubectl drain vela-w2 --ignore-daemonsets --delete-emptydir-data`.
2. Upgrade the k3s binary to the pinned target version using the Ansible playbook.
3. Restart `k3s-agent`, wait for `Ready`, and uncordon the node.
4. Observe pod restarts and latency for 15 minutes before rolling to the remaining nodes.

## Rollback Procedure

If API server errors exceed 1% during control-plane upgrade:

- Restore the pre-upgrade etcd snapshot with `k3s server --cluster-reset --cluster-reset-restore-path=<snapshot>`.
- Reinstall the previous k3s binary version and verify workload health.

#k3s #kubernetes #runbook
