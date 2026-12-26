---
type: project
created: 2026-02-19
updated: 2026-03-18
status: active
sensitivity: private
tags: [networking, wireguard, vlan, homelab]
---

# Home Lab Networking Topology

Reference layout for the fictional home lab rack and remote access mesh.

## WireGuard Mesh Topology

All remote laptops and cloud VPS nodes connect over a private WireGuard mesh (`10.42.0.0/24`) with persistent keepalives set to 25 seconds for NAT traversal. Peer keys are generated locally on each device.

## VLAN Segmentation

Separate untrusted smart-home appliances from personal workstations and management interfaces:

- **VLAN 10 (LAN)**: trusted laptops and desktops.
- **VLAN 20 (IoT)**: smart plugs, sensors, and cameras with no outbound initiate rights to VLAN 10.
- **VLAN 30 (Management)**: router UI, switch console, and IPMI ports reachable only over WireGuard.

## Split-Horizon DNS with CoreDNS

Internal hostnames (`*.lab.internal`) resolve to private mesh addresses inside CoreDNS, while public domains forward upstream over DNS-over-TLS. See also [[backup-restore-strategy]].

#homelab #wireguard #vlan #dns
