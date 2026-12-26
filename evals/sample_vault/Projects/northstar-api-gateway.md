---
type: project
created: 2026-02-14
updated: 2026-03-20
status: active
sensitivity: private
tags: [api-gateway, security, rate-limiting, northstar]
---

# Northstar API Gateway

Design summary for the synthetic Northstar edge gateway handling external API traffic.

## Token Bucket Rate Limiting

Apply per-API-key rate limits using a distributed token bucket stored in Redis:

- Default burst capacity: 100 requests.
- Sustained refill rate: 20 requests per second.
- Return `429 Too Many Requests` with a `Retry-After` header when tokens are exhausted.

## JWT Validation Middleware

Verify `RS256` signatures against cached JWKS keys refreshed every 15 minutes. Reject tokens missing `exp`, `iss`, or `aud` claims before routing upstream.

## Circuit Breaker and Canary Splitting

Trip the circuit breaker when upstream 5xx errors exceed 25% over a rolling 30-second window (minimum 20 requests). Half-open probes allow 10% traffic after 15 seconds. Route canary releases with weighted headers (`5% -> 25% -> 100%`) while monitoring alerts in [[observability-alerting-rules]].

#northstar #api-gateway #rate-limiting #jwt
