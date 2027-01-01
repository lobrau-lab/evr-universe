# Architecture Overview — EVR + NOVA Reliability Platform

The platform separates **intelligence**, **authoritative execution**, and **infrastructure/telemetry** across three independent layers with explicit boundaries.

```
┌──────────────────────────────────────────────────────────┐
│  EVR-UNIVERSE (Go — evrd)                                │
│  Inference gateway · Provider routing · Telemetry · Audit│
└──────────────────────────┬───────────────────────────────┘
                           │ HTTP / JSON / Streaming (no cgo)
┌──────────────────────────▼───────────────────────────────┐
│  NOVA (Swift 6 — GameIntelligence + GameEngineBridge)    │
│  A* Pathfinding · Behavior Trees · Action Proposals      │
└──────────────────────────┬───────────────────────────────┘
                           │ Opaque C17 ABI (CEvrEngine)
┌──────────────────────────▼───────────────────────────────┐
│  EVR C17 Engine (evr-universe/engine/)                   │
│  ECS · Fixed-Step Physics · Integer Multi-Rate Clocks    │
│  Read-Only Perception · Action Policy Gate · FNV-1a Hash │
└──────────────────────────────────────────────────────────┘
```

## Non-Negotiable Architectural Invariants

1. **Intelligence proposes; deterministic engine authorizes:** NOVA cannot mutate world state directly. Every action enters C's scheduled proposal queue and passes through policy, ownership, rate-limit, and physics validation before execution.
2. **Read-only band-limited perception:** Perception takes `const evr_sim_world_t *` and filters entities by range, FOV cone, spatial quantization, and authoritative velocity threshold. Agents cannot see outside their sensor envelope.
3. **Integer multi-rate temporal scheduling:** A single master tick drives Physics (`60 Hz`, divisor 1), Perception (`30 Hz`, divisor 2), AI (`10 Hz`, divisor 6), and Environment (`0.01 Hz`, divisor 6000) in canonical order (`PHYSICS → ENVIRONMENT → PERCEPTION → AI`).
4. **Canonical replay baseline:** Cross-language FNV-1a-64 hashing over quantized fixed-point micro-units preserves the `840640afb6fcf1f1` regression fixture bit-for-bit between C17 and Swift 6.
5. **Honest telemetry:** Unmeasured metrics are explicitly serialized as JSON `null` — never fabricated as `0`.
