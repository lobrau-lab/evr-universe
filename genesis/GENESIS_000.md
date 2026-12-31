# GENESIS-000 — EVR-FLASH Root Charter & Foundation Package

**Authority:** Governed by `/Users/tk/Documents/Obsidian/mac.vault/GENESIS PSYCHO EVR-FLASH MASTER 33.md` and `docs/FOUR_LAWS.md`.  
**Package Path:** `evr-universe/genesis/` (zero external Go dependencies; Go 1.22 stdlib only).

## Package Contents
- `schemas/GENESIS_SCHEMA.json` — Universal Genesis Seed contract (`L0–L6`, lineage, expansion budgets, authority separation).
- `schemas/EVENT_ENVELOPE.schema.json` — `PEP/1.0` canonical event envelope (SQLite WAL authoritative journal + outbox, derived JSONL, CAS artifact digests, SHA-256 hash chain, epistemic states).
- `schemas/GEX_GRAPH.schema.json` — `GEX/1.0` declarative executable task graph contract (DAG dependencies, fail-closed policy, acceptance assertions).
- `validator.go` — Deterministic Go validator enforcing `AT-0`, `AT-1`, `AT-2`, and `AT-4` invariants.
- `validator_test.go` — Automated unit and adversarial acceptance test suite verifying schemas, authority gates, hash chains, DAG cycle/dependency rejection, and live `seeds/*.json` lineage.
- `seeds/` — Dependency-ordered implementation seeds (`seed_000_root.json` through `seed_005_heartbeat_dreamer.json`) with cryptographically verified `parent_hash` chains.

## Mandatory Package Invariants
1. **No Self-Authorization:** A generated seed MUST enter as `status: "proposed"`. Transition to `authorized` requires an independent non-agent `approved_by` authority.
2. **Epistemic Boundary:** `heartbeat_dreamer` and reasoning agents MUST NOT emit `VERIFIED` knowledge records; they may only emit `HYPOTHESIZED` cognition records.
3. **Single Storage Authority:** SQLite WAL + transactional outbox is authoritative; JSONL is derived export; CAS stores immutable artifacts by SHA-256 digest.
4. **Null Honesty:** Unknown or unmeasured telemetry MUST remain `null`, never coerced to `0`.
5. **Deterministic Graph Gate:** No `GEX/1.0` graph with cycles, missing dependencies, duplicate node IDs, or missing acceptance criteria may dispatch.
