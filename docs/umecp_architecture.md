# Unified Model Engineering Control Plane (UMECP) — Architecture & Implementation Ledger

## 1. Three-Layer Architecture & Existing Infrastructure Map

| Layer | Authority / Owner | Repository & Live Modules |
| --- | --- | --- |
| **Control Plane (UMECP)** | Registry, transactional lifecycle, hardware nodes, scheduling reservations, desired-vs-observed reconciliation, promotion/rollback governance, audit trail | `evr-universe/server/umecp.go` (`/v1/umecp/*`) + sibling `umep/` (`contracts/umep.schema.json`, `control/supervisor/` Rust CAS/lease/Seatbelt) |
| **Execution & Telemetry Plane** | Inference gateway, MLX/GGUF/EVR/ANE workers, residency LRU, cache-to-rule promoter, EVR-NO numerical ops, EVR-CO electricity + Hardware TCO | `evr-universe/server/` (`router.go`, `providers.go`, `numops.go`, `events.go`, `cache.go`, `fastpath.go`), `ane/evr-ane-{embed,router}`, `umep/engines/*` |
| **Operator Interface** | Read-only console, `/monitor`, `/umecp`, HUD, voice/agent workflows (never an execution authority) | `Nova-Claw/` (`core/umecp_client.py`, `core/numops_client.py`, `core/hud.py`, `voice/assistant.py`), `umep/frontend/` |

## 2. 14-Domain Subsystem Inventory (Honest Status)

| # | Domain | Backing Implementation | Status |
| --- | --- | --- | --- |
| 01 | Model Registry | `evr-universe/server/umecp.go` (`ModelRecord`, `GET/POST /v1/umecp/models`) | **Implemented & Tested** |
| 02 | Artifact Manager | `umep/control/supervisor/src/cas.rs` (STO-001 atomic CAS) + SHA-256 checksums in `ModelRecord` | **Implemented & Tested** |
| 03 | Model Discovery | `evr-universe/server/adapters/discover_providers.py` + `umep/engines/inspector` | **Implemented & Tested** |
| 04 | Hardware Registry | `evr-universe/server/umecp.go` (`NodeRecord`) + `umep/control/supervisor/src/hardware.rs` | **Implemented & Tested** |
| 05 | Compatibility Engine | `umep/engines/verification` (`COMP-001`) + format/memory check in `umecp.go` | **Implemented & Tested** |
| 06 | Resource Scheduler | `umep/control/supervisor/src/lease.rs` + `POST /v1/umecp/schedule` memory reservation check | **Implemented & Tested** |
| 07 | Model Lifecycle | `umecp.go` transactional state machine (`DISCOVERED`..`RELEASED`, failure states `BLOCKED`/`FAILED`/`QUARANTINED`/`ROLLBACK_REQUIRED`) | **Implemented & Tested** |
| 08 | Inference Router | `evr-universe/server/router.go` + `evr-ane-router` (`0.127ms` ANE) + `FastPathRouter` | **Implemented & Tested** |
| 09 | Model Engineering | `umep/engines/{conversion,tokenizer}` + `evr-universe/scripts/export_ane_{embed,router}.py` | **Implemented & Tested** |
| 10 | Fine-Tuning Manager | `umep/engines/training` (`AnePrepareConfig`, `SIGUSR1` checkpoints) + `evr-universe/evr/train.py` | **Implemented & Tested** |
| 11 | Evaluation Engine | `umep/engines/verification` + `evr-universe/evr/eval_metalforge.py` + `Nova-Claw/scripts/benchmark_models.py` | **Implemented & Tested** |
| 12 | Deployment Manager | `umecp.go` (`POST /v1/umecp/promote`, `POST /v1/umecp/rollback`, previous-release tracking) | **Implemented & Tested** |
| 13 | Observability | `evr-universe/server/numops.go` (`EVR-NO` + `EVR-CO` + Hardware TCO) + `events.go` | **Implemented & Tested** |
| 14 | Governance Engine | `umecp.go` append-only `AuditEntry` trail + gated promotion rules (blocks unvalidated artifacts & silent overwrites) | **Implemented & Tested** |

## 3. Known Limitations & Multi-Node Boundary
- Multi-node hardware profiles (`macos_m5_air`, `arch_rtx5070`, `hp_slim_cpu`) are registered in the Hardware Registry for compatibility and scheduling decisions; remote execution over LAN requires configuring remote `openai` provider URLs (no cross-LAN tensor/pipeline sharding).
- `evrd` binds loopback `127.0.0.1:8080` by default; remote operator access requires Tailscale or an authenticated TLS reverse proxy.

## 4. API Reference (`/v1/umecp/*`, Bearer-authenticated)
- `GET /v1/umecp/status` — Complete control-plane snapshot (models, nodes, drift, audit log, residency).
- `POST /v1/umecp/models` — Register/update a model record (refuses silent overwrite of `APPROVED`/`RELEASED` artifacts).
- `POST /v1/umecp/transition` — Advance lifecycle state (`DISCOVERED` → `REGISTERED` → `VALIDATED` → `EVALUATED` → `APPROVED` → `RELEASED` or failure states).
- `POST /v1/umecp/promote` — Gated promotion to `RELEASED` (requires prior `VALIDATED` + `EVALUATED` + `APPROVED` or explicit gate flags, records previous release for rollback).
- `POST /v1/umecp/rollback` — Atomic rollback to previous `RELEASED` version with audit record.
- `POST /v1/umecp/reconcile` — Compares desired state vs. live `ProviderRegistry` observed state and returns exact drift findings.
- `POST /v1/umecp/schedule` — Checks node format compatibility and safe memory headroom before reserving resources.
