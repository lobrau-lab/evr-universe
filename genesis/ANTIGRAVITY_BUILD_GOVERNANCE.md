# Antigravity Build Governance (`seed-002a-antigravity-build-governance`)

**Level:** `L2` (Subordinate to `seed-002-gex-scheduler`, `parent_hash: sha256:a9472837db6b0c15688bac63d5ac62a54f2173f43989e830bde822759579e8f7`)  
**Status:** `authorized` (`approved_by: owner:tk`; subordinate scope — cannot expand parent seed-002 authority)  
**Boundary Distinction:** Antigravity is a **governed build accelerator** for `evr-universe`. It is **not** a proven GEX runtime worker until a dedicated adapter is implemented and passes acceptance.

## Phase 0 — Verified Repository Reconnaissance (2026-12-30)

- **Repository:** `/Users/tk/projects/evr-universe`
- **Branch / HEAD:** `main` @ `5c345545a35a8d366fdf9328b9b5348d9a86c49d`
- **Uncommitted Owner Work:** Present in `.gitignore`, `server/*`, `evr/*`, `scripts/fragility_test.py`, `third_party/`, and `genesis/` — workers must **never** run in the main checkout or overwrite uncommitted owner changes.
- **Go / CGO / SQLite Environment:** `go1.27.5 darwin/arm64` (`go.mod`: `module evr-universe`, `go 1.22`, zero external Go dependencies), CGO linking macOS system `libsqlite3` (`3.54.0 2026-04-09 12:25:13`).
- **Committed Seed Hashes:**
  - `genesis-000` (`L0`, `authorized`): `sha256:ffd321179933a0f749f7b1f222821583bfc75cccce9e84ec3ca35ad717635032`
  - `seed-001-data-pep` (`L1`, `authorized`): `sha256:c5218b5e070f2a2a8a9d7eef66180691fed938162da4be7ca06cd076edb7fc80`
  - `seed-002-gex-scheduler` (`L1`, `authorized`): `sha256:a9472837db6b0c15688bac63d5ac62a54f2173f43989e830bde822759579e8f7`

## 10 Mandatory Governance Controls

| Control | Requirement |
|---|---|
| Workspace scope | Restrict agents strictly to `/Users/tk/projects/evr-universe` (and dedicated worktrees). |
| Git isolation | Separate `git worktree` per coding agent; note that a worktree is branch isolation, not a host security sandbox. |
| File ownership | Non-overlapping write ownership across concurrent workers. |
| Tool permissions | Minimum necessary commands and tools; inspect/test sandbox settings rather than assuming them. |
| Network access | Disabled by default unless explicitly authorized for a specific step. |
| Secrets | Never expose credentials, API keys, or auth tokens to worker contexts. |
| Approval | Human Owner authorization required for consequential operations and seed promotions. |
| Integration | Lead agent owns all patch validation, conflict checks, and merges; workers never merge to `main`. |
| Verification | Independent verifier agent executes tests directly on integrated code; never trust worker self-reports. |
| Evidence | Preserve exact commands, outputs, commit hashes, and rejected patches. |

## Hardware-Calibrated Pilot Ceiling & 8-Phase Sequencing

- **Pilot Ceiling (M5 Air 32 GB UMA / Desktop 64 GB RAM, 12 GB VRAM):** At most **3 active workers + 1 lead + 1 independent verifier**. Measure build time, integration time, rework rate, token consumption, test failures, memory usage, and parallel speedup before scaling.
- **Orchestration Mapping:** `/teamwork` for multi-phase milestone management; `/swarm` for cleanly partitioned parallel phases (e.g., Phase 2); `/boost` for tightly coupled race or recovery bugs.

| Phase | Activity | Parallelism |
|---|---|---|
| 0 | Read-only repository reconnaissance | 1 lead + research |
| 1 | Freeze contracts, schemas, state machines, and ADRs | 1 lead |
| 2 | Graph engine, lease engine, adversarial test design | 3 workers (`/swarm`) |
| 3 | Task state and atomic PEP integration | 1–2 workers |
| 4 | Single-worker execution coordinator | 1–2 workers |
| 5 | Recovery, cancellation, reconciliation | 1–2 workers |
| 6 | Independent verification and fault injection | 1 verifier |
| 7 | Integration, repair, and final acceptance | Lead + verifier |

## Tracked Architectural Requirements Ledger

1. **Database migrations:** Versioned, reversible where possible, tested against existing SQLite WAL files.
2. **Schema evolution:** Explicit `PEP/1.0` and `GEX/1.0` protocol/event versions.
3. **Clock behavior:** Monotonic deadlines where possible; wall-clock jumps must not silently extend leases.
4. **Backpressure:** Bounded ready queues and admission control.
5. **Shutdown:** Graceful stop and lease reconciliation on coordinator exit.
6. **Resource reservations:** Explicit CPU, memory, GPU/UMA, disk, and worker limits.
7. **Worker identity:** Stable `worker_id` distinct from `task_pk` and `attempt_id`.
8. **Retry policy:** Bounded retries with classified failure causes.
9. **Observability:** Trace IDs, causal event links, and `null` for unknown telemetry (`DS-004`).
10. **Garbage collection:** Safe CAS orphan detection (`FindOrphanCASArtifacts`) and retention rules.
11. **Security testing:** Malformed worker payloads, path traversal, and unauthorized capability checks.
12. **Deterministic replay:** Reconstruct state from authoritative PEP events without repeating external side effects.
