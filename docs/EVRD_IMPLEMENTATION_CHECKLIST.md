# EVRD Implementation Checklist

Baseline audited at `main` / `origin/main` commit `23c207c` (`docs(evr): add SPARK Omega master specification`; parent `6f0ae07`).

## Implementation Standard

**Build -> Verify -> Measure -> Evolve.**

### Critical Rules

- Do not enable native MLX inference by default (`EVR_NATIVE_MLX=0`).
- Do not add Ollama or another broker daemon.
- Do not introduce additional Go dependencies (`go.mod` stays pure stdlib `go 1.22`).
- Do not replace client-owned security or memory policies with daemon responsibilities.
- Do not claim prefix caching works until actual cache reuse is measured (`cached_tokens > 0`).
- Do not claim cancellation works until backend generation actually stops.
- Do not treat a successful HTTP response (`200 OK`) as proof of successful inference.

## Implementation Gates

| Gate | Acceptance Criteria |
| --- | --- |
| G1: Security | Unauthorized requests rejected; no external interface binding |
| G2: Scheduling | One active generation per resident model; bounded queue |
| G3: Resource safety | Active + cache memory enforced against budget |
| G4: Inference | Streaming and non-streaming honor identical generation controls |
| G5: Cancellation | Cancelled/disconnected generations stop consuming compute |
| G6: Routing | No undisclosed model substitution |
| G7: Evidence | Missing measurements remain `null` |
| G8: Integration | All three clients pass compatibility tests |
| G9: Soak | Repeated workloads show no deadlocks, runaway residency, or unexplained degradation |

## Integration Ownership

| Capability | evrd | NOVA-SWIFT | local-spark | Nova-Claw |
| --- | --- | --- | --- | --- |
| Inference | Owner | Client | Client | Client |
| Model residency | Owner | — | — | — |
| GPU scheduling | Owner | — | — | — |
| Cancellation | Owner | Requester | Requester | Requester |
| Sandboxing | — | Owner | Owner | Owner |
| Tool permissions | — | Owner | Owner | Owner |
| Memory stores | Telemetry only | Owner | Owner | Owner |
| Evidence | Shared source | Consumer | Consumer | Consumer |

## P0 — Safety and Correctness

### EVR-P0-1 · Rebuild & pin `evrd` binary provenance
- **Status:** Implemented (uncommitted; rebuilt `server/evrd` with `buildGitSHA=23c207c`, `11,708,930` bytes)
- **Affected files:** `server/main.go`, `server/router.go`, `server/main_test.go`, `server/evrd`
- **Requirements:** Rebuild `server/evrd` from clean `HEAD` with `-ldflags "-X main.buildGitSHA=<sha>"` and expose `git_sha` in `GET /health` (default `"unknown"` if built without ldflags). Note stale `server/server` binary (`Dec 18`).
- **Dependencies / Blockers:** None. Unblocks live testing across `NOVA-SWIFT`, `local-spark-agent`, and `Nova-Claw`.
- **Regression tests:** `go test ./...` verifying `/health` includes `git_sha`.
- **Acceptance criteria:** Built `server/evrd` matches current `HEAD` SHA and reports it on `/health`.

### EVR-P0-2 · Loopback enforcement, fail-closed auth & env-var contract
- **Status:** Implemented (uncommitted; Gate `G1` verified via unit tests)
- **Affected files:** `server/auth_token.go`, `server/main.go`, `server/main_test.go`
- **Requirements:** Reject non-loopback bind addresses at startup; fail closed on missing/invalid `EVR_AUTH_TOKEN` or `~/.evr/auth_token` (preserving `0700`/`0600`/`O_NOFOLLOW`); reject unauthorized API requests with `401`. Document canonical `EVR_AUTH_TOKEN` (note: `NOVA-SWIFT` currently checks `EVR_API_TOKEN` before falling back to `~/.evr/auth_token`).
- **Dependencies / Blockers:** None.
- **Regression tests:** Non-loopback bind rejected; missing/bad bearer token returns `401`.
- **Acceptance criteria:** Zero external interface binding; unauthorized requests rejected; zero tokens logged.

### EVR-P0-3 · Fail-closed registry validation & residency admission
- **Status:** Implemented (uncommitted; Gates `G1`/`G3` verified via unit tests)
- **Affected files:** `server/providers.go`, `server/providers_test.go`, `server/main.go`
- **Requirements:** Reject malformed entries at startup; enforce explicit single-model admission against residency budget (`24,576 MB` default vs `141,885 MB` declared across 16 `kind=command` providers). Keep `EVR_NATIVE_MLX=0` default.
- **Dependencies / Blockers:** `EVR-P0-1`. Blocks `EVR-P3-2`.
- **Regression tests:** Invalid registry fails startup; oversized single model rejected cleanly rather than silently admitted.
- **Acceptance criteria:** Malformed `EVR_MODEL_REGISTRY` exits non-zero; oversized model cannot bypass residency budget.

### EVR-P0-4 · Unified Metal lease coordination
- **Status:** Pending (Gate: `G3`)
- **Affected files:** `server/providers.go`, `server/adapters/mlx_provider.py`
- **Requirements:** Acquire existing leases in fixed order (`~/.deepclaw/supervisor.sock` if present, then `fcntl.flock` on `/tmp/deepclaw-locks/metal_compute.lock`); release deterministically on finish, error, or cancel.
- **Dependencies / Blockers:** `EVR-P0-1`.
- **Acceptance criteria:** Concurrent holder causes wait/backpressure or `503`; lock always released.

### EVR-P0-5 · Cooperative cancellation end-to-end
- **Status:** Pending (Gate: `G5`)
- **Affected files:** `server/main.go`, `server/router.go`, `server/providers.go`, `server/adapters/mlx_provider.py`
- **Requirements:** Implement `POST /v1/cancel/<request_id>` and propagate HTTP client disconnects to stop backend generation and free the slot.
- **Dependencies / Blockers:** `EVR-P0-4`. Client impact: `NOVA-SWIFT`, `local-spark-agent`.
- **Acceptance criteria:** Cancelling a 512-token generation stops backend emission within 2s and leaves the slot clean.

### EVR-P0-6 · UMA active + cache memory guard
- **Status:** Pending (Gate: `G3`)
- **Affected files:** `server/adapters/mlx_provider.py`, `server/providers.go`
- **Requirements:** Gate residency with `mx.get_active_memory() + mx.get_cache_memory()` against budget; evict idle slot or return `503` cleanly. Record `iogpu.wired_limit_mb` in telemetry.
- **Dependencies / Blockers:** `EVR-P0-3`.
- **Acceptance criteria:** Simulated overrun evicts or returns `503` without OOM.

## P1 — Inference Reliability

- **EVR-P1-1 (`G2`):** Single-slot scheduling & bounded queue (`server/router.go`, `server/providers.go`).
- **EVR-P1-2 (`G4`):** Forward `max_tokens`, `temperature`, `top_p`, and `repetition_penalty` into streaming and non-streaming adapters (`server/providers.go`, `server/adapters/mlx_provider.py`, `server/adapters/gguf_provider.py`).
- **EVR-P1-3 (`G6`):** Explicit fallback behavior (`X-EVR-Fallback-From`/`X-EVR-Fallback-To`), no silent downgrade to incompatible micro-models, internal stream fallback in `router.go`.
- **EVR-P1-4 (`G4`, `G6`):** Remove silent `except Exception:` swallowing in `mlx_provider.py`.

## P2 — Protocol Compatibility

- **EVR-P2-1 (`G4`):** GPT-OSS Harmony framing (`<|channel|>analysis<|message|>...<|end|>`, `<|channel|>final<|message|>`) & real `finish_reason` (`stop`/`length`/`cancelled`).
- **EVR-P2-2 (`G4`):** Implement `GET /v1/runtime/metrics` compatible with `NOVA-SWIFT` `RuntimeMetrics` + explicit `400`/`404`/`405`/`501` error semantics.
- **EVR-P2-3 (`G4`, `G7`):** Verify `X-EVR-Agent`, `X-EVR-Session`, `X-EVR-Trace`, and `X-EVR-Task` propagation end-to-end into adapter `session_id`, logs, and telemetry.

## P3 — Residency and Performance

- **EVR-P3-1 (`G9`):** Measure real prefix-cache / KV reuse (`cached_tokens > 0` across turn 2+ with matching `X-EVR-Session`).
- **EVR-P3-2 (`G3`, `G9`):** Bounded LRU KV slot eviction & UMA accounting on model switch.

## P4 — Evidence and Observability

- **EVR-P4-1 (`G7`):** Remove heuristic token estimation (`(chars + 3) // 4`) in `mlx_provider.py`; keep unmeasured metrics `null`; preserve deterministic `outcome_id` and three-valued `verified`.

## P5 — Integration and Soak Testing

- **EVR-P5-1 (`G8`):** Three-client compatibility matrix (`NOVA-SWIFT`, `local-spark-agent`, `Nova-Claw`) against the same `evrd` instance.
- **EVR-P5-2 (`G9`):** Multi-client soak test with `EVR_NATIVE_MLX=0` verifying zero deadlocks, bounded memory, and stable latency.

## Client Dependency Map

- **`NOVA-SWIFT`:** `EVR-P0-2`, `EVR-P0-5`, `EVR-P1-2`, `EVR-P2-1`, `EVR-P2-2`.
- **`local-spark-agent`:** `EVR-P0-5`, `EVR-P1-1`, `EVR-P1-2`, `EVR-P2-1` (plus separate Spark-side cap on JSON-drift retries).
- **`Nova-Claw`:** `EVR-P0-4`, `EVR-P1-1`, `EVR-P1-2`, `EVR-P2-1`, `EVR-P3-1`.
