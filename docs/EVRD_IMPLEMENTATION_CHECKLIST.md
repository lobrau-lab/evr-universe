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
- **Status:** Committed at `05f28e6` (rebuilt `server/evrd` with `buildGitSHA=05f28e6`, `11,708,930` bytes)
- **Affected files:** `server/main.go`, `server/router.go`, `server/main_test.go`, `server/evrd`
- **Requirements:** Rebuild `server/evrd` from clean `HEAD` with `-ldflags "-X main.buildGitSHA=<sha>"` and expose `git_sha` in `GET /health` (default `"unknown"` if built without ldflags). Note stale `server/server` binary (`Dec 18`).
- **Dependencies / Blockers:** None. Unblocks live testing across `NOVA-SWIFT`, `local-spark-agent`, and `Nova-Claw`.
- **Regression tests:** `TestHealthIncludesGitSHAAndAuthFailsClosed` (passed with `-race`).
- **Acceptance criteria:** Built `server/evrd` matches current `HEAD` SHA and reports it on `/health`.

### EVR-P0-2 · Loopback enforcement, fail-closed auth & env-var contract
- **Status:** Committed at `05f28e6` (Gate `G1` verified via unit tests; 2 baseline loopback listener tests remain sandbox-blocked)
- **Affected files:** `server/auth_token.go`, `server/main.go`, `server/main_test.go`
- **Requirements:** Reject non-loopback bind addresses at startup; fail closed on missing/invalid `EVR_AUTH_TOKEN` or `~/.evr/auth_token` (preserving `0700`/`0600`/`O_NOFOLLOW`); reject unauthorized API requests with `401`. Document canonical `EVR_AUTH_TOKEN` (note: `NOVA-SWIFT` currently checks `EVR_API_TOKEN` before falling back to `~/.evr/auth_token`).
- **Dependencies / Blockers:** None.
- **Regression tests:** `TestValidateListenAddrRequiresLoopbackIP`, `TestParseOriginsRejectsMalformedAndPreservesExactOrigin`, `TestCORSOriginMatchingUsesCanonicalExactHost`, `TestHealthIncludesGitSHAAndAuthFailsClosed` (all passed with `-race`).
- **Acceptance criteria:** Zero external interface binding; unauthorized requests rejected; zero tokens logged.

### EVR-P0-3 · Fail-closed registry validation & residency admission
- **Status:** Committed at `05f28e6` (Gates `G1`/`G3` verified via unit tests)
- **Affected files:** `server/providers.go`, `server/providers_test.go`, `server/main.go`
- **Requirements:** Reject malformed entries at startup; enforce explicit single-model admission against residency budget (`24,576 MB` default vs `141,885 MB` declared across 16 `kind=command` providers). Keep `EVR_NATIVE_MLX=0` default.
- **Dependencies / Blockers:** `EVR-P0-1`. Blocks `EVR-P3-2`.
- **Regression tests:** `TestLoadProviderConfigRejectsNegativeMemory`, `TestCommandBackendDeniesOversizedModelAdmission`, `TestCommandBackendModelGateFailClosed` (all passed with `-race`).
- **Acceptance criteria:** Malformed `EVR_MODEL_REGISTRY` exits non-zero; oversized model cannot bypass residency budget.

### EVR-P0-4 · Unified Metal lease coordination
- **Status:** Verified & Closed (Gate `G3` verified via `-race` unit tests including live Unix socket supervisor test on Apple M5)
- **Affected files:** `server/metal_lease.go`, `server/metal_lease_test.go`, `server/providers.go`
- **Requirements:** Acquire existing leases in fixed order (`~/.deepclaw/supervisor.sock` if present, then `syscall.Flock` on `/tmp/deepclaw-locks/metal_compute.lock`); release deterministically in reverse order via `sync.Once` on finish, error, panic, or cancel. Bounded waiting with explicit failure behavior.
- **Dependencies / Blockers:** `EVR-P0-1`.
- **Regression tests:** `TestMetalLeaseFlockMutualExclusionAndRelease` (PASS), `TestMetalLeaseCancelWhileWaiting` (PASS), `TestMetalLeaseDisabledIsNoOp` (PASS), `TestMetalLeaseSupervisorAndFlockOrder` (PASS, `0.03s` with `-race` on unrestricted host).
- **Acceptance criteria:** Concurrent holder causes wait/backpressure or timeout error; lock always released.

### EVR-P0-5 · Cooperative cancellation end-to-end
- **Status:** Verified & Closed (Gate `G5` verified via `-race` unit tests)
- **Affected files:** `server/cancel.go`, `server/cancel_test.go`, `server/router.go`
- **Requirements:** Implement `POST /v1/cancel/{request_id}` (mapped via `request_id` or `X-EVR-Trace`) and propagate HTTP client disconnects via `context.WithCancel` to stop backend generation and free the model slot and Metal lease. Race-safe and idempotent.
- **Dependencies / Blockers:** `EVR-P0-4`. Client impact: `NOVA-SWIFT`, `local-spark-agent`.
- **Regression tests:** `TestInflightTrackerIdempotentAndRaceSafe` (PASS), `TestCancelEndpointAuthAndIdempotency` (PASS), `TestCommandBackendCancelStopsWorkerAndRecovers` (PASS).
- **Acceptance criteria:** Cancelling an in-flight generation stops the backend worker, releases slot/lease, and allows subsequent requests to succeed.

### EVR-P0-6 · UMA active + cache memory guard
- **Status:** Verified & Closed on Apple M5 (`2026-12-31` unrestricted hardware validation passed — P0 complete, ready for P1)
- **Affected files:** `server/adapters/mlx_provider.py`, `server/adapters/test_uma_guard.py`, `server/adapters/test_mlx_provider.py`, `server/providers.go`, `server/router.go`, `server/uma_guard_test.go`
- **Requirements:** Gate residency strictly with `mx.get_active_memory() + mx.get_cache_memory()` (never `mx.get_peak_memory()`) against configured budget (default `24,576 MB`); check before/after model load and generation; evict idle LRU KV slots before rejecting; never evict active generation slots; return explicit HTTP `503` (`code: "uma_memory_pressure"`, `NonFallbackError`) when memory cannot be reclaimed; capture `iogpu.wired_limit_mb` (`null` when unavailable, `0` flagged `iogpu_wired_limit_reliable: false`).
- **Live M5 Hardware Readings (`2026-12-31`):**
  - Device: `Apple M5` (`architecture: applegpu_g17g`, `Device(gpu, 0)`, `metal_available: true`)
  - Physical UMA memory: `34,359,738,368` bytes (`32,768 MB`); `max_recommended_working_set_size`: `26,800,603,136` bytes (`25,559 MB`, confirming `24,576 MB` default budget stays below Metal recommended working set)
  - `sysctl -n iogpu.wired_limit_mb`: `0` (confirmed `iogpu_wired_limit_reliable: false` guard is required on this host)
  - Live `2048x2048` float16 matmul probe: `active` `0` → `16,777,218` bytes (`16.0 MB`), `cache` `0` bytes
- **Regression tests:** `test_uma_guard.py` (6/6 PASS), `test_mlx_provider.py` (6/6 PASS), `TestParseIOGPUWiredLimitMB` / `TestResidencySnapshotIncludesWiredLimitField` / `TestRouterReturns503OnUMAPressure` / `TestUMAGuardActiveSlotProtectionAndEvictionCycles` (4/4 PASS with `-race`). All 3 previously sandbox-blocked Go `-race` tests verified PASS on unrestricted host (`TestOSCMessageIsSentOnlyToConfiguredLoopback` 0.00s, `TestMetalLeaseSupervisorAndFlockOrder` 0.03s, `TestOpenAIHTTPBackendNormalizesChatAndEmbeddings` 0.00s; `ok evr-universe/server 1.471s`).
- **Acceptance criteria:** Simulated overrun evicts idle LRU slots or returns explicit `503` without fallback; active slots protected; `iogpu_wired_limit_mb` preserves `null` and treats `0` as unreliable. Unrestricted M5 hardware validation passed.

## P1 — Inference Reliability

- **EVR-P1-1 (`G2`):** **Verified & Implemented** — Single-slot scheduling (`limit=1`) + FIFO bounded per-model waiter queue (`defaultMaxModelQueue=8` or `control.MaxQueue()`) integrated directly with `InflightTracker` cancellation and acquired *before* `MetalLease` (zero second GPU lock); returns `HTTP 429` (`queue_full`) on overflow (`server/router.go`, `server/scheduler_p1_test.go`: `TestP1SingleSlotAndBoundedModelQueueReturns429` PASS, `TestP1QueuedRequestCancellationFreesSlotImmediately` PASS with `-race`).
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
