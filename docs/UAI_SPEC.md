# UAI Specification (`evr-universe/docs/UAI_SPEC.md`)

**Version:** `1.0-rc1` (UAI-1 Freeze Candidate)  
**Date:** 2026-12-17  
**Scope:** Four existing repositories (`evr-universe`, `Nova-Claw`, `local-spark-agent`, `umep`) — **no new UAI repository**.  
**Status Note:** Authoritative design baseline. No repo claim (tests passing, endpoint live, latency benchmark) is treated as verified until backed by repo diff + runtime test output.

---

## 0. Governing Thesis

> The LLM proposes; a deterministic renderer computes; telemetry measures; the reproducibility record replays.

Every measurable quantity, decision boundary, resource lease, and adaptation proposal is bound to this pipeline. Any computation that cannot be replayed from a finite, versioned, seedable record (with explicit state snapshots where external state exists) is decorative and MUST NOT enter the sound core.

---

## 1. Five-Check Soundness Standard

Applies to every **measurable quantity**. Opaque identifiers (`trace_id`, `task_id`, `outcome_id`) carry domain + format + stability invariants instead of units.

| # | Check | Requirement | Failure Mode Ruled Out |
|---|---|---|---|
| 1 | **Units / Dimensions** | Dimensional homogeneity over base units (time, length, mass, information, currency, energy) | Adding area to frequency (`pi*r^2 + f`), mixing FLOPs and bytes without conversion |
| 2 | **Domain / Range** | Total function over declared domain; output inside declared range | Division by zero, `log(0)`, softmax overflow, negative durations, `attempt_id < 0` |
| 3 | **Named Mapping** | Explicit behavioral target (what the quantity controls or measures) | Unmotivated frequency formulas, ungrounded composite "scores" |
| 4 | **Reproducibility** | Finite provenance record: `seed`, `config_hash`, `engine_version`, `rng_algorithm`, plus (for inference) `model_hash`, `tokenizer_digest`, `runtime_digest`, `backend`, `quant`, `batch_shape` | Unseeded PRNG, floating `"latest"` alias, unversioned prompts |
| 5 | **Bounds** | Finite time, finite memory, finite state, capped retries/recursion/output | Uncapped rejection loops, unbounded stdout capture, infinite retries |

**Atomic Per-Field Contract (six-tuple):**  
`(units | dimensionless, domain, range, provenance, precision, invariant)`

### 1.1 UAI-1 Core Field Contracts

| Field | Units | Domain | Range | Provenance | Precision | Invariant |
|---|---|---|---|---|---|---|
| `trace_id` | dimensionless (opaque) | `^[0-9a-f]{32}$` | — | harness/caller | exact | Top-level in all streams; identical across a trace |
| `task_id` | dimensionless (opaque) | `^[A-Za-z0-9._:-]{1,128}$` | — | harness/caller | exact | Stable across retry attempts of a task |
| `attempt_id` | dimensionless index | integer `>= 0` | `0..N` | caller | exact | 0-based retry index; unique within `(trace_id, task_id)` |
| `sequence_id` | dimensionless ordinal | integer `>= 0` | monotonic per `(trace_id)` | emitter | exact | Authoritative causal ordering (never rely solely on wall clock) |
| `duration_ms` | `ms` | integer `>= 0` | `>= 0` (warn if `> timeout_ms + grace_ms`) | monotonic clock | `+/- 1 ms` | OS jitter allowed; never asserted strictly `<= timeout_ms` |
| `timeout_ms` | `ms` | integer `> 0` | `> 0` | config/policy | exact | Bound passed to subprocess supervisor |
| `exit_code` | dimensionless | `{0..255} U {null}` | — | OS wait status | exact | `0` = normal success; `null` when killed by signal, timeout, or blocked |
| `signal` | dimensionless | `int \| null` | POSIX signal | OS wait status | exact | Non-null iff terminated by signal |
| `termination_reason` | dimensionless enum | `{"exit","signal","timeout","blocked","cancelled"}` | — | supervisor | exact | Consistent with `exit_code` / `signal` |
| `success` | dimensionless bool | `{true, false, null}` | — | `is_tool_result_success()` | exact | `null` when unknown; MUST NOT coerce `null` to `false` |
| `verified` | dimensionless bool | `{true, false, null}` | — | `VerifiedOutcome()` | exact | Computed predicate only; missing evidence stays `null` |
| `n_attempts` | dimensionless count | integer `>= 0` | — | deduped ledger | exact | Equals unique `(trace_id, task_id, attempt_id)` row count |
| `n_tasks` | dimensionless count | integer `>= 0` | `<= n_attempts` | deduped ledger | exact | Equals unique `(trace_id, task_id)` count (max `attempt_id`) |
| `pass_rate` | dimensionless | `[0, 1] U {null}` | `[0, 1]` | `s / n` | 3 dp | `null` iff `n == 0` |
| `wilson_lo`, `wilson_hi` | dimensionless | `[0, 1] U {null}` | `[0, 1]` | Wilson (`z = 1.96`) | 3 dp (`floor`/`ceil`) | `null` iff `n == 0`; rounded `lo <= pass_rate <= hi` |

---

## 2. Layer Map & Current Hardware Reality

`L1` and `L3` are **state-transition functions** over explicit input snapshots (`fs_snapshot_hash`, `env_hash`, `runtime_digest`, `backend`, `batch_shape`), not context-free pure functions of `(config, seed)`.

| Layer | Object / Repo Mapping | Sound Invariant | Implementation Boundary |
|---|---|---|---|
| **L0-ideal** | Conceptual substrate | Deterministic instruction stream under pinned microcode + page tables; zero ambient authority | Reference abstraction only (not achieved on consumer macOS/Linux/Win11) |
| **L0-host** | Actual runtime (`M5 Air 32 GB` Tahoe; `Ryzen 7 7800X3D` + `64 GB` + `RTX 5070 12 GB sm_120` Arch/Win11; aux `HP Slim 32 GB`) | `execve` allowlist, `env_clear()`, `O_CLOEXEC`, OS sandbox + startup canary, loopback/UDS only, Tailscale overlay | macOS: `sandbox-exec` (deprecated, canary-gated); Arch: `openat2` + `bwrap`/Landlock |
| **L1** | Universal Inference Server (`evrd` / `evr-universe`, Go, `127.0.0.1:8080/v1`) | Greedy decode reproducible as `f(model_hash, tokenizer_digest, runtime_digest, backend, quant, batch_shape, prompt, seed=0)` | `ResidentLlamaServerManager` (`max=1`, `300s` idle TTL) + MLX; cooperative `POST /v1/vram/release`; **no Ollama** |
| **L2** | Architecture budget math (`uai_core.py` `params`/`kv_bytes_per_token`; future `archforge`) | Memory/param figures derive from exact closed-form integer equations + explicit assumption flags (`tied`, `attn`, `norm`, `ffn`, `qkv_bias`) | `tied=False` pinned (`Llama-2 7B` = `6,738,415,616`; `tied=True` = `6,607,343,616`; KV = `524,288` B/tok) |
| **L3** | Coding/ops agent (`local-spark-agent`, Rust) | Canonical workspace path confinement; bounded episode + timeout (`114s`) + output cap (`31 KiB`); metadata-only `tool.completed` | Tools: `list_dir`, `grep`, `read_file` (denylist), `edit_file` (single-match + atomic rename), `write_file`, `run_command` (layered sandbox); `#[serde(deny_unknown_fields)]` |
| **L4** | Harness & deterministic router (`Nova-Claw` + `umep` contracts) | Pure routing `R(input, config_version, bundle_cas)`; **no LLM in critical routing or write-back path**; **cap at 6 stacked router layers (no 7th)** | ACIE/DTEvolve authority lives inside existing layers (Tier 0 zero-token bypass + compiled DAG Tier 2). Confirm `dtevolve` repo placement |
| **L4.5** | **Probability Drive** | Estimates distributions, uncertainty type, and expected utility; **zero execution authority** | Split: `PD-generation` (sandbox allowed) vs. `PD-adaptation` (**blocked until UAI-1 B6 green**); `epsilon = 0.0` during UAI-1 |
| **L5** | Creation / simulation (`seqlib`, `step-sys`, `UA LUNA`, UAI-2 workload) | Same `config + seed + engine_version + rng_algorithm` -> byte-identical artifact | `owner_scope: "local:tk:music"` / `"local:tk:media"`; Bjorklund + `rot_right`; SplitMix64 cross-language PRNG |
| **L6** | Evidence Spine (`evrd` JSONL + Go `ClusterLedger` SQLite WAL) | Single-writer `evrd` JSONL (`agent_events`, `interactions`, `outcomes`) + `.idx` sidecar; transactional state (`tasks`, `approvals`, `vram_leases`) **only** in `ClusterLedger` | `deprecated_stores: ["nsa_audit.db", "ollama"]` rejected on startup; `umep` Draft 2020-12 JSON Schema validation (`/contracts/umep.schema.json`) |

### 2.1 Three Non-Conflatable Inference Guarantees (`L1`)
1. **Byte-identical decode** inside one pinned `(model_hash, tokenizer_digest, runtime_digest, backend, quant, batch_shape, decoding_cfg)` environment.
2. **Numerical logit/logprob drift bounds** across controlled runtime or quantization upgrades.
3. **Behavioral agreement** across heterogeneous hardware backends (`M5 Metal` vs. `RTX 5070 CUDA`), which is strictly weaker and MUST be disclosed.

Placeholder digests (e.g., `sha256:0000...`) MUST fail closed at startup.

---

## 3. Authority, `owner_scope`, Isolation, and Suppression

- **Three authorities:** (1) Deterministic runtime executes; (2) Offline LLM / supervisor proposes (treated as untrusted); (3) Human operator (`local:tk`) authorizes.
- **Five-level trust hierarchy:** Host policy/OS sandbox > app-issued scoped capability token > validated deterministic rules (`bundle_cas`) > `llm_inferred` > `untrusted_external` (data, never instructions).
- **Capability tokens & `suppression_risk`:** Rules carry `suppression_risk` (`none | low | medium | high`) covering `mute`, `archive`, `downgrade_priority`, `mark_read`, and `hide`. Risk `high`/`critical` or `suppression_risk == "high"` requires an app-issued, expiring, bounded (`max_uses`), non-wildcard target token. Any model-supplied `approval_id` MUST be rejected. Absence or timeout fails closed.
- **Atomic `bundle_cas`:** Pin `ir_cas`, `graph_cas`, `extractor_cas` (`model_id@sha256`, prompt hash, parser), `taxonomy_cas` (closed enums), and `policy_cas` (including external read-only `limits.json` SHA-256) as one immutable bundle.
- **Kleene 3-valued evaluation:** `{TRUE, FALSE, UNKNOWN}` (`null`/`None` = `UNKNOWN`). `NOT UNKNOWN = UNKNOWN`. Under `fail_closed` default: `DENY > UNKNOWN > REVIEW > ALLOW > default_effect (REVIEW)`.
- **`owner_scope` isolation:** Default deny; `cross_scope_learning = false`. Scopes: `local:tk:ops` (`allow_rule_mining = true`), `local:tk:music` (`false`), `local:tk:media` (`false`). Creative drafts/lyrics MUST NOT enter ops governance pools.
- **Dual-scheduler rule & VRAM lease:** Go daemon (`ClusterLedger`) is the sole VRAM lease broker on `arch_rtx5070` (`12288 MiB`, `single_tenant = true`). `Prefect`/`asyncio` batch media DAGs run strictly inside an acquired Go lease calling `POST http://127.0.0.1:8080/v1/vram/release` (Bearer auth) first.
- **Visibility & rollback:** Suppressed items remain inspectable and restorable in one action with a 5-part explanation (what, why, `rule_id`/`bundle_cas`, supporting cluster count/preference, override/disable control).

---

## 4. Probability Drive (`UAI-L4.5`) — Frozen Header

> Probability Drive (UAI-L4.5): estimates per-tier outcome distributions, uncertainty type, and expected utility from the outcome ledger; produces scored recommendations consumed by versioned deterministic policy. Holds no execution authority.

- `PD-generation` (sandbox candidate sampling/ranking) is admissible now without touching production paths.
- `PD-adaptation` (reading `outcomes.jsonl` and proposing constraint diffs) is **blocked until UAI-1 B6 passes**.
- **Posterior sampling of tiers is forbidden.** The only admissible exploration post-B6 is a versioned, logged, SplitMix64-seeded `epsilon`-greedy flag. During UAI-1, **`epsilon = 0.0`**.
- Utility weights (`lambda_c`, `lambda_l`) are explicit human-chosen config parameters, never learned autonomously.

---

## 5. UAI-1 Evidence, Storage, and Verification Contracts

### Contract 1 — Server-Derived `outcome_id` & `409`/`422` Semantics
- `outcome_id = hex(SHA256(canonical_json([trace_id, task_id, attempt_id])))[:32]` (first 32 lowercase hex chars = 128 bits; canonical JSON array with `separators=(",",":")`, **no `"|"` delimiter**).
- `payload_hash = hex(SHA256(canonical_json(normalized_client_fields)))` — **excludes** server-assigned stamps (`ingested_at`, `outcome_id`) and rejects type coercions (`1` vs `"1"`).
- Responses on `POST /v1/telemetry/outcomes`:
  - First valid write: `201 Created` (after synchronous **`fsync()`** to `~/.evr/telemetry/outcomes.jsonl`).
  - Retry matching `(trace_id, task_id, attempt_id)` AND matching `payload_hash` (and matching client `outcome_id` if provided): `200 OK` returning stored record; line count unchanged.
  - Matching `(trace_id, task_id, attempt_id)` with **different** `payload_hash`: `409 Conflict`; nothing written.
  - Mismatched client-supplied `outcome_id`, invalid schema, or disallowed text field: `422 Unprocessable Entity`; nothing written.

### Contract 2 — Retry Semantics & Dual Aggregation
- `attempt_id` is 0-based within `(trace_id, task_id)`.
- `GET /v1/telemetry/outcomes` MUST emit both:
  - `per_attempt`: across all deduped rows (`n_attempts`).
  - `per_task`: across the single row with **`max(attempt_id)`** per `(trace_id, task_id)` (ordered by integer `attempt_id`, never wall-clock time).
- Record `config_version`, `config_sha256`, `engine_version`, and `policy_hash` (`bundle_cas`) on every outcome row.

### Contract 3 — Wilson Interval (`z = 1.96`) & Small-Sample Gate
- Fixed literal `z = 1.96` in UAI-1 (configurable confidence deferred to UAI-2).
- Given `s` successes in `n` trials:
  - If `n == 0`: return `(pass_rate=null, wilson_lo=null, wilson_hi=null)`.
  - Otherwise compute in `float64`:  
    `denom = 1 + z^2 / n`, `center = (s/n + z^2 / (2*n)) / denom`, `half = (z / denom) * sqrt((s/n)*(1 - s/n)/n + z^2 / (4*n^2))`.
  - Clamp to `[0, 1]`; round `pass_rate` to 3 dp, `floor` `wilson_lo` to 3 dp, `ceil` `wilson_hi` to 3 dp so `lo <= pass_rate <= hi`.
- Reference check: `4/4` -> `(1.000, 0.510, 1.000)`.
- **Policy-change gate:** Requires `n >= 30` **independent task/repo clusters** (not 30 retries of 3 bugs) **AND** `wilson_lo > threshold`. Acceptance runs are regression checks, never policy evidence.

### Contract 4 — Metadata-Only `tool.completed` & Storage / Redaction
- Strict field allowlist enforced by **set-intersection rejection** (reject any payload containing `stdout`, `stderr`, `output`, `prefix`, `tail`, `body`, `content`, etc. — never silently strip):
  - `schema_version`, `owner_scope`, `trace_id`, `session_id`, `task_id`, `attempt_id`, `sequence_id`, `event_time`, `started_at`, `ended_at`, `tool_name`, `tool_class` (`"mutating"|"verifier"|"diagnostic_readonly"`), `verifier_role` (`bool`), `artifact_refs` (`list[str]`), `exit_code` (`0..255|null`), `signal` (`int|null`), `timeout_ms`, `timed_out` (`bool`), `termination_reason`, `duration_ms`, `stdout_bytes_captured`, `stdout_bytes_seen`, `stderr_bytes_captured`, `stderr_bytes_seen`, `truncated` (`bool`), `stdout_hash_scope` / `stderr_hash_scope` (`"full_stream"|"partial_timeout"|"none"`), `stdout_commitment` / `stderr_commitment` (`HMAC-SHA256(epoch_key, stream)` when secrets may echo; bare `sha256` permitted only on confirmed non-secret metadata paths), `success` (`true|false|null`), `redaction_applied` (`bool`).
- **Drain semantics:** Keep draining stdout/stderr into the streaming hasher up to `timeout_ms` while capping retained bytes at `31,744` (`31 KiB`). Set `truncated = true` if `bytes_seen > bytes_captured` or timed out mid-stream.
- **Storage split & retention (`evrd` single-writer goroutine, zero CGO/SQLite):**
  - `agent_events.jsonl`: `50 MB` rotate, `zstd` seekable frames + `.idx` sidecar, `90d / 500 MB`, `trace_id` **top-level** (legacy read fallback to `metadata.trace_id` only).
  - `interactions.jsonl`: deletable content vault, `50 MB` rotate, `30d / 2 GB`, `crypto_shred: true` via per-epoch key (`HMAC-SHA256` commitments in structural chain survive shredding without dictionary confirmation leaks). Training export to `evr/build_corpora.py` requires explicit pre-shred `training_eligible: true`.
  - `outcomes.jsonl`: `fsync()` before `200`/`201`; tolerate a single truncated trailing line on boot recovery; `365d / 250 MB` suggested cap.
- **Replay endpoint:** `GET /v1/telemetry/traces/<trace_id>` (`^[0-9a-f]{32}$`, loopback/UDS, `Cache-Control: no-store`). **Metadata-only default.** `?include_content=1` requires Bearer auth checked via `crypto/subtle.ConstantTimeCompare` against `~/.evr/auth_token` (mode `<= 0600`).
- **Pre-write redaction (client + server):** Load `~/.evr/auth_token` literally for exact scrub, plus prefix regex (`sk-*`, `ghp_*`, `AKIA*`, `Bearer `, PEM) and key-value heuristics. Default read denylist: `.env`, `.env.*`, `*.pem`, `*.key`, `~/.evr/auth_token`, `~/.ssh/*`. Support `--no-content-log`.

### 5.1 `VerifiedOutcome(trace_id, task_id, attempt_id)` Predicate

Evaluated strictly within one `(trace_id, task_id, attempt_id)` ordered by monotonic `sequence_id` (not wall clock):

1. Let `M` = set of successful `mutating` events (`success == true`), with mutated artifact set `A(M)` (canonical paths).
2. If `M` is empty: return **`null`** (no mutation occurred to verify — read-only tasks are unverified, not failed).
3. Find `verifier` events (`verifier_role == true`) whose `sequence_id` exceeds `max(sequence_id for m in M where artifact_refs(m) intersects artifact_refs(v))` (where `"*"` intersects any path).
4. If no such post-mutation verifier exists, or the only post-mutation verifier ended with `termination_reason == "cancelled"`: return **`null`**.
5. For the latest covering post-mutation verifier `v`:
   - If `v.termination_reason in ("signal", "timeout")` or `v.exit_code != 0` or `v.timed_out == true` or `v.success == false`: return **`false`**.
   - If any subsequent `mutating` event touching `artifact_refs(v)` occurred after `v`: re-evaluate from step 3 (stale verification -> **`null`** until re-verified).
   - Subsequent `diagnostic_readonly` events (`git status`, `grep`, `list_dir`) do **not** invalidate `v`.
   - If `v.termination_reason == "exit"` and `v.exit_code == 0` and `v.success == true`: return **`true`**.
   - Otherwise: return **`null`**.

---

## 6. Cross-Language PRNG & UAI-2 Pins

- **Forbidden on cross-language paths:** Python `random.Random` (MT19937), `secrets`, `openssl rand` (reserved for auth tokens only).
- **Required PRNG:** `SplitMix64` (uint64 wrapping) with `subseed(master, domain, index) = u64_le(SHA256(canonical_json([u64(master), domain, index]))[:8])`, no spaces after `,` or `:`.
- **Euclidean rhythm convention:** Bjorklund + `rot_right` (`seqlib/generators.py` & `uai_core.py` v0.3.0).
- **Reference workload:** `seqlib` (`dm140_trapmetal_ind_v1`, 6 MIDI tracks) deferred to UAI-2.

---

## 7. Build Order, Acceptance Tests, and Explicit Exclusions

**UAI-1 build order:** (1) Freeze `UAI_SPEC.md` -> (2) **B2** `spark` `run_command` (layered `execve` + OS sandbox + canary + network deny + `env_clear()` + `O_CLOEXEC`) + verifier -> (3) **B3** shared `tool.invoked` / `tool.completed` schema -> (4) **B4** `trace_id` join + `GET /v1/telemetry/traces/<32hex>` -> (5) **B5** `POST`/`GET /v1/telemetry/outcomes` (`fsync`, `409`/`422`, Wilson) -> (6) **B6** 8-test conformance suite.

| # | Acceptance Test | Pass Condition |
|---|---|---|
| 1 | Duplicate events do not duplicate outcomes | POST same `(trace_id, task_id, attempt_id)` + payload twice -> `201` then `200`, identical `outcome_id`, line count `+1`; altered payload -> `409`, line count `+0` |
| 2 | Failed tools cannot produce verified successes | `edit_file` ok + `py_compile` exit `1` -> `verified == false`, `success == false` |
| 3 | Unauthorized commands cannot execute | Disallowed argv or blocked arg -> no child PID, canary untouched, `tool.invoked {status: "requested"}` → `tool.completed {termination_reason: "blocked", exit_code: null, signal: null, success: false, duration_ms: 0, verifier_role: false}` (excluded from runtime-crash/latency metrics) |
| 4 | Trace reconstruction connects all four | `GET /v1/telemetry/traces/<32hex>` returns inference -> `tool.invoked` -> `tool.completed` -> `outcome` in `sequence_id`/causal order; metadata-only without `?include_content=1` + Bearer |
| 5 | Missing telemetry remains missing | No verifier event (or cancelled) -> `verified: null`; `n == 0` -> `pass_rate: null, wilson_lo: null, wilson_hi: null` |
| 6 | Aggregation matches independent calculation | Recomputed `(n_attempts, n_tasks, s, pass_rate, wilson_lo, wilson_hi)` from raw JSONL matches `GET /v1/telemetry/outcomes` field-for-field to 3 dp |
| 7 | Restart preserves evidence | `kill -9 evrd`; restart -> identical GET records; `outcome_id` dedup intact; truncated trailing line tolerated |
| 8 | Spark & Nova live acceptance | `--runner spark` 4/4 and `--runner nova` suite pass (**blocked on B2 `run_command`**) |

**Explicitly rejected / deferred during UAI-1:** No new UAI repo; no 7th `Nova-Claw` router; no LLM in routing/write-back; no posterior tier sampling; no truncated text prefix in `tool.completed`; no APE / PD-adaptation activation; no `pi*r^2 + f` or toroidal tuning-standard claims; no `secrets`/`MT19937` in composition configs; no `nsa_audit.db` or `ollama`; no un-pinned model aliases.

---

## 8. Operator Sign-Off (Locked 2026-12-17)

1. **Default pinned model (`~/.config/spark/config.toml`):** Keep B2–B5 model-agnostic (mock/stub tests); pin exact `<model_id>@sha256:<digest>` from live `GET /v1/models` for B6 (`EVR-LUNI` default UAI-1 compliance; `evr-qwen:3-coder` explicit coding benchmark override).
2. **`dtevolve` placement (post-B6):** Consolidate inside `Nova-Claw` within the 6-layer router cap (no 5th repo, no 7th routing layer).
3. **Blocked `run_command` event convention (uniform lifecycle):** Emit `tool.invoked {status: "requested"}` followed by `tool.completed {termination_reason: "blocked", exit_code: null, signal: null, success: false, duration_ms: 0, stdout_bytes_captured: 0, stdout_bytes_seen: 0, stderr_bytes_captured: 0, stderr_bytes_seen: 0, truncated: false, verifier_role: false}`. Exclude `termination_reason == "blocked"` from runtime-crash and latency metrics.
4. **Path canonicalization & process-group teardown:** Canonicalize `artifact_refs` relative to workspace root (collapse `./`/`//`, reject `..`/NUL/symlink escapes; for non-existent files canonicalize nearest existing parent + validated leaf, noting APFS vs. ext4 case semantics). Drain stdout and stderr concurrently under a single shared deadline (`timeout_ms`) and spawn `run_command` in its own process group (`setpgid(0, 0)`) with group kill (`killpg(SIGKILL)`) on timeout/cancel.
5. **Deferred post-UAI-1:** `POST /v1/vram/release` (RTX 5070 single-tenant lease release before running `step-sys`/LTX-2 alongside `evrd`).
