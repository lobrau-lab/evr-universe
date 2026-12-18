# Unified Adaptive Intelligence (UAI) Architecture Contract

**Version:** 0.1.0  
**Status:** Active Architectural Contract  
**Scope:** Shared contracts across existing repositories (`evr-universe`, `Nova-Claw`, `local-spark-agent`, `umep`).  
**Non-Goals:** No fifth repository, no additional runtime service, and no seventh routing layer.

---

## 1. Definition & Governing Principle

> **Unified Adaptive Intelligence** is a distributed, evidence-governed architecture that coordinates model-backed reasoning, deterministic computation, autonomous execution, resource management, and supervised adaptation through shared contracts, traceable outcomes, and controlled policy evolution.

### The Governing Principle
> **Adaptive means the system changes only through an offline governed loop, never silently at runtime.**

- **Runtime execution** consumes an approved, immutable policy version (`policy_version`, e.g., `policy_v001`).
- **Adaptation** produces a candidate policy version offline, validates it via deterministic replay and regression gates, evaluates it in shadow mode, and promotes it only through explicit authorization.
- **Shadow evaluation is strictly distinct from promotion.** A shadow policy may score or log counterfactual decisions, but must **never** alter live routing, tool execution, or approvals until explicitly promoted.
- **Evidence** is append-only and stored independently of active policy bundles so that a faulty policy or rollback can never mutate or erase the trace that caught it.

### Architectural Separation (Unified ≠ One Control Plane)
Unification is achieved through **shared contracts**, not by collapsing distinct services into a single monolith:
1. One shared **identity and attribution** convention (`X-EVR-Agent`, `agent`).
2. One interoperable **event & outcome contract** (`UnifiedEvent`, `VerifiedOutcome`).
3. One **trace-correlation** convention (`session_id`, `task_id`, `run_id`, `trace_id`).
4. One **artifact-provenance** model (immutable version IDs for models, policies, and bundles).
5. One **authority and approval** model (models propose; application-owned enforcement authorizes).

---

## 2. The Five-Layer Model

### Layer 1: Perception
Converts raw user input, model outputs, tool outputs, and environment signals into **typed, provenance-bearing, taint-marked facts**.

- **Critical distinction (`Perception ≠ Inference`):** `evr-universe` (`evrd`) provides model inference, ANE embeddings, and ANE routing signals. Those outputs are *raw inference signals*, not trusted facts. `PerceptionLayer` (and equivalent typed parsers in each client) is responsible for validating schemas, attaching source/provenance metadata, marking untrusted data, and classifying error/blocked states before Layer 2 consumes them.

### Layer 2: Decision
Selects candidate actions, routes requests, or computes domain outputs using **frozen, versioned deterministic logic** on known paths (0 LLM tokens), escalating to model-backed reasoning only when no frozen rule or deterministic engine covers the case.

- Every decision must record the `policy_version` in effect.
- Deterministic domain engines (e.g., rule tables, versioned decision trees, config-driven math/MIDI renderers) live here; models may propose constraints or parameters, not silently overwrite the deterministic renderer.

### Layer 3: Authority
Independently enforces what actions are actually permitted at execution time.

- **Critical distinction (`Authority ≠ Decision-Making`):** A router, decision tree, or model can only *recommend* or *propose* an action. Application-owned enforcement must independently authorize filesystem access, process execution, model lifecycle changes, and policy promotion.
- **Honest scope note:** Today, `local-spark-agent`'s `PathSandbox` + `[y/N]` approval prompt, `Nova-Claw`'s `PermissionStore` + `Arbiter`, and `evr-universe`'s `UMECP` lifecycle gates each enforce **different parts** of Authority. They are complementary enforcement boundaries and must **not** be represented as a single already-complete security kernel.

### Layer 4: Evidence
Preserves an **append-only, trace-correlated record** of what was requested, what ran, what it cost, and whether the outcome was **independently verified** (as opposed to merely claimed by a model).

- Stored independently from active policy configuration (`~/.evr/telemetry/`).
- Must link raw interaction transcripts (`interactions.jsonl`), operational events (`agent_events.jsonl`), and verified task outcomes (`outcomes.jsonl`) via `trace_id` and `task_id`.

#### UAI-1 Outcome Ledger Contract (`POST /v1/telemetry/outcomes`, `GET /v1/telemetry/outcomes`)
Every completed, failed, or canceled task emits an idempotent `VerifiedOutcome` record:

| Field | Type | Required | Purpose |
| :--- | :--- | :--- | :--- |
| `outcome_id` | `string` | Yes | Idempotency key (deduplicated on retry) |
| `trace_id` | `string` | Yes | Joins `interactions.jsonl` and `agent_events.jsonl` |
| `session_id` | `string` | Optional | Correlates multi-turn session |
| `task_id` | `string` | Yes | Identifies the task instance |
| `timestamp` | `RFC3339` | Yes | UTC completion time |
| `agent` | `string` | Yes | Executing client (`local-spark`, `nova-claw`, etc.) |
| `model` | `string` | Yes | Primary inference model ID |
| `provider` | `string` | Optional | Serving provider (`evr_universe`, `mlx`, `gguf`, etc.) |
| `task_class` | `string` | Yes | Comparable task category (e.g., `code_repair`, `chat_qa`, `shell_ops`) |
| `attempts` | `int` | Yes | Number of attempts/steps (distinguishes first-try vs. retry recovery) |
| `final_outcome` | `enum` | Yes | `success`, `failure`, `partial`, `canceled`, `timeout`, `blocked` |
| `verification_result` | `enum` | Yes | `verified_pass`, `verified_fail`, `unverified`, `skipped` |
| `verification_source` | `string` | Optional | Verifier identity (e.g., `unittest`, `cargo_test`, `go_test`, `human`) |
| `duration_ms` | `float64` | Yes | End-to-end wall-clock execution duration |
| `cost_usd` | `float64` | Optional | Measured/estimated compute + electricity cost from `EVR-CO` |
| `policy_version` | `string` | Yes | Immutable policy version active during execution |
| `metadata` | `object` | Optional | Redacted structured details (e.g., `files_touched`, `tool_calls`) |

Aggregated queries (`GET /v1/telemetry/outcomes?group_by=agent,model,task_class`) must return **`sample_size`** (`n`), verified pass rate, first-attempt rate, retry rate, median/p95 duration, and total/mean cost per group so downstream evaluators never act on under-sampled data.

### Layer 5: Adaptation (Adaptive Policy Engine — APE)
An offline, sequential, deterministic evaluation and policy-promotion capability (not an independent agent executor or another live router).

**Formal Governance Loop:**
1. **Consume Verified Outcomes** from the Evidence Outcome Ledger.
2. **Deterministic Evaluation:** Compute performance by `(agent, model, task_class)` enforcing minimum sample sizes (e.g., `n >= 20`) and uncertainty bounds (e.g., Wilson confidence intervals); detect regressions, retry inflation, and cross-class trade-offs.
3. **Candidate Constraint Update:** Generate a versioned candidate policy proposal (`policy_vNNN.json`) with full provenance linking to the triggering evidence IDs.
4. **Deterministic Replay & Canary Regression:** Replay historical routing/policy decisions deterministically against the candidate and run the fixed live acceptance suite (e.g., `acceptance_repair.py`). Reject candidates violating safety or regression bounds.
5. **Shadow Evaluation (Non-Actuating):** Optionally log counterfactual decisions for the candidate alongside the active policy without altering live behavior.
6. **Authorization & Promotion:** Require explicit human/operator diff review and authorization before promoting the immutable bundle to active `policy_version`.
7. **Post-Promotion Verification & Rollback:** Track subsequent verified outcomes under the new `policy_version` and roll back automatically or on operator command if verified pass rate drops or safety/retry thresholds regress.

*An LLM may propose candidate changes or summarize evidence, but it can never directly authorize or deploy a policy change.*

---

## 3. Capability Inventory (Verified on Disk — Dec 17, 2026)

Status legend: **`implemented`** (working & tested on disk), **`partial`** (exists with known gaps), **`proposed`** (specified here, not yet built).

| Layer | Capability | Repo & Location | Status | Notes / Known Gaps |
| :--- | :--- | :--- | :--- | :--- |
| **1. Perception** | OpenAI/Ollama inference, ANE CoreML router & embed workers | `evr-universe/server/` (`providers.go`, `router.go`, `models/ane/`) | `implemented` | Provides raw inference/embedding signals (not typed facts) |
| **1. Perception** | Typed `ObservationProcessor` & error/blocked status tagging | `Nova-Claw/core/cognitive.py`, `skills/registry.py` | `partial` | Marks `Error:` & `[Status: BLOCKED\|FAILED\|TIMEOUT\|CANCELED]`; not yet unified with `local-spark-agent` |
| **1. Perception** | Strict closed-schema JSON decision parser (`deny_unknown_fields`) | `local-spark-agent/src/main.rs` | `implemented` | Rejects malformed/injected fields; lacks taint metadata |
| **2. Decision** | Static/lexical/NL routers & `/if` rule engine | `Nova-Claw/core/` (`static_router.py`, `if_helpers.py`, `lexical_cascade_router.py`) | `partial` | 6 overlapping pre-LLM layers; needs consolidation & explicit `policy_version` tagging |
| **2. Decision** | Cache-to-rule promoter & fastpath table | `evr-universe/server/` (`fastpath.go`, `cache.go`) | `partial` | Operational; needs versioned policy bundle provenance |
| **2. Decision** | Frozen versioned decision tree (`dtevolve` consolidation) | `Nova-Claw/core/` | `proposed` | To be consolidated under `StaticDecisionRouter` / `/if` |
| **3. Authority** | Descriptor-level `PathSandbox` (`O_NOFOLLOW`) + `[y/N]` write gate | `local-spark-agent/src/main.rs` | `partial` | Enforces `read_file`/`write_file`; needs approval-gated `run_command` |
| **3. Authority** | Workspace confinement, `PermissionStore` & `Arbiter` | `Nova-Claw/core/` (`workspace.py`, `permissions.py`, `arbiter.py`) | `implemented` | Enforces workspace roots & outbox promotion |
| **3. Authority** | Model lifecycle gates, hardware scheduling & rollback | `evr-universe/server/umecp.go` | `implemented` | Governs provider/model residency; separate from client sandboxes |
| **4. Evidence** | `UnifiedEvent` collector (`/v1/telemetry/events`) & `X-EVR-Agent` attribution | `evr-universe/server/events.go` | `implemented` | Idempotent `event_id`, 4096 ring buffer + `agent_events.jsonl` |
| **4. Evidence** | `EVR-NO` & `EVR-CO` metrics + Hardware TCO (`/v1/numops/*`) | `evr-universe/server/numops.go` | `implemented` | Verified end-to-end with `Nova-Claw` `/monitor` & HUD |
| **4. Evidence** | Per-tool `tool.invoked` events from `local-spark-agent` | `local-spark-agent/src/main.rs`, `evr_engine.rs` | `proposed` | Currently emits only `task.started`/`task.completed` + inference headers |
| **4. Evidence** | `trace_id` join (`interactions.jsonl` ↔ `agent_events.jsonl`) & Outcome Ledger | `evr-universe/server/` | `proposed` | Required for UAI-1 conformance |
| **5. Adaptation** | Adaptive Policy Engine (APE): evaluation, replay, shadow, promotion, rollback | Existing architecture (no new repo/service) | `proposed` | Required for UAI-2 conformance |
| **Model Eng.** | UMEP v0.1 ANE contracts, Rust supervisor, engines & Tauri UI | `umep/` (Phases 1–4) | `implemented` | Offline model engineering plane; integrates via immutable artifact provenance |

---

## 4. Maturity Gates & Conformance Criteria

Claims of maturity require passing automated conformance tests—never component counts.

| Level | Claim | Required Proof |
| :--- | :--- | :--- |
| **UAI-1** | **Unified** | Typed perception on tool/inference outputs; deterministic decisions tagged with `policy_version`; enforced authority boundaries (`PathSandbox` + approval-gated `run_command` in Spark, `PermissionStore`/workspace checks in Nova); correlated `trace_id` across `interactions.jsonl`, `agent_events.jsonl`, and `outcomes.jsonl`; and automated UAI-1 conformance tests proving verified outcomes (`verified_pass`/`verified_fail`) land in `evrd` from both `local-spark` and `nova-claw`. |
| **UAI-2** | **Adaptive** | APE consumes `n >= min_sample` verified outcomes per `(agent, model, task_class)`, proposes an immutable `policy_vNNN.json` bundle, passes deterministic replay + live canary regression, runs non-actuating shadow evaluation, promotes only after explicit authorization, and proves rollback + post-promotion outcome tracking. |
| **UAI-3** | **Intelligence** | Demonstrated integrated reasoning, planning, execution, domain-specific computation, and verified problem-solving across all five layers on multi-class benchmarks without violating authority or regression bounds. |

---

## 5. Implementation Order

1. **Write `evr-universe/docs/UAI_ARCHITECTURE.md`** *(complete — this document)*.
2. **Inventory existing implementations** (`implemented` / `partial` / `proposed`) *(complete — Section 3 above)*.
3. **Implement `tool.invoked` telemetry and approval-gated `run_command` in `local-spark-agent`** (plus `list_dir` / `grep` as needed for multi-step repair verification) and emit verified outcomes to `evrd`.
4. **Implement `trace_id` correlation (`interactions.jsonl` ↔ `agent_events.jsonl`) and the Outcome Ledger (`POST/GET /v1/telemetry/outcomes`) in `evr-universe` (`evrd`)**.
5. **Establish UAI-1 conformance tests** (unit + live acceptance verification across `evrd`, `local-spark-agent`, and `Nova-Claw`).
6. **Build APE (UAI-2)** as the governed offline adaptation capability within the existing architecture (consolidating `dtevolve` under `StaticDecisionRouter` / `/if` with shadow evaluation, promotion, and rollback).

**Contract rule:** This document is the architectural contract; the conformance tests are its enforcement.
