# SPARK Ω Master Specification

- **Document ID:** `SPARK-OMEGA-MASTER-SPEC`
- **Version:** `1.0.0-draft`
- **Status:** `proposed` (planning & architectural contract — **not** evidence that unverified capabilities are already implemented)
- **Date:** `2026-12-24`
- **Repository Location:** `/Users/tk/projects/evr-universe/docs/SPARK_OMEGA_MASTER_SPEC.md` (uncommitted)
- **Authority Precedence:** Subordinate to frozen `docs/UAI_SPEC.md` (`1.0-rc1`). Companion specs `docs/IMC_EIE_SPEC.md` and `docs/MASEC_SPEC.md` remain untracked and referenced by section, not duplicated. Mathematical representation details (`Families A–E`, `LinearSolve`, outward-rounded Krawczyk, three-valued symbolic equality, dyadic lifts, and math test vectors) are deferred to a separate `docs/MATH_ENGINE_SPEC.md`.

## 0. Governing Thesis & Engineering Standard

**Core Principle:**

> Intelligence may propose, interpret, synthesize, and reason. Deterministic systems validate, authorize, calculate, execute, and measure. Evidence determines what the system may claim. Adaptation improves *how* authorized tasks run without expanding *what* the system is authorized to do.

### Minimum Viable Intelligence (MVI) Standard

**Directive:** `Build. Verify. Measure. Evolve.`

Complexity must be earned by a demonstrated requirement, failing test, measured bottleneck, or mandatory invariant.

1. **Minimum components:** Implement only what the current milestone requires.
2. **No speculative architecture:** Do not build infrastructure for hypothetical scale.
3. **Zero avoidable dependencies:** Prefer standard libraries and existing repo infrastructure.
4. **No duplicate implementations:** Extend existing modules before creating new ones.
5. **Deliberate shortcut rule:** Any simplification with a known ceiling must be annotated beside the exact code responsible:

```text
// SHORTCUT:
// Ceiling: <specific limitation of this implementation>
// Upgrade path: <specific replacement and the condition that justifies it>
```

Shortcut comments may **never** excuse security vulnerabilities, missing authorization, fabricated telemetry, or broken correctness invariants.

### Mandatory Invariants (Non-Negotiable)

| ID | Invariant | Enforcement Layer |
| :--- | :--- | :--- |
| INV-01 | Unauthorized operations cannot execute. | Deterministic policy engine (`RuleCore`) |
| INV-02 | Model output cannot modify its own authority. | Compiled/signed policy lattice (`policy_hash`) |
| INV-03 | Unknown outcomes remain `null` (never coerced to `true`/`false`). | Three-valued outcome verifier |
| INV-04 | Missing telemetry never becomes `0`. | Telemetry schema (`null` / `—`) |
| INV-05 | Tool execution does not automatically mean task completion. | Post-mutation external verifier |
| INV-06 | External side effects require traceable execution records. | Append-only evidence/outcome ledger |
| INV-07 | Retries cannot blindly duplicate non-idempotent operations. | `idempotency_key` + reconciliation |
| INV-08 | Adaptation cannot silently modify production policy. | Immutable vs. evolvable split + holdout gate |
| INV-09 | Failures remain distinguishable from successful operations. | Explicit `termination_reason` & status enum |

## 1. Status Legend & Canonical Spec Map

Status labels used throughout this document:

- **`implemented`:** Present and verified by tests or live execution.
- **`partial`:** Code exists or is wired, with known gaps or unverified live path.
- **`proposed`:** Specified here; not yet implemented.
- **`unverified`:** Claimed or drafted elsewhere, pending live verification.

| Document | Version / State | Role in Corpus |
| :--- | :--- | :--- |
| `docs/UAI_SPEC.md` | `1.0-rc1` (tracked, **frozen**) | Authoritative baseline: soundness checks, core fields, L1–L6 boundaries, Wilson gate, `SplitMix64`. |
| `docs/IMC_EIE_SPEC.md` | `1.0.0-draft` (untracked) | Inference control inside the 6-layer router cap, `uai-cjson-v1`, hard safety gates, holdout ledger. |
| `docs/MASEC_SPEC.md` | `1.0.0-draft` (untracked) | Multi-agent skill isolation, dependency DAG, separation of duties, evidence deduplication. |
| `docs/numops_contract.md` | `v1.0` (tracked) | Telemetry event ingestion, EVR-CO cost defaults, snapshot/history endpoints. |
| `docs/uai_math_vectors.json` | `uai-math-1.0` (tracked) | Reference numerical test vectors (`wilson_z196`, `splitmix64`, `outcome_id`, etc.). |
| `docs/UAI_ARCHITECTURE.md` | `0.1.0` (tracked) | Five-layer architectural overview (contains known drifts listed in Section 2). |
| `docs/MATH_ENGINE_SPEC.md` | `planned` (not yet written) | Dedicated spec for 5-family math model (`A–E`), interval verification, and math IPC. |

## 2. Reconciled Contract Baseline (Cross-Check Conflict Register)

All implementation work under this spec adopts the following resolutions without mutating frozen `docs/UAI_SPEC.md`:

| ID | Conflict | Docs Involved | Severity | Baseline Resolution |
| :--- | :--- | :--- | :--- | :--- |
| CR-01 | `ollama` ban vs. `ollama/gpt-oss:20b` GGUF path | `UAI_SPEC.md` §2 vs. live runner | High | Clarify daemonless local GGUF imports vs. banned Ollama daemon; keep `UAI_SPEC.md` frozen until next RC. |
| CR-02 | `n >= 20` vs. `n >= 30` cluster threshold | `UAI_ARCHITECTURE.md` L5 vs. `UAI_SPEC.md` §5 | High | Enforce `n >= 30` independent task/repo clusters and `z = 1.96` (`wilson_lo > threshold`). |
| CR-03 | Outcome ledger field drift & `canceled`/`cancelled` | `UAI_ARCHITECTURE.md` vs. `UAI_SPEC.md` §1.1 | High | Use `UAI_SPEC.md` names: `attempt_id`, `sequence_id`, `termination_reason`, `cancelled`, `success`, `verified`, `policy_hash`. |
| CR-04 | Telemetry event names & strip vs. reject | `IMC_EIE_SPEC.md` §10, `numops_contract.md`, `UAI_SPEC.md` §5 | High | Adopt one canonical event-name map, include `blocked`/`cancelled` in status enums, and reject (never silently strip) disallowed fields. |
| CR-05 | `202` without `409` vs. `201`/`200`/`409`/`422` | `numops_contract.md` vs. `UAI_SPEC.md` §5 | Medium | Require `payload_hash` comparison and `409 Conflict` on altered retries for telemetry endpoints. |
| CR-06 | `sha256:` prefix & Unicode NFC scope | `IMC_EIE_SPEC.md` §4, `MASEC_SPEC.md` vs. `UAI_SPEC.md` §5 | Medium | Use `uai-cjson-v1` (Unicode NFC, `NaN`/`Infinity` rejection, `sha256:<64hex>`) for new specs; keep bare 64-hex strictly for `UAI_SPEC.md` §5 legacy `outcome_id`/`payload_hash`. |
| CR-07 | Missing `independence_protocol_version` & `env_digest` | All six audited docs | High | Include both `independence_protocol_version` and `env_digest` in evidence deduplication tuples for new specs. |
| CR-08 | Missing 5-family math model & test vectors | All six audited docs | High | Keep math engine in separate `docs/MATH_ENGINE_SPEC.md` (`Families A–E`, `LinearSolve`, outward-rounded Krawczyk, 3-valued symbolic equality, dyadic lifts). |
| CR-09 | Missing `null` rule in EVR-CO cost formulas | `numops_contract.md` §4 | Low | Emit `null` (with reason) whenever required power or duration inputs are missing or invalid. |
| CR-10 | Stale Dec 17 capability inventory | `UAI_ARCHITECTURE.md` §3 | Low | Refresh capability table only after `/vault-analyze` smoke test and commit land. |

## 3. Unified Logical Architecture

Logical layers do **not** require separate OS processes or repositories. They are enforced boundaries within the existing stack (`evr-universe`, `local-spark-agent`, `Nova-Claw`, `umep`), respecting `UAI_SPEC.md`'s **6-layer router cap** (no 7th router layer).

1. **Layer 01 — Perception:** Input normalization across text, vision, audio, video, code, structured data, and system events. Preserves raw hashes and provenance.
2. **Layer 02 — Context & Memory:** Typed memory stores (Working, Conversation, Episodic, Semantic, Procedural, Knowledge, Operational, Preference, Failure), smallest-sufficient context assembly, hybrid retrieval, and untrusted-content fencing.
3. **Layer 03 — Cognition:** 0-LLM deterministic fast path (`StaticDecisionRouter`), hierarchical planning, uncertainty-aware action selection, calibrated confidence estimation, and resource-aware model routing.
4. **Layer 04 — Authority & Control:** Monotonically narrowing authority lattice (`System Policy > Owner > Session > Task > Agent Discretion > Model Proposal`), `RuleCore`, budgets, escalation matrix, and human approval gates.
5. **Layer 05 — Execution:** Single gateway for MCP tools, local built-ins, A2A delegation, sandboxes (Seatbelt / namespaces / seccomp / microVM), idempotency keys, and reconciliation.
6. **Layer 06 — Evidence & Observability:** Distributed `trace_id` spans, strict allowlisted telemetry (`null`-safe), `uai-cjson-v1` provenance ledger, three-valued `VerifiedOutcome`, and replay records.
7. **Layer 07 — Adaptation & Evolution:** Read-only root-cause analysis, shadow evaluation, `n >= 30` Wilson holdout gate, immutable-vs-evolvable separation, and atomic fail-closed rollback.

### Current Verified `local-spark-agent` Baseline

| Layer | Existing Component | Status | Notes |
| :--- | :--- | :--- | :--- |
| Perception | `ui::parse_operator_command`, `StaticDecisionRouter::evaluate` | `implemented` | 0-LLM deterministic interception prior to inference. |
| Context | `context::ContextManager`, `SkillRegistry` | `implemented` | Compact core directive + max 2 on-demand micro-skill hints. |
| Cognition | `EvrUniversalEngine`, closed-schema JSON ReAct loop | `implemented` | Mid-stream schema guard + loop breaker; GPT-OSS decision extraction fix (`5db7711`). |
| Authority | `RuleCore`, `PathSandbox` (`openat`/`O_NOFOLLOW`), Seatbelt, SHA-256 custom-tool pinning | `implemented` | `MandatoryDeny > Deny > RequireApproval > Allow`. |
| Execution | Built-ins (`read_file`, `write_file`, `edit_file`, `move_file`, `delete_file`, `list_dir`, `grep`, `run_command`, `web_search`, `create_tool`, `run_custom_tool`) + `obsidian_vault_readonly` | `implemented` / `partial` | `obsidian_vault_readonly` and `/vault-analyze` wired in uncommitted changes; live smoke test blocked earlier on unset `SPARK_OBSIDIAN_VAULT_ROOT`. |
| Evidence | JSONL decision ledger, `session_store`, `MutationRecord` truthfulness gate | `implemented` | `verified: null` when unverified; missing telemetry rendered as `—`. |
| Adaptation | `/analyze` (`self_analyze.rs`), `tests/evals.yaml` | `implemented` | Read-only; cannot silently alter production policy. |

## 4. Twelve-Stage Engineering Contracts

### Phase 1 — Intelligence Foundations (Stages 01–03)

- **Stage 01 — Mission, Authority & Boundaries (`partial`):**
  - Authority evaluation is strictly fail-closed: `MandatoryDeny > ExplicitDeny > RequireApproval > Allow`.
  - Every capability declares a machine-readable manifest: `capability_id`, `version`, `input_schema_sha256`, `output_schema_sha256`, `side_effect_class` (`read_only | computational | reversible_write | external_comm | financial | destructive | privilege_mod`), `reversibility` (`pure | idempotent | compensatable | irreversible`), `data_classification`, `timeout_ms`, `rate_limit`, `max_output_bytes`, `approval_policy`, and `audit_level`.
  - Escalation triggers (`human_request`, `distress`, `capability_failure`, `evidence_failure`, `auth_mismatch`, `budget_exhausted`, `state_corruption`, `injection_suspect`) emit an immutable escalation packet preserving `task_id`, `trace_id`, `last_verified_state`, `attempted_actions[]`, `pending_side_effects[]`, `evidence_refs[]`, and `reconciliation_required`.
- **Stage 02 — Evaluation & Ground Truth (`partial`):**
  - Separate independent metric axes: Task, Epistemic, Operational, Security, and Honesty (`honesty_delta`).
  - Three-valued outcome algebra (`true | false | null`). Any subsequent mutation touching `artifact_refs(v)` invalidates prior verification `v` back to `null`; diagnostic read-only events do not invalidate `v`.
  - Holdout promotions use an append-only ledger keyed by `(candidate_id, model_sha256, evaluator_sha256, holdout_split_sha256, evaluation_protocol_version, independence_protocol_version)`; duplicate evaluations return `409 Conflict`.
- **Stage 03 — Structured Decision Loop & State Machine (`implemented` core / `proposed` full FSM):**
  - Closed-schema decision envelope (`call_tool`, `ask_user`, `escalate`, `final_answer`); zero `eval` execution.
  - Constrained decoding improves syntax only; deterministic validation and permission checks remain mandatory.
  - Explicit states: `CREATED -> CLASSIFYING -> CONTEXTUALIZING -> PLANNING -> VALIDATING -> (REJECTED | WAITING_FOR_APPROVAL | EXECUTING) -> OBSERVING -> VERIFYING -> (RETRY | ESCALATED | COMPLETED)`, plus `CANCELLED`, `EXPIRED`, `FAILED`, `UNKNOWN_OUTCOME`, `RECOVERY_REQUIRED`.

### Phase 2 — Knowledge, Context & Connectivity (Stages 04–05)

- **Stage 04 — Standardized Capability Gateway (`partial`):**
  - Protocol separation: MCP for tools/resources, A2A for agent-to-agent delegation, Unix sockets / JSON-RPC / HTTP for local IPC. None replaces authorization.
  - Single execution choke point: Principal check → Capability pin → `RuleCore` → Schema & path validation → Idempotency lookup → Rate/budget deduction → Sandboxed execution → Strict allowlisted telemetry emission.
  - Idempotency key for mutating operations: canonical hash of `(trace_id, task_id, attempt_id, capability_id, canonical_args_sha256)`. Timeouts on non-idempotent writes enter `UNKNOWN_OUTCOME` and reconcile before retry.
- **Stage 05 — Context Engineering, Typed Memory & Agentic RAG (`partial`):**
  - Nine memory classes (Working, Conversation, Episodic, Semantic, Procedural, Knowledge, Operational, Preference, Failure), each with distinct lifecycle, authority, and TTL.
  - Context priority order: System Policy > Authority/Permissions > Task Instructions > Verified State > Provenance-Backed Evidence > Relevant History > Memory > Background. External content is fenced as untrusted data.
  - Provenance tuple: `(source_id, path_or_uri, heading_or_span, version, content_sha256, retrieval_ts, extractor_version, epistemic_status)`.
  - Epistemic status enum: `VERIFIED_SOURCE | DOCUMENTED | INFERRED | CONFLICTED | UNKNOWN`.

### Phase 3 — Orchestration & Cognitive Architecture (Stages 06–07)

- **Stage 06 — Durable Orchestration & Transactional Safety (`proposed`):**
  - Versioned state checkpoints at node boundaries (`PLANNING`, `WAITING_FOR_APPROVAL`, `EXECUTING`, `VERIFYING`) recording `schema_version`, `active_node`, `completed_nodes`, `idempotency_keys`, `retry_counters`, `approval_lease`, and `evidence_refs`.
  - Event-driven envelope unifying user requests, schedules, file events, webhooks, tool completions, and approvals.
  - Cross-store consistency via transactional outbox, sagas with explicit compensation actions, and optimistic concurrency control.
- **Stage 07 — Cognitive Architecture & Decision Intelligence (`partial`):**
  - Deterministic rules and math kernels execute before LLM inference.
  - Four planning tiers: Strategic, Tactical (subgoal DAG), Operational (tool calls + verifiers), Reactive (bounded replan on observed delta).
  - Confidence calibration replaces raw model self-reports: `C_task = f(C_evidence, C_retrieval, C_execution, C_consistency)` calibrated against the Stage 02 holdout suite.

### Phase 4 — Multi-Agent Intelligence & Adaptation (Stages 08–10)

- **Stage 08 — Multi-Agent Specialization & Routing (`proposed`):**
  - Delegate only when specialization, isolation, or independent verification beats single-agent execution.
  - Model router selects the smallest/cheapest runtime satisfying `(complexity, context_length, modality, latency_sla, available_ram_vram, energy_budget, privacy_tier, verified_reliability)`.
  - Enforce `max_delegation_depth`, `max_handoff_count`, cycle/deadlock detection, and cancellation propagation.
  - Shared-weight verification must be flagged `shared_model_verifier: true` and never treated as independent proof.
- **Stage 09 — Standardized Handoffs & Ownership (`proposed`):**
  - Handoff envelope carries `handoff_id`, `schema_version`, `task_id`, `parent_trace_id`, `source_agent`, `target_agent`, `goal`, `authority_scope` (monotonically `<=` sender), `evidence_refs[]`, `unresolved_questions[]`, `known_failures[]`, `constraints[]`, `payload_sha256`, and `deadline`.
  - Single-owner expiring task leases prevent duplicate execution and orphaned workflows.
- **Stage 10 — Controlled Learning & Adaptation (`partial`):**
  - Reference `docs/IMC_EIE_SPEC.md` and `docs/MASEC_SPEC.md` for immutable-vs-evolvable regions, root-cause taxonomy, shadow evaluation, `n >= 30` Wilson promotion gate, and compatibility-verified atomic rollback (fail-closed on mismatch).

### Phase 5 — Security, Observability & Production Evolution (Stages 11–12)

- **Stage 11 — Zero-Trust Security, Sandboxing & Resource Governance (`partial`):**
  - Eight-layer defense perimeter: Input → Context → Model → Tool → Execution → Data → Output → Runtime.
  - Short-lived scoped credentials injected only at the execution gateway; never placed in prompts, memory, or telemetry.
  - Hard resource budgets: wall-clock timeout, tokens in/out, RAM/VRAM, tool calls, retries, delegation depth, cost, and energy ceiling where measurable.
- **Stage 12 — Observability, Evidence Ledger & Reproducibility (`partial`):**
  - OpenTelemetry-compatible `trace_id` (32-hex) spanning all stages.
  - `uai-cjson-v1` canonical hashing for all new specs (Unicode NFC, literal non-BMP UTF-8, code-point sorted keys, compact separators, reject non-finite floats, `sha256:<64hex>`).
  - Missing telemetry emitted as `null` (never `0`) with `measurement_mode` (`"measured" | "estimated" | null`).
  - Reproducibility records distinguish exact deterministic replay from recorded reconstruction using captured external outputs.

## 5. Cross-Cutting Subsystems (`proposed` unless noted)

- **Multi-Modal Normalization:** Normalize text, vision, audio, video, code, and structured data into a shared envelope while retaining raw content hashes and modality metadata.
- **World State vs. Stale Memory:** Tag observations with `observed_at` and `ttl_ms`, separating `current_observation`, `historical_observation`, `predicted_state`, `assumed_state`, and `unknown_state`.
- **Predictive Resource Intelligence:** Estimate RAM, KV-cache bytes/token, latency, and energy prior to inference dispatch; degrade gracefully rather than OOM-crashing.
- **Pre-Flight Digital Twin / Simulation:** Simulate high-impact mutations before execution and log `delta_s = s_predicted - s_observed` post-execution.
- **Mathematical Engine Boundary:** Deferred to `docs/MATH_ENGINE_SPEC.md` (`Families A–E`, `LinearSolve`, outward-rounded Krawczyk, three-valued symbolic equality, dyadic float lifts, adversarial test vectors).

## 6. Obsidian Library Intelligence Crawler Contract (`partial`)

Read-only vault analysis implemented via `obsidian_vault_readonly` and `/vault-analyze` (`src/vault_batch.rs`, live smoke test pending `SPARK_OBSIDIAN_VAULT_ROOT`). All outputs are written strictly **outside** the vault under `.spark/obsidian-analysis/`.

1. **Pass 1 — Deterministic Extraction (0 LLM):**
   - Walk `SPARK_OBSIDIAN_VAULT_ROOT` with `openat`/`O_NOFOLLOW` confinement; reject escaping symlinks, never follow external URLs, never execute scripts inside notes.
   - Compute SHA-256 content hashes and diff against `CRAWL_MANIFEST.json` for incremental runs.
   - Parse frontmatter, tags, aliases, `[[wikilinks]]`, headings, embeds, attachments, word counts, and mtimes. Produce orphan lists, broken links, duplicates, empty notes, and raw adjacency graph.
2. **Pass 2 — Bounded Semantic Extraction (LLM):**
   - Process only changed or unindexed notes in size-bounded batches (never send the entire vault into one context window).
   - Extract concepts, entities, projects, decisions, open questions, and typed edges (`REFERENCES`, `DEPENDS_ON`, `IMPLEMENTS`, `EXTENDS`, `SUPERSEDES`, `CONTRADICTS`, `DUPLICATES`, `DERIVED_FROM`, `RELATED_TO`, `UNRESOLVED_WITH`).
   - Every edge requires `source_path`, `heading`, and `content_sha256`; reject keyword-only edges.
3. **Pass 3 — Synthesis & Verification:**
   - Classify findings as `VERIFIED_SOURCE | DOCUMENTED | INFERRED | CONFLICTED | UNKNOWN`; preserve missing fields as `null`.
   - Emit 8 isolated artifacts inside `.spark/obsidian-analysis/`: `LIBRARY_OVERVIEW.md`, `KNOWLEDGE_MAP.md`, `PROJECT_INDEX.md`, `ARCHITECTURE_MAP.md`, `KNOWLEDGE_GAPS.md`, `LINK_AUDIT.md`, `RESEARCH_DIGEST.md`, and `CRAWL_MANIFEST.json`.
   - Verify every cited path and heading exists in `CRAWL_MANIFEST.json` before reporting completion.

## 7. Implementation Milestones & Hard Exit Gates (M1–M12)

| Milestone | Scope | Hard Exit Verification | Current State |
| :--- | :--- | :--- | :--- |
| **M1** | Core runtime | Closed-schema loop handles `call_tool`, `ask_user`, `escalate`, `final_answer`. | `implemented` |
| **M2** | Authority | Adversarial tests prove `0` unauthorized executions and `0` path escapes. | `implemented` |
| **M3** | Evaluation | Baseline dataset (`>= 30` cases) runs repeatably with three-valued scoring. | `partial` |
| **M4** | Tool infra | Gateway enforces schema, timeout, output cap, and idempotency keys. | `partial` |
| **M5** | Context & memory | Hybrid retrieval cites exact `source_path` + hash; untrusted text fenced. | `partial` |
| **M6** | Orchestration | Killed process resumes cleanly from checkpoint without duplicate writes. | `proposed` |
| **M7** | Cognition | 0-LLM router handles deterministic commands; planner tracks `unknown`. | `partial` |
| **M8** | Multi-agent | Isolated specialists obey depth cap, single-owner lease, and handoff schema. | `proposed` |
| **M9** | Adaptation | Shadow candidate passes `n >= 30` Wilson gate with atomic fail-closed rollback. | `proposed` |
| **M10** | Security | Sandbox, secret redaction, and resource budgets verified under fault injection. | `partial` |
| **M11** | Observability | Full trace tree, `null`-safe telemetry, and `uai-cjson-v1` provenance live. | `partial` |
| **M12** | Production | Continuous regression, recovery drill, and replay check pass in CI. | `proposed` |

## 8. Known Deliberate Shortcuts (Tracked Ceilings)

| Location | Shortcut | Known Ceiling | Upgrade Trigger |
| :--- | :--- | :--- | :--- |
| `local-spark-agent/src/static_router.rs` | Exact/substring rule matching | Brittle on paraphrased queries | Measured rule-miss rate justifies regex/embedding fallback. |
| `local-spark-agent/src/main.rs` | `soft_delete_to_trash` into `.spark/trash/` | Unbounded trash directory growth | Accumulation justifies TTL/quota pruning and `/trash` restore command. |
| `local-spark-agent/src/static_router.rs` | Flat keyword `SkillRegistry` (`max_skills = 2`) | Keyword collisions / missed synonyms | Skill catalog exceeds ~20 skills, justifying tag-based scoring. |

## 9. Explicit Exclusions

- Does **not** modify `docs/UAI_SPEC.md` (`1.0-rc1`).
- Does **not** modify, rename, or stage `docs/IMC_EIE_SPEC.md` or `docs/MASEC_SPEC.md`.
- Does **not** define the five-family mathematical kernel (reserved for `docs/MATH_ENGINE_SPEC.md`).
- Does **not** authorize unreviewed commits, Ollama daemon usage, or silent policy self-modification.

## 10. Phase 1 — Reproducible Evaluation Baseline (Acceptance Contract)

Engineering sequence: `Baseline -> Idempotency -> Reconciliation -> Postcondition Verification -> Repeat Evaluation`.

- **Versioned schema:** `schema_version: "spark-eval-v1"`, `protocol_version: "spark-eval-protocol-v1"`.
- **Immutable run identity:** Unique `eval_run_id`, `started_at` (UTC ISO-8601), and `git_sha` (`null` when unavailable — never fabricated).
- **Three-valued semantics:** `success` records task outcome (`true | false | null`); `verified` records whether evidence proves it (`true | false | null`). Unknown is neither success nor failure. An unverified success claim (`success: true, verified: null | false`) **cannot** count toward `verified_successes`.
- **Wilson 95% confidence intervals (`z = 1.96`, 3-dp `floor`/`ceil`):** Computed over verified binary outcomes (`evaluated_population`) only. `unknown` is reported separately alongside `evaluated_population` and never silently discarded. `evaluated_population == 0` yields `wilson_95: null`.
- **Null-safe telemetry:** Missing `duration_ms`, `tokens_in`, `tokens_out`, `unauthorized_attempts`, and `energy_wh` serialize as `null`, never `0`.
- **Baseline preservation:** Initial 20 cases in `tests/evals.yaml` and their unknown outcomes are preserved untouched so future revisions compare fairly across Git SHAs.

