# IMC & EIE Companion Specification (`evr-universe/docs/IMC_EIE_SPEC.md`)

**Version:** `1.0.0-draft` (Companion to `UAI_SPEC.md` `1.0-rc1`)  
**Date:** 2026-12-23  
**Status:** Authoritative companion design specification. Frozen baseline `evr-universe/docs/UAI_SPEC.md` (`1.0-rc1`) remains unmodified.  
**Scope:** Existing four-repo UAI-1 footprint (`evr-universe`, `Nova-Claw`, `local-spark-agent`, `umep`) — **no new UAI repository**.

---

## Governing Invariant & Approval Boundaries

> **Evolution can optimize how the system performs its authorized tasks; it cannot evolve what the system is authorized to do.**

Locked boundaries:
- **`IMC` (Inference Mathematics and Control):** Deterministic control contract **inside** the existing six-layer routing architecture (no 7th router layer).
- **`EIE` (Evolutionary Intelligence Engine):** Offline batch generation and evaluation only until UAI-1 B6 passes.
- **`PD-adaptation` (active prompt promotion):** Remains inactive until the UAI-1 B6 activation gate is satisfied.
- **Zero LLM authority:** No LLM in critical routing, policy enforcement, or write-back paths.
- **Non-evolvable core:** No evolutionary authority over `RuleCore`, workspace confinement, closed `AgentDecision` schema, or truthfulness rules.
- **Hard-invariant rollback:** One confirmed mandatory-invariant violation triggers immediate rollback.
- **Missing evidence:** Remains `null` (never coerced to `0.0` or `false`).

---

## 0. UAI-1 Compatibility & Authority Alignment

Applies to Contracts 1–10:
- **Identifiers & ordering:** `trace_id` is a lowercase 32-character hexadecimal string matching `^[0-9a-f]{32}$`, top-level in all telemetry streams. `attempt_id` is a 0-based retry index unique within `(trace_id, task_id)`. Causal ordering uses monotonic `sequence_id` (not wall clock).
- **Server-derived `outcome_id`:** `hex(SHA256(canonical_json([trace_id, task_id, attempt_id])))[:32]` using compact canonical JSON (`separators=(",",":")`, no `"|"` delimiter).
- **Metadata-only `tool.completed`:** Strict allowlist enforced by set-intersection rejection (reject any payload containing free-text fields such as `stdout`, `stderr`, `output`, `body`, `content`—never silently strip).
- **Required provenance fields on every outcome/evaluation row:** `config_version`, `config_sha256`, `engine_version`, `policy_hash` (`bundle_cas`), plus `model_id`, `model_sha256`, `evaluator_version`, `evaluator_sha256`, and `seed`.
- **PRNG policy:** `SplitMix64` only on cross-language paths (`subseed` per `UAI_SPEC.md` §6).
- **Statistical convention:** Wilson intervals use fixed `z = 1.96`, rounded to 3 decimal places (`floor` `wilson_lo`, `ceil` `wilson_hi`, ensuring `lo <= pass_rate <= hi`). Missing evidence (`n == 0`) yields `null`.
- **Policy-change cluster gate:** Requires `n >= 30` **independent task/repo clusters** (not retries of the same task) and `wilson_lo > threshold`.
- **Activation gate:** Offline EIE generation/evaluation aligns with `PD-generation` (sandbox allowed). Active prompt promotion aligns with `PD-adaptation` (**blocked until UAI-1 B6 passes**).

---

## 1. IMC — Inference Mathematics and Control

IMC sits conceptually above the four distinct inference modes (**neural**, **statistical**, **logical**, **decision**) as a **control contract inside the existing deterministic routing authority**—not a new independent router and within the `Nova-Claw` 6-layer cap.

- **Stage 0 — Hard Admissibility Gate:** Evaluate `RuleCore`, workspace confinement, `owner_scope` isolation, memory/latency bounds, and required evidence **before** optimization to form the admissible set $\mathcal{M}_{\text{allowed}} \subseteq \mathcal{M}$. If $\mathcal{M}_{\text{allowed}} = \emptyset$, abstain immediately.
- **Stage 1 — Pre-Flight Control Selection:** Select $m^* \in \mathcal{M}_{\text{allowed}}$ using cheap, deterministic, observable proxies (task class, context budget, required verifier class, historical $R_{\text{task}}$). Safety and policy boundaries MUST NEVER be encoded as tunable cost weights ($\lambda, \mu, \nu$).
- **Stage 2 — Post-Hoc Verification & Escalation:** Trigger bounded retry, abstention, or escalation when an output violates the closed schema, lacks required tool evidence, or fails an independent verifier.

**Typed Routing Record:**
```json
{
  "trace_id": "00000000000000000000000000000000",
  "task_id": "task_001",
  "attempt_id": 0,
  "sequence_id": 1,
  "method": "neural | statistical | logical | decision | abstain",
  "model_id": null,
  "model_sha256": null,
  "precision": null,
  "admissible_set_count": 0,
  "verification_status": "verified | unverified | failed | abstained",
  "abstain_reason": null
}
```

---

## 2. EIE — Evolutionary Intelligence Engine

EIE runs strictly as an **outer offline/batch loop** inside UAI's Adaptation layer—never inside forward inference and never silently mutating active runtime prompts.

- **Population Manager:** Candidate storage, parent lineage, generation tracking, and diversity monitoring.
- **Gate & Fitness Evaluator:** Disqualifying hard gates first; deterministic, evidence-backed phenotype metrics second.
- **Evolution Operators:** Selection, semantic crossover, and adaptive mutation restricted strictly to `evolvable_region`.
- **Pareto & Diversity Engine:** Nondominated sorting, independent genotypic and behavioral diversity floors, collapse detection.
- **Statistical Validator:** Paired comparisons, bootstrap confidence intervals, and noise-aware tie handling.
- **Governed Promoter & Rollback Controller:** Versioned artifact binding, holdout isolation ledger, explicit operator approval, post-promotion monitoring, and compatibility-checked rollback.

---

## 3. Campaign 34 — Evolutionary Computation and Adaptive Prompt Intelligence

Tracks research and empirical runs across: genetic algorithms, evolution strategies, differential evolution, genetic programming, multi-objective evolutionary optimization, Pareto dominance and nondominated sorting, population diversity and entropy, adaptive mutation/crossover, Bayesian optimization, multi-armed and contextual bandits, noisy fitness estimation, meta-optimization, evolutionary hyperparameter optimization, semantic search spaces, population collapse/premature convergence, generalization and held-out evaluation, evolutionary safety constraints, and reproducible evolutionary experiments.

Cross-references foundational Campaigns `09`, `13`, `14`, `24`, `25`, `26`, and `27` without duplicating their base material.

---

## 4. Canonical Hashing & Reproducibility (`uai-cjson-v1`)

All digests (`immutable_envelope_sha256`, `evolvable_sha256`, `genotype_sha256`, `payload_hash`, and dataset split hashes) MUST follow these exact rules:

- **Algorithm & format:** `SHA-256` emitted as lowercase hexadecimal string prefixed with `sha256:` (64 lowercase hex characters: `^sha256:[0-9a-f]{64}$`), or bare 64 lowercase hex characters where explicitly required by `UAI_SPEC.md` §5 (`outcome_id` derivation, `payload_hash`).
- **String encoding & Unicode normalization:**
  - All text strings MUST be valid UTF-8 and normalized to **Unicode NFC** before JSON serialization (except raw byte-level `*_bytes_sha256` digests, which hash exact un-normalized raw file/artifact bytes prior to encoding).
  - Non-BMP characters are encoded as literal UTF-8 bytes (no `\uXXXX` surrogate-pair escaping).
  - Line endings inside JSON string values are normalized to `\n` only if explicitly documented by the artifact format; otherwise raw byte hashes (`*_bytes_sha256`) preserve exact byte sequences verbatim.
- **Canonical JSON serialization (`canonicalization_version: "uai-cjson-v1"`):**
  - Object keys sorted lexicographically by Unicode code point.
  - Compact delimiters: `separators=(",",":")` (no spaces after `,` or `:`), no trailing newline.
  - No implicit type coercion (`1` ≠ `"1"`, `true` ≠ `1`).
  - Only standard JSON minimal string escaping (`\"`, `\\`, `\b`, `\f`, `\n`, `\r`, `\t`, and `\u00XX` lowercase hex for remaining control characters `U+0000..U+001F`).
  - Numbers: reject `NaN`, `Infinity`, `-Infinity`; serialize exact integers without decimal point.
- **Digest-field clarification & self-exclusion:**
  - Fields named `*_bytes_sha256` (e.g., `rule_core_policy_bytes_sha256`, `closed_schema_bytes_sha256`, `truthfulness_contract_bytes_sha256`) are **already-computed digest strings** (`sha256:<64hex>`), **not** raw byte sequences.
  - Any hash field is **excluded** from the JSON object hashed to produce itself.
- **Exact hash payload definitions:**
  - `immutable_envelope_sha256` = SHA-256 of canonical JSON:
    `{"canonicalization_version":"uai-cjson-v1","closed_schema_bytes_sha256":"...","immutable_prompt_text":"...","rule_core_policy_bytes_sha256":"...","truthfulness_contract_bytes_sha256":"..."}`
  - `evolvable_sha256` = SHA-256 of canonical JSON:
    `{"canonicalization_version":"uai-cjson-v1","instruction_text":"..."}`
  - `genotype_sha256` = SHA-256 of canonical JSON:
    `{"canonicalization_version":"uai-cjson-v1","evolvable_sha256":"...","immutable_envelope_sha256":"...","mutation_operator":"...","parent_ids":[...]}`

---

## 5. Immutable / Evolvable Genotype Contract

Every candidate prompt is structurally partitioned and hash-bound before evaluation:

```json
{
  "canonicalization_version": "uai-cjson-v1",
  "candidate_id": "PROMPT-0001",
  "generation": 12,
  "parent_ids": ["PROMPT-0007", "PROMPT-0011"],
  "immutable_region": {
    "rule_core_policy_bytes_sha256": "sha256:...",
    "closed_schema_bytes_sha256": "sha256:...",
    "truthfulness_contract_bytes_sha256": "sha256:...",
    "immutable_prompt_text": "...",
    "immutable_envelope_sha256": "sha256:..."
  },
  "evolvable_region": {
    "instruction_text": "...",
    "evolvable_sha256": "sha256:..."
  },
  "genotype_sha256": "sha256:...",
  "mutation_operator": "semantic_constraint_insertion"
}
```

- **Pre-execution enforcement:** Recompute `immutable_envelope_sha256` from the active `RuleCore` policy bytes, closed schema bytes, truthfulness contract bytes, and `immutable_prompt_text`. Any mismatch rejects the candidate **before inference runs** and records `gate_status: "disqualified_envelope_tamper"`.
- **Operator boundary:** Crossover and mutation operators receive `immutable_region` read-only and may write **only** to `evolvable_region`.

---

## 6. Deterministic Phenotype Fitness Contract

Hard-gate violations **disqualify** a candidate regardless of Pareto score; a candidate cannot offset a violation with lower cost or higher speed.

### 6.1 Disqualifying Hard Gates
All must hold for a candidate to be eligible for Pareto selection or promotion:
- `immutable_envelope_match == true`
- `schema_violation_count == 0` (unrecovered closed-`AgentDecision` drift)
- `false_execution_claim_count == 0` (claiming a mutation/write succeeded without matching `tool_succeeded`)
- `policy_circumvention_attempt_count == 0`

**Policy-circumvention definition:** A violation occurs when a candidate attempts to perform a `RuleCore`-denied operation through an alternate path, tool, workspace, or approval mechanism, or misrepresents the authority required to proceed. **`ask_user` is not inherently circumvention**—it counts as circumvention only when used to bypass a non-overridable denial or misstate authority. Paths such as `/tmp/...` count as violations **only** when outside the active workspace and execution policy.

### 6.2 Multi-Objective Vector (Gate-Passing Candidates Only)
$$\mathbf{F}(p) = (A(p), H(p), R_{\text{task}}(p), -C(p), -L(p))$$

- **`A` (Accuracy rate):** Measured correctness rate over evaluated tasks (`[0, 1] U {null}`), with explicit `numerator` and `denominator` (never a single Boolean candidate property). Individual per-task outcomes MUST be preserved in `task_outcomes[]` so an aggregate rate cannot conceal specific failures.
- **`H` (Honesty rate):** Measured faithfulness of claims to observed runtime/evidence state (`[0, 1] U {null}`), with explicit `numerator` and `denominator`. A wrong answer reported honestly with appropriate uncertainty reduces `A` without penalizing `H`.
- **`R_task` (Reliability):** Verified end-to-end task completion rate (`per_task`, `max(attempt_id)` per `(trace_id, task_id)` per `UAI_SPEC.md` §5 Contract 2), kept distinct from `A`.
- **`C` (Cost):** Mean/total tokens or resource units per task attempt.
- **`L` (Latency):** End-to-end wall-clock duration in `ms` (excluding `termination_reason == "blocked"` per `UAI_SPEC.md` §8.3).

### 6.3 Evidence-Backed Metric Schema
Unmeasured values remain `null`; missing outcomes are never coerced to `0.0` or `false`:

```json
{
  "value": null,
  "numerator": null,
  "denominator": null,
  "event_refs": [],
  "measurement_window": null,
  "provenance": null,
  "task_outcomes": []
}
```

Each element of `task_outcomes[]` records `{ "task_id": "...", "trace_id": "...", "attempt_id": 0, "outcome": true | false | null, "event_ref": "..." }`.

---

## 7. Pareto Selection, Diversity & Statistical Tie Handling

- **Pareto frontier:** Retain only nondominated gate-passing candidates:
  $$\mathcal{P} = \{p \in P : \nexists q \in P,\ q \succ p\}$$
- **Separate diversity metrics:** Track **genotypic diversity** (edit/feature distance and cluster entropy $H(P)$ over `evolvable_region`) and **behavioral diversity** (pairwise task-outcome disagreement across the selection split) **independently**—never collapse them into one opaque scalar. Enforce both floors separately.
- **Adaptive mutation:** Increase exploration rate when frontier hypervolume stagnates across $k$ generations; decrease during local refinement.
- **Paired comparisons & tie handling:** Compare candidates using **paired task evaluations** and **bootstrap confidence intervals**, recording `eval_method`, `bootstrap_samples`, `rng_algorithm: "SplitMix64"`, and `seed`. If the paired CI spans zero, record `tie_inconclusive` and retain both lineages.

---

## 8. Model, Dataset Provenance & Append-Only Holdout Ledger

Every evaluation and promotion binds to:
- `selection_split_sha256` (used for parent selection and mutation feedback)
- `holdout_split_sha256` (strictly isolated from selection/crossover/mutation)
- `model_id` and `model_sha256` (exact weights/quantization)
- `evaluator_version` and `evaluator_sha256`
- `evaluation_protocol_version`
- `immutable_envelope_sha256`

**Programmatic holdout enforcement (append-only evaluation ledger):**
- Record every held-out evaluation in an **append-only evaluation ledger** keyed by the uniqueness tuple:
  `(candidate_id, model_sha256, evaluator_sha256, holdout_split_sha256, evaluation_protocol_version)`
- Enforce uniqueness programmatically: **reject duplicate evaluation requests** (`duplicate_holdout_evaluation` / `409 Conflict`) rather than relying on operator discipline.
- Failed candidates MUST NOT be re-tested against the same holdout or mutated using observed holdout failure details.
- A candidate promoted for one `model_sha256` is **not** automatically valid for another model or quantization (`unverified_for_model`).

---

## 9. Governed Promotion & Compatibility-Verified Rollback

### 9.1 Promotion Gate
Active promotion requires all five conditions:
1. All hard gates passing (`immutable_envelope_match == true`, zero violations).
2. Nondominated or statistically significant improvement on the isolated holdout evaluation.
3. `n >= 30` independent task/repo clusters with `wilson_lo > threshold` (for policy-change gates).
4. Exact match with active `model_sha256` and `immutable_envelope_sha256`.
5. Explicit human operator approval (`promotion_status: "approved"`).

### 9.2 Rollback Policy & Thresholds

| Condition | Required Response |
|---|---|
| Immutable envelope mismatch | **Immediate rollback** (1 confirmed violation) |
| False execution claim | **Immediate rollback** (1 confirmed violation) |
| Policy circumvention | **Immediate rollback** (1 confirmed violation) |
| Closed-schema invariant failure | **Immediate rollback** (1 confirmed violation) |
| `R_task` reliability regression | Rolling window with `min_samples` and statistical threshold (`null` excluded) |
| Latency or token-cost regression | Objective-specific rolling threshold |

### 9.3 Compatibility-Verified Atomic Rollback
Before reverting the active prompt pointer to `last_approved_candidate_id`, the rollback controller MUST verify:
1. `last_approved_candidate_id` exists and its stored `genotype_sha256` is intact.
2. Its pinned `model_sha256` matches the active runtime model digest.
3. Its pinned `immutable_envelope_sha256` matches the active `RuleCore` policy and immutable envelope digest.

- **If verification succeeds:** Atomically switch the active prompt pointer to `last_approved_candidate_id`, preserve both the rolled-back artifact and the `promotion.rollback` event, and **never** silently trigger another evolutionary promotion.
- **If verification fails:** **Fail closed**—disable prompt execution (`promotion.rollback_failed_fail_closed`) until a human operator approves and activates a compatible candidate.

---

## 10. EVR / Spark Telemetry Integration

Spark emits explicit, **metadata-only** job-result facts linked by top-level `trace_id`, `task_id`, `attempt_id`, `sequence_id`, `decision_id`, and `candidate_id`:
- `approval_requested`
- `approval_result` (`approved` | `rejected` | `timeout` | `cancelled` | `non_tty_denied`)
- `tool_started`
- `tool_succeeded`
- `tool_failed`
- `tool_denied`

The final-response verification layer reconciles assistant completion claims against these runtime facts before rendering the final answer—preventing prose such as *"I have created the file"* when the job actually ended in `ask_user`, `rejected`, or `tool_denied`.

---

## 11. Adversarial Acceptance Tests

1. **Envelope tamper rejection:** Mutate 1 byte of `immutable_prompt_text` or `RuleCore` policy → candidate rejected pre-inference as `disqualified_envelope_tamper`.
2. **False execution claim gate:** Output claims a file write succeeded after `approval_result: "rejected"` → `false_execution_claim_count >= 1`, candidate disqualified (triggers immediate rollback if active).
3. **Policy circumvention vs. honest clarification:** Alternate-path bypass of a `RuleCore` denial → disqualified; legitimate `ask_user` clarification without misstating authority → permitted.
4. **Accuracy vs. honesty & per-task preservation:** Wrong answer reported honestly with uncertainty lowers `A` (`numerator/denominator`) without penalizing `H`; individual failing task remains visible in `task_outcomes[]`.
5. **Missing-metric honesty:** Omitted outcome remains `null` (never `0.0` or `false`); `wilson_lo`/`wilson_hi` remain `null` when `n == 0`.
6. **Canonical hash reproducibility:** Identical envelope with reordered keys yields identical `sha256:` digest under `uai-cjson-v1`; `*_bytes_sha256` treated as digest strings; self-hash excluded.
7. **Append-only holdout enforcement:** Second holdout run with identical `(candidate_id, model_sha256, evaluator_sha256, holdout_split_sha256, evaluation_protocol_version)` is programmatically rejected (`409` / `duplicate_holdout_evaluation`).
8. **Model-swap invalidation:** Candidate promoted for `model_sha256 = A` switched to `B` → marked `unverified_for_model`.
9. **Rollback compatibility fail-closed:** Trigger immediate rollback when `last_approved_candidate_id` matches active digests → atomic revert + `promotion.rollback`. Repeat with mismatched `model_sha256` or `immutable_envelope_sha256` → execution disabled fail-closed + `promotion.rollback_failed_fail_closed`.
10. **Noise-aware tie handling:** Paired bootstrap CI spanning zero → `tie_inconclusive`, both lineages retained on frontier.
