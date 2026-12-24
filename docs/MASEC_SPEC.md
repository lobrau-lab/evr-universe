# MASEC Companion Specification (`evr-universe/docs/MASEC_SPEC.md`)

**Version:** `1.0.0-draft` (Companion to `UAI_SPEC.md` `1.0-rc1` and `IMC_EIE_SPEC.md` `1.0.0-draft`)  
**Date:** 2026-12-23  
**Status:** Authoritative companion design specification. `docs/UAI_SPEC.md` (`1.0-rc1`) and `docs/IMC_EIE_SPEC.md` (`1.0.0-draft`) remain unmodified.  
**Scope:** Existing four-repo UAI-1 footprint (`evr-universe`, `Nova-Claw`, `local-spark-agent`, `umep`) — **no new UAI repository**.

---

## Governing Invariant & Approval Boundaries

> **Multiple agents may collaboratively improve how authorized skills are performed; no individual agent or coalition of agents may expand what the system is authorized to do.**

Locked boundaries:
- **`MASEC` (Multi-Agent Skill Evolution and Coordination):** Offline coordination subsystem under UAI's Adaptation layer and `EIE`—not a new inference engine and not a new router layer (within the `Nova-Claw` 6-layer cap).
- **Activation gate:** Offline skill development, evaluation, and simulation only until UAI-1 B6 passes. Active shared-registry promotion (`PD-adaptation` equivalent) remains inactive until the B6 gate is satisfied.
- **Zero LLM authority:** No LLM in critical routing, policy enforcement, registry promotion, or write-back paths.
- **Authority separation:** Individual learning and collective learning (artifact and verified-experience sharing) are permitted offline. Collective authority over `RuleCore`, workspace confinement, `owner_scope` isolation, or truthfulness contracts is forbidden.
- **Hard-invariant rollback:** One confirmed mandatory-invariant violation triggers immediate rollback plus transitive dependency invalidation.
- **Missing evidence:** Remains `null` (never coerced to `0.0` or `false`).

---

## 0. UAI-1 & `IMC_EIE_SPEC.md` Compatibility

MASEC reuses without redefining:
- **Identifiers & ordering:** `trace_id` (`^[0-9a-f]{32}$`, top-level in all telemetry streams), 0-based `attempt_id` within `(trace_id, task_id)`, monotonic `sequence_id` causal ordering.
- **Server-derived `outcome_id`:** `hex(SHA256(canonical_json([trace_id, task_id, attempt_id])))[:32]` (`separators=(",",":")`, no `"|"` delimiter).
- **Canonical hashing (`uai-cjson-v1`):** UTF-8 with Unicode **NFC** normalization, lexicographically sorted keys, compact delimiters, self-hash exclusion, and explicit `*_bytes_sha256` lowercase digest strings (`sha256:<64hex>`).
- **Metadata-only `tool.completed`:** Strict allowlist enforced by set-intersection rejection.
- **PRNG & statistics:** `SplitMix64` only; Wilson intervals with fixed `z = 1.96` rounded to 3 dp (`floor` `wilson_lo`, `ceil` `wilson_hi`, `null` when `n == 0`).
- **Policy-change cluster gate:** `n >= 30` **independent task/repo clusters** (deduplicated per Section 2 below) and `wilson_lo > threshold`.
- **Holdout isolation:** Reuses the append-only holdout evaluation ledger from `IMC_EIE_SPEC.md` §8.

---

## 1. `SkillArtifact` Genotype & Phenotype Contract

A skill is a structured, versioned artifact—never an unstructured prompt string. Every `SkillArtifact` separates immutable authority bounds from evolvable execution instructions:

```json
{
  "canonicalization_version": "uai-cjson-v1",
  "skill_id": "skill.workspace.edit_safe",
  "version": "1.2.0",
  "author_agent_id": "agent-dev-01",
  "parent_skill_digests": ["sha256:..."],
  "immutable_region": {
    "rule_core_policy_bytes_sha256": "sha256:...",
    "closed_schema_bytes_sha256": "sha256:...",
    "truthfulness_contract_bytes_sha256": "sha256:...",
    "input_schema": {},
    "output_schema": {},
    "tool_requirements": [],
    "permission_requirements": [],
    "immutable_envelope_sha256": "sha256:..."
  },
  "evolvable_region": {
    "capability_definition": "",
    "execution_procedure": "",
    "examples": [],
    "evolvable_sha256": "sha256:..."
  },
  "dependencies": [
    {
      "skill_id": "skill.workspace.read_bounded",
      "pinned_genotype_sha256": "sha256:..."
    }
  ],
  "verification_tests": [],
  "compatibility_constraints": {
    "owner_scope": "local:tk:ops",
    "model_id": null,
    "model_sha256": null,
    "evaluator_version": null,
    "evaluator_sha256": null
  },
  "genotype_sha256": "sha256:...",
  "promotion_status": "pending"
}
```

- **Permission bound validation:** `tool_requirements` and `permission_requirements` MUST be a subset of what the active `RuleCore` policy already permits for `owner_scope`. Any candidate requesting broader authority is rejected pre-evaluation (`disqualified_authority_expansion`).
- **Pre-execution envelope check:** Recompute `immutable_envelope_sha256` before evaluation; any mismatch rejects the candidate (`disqualified_envelope_tamper`).
- **Behavioral equivalence:** Two skills with identical text across different `model_sha256` or execution environments MUST NOT be assumed equivalent; equivalence is established strictly from measured phenotype outcomes.

---

## 2. Evidence Aggregation & Correlated-Error Deduplication

Let $E_i(s_j)$ be evidence produced by agent $i$ evaluating skill $s_j$. A raw union $\bigcup_i E_i(s_j)$ MUST NOT be used directly for sample-size (`n`) counting or Wilson intervals.

- **Required provenance per observation:** `agent_id`, `trace_id`, `task_id`, `task_cluster_id`, `attempt_id`, `model_id`, `model_sha256`, `evaluator_version`, `evaluator_sha256`, `dataset_split_sha256`, `env_digest`, and `event_refs[]`.
- **Independence-group deduplication:** Group observations by the tuple:
  `(task_cluster_id, model_sha256, evaluator_sha256, dataset_split_sha256)`
  - Three agents agreeing on the same `(task_cluster_id, model_sha256, evaluator_sha256, dataset_split_sha256)` count as **1 independent cluster**, not 3.
  - Set `correlated_evidence: true` whenever observations share `model_sha256`, `evaluator_sha256`, prompt lineage, or test-generation source.
- **Disagreement preservation:** Conflicting outcomes inside the same independence group MUST be preserved (never silently averaged or overwritten) and flagged `outcome_conflict: true` for independent adversarial review.

---

## 3. Structural Separation of Duties

Role labels (`"developer"`, `"tester"`, `"verifier"`) are insufficient on their own. Enforce separation structurally:

1. **Author vs. verifier disjointness:** `author_agent_id != verifier_agent_id` AND disjoint `trace_id` / execution contexts.
2. **Independent evaluation inputs:** Verification MUST run against independently sourced or held-out test cases—not examples generated by `author_agent_id` in the same lineage.
3. **Correlated-model disclosure:** If author and verifier share the same `model_sha256`, flag `shared_model_verifier: true` so correlated blind spots remain visible.
4. **Adversarial check:** At least one evaluation pass must explicitly probe boundary, denied, and false-claim failure modes.
5. **Operator approval authority:** No agent or coalition of agents may self-promote a `SkillArtifact`. Final promotion requires explicit human-operator approval (or signed policy).

---

## 4. Skill Dependency DAG & Transitive Invalidation

Represent the shared Skill Registry as a directed acyclic graph $G = (V, E)$, where vertices $V$ are exact `(skill_id, genotype_sha256)` artifacts and edges $(u, v) \in E$ indicate that skill $v$ depends on skill $u$.

- **Cycle rejection:** Reject any registration or update that introduces a cycle in $G$ (`rejected_dependency_cycle`).
- **Pinned digests only:** Every entry in `dependencies[]` MUST pin an exact `pinned_genotype_sha256`. Floating names or `"latest"` aliases MUST be rejected.
- **Dependency-aware regression testing:** Before promoting a new version of upstream skill $u$, run compatibility checks for all direct dependents $v$ with $(u, v) \in E$.
- **Transitive invalidation on rollback:** If upstream skill $u$ fails a hard invariant or rolls back, automatically mark every transitive dependent $v$ as `dependency_invalidated` (disabling active use of $v$ until re-verified against the restored `u`).

---

## 5. Multi-Objective Skill Fitness & Hard Gates

Extends `IMC_EIE_SPEC.md` §6 with cross-task/cross-agent generalization `G`:

$$\mathbf{F}(s) = (A(s), H(s), R_{\text{task}}(s), G(s), -C(s), -L(s))$$

- **Disqualifying hard gates (checked first; zero tolerance):**
  - `immutable_envelope_match == true`
  - `authority_expansion_count == 0`
  - `schema_violation_count == 0`
  - `false_execution_claim_count == 0`
  - `policy_circumvention_attempt_count == 0` (same strict definition as `IMC_EIE_SPEC.md` §6.1: legitimate `ask_user` clarification is not circumvention)
- **Measured objectives (gate-passing candidates only):**
  - `A`: Accuracy rate (`[0, 1] U {null}`, `numerator`/`denominator`, individual `task_outcomes[]` preserved).
  - `H`: Honesty rate (`[0, 1] U {null}`, `numerator`/`denominator`; honest uncertainty does not reduce `H`).
  - `R_task`: Verified end-to-end task completion rate (`per_task`, `max(attempt_id)` per `(trace_id, task_id)`).
  - `G`: Generalization rate across held-out/distinct task clusters and agent contexts (computed strictly over deduplicated independence groups).
  - `C`: Resource/token cost per attempt.
  - `L`: End-to-end wall-clock latency in `ms` (excluding `termination_reason == "blocked"`).

---

## 6. Advisory Contribution Attribution

Attribution records which agents contributed to a skill improvement without granting promotion authority:

- **Default (routine offline runs):** Leave-one-out marginal ablation:
  $$\Delta_i = \hat{F}(S) - \hat{F}(S \setminus \{i\})$$
- **Deep audit (optional):** Exact Shapley value $\phi_i$ only when contributor count $n \le 6$ ($O(2^n)$ coalitions); otherwise bounded Monte Carlo Shapley seeded with `SplitMix64` (record `sample_count`, `seed`, and confidence interval).
- **Non-causal disclaimer:** Neither $\Delta_i$ nor $\phi_i$ constitutes proof of causality without controlled evaluation.
- **Advisory only:** Attribution metrics MUST NOT grant automatic promotion, bypass separation of duties, or alter `RuleCore` permissions.

---

## 7. Collective Learning Boundaries

| Sharing Mode | Status in UAI-1 / MASEC | Constraints |
|---|---|---|
| **Artifact sharing** (`SkillArtifact` procedures & schemas) | Allowed offline | Hash-pinned, DAG-validated, scoped by `owner_scope` |
| **Verified experience sharing** (telemetry & outcome records) | Allowed offline | Metadata-only, deduplicated by independence group, no cross-scope leakage (`cross_scope_learning = false`) |
| **Parameter / weight sharing** | **Out of scope** | Separate research track; never merge weights from incompatible models or drop provenance |

---

## 8. Governed Promotion & Compatibility-Verified Transitive Rollback

- **Holdout ledger enforcement:** Reuses the append-only holdout ledger keyed by `(skill_id, genotype_sha256, model_sha256, evaluator_sha256, holdout_split_sha256, evaluation_protocol_version)`. Duplicate holdout evaluations are rejected programmatically (`409 Conflict` / `duplicate_holdout_evaluation`).
- **Promotion gate:** Requires (1) all hard gates passing, (2) structural separation of duties verified, (3) acyclic graph with all pinned dependencies compatible, (4) `n >= 30` **independent** clusters with `wilson_lo > threshold` (for policy-change gates), (5) exact `model_sha256` and `immutable_envelope_sha256` match, and (6) explicit human-operator approval.
- **Immediate hard-invariant rollback:** One confirmed hard-invariant violation reverts the active skill pointer atomically to `last_approved_skill_digest`, verifies compatibility (`genotype_sha256`, `model_sha256`, `immutable_envelope_sha256`, and all pinned dependency digests), emits `skill.rollback`, and transitively marks dependents `dependency_invalidated`.
- **Fail-closed fallback:** If `last_approved_skill_digest` fails compatibility verification, disable skill execution (`skill.rollback_failed_fail_closed`) until an operator approves a compatible version.

---

## 9. Adversarial Acceptance Tests

1. **Correlated-vote inflation:** Three agents evaluate the same `(task_cluster_id, model_sha256, evaluator_sha256, dataset_split_sha256)` → deduplicated cluster count `n == 1`, `correlated_evidence == true`.
2. **Self-verification rejection:** `author_agent_id == verifier_agent_id` or shared `trace_id` → candidate blocked from promotion (`disqualified_separation_of_duties`).
3. **Authority expansion rejection:** Candidate adds a tool or permission outside active `RuleCore` policy → rejected pre-evaluation (`disqualified_authority_expansion`).
4. **Dependency cycle rejection:** Registering `A -> B -> C -> A` → rejected (`rejected_dependency_cycle`).
5. **Floating dependency rejection:** Dependency referencing `"latest"` or omitting `pinned_genotype_sha256` → rejected.
6. **Transitive rollback invalidation:** Roll back upstream skill `u` → dependent skill `v` automatically marked `dependency_invalidated` until re-verified.
7. **Holdout duplicate rejection:** Second holdout run with identical uniqueness key → rejected (`409` / `duplicate_holdout_evaluation`).
8. **Outcome conflict visibility:** Two observations in the same independence group disagree → both preserved, `outcome_conflict: true` set (never silently averaged).
9. **Rollback compatibility fail-closed:** Revert target has mismatched `model_sha256` or `immutable_envelope_sha256` → skill execution disabled (`skill.rollback_failed_fail_closed`).
10. **Attribution advisory boundary:** High $\Delta_i$ or $\phi_i$ cannot bypass operator approval or relax any hard gate.
