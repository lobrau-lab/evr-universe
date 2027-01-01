# Evidence Format Documentation

Every run of `./scripts/run_stage10_demo.sh` emits six self-contained evidence artifacts under `artifacts/stage10/`.

## 1. `evr_sim_trace.json` (`evr_sim_trace/v1`)
Array of canonical simulation frames matching `docs/schemas/EVR_SIM_TRACE_V1.schema.json`:
- `schema_version`: `"evr_sim_trace/v1"`
- `seed`, `tick`, `fixed_dt_sec`
- `entities`: canonically sorted ascending by `id` (`pos`, `vel`, `tag`)
- `decisions`: NOVA planner proposals (`entity_id`, `planner`, `action`, `score`)
- `telemetry`: `state_hash` (16-char lowercase hex FNV-1a-64), plus `step_us` and `memory_used_bytes` (`null` when unmeasured).

## 2. `action_ledger.json` (`evr_action_ledger/v1`)
Per-scenario authoritative action records emitted from C's `evr_action_scheduler_t`:
- `ledger_hash`: canonical FNV-1a-64 digest over all records in order
- `accepted_count`, `denied_count`
- `records[]`: `proposal_id`, `actor_id`, `scheduled_master_tick`, `resolved_master_tick`, `command_type`, `outcome` (`ACCEPTED`, `DENIED_POLICY`, `DENIED_RATE_LIMIT`, `DENIED_VALIDATION`, `DENIED_EXPIRED`, `DENIED_QUEUE_FULL`), `validation_status`, `pre_state_hash`, `post_state_hash`, `rationale_hash`, `planner_tag`.
- Invariant: every denied record satisfies `pre_state_hash == post_state_hash`.

## 3. `replay_report.json` (`evr_replay_report/v1`)
Independent Run 1 vs. Run 2 parity proof plus the canonical baseline fixture check (`840640afb6fcf1f1`).

## 4. `reliability_report.json` (`evr_reliability_report/v1`)
Per-scenario verdicts (`normal_execution`, `invalid_proposal`, `time_dilation`, `replay`), measured wall-clock duration in milliseconds, and explicit `null` placeholders for unmeasured hardware counters.

## 5. `verification_report.md`
Human-readable executive summary table for customer walkthroughs and audit sign-off.

## 6. `manifest.json` (`evr_stage10_manifest/v1`)
Source git revisions (`evr_universe_sha`, `nova_sha`), UTC timestamp, baseline fixture hash, and SHA-256 digests of all 5 exported files.
