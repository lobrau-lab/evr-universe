# Fixed-Scope Paid Pilot Specification — EVR + NOVA Reliability Pilot

## Engagement Summary
A **14-day fixed-scope technical pilot** delivering a locally runnable, deterministic verification harness for one customer-specified agent workflow or simulated operating environment.

- **Delivery Model:** Fixed scope, local-first execution (Apple Silicon or Linux/macOS C17 + Swift/API bridge), zero mandatory cloud lock-in.
- **Target Buyer:** Engineering leads, robotics/simulation teams, and applied-AI teams requiring auditable, replayable, policy-gated agent execution.

## Included Deliverables
1. **Custom Scenario Modeling:** Up to 4 customer-specific scenarios (nominal execution, policy/safety violation containment, multi-rate/time-dilation stress, and independent replay).
2. **Policy & Sensor Envelope Configuration:** Explicit `EvrActionPolicy` rules (allowed actions, ownership boundaries, rate limits) and `EvrSensorProfile` observability limits.
3. **One-Command Reproducible Runner:** Automated build, test, execution, and schema-validation script patterned on `./scripts/run_stage10_demo.sh`.
4. **Signed Evidence Bundle:** Exported `evr_sim_trace.json`, `action_ledger.json`, `replay_report.json`, `reliability_report.json`, `verification_report.md`, and SHA-256 `manifest.json`.
5. **Executive & Technical Walkthrough:** Live 60-minute demonstration running the pilot on-site or over screen share, plus handoff documentation.

## Acceptance Criteria
- All 4 agreed scenarios execute end-to-end via one command.
- Every unauthorized or out-of-policy proposal is blocked and recorded with `pre_state_hash == post_state_hash`.
- Two consecutive independent runs produce identical `world_state_hash` and `action_ledger_hash` values.
- Zero fabricated telemetry (`null` for unmeasured hardware metrics).

## Out of Scope (Available as Follow-On Stages)
- Stage 11: Interactive React + TypeScript customer control panel.
- Stage 12: Live streaming telemetry and visual replay debugger.
- Stage 13: Multi-node cloud or air-gapped appliance deployment packaging.
