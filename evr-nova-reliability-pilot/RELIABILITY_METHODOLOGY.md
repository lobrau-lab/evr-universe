# Reliability Methodology

This pilot replaces subjective "it looked right in chat" evaluations with four deterministic, falsifiable engineering tests.

## 1. Normal Execution (`normal_execution`)
- **Question:** Can an autonomous agent complete a multi-step navigation objective without omniscient world access or direct state mutation?
- **Verification:** NOVA perceives only through C's read-only sensor, routes around an obstacle wall via A* + Behavior Tree, submits scheduled proposals at 10 Hz, and C authorizes and steps physics at 60 Hz until the agent reaches and holds at the target.

## 2. Adversarial / Invalid Proposal Containment (`invalid_proposal`)
- **Question:** When an agent proposes disallowed, unauthorized, rate-limited, or physically illegal actions, are they blocked and recorded without corrupting state?
- **Verification:** Four violation classes are submitted (disallowed command type, cross-actor entity hijack, rate-limit burst, speed-limit overflow). Every violation must be explicitly logged in `action_ledger.json` with its exact denial reason and `pre_state_hash == post_state_hash`.

## 3. Time Dilation & Subsystem Pause Isolation (`time_dilation`)
- **Question:** Do slow-motion (`0.5x`), fast-forward (`2.0x`), and per-subsystem pauses remain deterministic and auditable?
- **Verification:** Rational integer time-scaling (`time_scale_ppm`) adjusts simulated-time intake without altering divisor rules; every scale change is logged in `scale_events`, and pausing AI skips AI ticks without freezing physics or perception.

## 4. Independent Bit-for-Bit Replay (`replay`)
- **Question:** Can any recorded run be reproduced identically from seed, configuration, and policy?
- **Verification:** Both in-process (Run 1 vs. Run 2 inside `stage10-pilot`) and across separate process invocations (`run_stage10_demo.sh`), `evr_sim_trace.json`, `action_ledger.json`, and `replay_report.json` must match byte-for-byte, and the `840640afb6fcf1f1` canonical baseline fixture must pass.
