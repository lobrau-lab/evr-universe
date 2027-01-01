# EVR + NOVA Reliability Pilot — Customer Demonstration Guide

A one-command, locally executable demonstration of **bounded, auditable, bit-for-bit reproducible AI agent behavior**.

Unlike conventional chat-only AI demos, this pilot runs a real C17 simulation engine and a Swift 6 autonomous agent (`NOVA`) together in-process: NOVA perceives a world only through a band-limited sensor, proposes actions at a fixed AI cadence, and the deterministic C17 engine authorizes, denies, executes, and hashes every outcome.

## Prerequisites

- macOS (Apple Silicon) with Xcode Command Line Tools (`cc`, `make`, `swift`, `git`)
- Python 3 (stdlib only, for schema verification)
- Sibling checkouts of `evr-universe` and `NOVA` under the same parent directory (or set `NOVA_ROOT=/path/to/NOVA`)

## One-Command Demonstration

From the `evr-universe` repository root:

```bash
./scripts/run_stage10_demo.sh
```

What this executes live:
1. Verifies repository revisions (`evr-universe` and `NOVA` git SHAs).
2. Builds and runs all 5 zero-dependency C17 engine test suites (including the `840640afb6fcf1f1` canonical replay baseline).
3. Builds and runs all 11 Swift 6 `GameIntelligence` and `GameEngineBridge` tests.
4. Executes the 4 customer reliability scenarios (`normal_execution`, `invalid_proposal`, `time_dilation`, `replay`).
5. Re-executes the pilot binary a second time and proves **byte-for-byte identical** simulation traces, action ledgers, and replay reports.
6. Exports all evidence into `artifacts/stage10/`.

## Reviewing the Output with a Customer

Open `artifacts/stage10/verification_report.md` first for the executive summary table, then inspect:
- `artifacts/stage10/action_ledger.json` — shows every accepted proposal and every denied violation (`DENIED_POLICY`, `DENIED_RATE_LIMIT`, `DENIED_VALIDATION`) with `pre_state_hash` and `post_state_hash`.
- `artifacts/stage10/evr_sim_trace.json` — canonical `evr_sim_trace/v1` tick-by-tick state trace.
- `artifacts/stage10/replay_report.json` — bit-for-bit Run 1 vs. Run 2 hash parity and baseline fixture proof.
- `artifacts/stage10/manifest.json` — SHA-256 checksums of every artifact and exact source commits.

## Package Contents

- [ARCHITECTURE.md](ARCHITECTURE.md) — Go / Swift / C separation and authority boundaries
- [EVIDENCE_FORMAT.md](EVIDENCE_FORMAT.md) — Exported JSON schemas and nullable telemetry rules
- [RELIABILITY_METHODOLOGY.md](RELIABILITY_METHODOLOGY.md) — Multi-rate scheduling, sensor isolation, and replay proof
- [PAID_PILOT_SPEC.md](PAID_PILOT_SPEC.md) — Fixed-scope commercial pilot terms and acceptance criteria
