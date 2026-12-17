# EVR-NO / Nova-Claw Shared Telemetry, Numerical Operations & Cost Contract (v1.0)

## 1. Ownership & Authority Boundary
- **EVR-Universe (`evrd`)** is the single authoritative engine for telemetry ingestion, deduplication, durable persistence, numerical aggregation, hardware sampling, and cost accounting (EVR-CO).
- **Nova-Claw** (and any future HUD, web UI, or CLI) is a **read-only consumer** of calculated metrics and a **non-blocking publisher** of internal agent lifecycle/tool events. Nova-Claw must never duplicate the numerical engine or rewrite historical records.
- **Observability is never authority:** Monitoring observes; policy authorizes; execution executes; the ledger records.

## 2. Unified Event Schema (`POST /v1/telemetry/events`)
Every event carries:
- `event_id` (string, unique): **Idempotency key**. Re-ingesting an existing `event_id` returns `200 OK` (`deduplicated: true`) and never inflates counts or token totals.
- `agent` (string): e.g. `"nova"`, `"evrd"`.
- `session_id`, `task_id`, `run_id`, `trace_id` (strings): Correlation IDs.
- `timestamp` (RFC3339 UTC).
- `event_type` (string): `inference.request`, `inference.response`, `inference.error`, `agent.started`, `agent.stopped`, `agent.state`, `agent.decision`, `task.started`, `task.completed`, `task.failed`, `tool.invoked`, `tool.completed`, `tool.failed`, `retry.initiated`, `model.fallback`, `filesystem.read`, `filesystem.write`, `terminal.command.started`, `terminal.command.completed`, `security.policy_denied`.
- `operation` (string), `status` (`started` | `success` | `error` | `denied` | `degraded` | `timeout`).
- `model`, `provider`, `tool_name`, `agent_state` (`idle` | `thinking` | `working` | `writing` | `monitoring`).
- `input_tokens`, `output_tokens`, `cached_tokens` (int >= 0), `latency_ms`, `ttft_ms` (float64 >= 0).
- `metadata` (object): Secret-redacted, metadata-only by default (`prompt_content` and `response_content` stripped).

## 3. Missing-Telemetry & Provenance Rules
- **Null vs. Zero:** Any unavailable hardware sensor (e.g., GPU utilization % or VRAM on a node without a readable sensor, or wall-power meter) MUST be encoded as JSON `null` and displayed as `--`, never fabricated as `0`.
- **Measured vs. Estimated:** Every cost and hardware figure includes `measurement_mode` (`"measured"` vs `"estimated"`) and its exact source/formula.

## 4. EVR Cost Operations (EVR-CO)
- Configurable via env:
  - `EVR_ELECTRICITY_USD_PER_KWH` (default `0.15`)
  - `EVR_NODE_WATTS_ACTIVE` (default `28.0` W for M5 MacBook Air, override per node)
  - `EVR_NODE_WATTS_IDLE` (default `6.0` W)
- Formulas:
  - `energy_kwh = (watts / 1000.0) * (duration_ms / 3_600_000.0)`
  - `electricity_cost_usd = energy_kwh * usd_per_kwh`
  - Tracks total active inference/task electricity cost, wasted cost on failed operations, estimated hourly operating cost at current state, and average cost per completed operation.

## 5. Metrics API (`evrd`, loopback authenticated)
- `POST /v1/telemetry/events` — Idempotent event ingestion (`202 Accepted` for new, `200 OK` for duplicate).
- `GET /v1/numops/snapshot` — Single-request authoritative dashboard snapshot:
  - `schema_version`, `generated_at`, `node_id`
  - `inference`: `requests`, `tokens_per_sec`, `total_input_tokens`, `total_output_tokens`, `total_cached_tokens`, `avg_latency_ms`, `p50_latency_ms`, `p95_latency_ms`, `p99_latency_ms`, `avg_ttft_ms`, `error_rate`, `by_model`
  - `agent`: `state`, `active_tool`, `last_activity_at`, `tasks_completed`, `tasks_failed`, `task_completion_rate`, `tool_invocations`, `tool_success_rate`, `retry_count`, `retry_rate`, `failure_count`
  - `hardware`: `cpu_percent`, `ram_percent`, `ram_used_mb`, `ram_total_mb`, `gpu_percent` (`null` if unavailable), `vram_percent` (`null` if unavailable), `power_draw_watts`, `power_measurement_mode`, `free_storage_percent`, `free_storage_gb`
  - `cost`: `electricity_rate_usd_per_kwh`, `measurement_mode`, `current_hourly_usd`, `total_energy_kwh`, `total_electricity_usd`, `cost_per_completed_op_usd`, `wasted_failed_usd`
- `GET /v1/numops/history?window=1h|24h|all&model=...&agent=...` — Time-windowed filtered historical breakdown surviving `evrd` restarts.
