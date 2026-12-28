# EVR Background Context-Hygiene Worker Contract (v0.1)

## Architectural Distinction

EVR already has the infrastructure for independent co-resident helper models (`AdmitResident`, `heavySlot`, `X-EVR-Session`, and `/v1/telemetry/events`). It does **not** yet have speculative decoding.

1. **Co-resident helper models:** The existing residency manager can support a small background model alongside a primary model (e.g., `gpt-oss-20b`), provided their configured memory estimates fit within the `24,576 MB` admission budget and active workers do not prevent admission.
2. **Background context hygiene:** A small model can independently summarize context, extract memories, classify tasks, or rewrite queries, communicating with the primary model through text or structured JSON. Tokenizer compatibility is **not** required.
3. **Speculative decoding:** A separate optimization requiring compatible token-ID representations and special-token behavior between draft and target models (same-family siblings are the sensible starting point, subject to backend-specific compatibility checks).
4. **No immediate `evrd` changes required:** Existing worker lifecycle, residency controls, and IPC already provide the foundation for background intelligence.

> **Qualification:** The 24 GB residency budget is an admission-control limit, not a guarantee that macOS will always have enough available physical memory. Actual UMA pressure, model-loading peaks, KV-cache growth, and other applications still matter.

### Recommended Implementation Order

| Priority | Work | Reason |
| --- | --- | --- |
| 1 | Background context-hygiene worker | Uses existing infrastructure without tokenizer coupling |
| 2 | Measure actual UMA and latency impact | Establishes whether co-residency helps in practice |
| 3 | Add optional speculative decoding | Requires compatible model pairs |
| 4 | Evaluate GGUF n-gram lookup | Potential acceleration without a separate draft model |

---

## 1. Role & Hard Boundaries

- **Async only:** Runs between turns; never blocks foreground chat generation or tool execution.
- **Zero-corruption rule:** Never summarizes, rewrites, or compresses source code, diffs, stack traces, shell output, JSON/tool payloads, or exact IDs/paths. Those payloads must bypass the worker verbatim.
- **Fail-open to foreground, fail-closed to state:** If the worker times out, hits memory pressure, or emits invalid JSON, foreground chat continues unaffected and nothing is written to memory or context.

## 2. Lifecycle & Memory Admission

- **Registration:** Standard `persistent: true` command worker in `providers.json` (e.g., a ~2B MLX helper) with an honest `memory_mb` estimate that includes peak KV cache (target `<= 2500 MB`).
- **Below heavy threshold:** Must stay strictly under `defaultHeavyModelMB` (`10240 MB`) so it never competes for `heavySlot` or the cross-process Metal lease.
- **Admission & yield policy:** Admitted through `AdmitResident()` under the `24576 MB` UMA budget, with one extra rule for background callers: **never evict an active or recently used foreground primary model to admit a background job.** On `UMAPressureError` (HTTP `503`), the job is skipped and logged with `dropped_reason: "uma_pressure"`.
- **Idle teardown:** Reap the worker after an idle TTL (default `300s`) so macOS reclaims RAM when chat is quiet.

## 3. Allowed Task Types

Deterministic code (regex, `StaticDecisionRouter`, SQLite lookups) always runs first. The helper only handles four bounded semantic jobs:

| `task_type` | Trigger | Input | Max Output | Bypass Condition |
| --- | --- | --- | --- | --- |
| `extract_memory` | Post-turn (after reply completes) | Last user + assistant turn | 384 tokens | Trivial acks / slash commands |
| `compress_context` | History > threshold | Older prose turns / non-code docs | 512 tokens | Any code block, diff, path, or tool JSON |
| `rewrite_query` | Pre-retrieval (opt-in) | Shorthand user query | 128 tokens | Exact file/symbol/grep queries |
| `classify_intent` | Fallback only | Ambiguous user prompt | 64 tokens | Already matched by static router |

## 4. Structured Output Envelope

Every task returns strict JSON validated before any consumer touches it:

```json
{
  "schema_version": "1",
  "task_type": "extract_memory",
  "trace_id": "<32-char lowercase hex>",
  "status": "ok",
  "skipped_reason": null,
  "payload": {
    "facts": [],
    "open_tasks": [],
    "entities": []
  }
}
```

- **Hard limits:** `timeout <= 8s`, `temperature <= 0.1`, zero retries on schema failure (discard and record `status: "failed"`).
- **Isolated KV slot:** Must send `X-EVR-Session: bg-<task_type>-<session_id>` so background prompts never overwrite or fragment the foreground session's KV cache.

## 5. Preemption & Cancellation

- **Foreground always wins:** Because unified memory bandwidth is shared on Apple Silicon (M5), starting any foreground inference request cancels in-flight background requests immediately via `context.Context` cancellation (no concurrent dual-model generation).
- **Single-flight per session:** At most one queued background job per `(session_id, task_type)` — newer turns supersede older pending jobs rather than building a backlog.

## 6. Telemetry & Go/No-Go Measurement Gate

Every background call sets `X-EVR-Agent: evr-bg-worker`, `X-EVR-Trace` (same trace ID as the foreground turn), and `X-EVR-Task`, emitting metadata-only events to `/v1/telemetry/events`:

- Recorded fields: `latency_ms`, `prompt_tokens`, `completion_tokens`, `schema_valid`, `preempted`, `dropped_reason`, and `residency_used_mb`.
- **Step 2 benchmark gate (before adding speculative decoding):** Compare 20 multi-turn chats with the worker off vs. on and keep it only if:
  - Foreground TTFT/ITL regression is `< 5%`
  - UMA evictions are `0`
  - Schema-valid rate is `>= 95%`
