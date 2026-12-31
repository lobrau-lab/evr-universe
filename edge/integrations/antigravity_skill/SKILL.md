---
name: evr-local-compute-offload
description: Route eligible AI subtasks to the local EVR-EDGE compute gateway to save cloud tokens, cost, and latency while escalating frontier reasoning to cloud. Use when offloading classification, JSON generation, structured extraction, summarization, embeddings, data transformation, or bounded code/planning tasks to local hardware.
---

# EVR-EDGE Local Compute Offloading (Antigravity Skill)

Delegate high-volume, structured, or privacy-sensitive subtasks to the local EVR-EDGE gateway (`POST /v1/compute/tasks`) using the local CLI tool `/Users/tk/projects/evr-universe/edge/evr-offload` or direct authenticated HTTP calls, keeping cloud compute for frontier reasoning and final synthesis.

## When to Offload Locally vs. Keep in Cloud

- **Excellent local fit (offload first):** `prompt_classification`, `json_generation`, `structured_extraction`, `summarization`, `embeddings`, `data_transformation`.
- **Good local fit (offload when latency budget >= 1500 ms):** `code_review`, `code_generation`, `agent_planning`.
- **Conditional local fit:** `large_context_reasoning` only when input <= 32,768 tokens and local memory headroom is sufficient.
- **Cloud-only (always escalate):** `frontier_reasoning`.

## Local Tool Commands

Check worker health and installed models:

```bash
/Users/tk/projects/evr-universe/edge/evr-offload capabilities
```

Classify placement before running:

```bash
/Users/tk/projects/evr-universe/edge/evr-offload classify \
  --op structured_extraction --input-tokens 1400 --latency-budget-ms 3000
```

Submit a bounded local task:

```bash
/Users/tk/projects/evr-universe/edge/evr-offload run \
  --op json_generation --max-tokens 512 --timeout-ms 15000 \
  --input "Extract invoice_id and total as JSON: ..."
```

Cancel an active task immediately:

```bash
/Users/tk/projects/evr-universe/edge/evr-offload cancel <task_id>
```

## Security and Honesty Invariants

1. **Fail closed:** If `evr-offload` returns `503` (unreachable or admission paused) or `409` (escalated to `CLOUD`), execute in cloud rather than bypassing the gateway.
2. **No unsafe capabilities:** Never pass shell commands, filesystem traversal, model download URLs, or local private memory paths through EVR-EDGE.
3. **Honest telemetry:** Preserve `null` for any unmeasured telemetry field (`input_tokens`, `output_tokens`, `latency_ms`, `peak_memory_mb`, `estimated_avoided_usd`). Never substitute `0` for unmeasured values.
