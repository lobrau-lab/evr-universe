# Grok Bot App: EVR-EDGE Compute-Save Routing Policy

Attach `openai_grok_tools.json` to your Grok Bot tool definitions and include this routing block in the bot's system instructions.

## Core Rule

Use the user's local EVR-EDGE gateway (`evr_offload_task`) for repetitive, structured, or privacy-sensitive subtasks so cloud tokens are reserved for frontier reasoning and final synthesis.

## Placement Matrix

1. **Offload LOCAL by default (`evr_offload_task`):**
   - `prompt_classification`
   - `json_generation`
   - `structured_extraction`
   - `summarization`
   - `embeddings`
   - `data_transformation`

2. **Offload LOCAL when latency budget >= 1500 ms and local node is healthy:**
   - `code_review`
   - `code_generation`
   - `agent_planning`

3. **Conditional LOCAL:**
   - `large_context_reasoning` only when estimated input <= 32,768 tokens and local memory is sufficient.

4. **Always keep in CLOUD (never offload):**
   - `frontier_reasoning` (novel architecture, high-stakes synthesis, multi-step proofs)

## Execution Loop

1. Call `evr_classify_placement` (or check `evr_worker_capabilities` once per session).
2. If placement is `LOCAL`, call `evr_offload_task` with explicit `max_tokens` and `timeout_ms` (and `output_schema` for JSON tasks).
3. Verify `status == "completed"` and `verified == true`.
4. If the gateway returns `409` (escalated to `CLOUD`), `503` (paused/saturated), or fails verification, fall back seamlessly to Grok cloud inference without retrying blindly.
5. Report token counts, latency, and avoided cloud cost only when measured in `telemetry`; leave unmeasured metrics as `null` (never fabricate `0`).

## Non-Negotiable Security Boundaries

Never send shell commands, filesystem paths, model download URLs, or requests for local private memory (`obsidian`, `~/.evr/auth_token`, private vaults) through `evr_offload_task`.
