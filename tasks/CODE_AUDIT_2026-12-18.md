# EVR-Universe Code Audit — 2026-12-18

Scope: `server/*.go`, `server/adapters/*.py`, `evr/*.py` (training, brief), `providers.json`,
`scripts/start_evrd.sh`, telemetry loop end-to-end into Nova-Claw.
Method: full read of server + adapters + telemetry path; `go vet` clean; `go test ./server/` PASS (14s);
`go test -race` (subset) PASS; Python adapter tests **FAIL 2/8** (see P0-6).
Note: `evrd` was not running during the audit (nothing on :8080); `server/evrd` binary is dirty in git.

## Verdict vs intent

| Intent | Reality |
|---|---|
| Super light, minimal overhead | Binary is 10–11 MB, but runtime = evrd + up to 15 Python workers. 15 providers, **all `command` kind**, declared residency sums to **121,210 MB** vs default residency budget 24,576 MB (`providers.go:59`) → constant evict/reload thrash by design. Per-request Python spawn for neuroplastic routing (`router.go:421`, up to 3 s) before cache lookup. Cache persistence rewrites whole cache to disk under lock on every miss (`cache.go:285-317`). Two telemetry file open/write/close per successful inference. |
| Universal: any model, any format | MLX ✅, MLX-VLM ⚠️ text-only, GGUF ⚠️ external `llama-server` binary required (not vendored, version-sensitive flags unprobed), EVRbin ✅ (custom). Plain HF safetensors ❌, ONNX ❌, CoreML ❌ (`.venv-coreml/` + `ane/` exist, nothing registers them). Embeddings advertised in Go contract, rejected by **every** adapter. Anthropic/Gemini native shapes ❌. Sampling params (`top_p/top_k/rep_penalty`) silently dropped for most providers. |
| Track metrics: accuracy, speed, honesty, CPU freq, power | Speed: TTFT/ITL only real on HTTP streaming path; 0/absent on the main MLX command path. Accuracy/honesty: client-asserted, Nova never submits (`scores.jsonl` absent on disk, `outcomes.jsonl` = 1 line). CPU freq: **not measured anywhere**. Power: assumed constant 28 W/6 W (`numops.go:246-254`), labelled `estimated` in API but rendered raw in Nova HUD. GPU% / VRAM%: always `null`. |
| Collect what the LLM does, server→agent, learn from it | Collection exists (two tracks, below) but the loop is **write-only**: scores/outcomes never change routing, cache promotion, or UMECP gates. Fallback ranks by resident-set/memory/name, not accuracy. Cache promotion is hit-count only — a repeatedly-hit wrong answer becomes a permanent 0-token fastpath rule. Five unjoined stores, incompatible trace IDs. |
| Serve anywhere | Loopback-only by default (good), but the Ollama compat surface (`/api/*`, `/v1/models`) is **unauthenticated for any local process**, and one shared token gates inference + `/v1/settings` + action executor (file write) + fastpath global model switch. |

## What is actually collected per request

**Track A — metadata events** (`events.go:441`, `~/.evr/telemetry/agent_events.jsonl`, 762 lines):
agent, session/task/trace headers, model, hardcoded provider `"evr_universe"`, prompt/completion/cached
tokens, wall latency, TTFT/ITL, `finish_reason`, `has_tools` (bool only — no tool names/args), cache-hit flags.
Tool lifecycle detail exists only if a client POSTs it.

**Track B — full-content interactions** (`cache.go:467`, `interactions.jsonl`, 450 lines, 6.3 MB):
full verbatim messages incl. system prompt, full response + raw tool_calls, formatted training text,
tokens, TTFT/ITL, duration, heuristic route label. Successes only — errors, cache hits, fastpath turns,
and degraded outputs are excluded (training corpus biased to successes). Secrets protection = substring
denylist (`sk-`, `hf_`, `Bearer `, …) that drops the whole record; no redaction, no retention cap.
`GET /v1/telemetry/traces/{id}?include_content=1` re-exposes it.

**NumOps hardware** (`numops.go:158-259`): RAM real (`vm_stat`), storage real (`Statfs`),
CPU% = load-average proxy, power = constants, GPU/VRAM = null, cost $ derived from assumed watts.

**Accuracy/honesty machinery** (well-designed, unused): `ComputeVerifiedOutcome` (`outcomes.go:493`)
is strict (mutating tool event → later verifier event on same artifacts → exit 0). Never fires from Nova:
Nova emits different event names without verifier fields, its trace IDs are `trace_<12hex>` vs required
32-char hex (`events.go:67`), its `correlation_headers()` is never called, and forwarding to evrd is
off by default (`forward_to_evrd=False`). Nova's own loop (`improvement_telemetry.py`, hashed prompts,
`/good`/`/bad`) is separate and manual-report-only. Nova HUD also reads `scores['total_points']`
but server sends `honesty_points` → floating HUD honesty always `--`
(`Nova-Claw/core/numops_client.py:438`).

## P0 bugs

1. **Unauthenticated Ollama surface + single shared admin token** — `ollama.go:54`, `router.go:204`.
   Any local process gets free inference; same token writes files via executor and switches the global default.
2. **Fallback tries exactly one candidate** — stray `break` at `router.go:607-628`. Ranked list computed, never iterated. Streaming has no fallback at all.
3. **Streaming tool calls mangled** — `providers.go:694-721` overwrites instead of accumulating indexed fragments; name + most arguments lost, then cached and replayed.
4. **Command workers can wedge permanently** — blocking `stdin.Write` under `workerMu` ignores ctx (`providers.go:976-1007`); ready-greeting is a substring match (`:969`) so one stray log line desyncs the JSON-lines protocol off-by-one forever; scanner error discarded (>8 MB line reported as EOF); workers never stopped on shutdown; SIGKILL to direct child only, grandchildren orphaned (`:910-919`, no process group).
5. **One 300 s timeout covers model load + generation; retry = full reload inside expired budget** (`providers.go:977,987`). GGUF worst case arithmetically impossible: 120 s ready + 240 s chat > 300 s provider timeout.
6. **MLX prefix-cache reuse is broken — verified by failing tests.** `test_lm_prefix_cache_trims_and_reuses_shared_tokens`: `cached_tokens=0` on turn 2. `test_vlm_resets_cache_and_retries_on_warm_cache_error`: cache state not reset. This is the smoothness bug from the Ollama comparison, confirmed failing in-tree.
7. **MLX generation exceptions swallowed, whole generation silently re-run** (`mlx_provider.py:429-433`) — doubles latency, masks api drift as "slow".
8. **No context enforcement in MLX/GGUF paths** (`mlx_provider.py:353`, `gguf_provider.py:228` fixed `-c 16384`); overflow = opaque worker death / HTTP 400 with body discarded. Go `commandRequest` has no `num_ctx` field, so adapter support is dead via evrd.
9. **Cache key ignores enriched prompt + effective tools** (`router.go:421-446`) — hit can replay an answer generated with different memory/tools; persistence does full-cache disk IO under lock per miss (`cache.go:155-185`).
10. **Heavy/residency guard only applies to command providers** (`providers.go:214-246` returns 0 for HTTP/native); alias spellings (`evr-qwen:7b` vs `evr-qwen-7b`) get different model locks for the same backend (`router.go:387`).
11. **Privacy split-brain** — events redact carefully; interactions store full plaintext prompts indefinitely, no rotation on any JSONL, stores keep everything in memory and rescan whole files per query (`events.go:287`, `cache.go:560`).
12. **Learning loop write-only** (see table). `FallbackCandidates` (`providers.go:304-365`) ignores accuracy; UMECP gates are client-set booleans (`umecp.go:291-312`); cache promotion ignores scores (`router.go:448-460`).

## P1 bugs / gaps

- `lockModel` ignores ctx (`router.go:186-202`) — disconnected clients queue forever holding 16 MB bodies.
- Rate limiter: trusts `X-Forwarded-For`, loopback-exempt (dead by default on loopback bind), map never expires, IPv6 loopback broken, **no tests** (`ratelimit.go:33-53`).
- HTTP timeouts inverted: `ReadTimeout 15s`, no `WriteTimeout`, upstream client 120 s caps legitimate streams; graceful shutdown races `main` exit (`main.go:77-97`).
- BPE tokenizer O(merges × tokens) with per-merge allocation, no early exit (`tokenizer.go:190-205`); symptoms patched by byte-clipping in `evr_cgo.go:320`.
- `applyInputPolicy` HTML-escapes all tool output (`policy.go:6-18`) — permanent prompt tax, corrupts code/JSON tool results.
- Fastpath: unsynchronized `enabled` read (data race, `fastpath.go:195`), promotion overwrites locked facts.
- EVR adapter: RNG reseeded `default_rng(7)` every request (`evr_model_provider.py:250`) — identical sampling per prompt; `evr_reset` result unchecked; assistant `tool_calls` dropped.
- VLM: `num_images=0` hardcoded (`mlx_provider.py:137`) — images silently dropped, text-only answer, no warning. VLM cache reused blind per slot.
- GGUF: idle reaper can kill `llama-server` mid-request (TTL floor 15 s < 240 s HTTP timeout, `_last_used` never refreshed during generation); watcher zombies (kill without wait); port bind TOCTOU; llama-server launched with no API key; two prompt formats (server vs one-shot) for same model.
- Sampling params dropped: HTTP forwards only temperature; command sends only temp+max_tokens; `SamplingBackend` branch unreachable for dual-interface backends (`providers.go:494-507,1062`).
- `stream=true` on command/native silently degrades to one buffered frame dressed as SSE (`router.go:690`).
- Snapshot/rollback: default-model only, hard-errors on HTTP/command (`router.go:906-969`) — false universal claim.
- `/v1/embeddings` usage reports `prompt_tokens = len(texts)` — invented numbers (`router.go:900`).
- Dead code: `EchoEngine` (backend.go:66, tests only — makes snapshot "work" in tests for a backend that can't exist in prod), `EVRTokenizer.Encode` trusted path, `FastPathRouter.SetPromotedPath` (zero callers), test-only router constructors.

## P2 wiring / config drift

- `logic-oracle` provider implemented but registered nowhere (not in `providers.json`, not emitted by `discover_providers.py`). 4 of 5 EVR-v3 specialists + `evr/auto` missing from live `providers.json` though AGENTS.md lists them.
- `discover_providers.sync_models` non-atomically replaces whole `providers.json` (hand edits lost, crash = corruption), picks snapshot dir by lexicographic hash not mtime, registers non-MLX HF models as MLX (fail at first request), trusts any local process answering 200 on scanned ports, `--mode move` destructively moves HF cache (`discover_providers.py:434,49`).
- `start_evrd.sh`: hardcoded `/Users/tk` paths; execs prebuilt binary with no freshness check (binary currently dirty in git); mints ephemeral token never persisted — clients can't learn it; uses alias `evr-qwen:3.5` instead of canonical `evr-qwen-3.5` (typo = `log.Fatal`); exports no residency budget (121 GB declared vs 24.5 GB default → thrash); engram env never set so that provider fails every request.
- Residency math: budget 24,576 MB shared by 13 persistent workers totalling 121 GB declared. Every model switch = multi-GB reload. Either budget honestly (env knob exists: `EVR_RESIDENCY_BUDGET_MB`) or trim `providers.json` to what fits 32 GB.
- Security positives to keep: no `shell=True` in adapters; argv-only subprocesses; `allow_pickle=False` everywhere in training code; verifier runs generated code under `sandbox-exec` fail-closed; executor symlink/confirm flow; Go 8 MB response cap.

## CPU freq / power: what "real" would take on macOS

No `powermetrics`, IOReport, or sysctl frequency anywhere in `server/`. Honest options, cheapest first:
1. Keep estimates but label them everywhere (Nova HUD currently doesn't) and stop deriving cost-per-op from assumed watts.
2. Spawn `powermetrics` sampled (needs sudo for some counters; CPU/GPU power via IOReport is the reliable path) at low frequency (1 sample/5 s, cached) — acceptable overhead, real watts + freq.
3. Per-request attribution: integrate power samples over the request window; join by timestamp in Track A. Never fabricate per-request numbers from global averages.

## Recommendations — phased

### Phase 0 — stop the bleeding (days, small diffs)
1. Delete stray `break` in fallback loop; accumulate streaming tool-call fragments by index.
2. Fix the 2 failing MLX cache tests — this is the single highest-value perf fix; until prefix reuse works, every turn pays full prefill.
3. Strict ready-greeting equality; process-group kill (SIGTERM→grace→SIGKILL); separate startup vs request timeouts; no retry on timeout.
4. Cache key on enriched messages + effective tools; persist async outside lock.
5. `lockModel(ctx)` with cancellation; fix or delete the rate limiter (currently security theatre).
6. Split tokens: inference vs admin/action; default `EVR_ALLOW_LOOPBACK_OLLAMA=0`.
7. Trim `providers.json` to fit the residency budget; register logic-oracle + missing specialists or delete their code/docs claims; make `start_evrd.sh` build-if-stale and persist the minted token.

### Phase 1 — close the learning loop (the actual point of the project)
1. Make Nova produce outcomes: 32-hex trace IDs, actually send `correlation_headers()`, emit `tool.completed` with `tool_class/verifier_role/artifact_refs`, POST outcomes + scores (map `/good`/`/bad` → `Accurate`), forward to evrd by default. Delete dead `AsyncEventPublisher` or use it.
2. One cheap closed loop: rank `FallbackCandidates` by Wilson-lower-bound accuracy from `ScoreStore` after health; gate cache promotion on score ≥ threshold; gate UMECP `EVALUATED→APPROVED` on accuracy from store, not client booleans. ~10 lines each at existing seams.
3. Fix HUD `total_points` → `honesty_points`; label watts `(est.)`.
4. Rotate JSONL at ~50 MB/7 days (stores already open per record — rename+reopen is easy); redact-then-store in Track B (reuse Nova ledger regexes); include errors/cache-hits in interactions or a separate error track (current corpus bias).
5. Record per-request: temperature/max_tokens/tools-offered, queue-wait vs inference split, cached_tokens from adapter (fix P0-6 first), real TTFT on command path (timestamp first `stream_generate` piece — adapters already iterate pieces, just return the timing).
6. Implement embeddings in at least the MLX adapter or stop advertising the route; pass `tools` natively to llama-server instead of system-prompt JSON blobs; honor `num_ctx` end-to-end.

### Phase 2 — next build (successor to Nova-Claw), designed from this evidence
- **One process owns the model**: native MLX runner-style (weights + KV + streaming in-process, like Ollama) behind an OpenAI-compatible HTTP backend in evrd. The Go→Python-subprocess→collect-all hop is the root of the TTFT/streaming/cache failures; don't rebuild it. Command providers stay for exotics (engram, logic-oracle) off the hot path.
- **Single context authority**: model-native ctx from model config, one rollover ratio, one compactor. Delete stacked caps (global × harness × 0.95 × 0.80).
- **Session-affinity KV**: stable system prefix (tools/memory snapshot per session, not per turn), `X-EVR-Session` mandatory, prompt-cache TTL.
- **Telemetry as one store, one ID format**: uuid4-hex everywhere; events + content + outcomes in one append log with retention; power via powermetrics/IOReport sampled, attributed by timestamp join.
- **Scores must actuate**: routing, promotion, and model-selection read the score store on the hot path (in-memory aggregates, Wilson bounds). A metric nobody reads is a bug, not a feature.
- **Universality honestly**: capability probe at registration (`--capabilities` / `--version`), fail fast at load, publish the support matrix in `providers.example.json`. GGUF via HTTP backend to a supervised llama-server is already the right shape — extend to ONNX/CoreML the same way (separate worker, HTTP contract), not new in-process formats.
