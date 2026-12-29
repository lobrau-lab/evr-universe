## Original Development, Independence & Third-Party Policy

EVR Universe is an independently conceived and developed project under its own identity and ownership.

Its intended development principle is original creation from the ground up. Project-specific implementations, architectures, model experiments, interfaces, documentation, and original assets are developed specifically for EVR Universe rather than assembled from or rebranded from preexisting third-party products.

### Independent Intellectual Property

EVR Universe does not claim ownership of unrelated third-party intellectual property. Its own original work is distinguished from external technologies, standards, and infrastructure that may exist in the broader computing ecosystem.

The project does not represent itself as affiliated with, sponsored by, endorsed by, or commercially associated with another company's brand or products.

### Third-Party Model Procurement

EVR Universe does not provide a third-party model marketplace, model brokerage, model procurement service, or bundled third-party model downloads.

Its model-development direction prioritizes original model research and independently developed model artifacts.

### Originality and Provenance

Claims of originality are subject to verifiable development history, source provenance, dependency inventories, licensing records, and artifact documentation. No claim of complete third-party independence should be interpreted as established until those records support it.

---
license: apache-2.0
language:
  - en
tags:
  - evrd
  - inference-gateway
  - agent-observability
  - mlx
  - apple-silicon
---

# EVR Universe (`evrd`)

**`evrd` is a local-first agent inference gateway and observability/verification control plane.**  
It fronts local MLX, `llama.cpp` (GGUF), Apple Neural Engine (CoreML), and OpenAI-compatible HTTP runtimes behind a single authenticated loopback API — and pairs every inference call with correlated, metadata-only tool telemetry, trace reconstruction, and deterministic outcome verification.

> **Optional Research Lab:** This repository also contains the from-scratch **EVR** (*Epistemic Vector-Recurrent*) Metal/MLX model trainer and `.evrbin` runtime (`evr/`). **No `.evrbin` model is required to build or run `evrd`.**

---

## Independence, Original Development & Model Procurement

**EVR Universe is an independently conceived and originally developed project.** It is not affiliated with, sponsored by, endorsed by, or commercially associated with any third-party company, brand, model developer, hardware manufacturer, or software provider. The only brand identity represented by this project is its own.

### Original Code vs. Optional Runtime Interoperability
- **Original first-party server (`evrd`):** The core Go gateway (`server/*.go`) is written from scratch using **only the Go standard library** (zero third-party Go dependencies in [go.mod](go.mod)) plus standard macOS system frameworks (`Accelerate`, `Foundation`, `Metal`) when compiled with `-tags evr`.
- **Optional runtime adapters:** Optional local adapters (`server/adapters/`) and scripts interoperate with user-installed open-source runtimes (such as Apple's `mlx-lm`, `llama.cpp`, or OpenAI/Ollama-compatible HTTP servers) strictly for compatibility and interoperability. Those external runtimes remain under their own respective licenses and are not claimed as EVR Universe intellectual property.
- **Provenance discipline:** References to third-party runtimes, protocols, or hardware are for technical documentation and interoperability only and do not imply partnership, endorsement, or authorization.

### Third-Party Model Files Are Not Included
EVR Universe does **not** distribute, bundle, host, procure, broker, or automatically download third-party model files.

- Users independently choose, obtain, and configure any external model files from their respective authorized sources.
- Users are solely responsible for reviewing and complying with each external model's license, usage restrictions, attribution requirements, and applicable terms.
- EVR Universe does not guarantee the availability, authenticity, licensing status, safety, or performance of externally obtained model files.
- No third-party model files are required to build or run `evrd` itself. Optional from-scratch EVR model research artifacts are a separate project component governed by their own licensing terms.

**In short:** EVR Universe provides original local-first infrastructure. Users independently choose, obtain, configure, and assume responsibility for any external models or runtimes they connect.

---

## Why `evrd` Is Different

Proxies like LiteLLM, Ollama, and LM Studio focus on routing prompts to models. `evrd` is built specifically for **local autonomous coding and ops agents** that need auditable execution evidence:

1. **Correlated Trace Reconstruction (`GET /v1/telemetry/traces/{trace_id}`)**  
   Joins inference events, agent `tool.invoked` / `tool.completed` events, and verified outcomes across restarts using a 32-char lowercase hex `trace_id`. Defaults to **metadata-only** (`Cache-Control: no-store`); passing `?include_content=1` with Bearer auth (`ConstantTimeCompare`) joins secret-filtered interaction records from `interactions.jsonl`.
2. **Metadata-Only Tool Boundary (`422` Rejection)**  
   `POST /v1/telemetry/events` enforces a strict set-intersection rejection on `tool.completed` events — payloads containing raw text fields (`stdout`, `stderr`, `output`, `prefix`, `tail`, `body`, `content`) are rejected with HTTP `422` rather than silently logged.
3. **Deterministic Outcome Ledger (`POST` / `GET /v1/telemetry/outcomes`)**  
   - Server-derived `outcome_id = SHA256(canonical_json([trace_id, task_id, attempt_id]))[:32]` (delimiter-injection safe).
   - Synchronous `fsync()` to `~/.evr/telemetry/outcomes.jsonl` before returning `201 Created`; identical retries return `200 OK`; conflicting `payload_hash` returns `409 Conflict`; forged IDs or invalid schemas return `422`.
   - Computes a three-valued **`VerifiedOutcome`** (`true` / `false` / `null` — missing verifier evidence stays `null`, never coerced to `false`/`0`) ordered by monotonic `sequence_id`.
   - Reports both `per_attempt` and `per_task` (max integer `attempt_id`) reliability with fixed Wilson `z = 1.96` bounds (`n == 0` → `null`).
4. **Hardware-Aware Residency & Operational Accounting (`EVR-NO` / `EVR-CO`)**  
   - Single-machine Unified Memory residency LRU (`24,576 MB` default budget) across persistent MLX, single-resident `llama-server` GGUF, and M5 ANE CoreML Swift workers.
   - `GET /v1/numops/snapshot` tracks per-model/per-agent throughput, error rates, electricity cost, and optional hardware depreciation/TCO (`EVR_HARDWARE_PURCHASE_USD`), returning `null` for unavailable sensors rather than fabricated zeros.

---

## 2-Minute Quickstart (Zero `.evrbin` Required)

### 1. Create a local loopback auth token
```zsh
mkdir -p -m 700 "$HOME/.evr" && python3 -c 'import secrets; print(secrets.token_hex(32))' > "$HOME/.evr/auth_token" && chmod 600 "$HOME/.evr/auth_token"
```

### 2. Configure providers (MLX, GGUF, or any OpenAI-compatible server)
Copy [providers.example.json](providers.example.json) to `providers.json` and point it at your local MLX/GGUF/HTTP runtimes (or auto-discover local models):
```zsh
cp providers.example.json providers.json
```

Optional remote SpaceXSI provider: keep the `spacexsi/grok-4.7` entry from the example, create a key at [console.x.ai](https://console.x.ai), and export it before starting `evrd`. The key stays in the server process via `api_key_env`; it is never returned by `/v1/models`. `evrd` talks to Grok through the Responses API (`/v1/responses`) with `prompt_cache_key` / `x-grok-conv-id` and `previous_response_id` session continuation. If `XAI_API_KEY` is unset, that provider is skipped at startup so local models still load.
```zsh
export XAI_API_KEY="your_api_key"
```

Optional remote Google Gemini provider: keep `google/gemini-2.5-flash` or `google/gemini-2.5-pro` (`kind: "gemini"`) from the example, create a key at [aistudio.google.com/apikey](https://aistudio.google.com/apikey), and export `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) before starting `evrd`. The key stays server-side via `api_key_env` and is never returned by `/v1/models`.
```zsh
export GEMINI_API_KEY="your_gemini_api_key"
```


### 3. Build and start `evrd` (pure Go — no `.evrbin` needed)
```zsh
go build -o server/evrd ./server && EVR_PROVIDERS_FILE="$PWD/providers.json" EVR_LOG_ACTIVITY=1 ./server/evrd
```
*(To include native `.evrbin` Metal/CGO support on macOS, build with `CGO_ENABLED=1 go build -tags evr -o server/evrd ./server` and set `EVR_MODEL_PATH`.)*

### 4. Verify health, models, and a correlated trace
```zsh
curl -sS http://127.0.0.1:8080/health
```
```zsh
TOK=$(cat ~/.evr/auth_token) && curl -sS -H "Authorization: Bearer $TOK" http://127.0.0.1:8080/v1/models
```

---

## End-to-End Agent Trace & Verified Outcome Walkthrough

Any client (such as [`local-spark`](https://github.com/lobrau-lab/local-spark) or [`Nova-Claw`](https://github.com/lobrau-lab/Nova-Claw)) correlates an entire multi-step episode by passing `X-EVR-Agent`, `X-EVR-Trace` (32 lowercase hex chars), and `X-EVR-Task`:

```zsh
TOK=$(cat ~/.evr/auth_token)
TRACE="2233445566778899aabbccddeeff0011"

# 1. Run inference attributed to your agent and trace
curl -sS -X POST http://127.0.0.1:8080/v1/chat/completions \
  -H "Authorization: Bearer $TOK" \
  -H "Content-Type: application/json" \
  -H "X-EVR-Agent: local-spark" \
  -H "X-EVR-Trace: $TRACE" \
  -H "X-EVR-Task: repair_01" \
  -d '{"model":"EVR-LUNI","messages":[{"role":"user","content":"Check ledger_math.py"}]}'

# 2. Record a durable, idempotent outcome (fsync before 201; VerifiedOutcome computed from tool.completed events)
curl -sS -X POST http://127.0.0.1:8080/v1/telemetry/outcomes \
  -H "Authorization: Bearer $TOK" \
  -H "Content-Type: application/json" \
  -d "{\"trace_id\":\"$TRACE\",\"task_id\":\"repair_01\",\"attempt_id\":0,\"agent\":\"local-spark\",\"model\":\"EVR-LUNI\",\"success\":true,\"files_touched\":[\"ledger_math.py\"],\"verifier\":\"unittest\"}"

# 3. Replay the trace (metadata-only default; append ?include_content=1 to join interactions.jsonl)
curl -sS -H "Authorization: Bearer $TOK" "http://127.0.0.1:8080/v1/telemetry/traces/$TRACE"

# 4. Inspect grouped per_attempt / per_task reliability with Wilson z=1.96 bounds
curl -sS -H "Authorization: Bearer $TOK" "http://127.0.0.1:8080/v1/telemetry/outcomes"
```

---

## HTTP API Surface

| Endpoint | Auth | Purpose |
|---|---|---|
| `GET /health` | None | Liveness probe (`{"status":"ok","service":"evrd"}`) |
| `GET /v1/models` | Bearer / loopback | Deterministic sorted list of registered models |
| `POST /v1/chat/completions` | Bearer | OpenAI-compatible chat + tool calls + cache/fastpath + fallback |
| `POST /v1/embeddings` | Bearer | OpenAI-compatible embeddings (including M5 ANE CoreML worker) |
| `GET` / `POST /v1/telemetry/events` | Bearer | Ingest (`tool.invoked`, strict metadata-only `tool.completed`) & query (`?agent=`, `?trace_id=`, `?task_id=`) |
| `GET /v1/telemetry/traces/{trace_id}` | Bearer | Causal trace replay (`Cache-Control: no-store`; metadata-only default, `?include_content=1` joins interactions) |
| `GET` / `POST /v1/telemetry/outcomes` | Bearer | Durable `fsync` outcome ledger (`201`/`200`/`409`/`422`), `VerifiedOutcome`, and Wilson `z=1.96` aggregation |
| `GET` / `POST /v1/telemetry/scores` | Bearer | Durable `fsync` Accuracy & Honesty ledger (wrong ≠ dishonest; auto-audits unbacked file/test claims as `-1` honesty point) |
| `GET /v1/numops/snapshot`, `/history` | Bearer | `EVR-NO` throughput/latency/TTFT/hardware/scores metrics + `EVR-CO` electricity & optional TCO |
| `GET` / `POST /v1/umecp/*` | Bearer | UMECP model lifecycle transitions, promotion, rollback, and drift reconciliation |
| `GET` / `POST /v1/settings`, `GET /v1/stats` | Bearer | Runtime gateway settings, response cache stats, and promoted fastpath rules |
| `GET /api/version`, `/api/tags`, `/api/ps`, `POST /api/show`, `/api/chat` | Loopback | Ollama-compatible local surface |

---

## Verification Evidence & Honest Limitations

### What Is Verified Today
- **Go unit, streaming, Honesty & UAI-1 conformance suite:** `CGO_ENABLED=1 go test ./server` passes (`~1.0s`), including UAI-1 Acceptance Tests #1–#7 in [server/uai_conformance_test.go](server/uai_conformance_test.go) and true incremental SSE streaming (`ttft_ms`) + auto-audited Honesty score tracking in [server/stream_and_scores_test.go](server/stream_and_scores_test.go).
- **Live end-to-end agent repair (Acceptance Test #8):** Verified against live `evrd` on M5 32 GB for both `Nova-Claw` (`EVR-LUNI`, `4/4` passing tests) and `local-spark` (`evr-qwen:3-coder`, `4/4` passing tests, `27` correlated events, with `ComputeVerifiedOutcome` honestly reporting `verified: null` when the agent hit its step cap before a post-patch verifier).
- **M5 ANE CoreML offload:** `evr-ane-embed` (`1.494 ms` median, `41.4 MB` RSS) and `evr-ane-router` (`0.127 ms` median, `10.4 MB` RSS, `100/100` agreement).

### Known Limitations (Do Not Treat as Solved Yet)
1. **Streaming coverage by backend:** `OpenAIHTTPBackend` supports true incremental token-by-token SSE streaming and measured `ttft_ms`; non-streaming `CommandBackend` workers still fall back to buffered SSE frames until their JSON-lines protocol emits token deltas.
2. **Static provider config at boot:** `providers.json` is loaded once at startup (no live `POST /v1/providers/reload` yet).
3. **Loopback-only by default:** `evrd` binds `127.0.0.1:8080` and refuses non-loopback addresses unless `EVR_ALLOW_NON_LOOPBACK=1` is set; multi-host serving requires TLS/Tailscale.
4. **Deferred items:** `POST /v1/vram/release` (for multi-tenant RTX 5070 leasing), Anthropic `/v1/messages` translation, and `zstd` `.idx` rotation are specified in [docs/UAI_SPEC.md](docs/UAI_SPEC.md) and deferred post-UAI-1.
5. **Experimental EVR weights:** The from-scratch `.evrbin` models (`evr/`) are narrow research prototypes, not frontier-grade replacements for 7B–30B checkpoints.

---

## Development macOS App Bundle (`EVR.app`)

`evrd` can be packaged into a self-contained local development macOS `.app` bundle with **no Python runtime dependency** (native Go + CGO binary plus bundled dylibs and Metal shader resources):

```zsh
# 1. Build evrd with native .evrbin + GGUF (libllama Metal) support
cd /Users/tk/projects/evr-universe
CGO_ENABLED=1 go build -tags evr -o server/evrd ./server

# 2. Package EVR.app (defaults to dist/EVR.app)
./scripts/package_evr_app.sh
```

### Required Native Libraries Bundled in `Contents/Frameworks/`
- `libevr.dylib` (from `evr/libevr.dylib`)
- `libllama.1.dylib` (from Homebrew `llama.cpp`)
- `libggml.1.dylib` and `libggml-base.1.dylib` (from Homebrew `ggml`)
- `libomp.dylib` (transitive OpenMP runtime required by `libggml-base.1.dylib`)
- `Contents/Resources/shaders.metallib` (EVR Metal shader library)

The packaging script copies these libraries without modifying your Homebrew installation, rewrites install names to `@executable_path/../Frameworks/` and `@rpath`, strips `/opt/homebrew` rpaths, and fails if any `/opt/homebrew` reference remains.

### Inspecting Linkage & Running the Bundle
```zsh
# Verify zero /opt/homebrew runtime links
otool -L dist/EVR.app/Contents/MacOS/evrd
otool -L dist/EVR.app/Contents/Frameworks/*.dylib

# Run evrd directly from the bundle
./dist/EVR.app/Contents/MacOS/evrd --model-root /path/to/models --native-gguf
```

### Known Signing & Notarization Work Still Required
- `EVR.app` is currently **ad-hoc signed for local development only** — it is **not** Developer ID signed, hardened-runtime verified, or Apple-notarized, and is **not yet production-distributable** to end users.
- Production distribution still requires signing every inner `.dylib` and outer `.app` bundle with a `Developer ID Application` certificate (`codesign --options runtime --timestamp`), submitting to `xcrun notarytool`, and stapling with `xcrun stapler`.

---

## Architecture & Specifications

- **[docs/UAI_SPEC.md](docs/UAI_SPEC.md)** — Canonical UAI-1 specification (soundness standard, L0–L6 layer map, four evidence contracts, `VerifiedOutcome`, and acceptance tests).
- **[docs/numops_contract.md](docs/numops_contract.md)** — `EVR-NO` and `EVR-CO` metrics contract.
- **[docs/umecp_architecture.md](docs/umecp_architecture.md)** — UMECP control-plane architecture.
- **[ANE_PLAN.md](ANE_PLAN.md)** — Apple Neural Engine CoreML offload plan and benchmarks.
- **[AGENTS.md](AGENTS.md)** — Local model layout, benchmark policy, and HF backup workflow.

---

## License & Credits

- **License:** Free and open source under the **Apache License, Version 2.0** — see [LICENSE](LICENSE).
- **Credits & Acknowledgements:** See [CREDITS.md](CREDITS.md).
