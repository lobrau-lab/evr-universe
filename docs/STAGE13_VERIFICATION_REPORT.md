# Stage 13 Verification Report — NOVA as Unified EVR Client

> **Archival Provenance:** This document preserves the original historical Stage 13 (13A → 13B → 13C) verification evidence captured on **2027-01-01T13:19:19Z** (`2027-01-01T07:19:19-06:00`). It is **not** a newly generated rerun. Any future rerun must be recorded in a separate dated addendum and never overwrite this historical record.

---

## 1. Documented Repository Commits

| Stage | Repository | Commit SHA | Commit Timestamp | Summary |
| :--- | :--- | :--- | :--- | :--- |
| **13A** | `NOVA` | `c7840ba1894d64d8c98fdb02785f361480046eb4` | `2027-01-01T07:16:29-06:00` | Fast-path `--status` probe before loading 16 MB `LearnedRouteStore` / `LiveVoiceEngine` / `MemoryStore`, support `EVR_AUTH_TOKEN` preserving Keychain-first order, decode optional `usage` (`prompt_tokens`, `completion_tokens`, `total_tokens`), and wire `Task.checkCancellation()` + upstream `POST /v1/cancel/<id>` on SSE abort. |
| **13B** | `NOVA` | `2dfd932b9dd4c23496f62a4a365aed681cbd053f` | `2027-01-01T07:18:16-06:00` | Add `UnifiedInferenceContract.swift` (`ProviderOrigin`, `AgentCapability`, `AgentIdentity`, `UnifiedModelDescriptor`, `UnifiedTelemetry`, `TurnEvidenceRecord`, `SecretEnvResolver`, `EvrUnifiedProvider`, `CollaborativeSessionHub`) and `Stage13UnifiedClientTests.swift`. |
| **13C** | `evr-universe` | `7c31b0278ab730712109d1d536a2a62c4a2a2646` | `2027-01-01T07:19:35-06:00` | Add `scripts/verify_stage13_four_client.py` live 4-client EVR verification suite (`evrd` direct + `NOVA` CLI + `LLM-95` + `omni-suite`). |
| **Dependency** | `LLM-95` | `22ef7ad` | `2027-01-01` | Stage 12 hardened loopback Node server (`server.js`). |
| **Dependency** | `omni-suite` | `1d828ad` | `2027-01-01` | Stage 12 hardened standalone production server (`server.mjs`). |

**Preserved Baselines (Untouched):**
- Stage 10 canonical replay baseline: `840640afb6fcf1f1`
- Stage 11 commercial pilot freeze tag: `stage11-pilot-freeze` (`fe9f4ed` in `/Users/tk/projects/evr-nova-reliability-pilot`)

---

## 2. Historical Run #1 — Stage 13B Swift 6 Unit & Concurrency Tests

- **Executed:** `2027-01-01T13:17:51Z`
- **Command:**
  ```bash
  CLANG_MODULE_CACHE_PATH=/tmp/swift-clang-cache \
  SWIFTPM_MODULECACHE_OVERRIDE=/tmp/swift-mod-cache \
  TMPDIR=/tmp swift test --package-path /Users/tk/projects/NOVA/NOVA-SWIFT \
  --disable-sandbox --filter "Stage13UnifiedClientTests|GameIntelligenceTests|GameEngineBridgeTests"
  ```
- **Results:**
  - `Stage13UnifiedClientTests`: **3/3 PASS**
    - Capability enforcement blocks unauthorized external/streaming requests before provider dispatch and logs `status="denied"`.
    - Provider identity (`evr-local` vs `byok-gemini`) stays distinct from model identity (`evr-qwen` vs `gemini-2.5-pro`).
    - External BYOK credentials resolve in memory via `${ENV_VAR}` and never appear in serialized `TurnEvidenceRecord` JSON.
    - Unmeasured telemetry (`ttft_ms`, `completion_tokens`, `total_tokens`) remains `nil`, never `0`.
  - `GameIntelligenceTests`: **3/3 PASS**
  - `GameEngineBridgeTests`: **8/8 PASS**
  - `NovaTests` baseline: **28/28 PASS**

---

## 3. Historical Run #2 — Stage 13C Live 4-Client Verification

- **Executed:** `2027-01-01T13:18:48Z` → finished `2027-01-01T13:19:19Z` (Duration: **31s**)
- **Verification Script:** `scripts/verify_stage13_four_client.py` (preserved at `7c31b0278ab730712109d1d536a2a62c4a2a2646`)
- **Active Model:** `evr/evr-v3-200m-code` served by `server/evrd` (built with `CGO_ENABLED=1 go build -tags evr`)
- **Verbatim Command Output (Exit Code `0`):**

```json
{
  "stage": "Stage 13C \u2014 4-Client Live EVR Verification",
  "verdict": "PASS",
  "nova_status_ms": 548.54,
  "four_way_model_registry_parity": true,
  "model_count": 15,
  "concurrent_4_clients": {
    "evrd_direct_http": 200,
    "nova_cli_rc": 0,
    "llm95_http": 200,
    "omni_suite_http": 200
  },
  "token_leaks_detected": 0
}
```

### Key Observations from Live Run
1. **Stage 13A `--status` fast-path diagnosis verified:** Before `c7840ba`, `nova --status --url` blocked on initializing `LearnedRouteStore` (56,817 JSONL entries / 16 MB), `LiveVoiceEngine`, and `MemoryStore`. After fast-pathing `--status`, live `nova --status --url http://127.0.0.1:18890` completed in **`548.54 ms`** (`< 2000 ms` threshold).
2. **4-way model registry parity:** All four clients (`evrd` direct, `nova --status`, `LLM-95` `/api/inference/detect`, and `omni-suite` `/evr/v1/models`) returned the exact same sorted list of **15** models.
3. **4-client simultaneous inference:** Concurrent requests from all four clients completed cleanly (`200 / 0 / 200 / 200`) with **0** detected bearer-token leaks in stdout, stderr, or HTTP responses.

---

## 4. Environment & Verification Limitations

- **Local loopback execution:** Live 4-client verification bound ephemeral loopback ports (`18890`, `18891`, `18892`) outside the agent sandbox (`BypassSandbox: true`) on Apple Silicon macOS (M5, 32 GB Unified Memory).
- **External BYOK providers not exercised live in Stage 13C:** Stage 13C verified live local EVR inference and mock/unit BYOK isolation; live external provider adapters (OpenAI, xAI/Grok, OpenCode Go, Gemini, Anthropic) are deferred to Stage 14A.
- **Git push boundary:** Remote `git push origin main` requires macOS Keychain authentication from the user's regular Terminal; local commits are preserved cleanly and ready to push.
- **Native Metal Go test classification:** `TestQwen2NativeGenerateLiveMetal` remains explicitly classified as sandbox-blocked when run inside the restricted sandbox, never falsely reported as passed.
