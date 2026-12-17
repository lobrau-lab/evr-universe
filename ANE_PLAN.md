# M5 Apple Neural Engine (ANE / CoreML) Offload Plan

## Goal & Hardware Split (Mac M5, 32GB Unified Memory)
Keep autoregressive LLM decoding (`evr-qwen:*`, `EVR-LUNI`, `EvrQwenHeretic`, native EVR `libevr.dylib`) on **M5 Metal GPU**.

Offload static-shape, always-on workloads to the **16-core ANE** via native **Swift + CoreML (`MLComputeUnits.cpuAndNeuralEngine`)** so STT, embeddings, and routing never contend with Metal GPU leases (`MetalLeaseSupervisor`) or evict resident LLMs from `evrd`'s 24 GB residency budget.

## Environment Constraints (Read First)
- Do **NOT** install `coremltools` or `torch` into `/Users/tk/projects/Nova-Claw/venv` (Python 3.15).
- For any `.mlpackage` export step, use a separate isolated Python 3.12 conversion venv (`/Users/tk/projects/evr-universe/.venv-coreml`) only at build/export time; runtime must be pure Swift/CoreML (`.mlmodelc` compiled via `xcrun coremlcompiler compile`).
- Whenever rebuilding `evrd`, ALWAYS run from `/Users/tk/projects/evr-universe`:
  `PATH="/opt/homebrew/bin:$PATH" CGO_ENABLED=1 go build -tags evr -o server/evrd ./server`

---

## Phase 1: ANE Whisper STT (`Nova-Claw`) — Highest ROI, Zero Model Export
1. Install Homebrew `whisperkit-cli` (native Swift CoreML/ANE Whisper).
2. Edit `/Users/tk/projects/Nova-Claw/voice/stt.py`:
   - Add `"whisperkit_ane"` backend to `LocalSpeechRecognizer._detect_backend()` (detected via `shutil.which("whisperkit-cli")`, prioritized ahead of `mlx_whisper` when `WHISPER_BACKEND=auto` or `whisperkit_ane`).
   - Implement `whisperkit_ane` execution in `transcribe_audio_file()`, passing `--audio-path <file>` and `--model <self.model_name>` and cleanly parsing stdout.
3. Update `/Users/tk/projects/Nova-Claw/config.py` `WHISPER_BACKEND` comment/options to include `whisperkit_ane`.
4. **Verify:** Add unit tests covering backend detection + mocked CLI output; run `NOVA_DISABLE_SUPERVISOR=1 ./venv/bin/python -W ignore -m unittest test_nova_cli` and transcribe a sample `.wav` on ANE.

---

## Phase 2: Persistent ANE Embeddings Provider (`evr-universe` -> `Nova-Claw` RAG)
1. Create a native Swift CoreML CLI worker at `/Users/tk/projects/evr-universe/ane/evr-ane-embed/`:
   - Loads `/Users/tk/projects/models/ane/embed.mlmodelc` (static-shape FP16 CoreML export of `bge-small-en-v1.5` or `all-MiniLM-L6-v2`, fixed seq length 128/256, `MLComputeUnits.cpuAndNeuralEngine`).
   - Implements `evrd`'s persistent JSON-lines `CommandBackend` contract (`server/providers.go`):
     - Startup greeting on stdout: `{"ready": true}`
     - Request line on stdin: `{"operation": "embeddings", "inputs": ["..."]}`
     - Response line on stdout: `{"data": [[...float32...]]}` (L2-normalized)
2. Add an export script `/Users/tk/projects/evr-universe/scripts/export_ane_embed.py` (uses `.venv-coreml` to export `.mlpackage` -> `xcrun coremlcompiler compile` -> `/Users/tk/projects/models/ane/embed.mlmodelc`).
3. Register `evr/ane-embed` in `/Users/tk/projects/evr-universe/providers.json`:
   - `"kind": "command"`, `"persistent": true`, `"memory_mb": 120` (well below `heavyThresholdMB = 10240`, so it never serializes LLM calls).
4. Wire `Nova-Claw` memory/RAG embedding calls to optionally route to `POST /v1/embeddings` (`model: "evr/ane-embed"`) via env `NOVA_EMBED_MODEL=evr/ane-embed` with fallback to the existing embedder.
5. **Verify:**
   - Smoke-test persistent worker stdin/stdout + `POST /v1/embeddings` via `evrd`.
   - Confirm <5 ms/chunk latency and verify `evr-ane-embed` runs alongside a loaded `EVR-LUNI` worker without eviction.

---

## Phase 3: ANE Route Classifier (`evr/router.npz` -> CoreML)
1. Inspect `/Users/tk/projects/evr-universe/evr/router.py` (`EVRRouteClassifier`: 4096x128 hashed embedding + 128->64->2 ReLU MLP, ~530K params).
2. Add `/Users/tk/projects/evr-universe/scripts/export_ane_router.py` to export `evr/router.npz` to `/Users/tk/projects/models/ane/router.mlmodelc` using a fixed padded input shape `[1, 128]` (`int32` bucket indices + valid-length mask) -> `[1, 2]` softmax probs (`FP16`, `cpuAndNeuralEngine`).
3. Build `/Users/tk/projects/evr-universe/ane/evr-ane-router/` (persistent JSON-lines worker or tiny CLI) and wire it into `evr/auto` routing with automatic fallback to NumPy `evr/router.py` if `router.mlmodelc` is missing.
4. **Verify:** Parity test asserting `max(|ane_probs - numpy_probs|) < 1e-3` across `evr/router.dataset.jsonl` and <1 ms median latency.

---

## Out of Scope (Do Not Build in This Pass)
- Do **not** port autoregressive LLM token-by-token decoding (`evr-v3-200m-code`, `EVR-LUNI`, `evr-qwen:*`) to ANE — dynamic KV/recurrent state updates run faster on M5 Metal GPU + Neural Accelerators.

## Final Verification Gate
- `cd /Users/tk/projects/evr-universe && PATH="/opt/homebrew/bin:$PATH" go test -tags evr ./server/...`
- `cd /Users/tk/projects/Nova-Claw && NOVA_DISABLE_SUPERVISOR=1 ./venv/bin/python -W ignore -m unittest test_nova_cli test_lexical_cascade_router`
- Report benchmark table (latency ms + RAM MB) for Phases 1-3.
