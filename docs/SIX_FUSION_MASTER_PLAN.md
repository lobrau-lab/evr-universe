# Sovereign Six-Fusion Master Implementation Plan

**Scope:** Dependency-ordered engineering roadmap fusing `evr-universe`, `NOVA`, `Nova-Claw`, `nod`, `pyro`, `opennn`, and the offline `emergency_library` into one verifiable, local-first sovereign system.  
**Hard Constraints:**
1. **License Hygiene (Sharp Edge #2):** `opennn` is `AGPL-3.0-only`. It MUST remain an isolated out-of-process CLI/Unix-socket sidecar — never statically linked into Apache-2.0 `evr-universe`, `nod`, or `NOVA` binaries.
2. **No Legacy TF1 Debt (Sharp Edge #1):** Never resurrect TensorFlow 1.x / `tensorpack` from `deep-voice-conversion` on Apple Silicon; port only the two-stage non-parallel PPG concept into PyTorch + Pyro.
3. **Four Laws & `SOUL.md`:** Unknowns stay `null`, generation ≠ verification, deterministic authority gates before external side effects, and zero silent self-modification.

---

## Dependency Graph & Build Order

```text
Phase 1: Fusion #1 (Epistemic Abstention Engine — Pyro Uncertainty Gate)
   │
   ├──► Phase 2: Fusion #2 (Nod as Hands + EVR-Universe as Sovereign Brain via MCP)
   │       │
   │       └──► Phase 4: Fusion #4 (Air-Gapped "Field Medic" Voice Appliance)
   │
   ├──► Phase 3: Fusion #3 (Zero-Python C++20 OpenNN Micro-Routers — Isolated Sidecar)
   │       │
   │       └──► Phase 6: Fusion #6 (Autonomous Self-Redteaming & Regression Sentinel)
   │
   └──► Phase 5: Fusion #5 (Probabilistic Bayesian PPG Voice-Style Transfer)
```

---

## Fusion #1 — Epistemic Abstention Engine (`evr-universe` + `pyro` + `SOUL.md` + `nod`)

**Goal:** Turn `evr-universe/evr/pyro_bridge.py` from a checkout scanner into a live Bayesian Uncertainty Gate enforcing `SOUL.md` ("Unknowns stay `null`") before high-stakes actions or medical/survival answers.

- **Exact Files:**
  - `evr-universe/evr/pyro_bridge.py` — Add `BayesianAbstentionGate`:
    - Inputs: retrieval consensus score, tool exit signals (`0`/non-zero), model token logprobs (or `null` when unavailable), historical `VerifiedOutcome` Beta prior.
    - Inference: Pyro SVI / Beta-Bernoulli & Dirichlet-Categorical posterior when `torch`+`pyro` are installed, with a deterministic closed-form conjugate Beta-Binomial math fallback (zero-dependency) so tests and lightweight hosts still run exact Bayesian posteriors!
    - Output: `{posterior_mean, posterior_entropy, credible_interval_95, decision: "proceed" | "abstain_null" | "escalate_owner"}`.
    - Bonus: `simulate_step_failure()` causal intervention using `pyro.poutine.do` (or exact structural causal graph fallback) to estimate blast radius if step $k$ fails before `nod` runs a multi-step browser workflow.
  - `evr-universe/server/` — Optional loopback endpoint `POST /v1/epistemic/gate` delegating to the gate and recording `cognition.abstention.*` events in `PEPStore`.
  - `evr-universe/evr/test_pyro_bridge.py` — Unit + calibration tests verifying low-consensus / high-entropy inputs force `abstain_null` rather than hallucinating.
- **Acceptance Gate:** `unittest` proves high-entropy/conflicting evidence forces `abstain_null`, calibrated high-evidence passes `proceed`, and missing signals stay `null`.

---

## Fusion #2 — Nod as Hands, EVR-Universe as Sovereign Brain (`nod` + `evr-universe`)

**Goal:** Route `nod` 100% locally through `evrd` (M5 UMA / RTX 5070) and expose `evr-universe` capabilities as local MCP servers audited against `SOUL.md`.

- **Exact Files:**
  - `nod/src/providers/evrd.ts` — First-class OpenAI-compatible local provider targeting `http://127.0.0.1:8080/v1` with `~/.evr/auth_token` Bearer auth (zero cloud leakage).
  - `evr-universe/scripts/evr_mcp_server.py` — Local stdio/SSE MCP server exposing:
    - `emergency_search`, `emergency_edit`, `emergency_translate` (`evr/emergency_library.py`)
    - `epistemic_gate` (`evr/pyro_bridge.py`)
    - `reference_lookup` (`evr/reference_lookup.py`)
  - `nod/scripts/` & `nod/evals/` — Wire `SOUL.md` constitution checks into `check:guardrails` and `eval:capability` so browser/messaging actions pass AEGIS + Epistemic Gate before execution.
- **Acceptance Gate:** `nod` completes a local-only turn via `evrd` with zero external network calls, calls `emergency_search` over MCP, and blocks an unapproved external side effect via `check:guardrails`.

---

## Fusion #3 — Zero-Python C++20 Micro-Routers (`opennn` → `evr-universe` / `NOVA`)

**Goal:** Use OpenNN's standalone C++20 source-code export to build microsecond-latency native predictors for prompt routing and Metal UMA OOM prevention — strictly isolated out-of-process to respect `AGPL-3.0-only`.

- **Exact Files:**
  - `opennn/` (external build via `brew install cmake`):
    - Training script/dataset builder reading anonymized `evrd` `NumOpsSnapshot` / `interactions` telemetry (`prompt_len`, `active_models_mb`, `swap_mb`, `cache_hit`, `ttft_ms`, `oom_flag`).
    - Train tiny 2-layer tabular MLP in OpenNN → export standalone C++20 inference function.
  - `/Users/tk/projects/opennn/tools/evr_micro_router/` — Standalone C++20 Unix-socket/stdin-stdout sidecar binary (`evr-opennn-router`) kept **inside** the AGPL `opennn` repo, invoked over JSON-lines IPC by `evrd` (clean Apache-2.0 / AGPL-3.0 process boundary).
- **Acceptance Gate:** Sub-millisecond (`< 1 ms`) p99 prediction latency on Apple Silicon, zero Python startup overhead, and `evrd` gracefully falls back to `evr/router.py` when the sidecar is absent.

---

## Fusion #4 — Air-Gapped "Field Medic" Voice Appliance (`emergency_library` + `NOVA` VAD/Clone + `evrd` + `pyro`)

**Goal:** A 100% offline, hands-free voice survival/nutrition/alternative-medicine appliance that listens via VAD, translates on the fly, speaks in a calm cloned voice, and refuses to fabricate dosages when Pyro flags low confidence.

- **Exact Files:**
  - `evr-universe/evr/field_medic.py` — End-to-end air-gapped pipeline orchestrator:
    1. `NOVA-SWIFT` `LiveVoiceEngine.recordWithVAD()` + `whisperkit-cli` local STT.
    2. `EmergencyLibrary.search()` over offline SQLite WAL + IKMOD2 metadata.
    3. `BayesianAbstentionGate.evaluate()` — if confidence is below threshold or query asks for unverified dosing outside retrieved entries, **refuse & abstain** ("Unknown — consult a qualified clinician; no verified offline entry found").
    4. `EmergencyLibrary.translate_entry()` via local `evrd` when user requests another language.
    5. `NOVA-RUNTIME/runtime/voice_clone.py` synthesizes spoken response in a calm target voice profile.
  - `NOVA-SWIFT/Sources/NovaApp/main.swift` — Add `/medic [--lang <code>] <query>` slash command wired to `field_medic.py`.
- **Acceptance Gate:** Offline test (network disabled) proves verified water-purification / ORS queries return exact figures + translation, while fabricated-dosage queries trigger Pyro abstention.

---

## Fusion #5 — Probabilistic Bayesian Voice-Style Transfer (PPG Concept + `pyro`)

**Goal:** Re-implement the two-stage non-parallel PPG voice-conversion concept cleanly in PyTorch + Pyro on M5 (MPS) or RTX 5070 (CUDA) — zero TensorFlow 1.x.

- **Exact Files:**
  - `NOVA-RUNTIME/runtime/bayesian_vc.py` — Two-stage PyTorch + Pyro architecture:
    - **Stage 1 (Content Encoder):** Extract speaker-independent frame-level acoustic/phonetic bottleneck (log-Mel / Whisper encoder features → frozen phonetic posteriorgram `PPG`).
    - **Stage 2 (Bayesian Speaker VAE in Pyro):** `pyro.sample("z_speaker", Normal(0, 1))` latent speaker embedding + conditional decoder mapping `(PPG, z_speaker)` → Mel spectrogram → vocoder (HiFi-GAN / BigVGAN).
    - **OOD / Garble Guard:** Monitor posterior variance $\text{Var}(z_{\text{speaker}} \mid x)$ — flag high-variance frames before synthesis to prevent garbled vocals.
  - Target hardware: Train on `node-rtx-5070` (12 GB VRAM CUDA), run inference on `node-m5-air` (MPS/CPU) or `node-rtx-5070`.
- **Acceptance Gate:** Reconstructs target speaker timbre from non-parallel speech without TF1, logs posterior variance per utterance, and rejects OOD noise inputs.

---

## Fusion #6 — Autonomous Self-Redteaming & Regression Sentinel (`nod` + `pyro` + `opennn`)

**Goal:** Continuous local CI loop that runs Bayesian sequential A/B tests on model/prompt/`SOUL.md` swaps and automatically catches latency/refusal regressions without burning GPU hours.

- **Exact Files:**
  - `evr-universe/evr/regression_sentinel.py`:
    - **Bayesian Sequential A/B Engine (Pyro / conjugate Beta):** Computes $P(\text{Candidate} > \text{Baseline} \mid \text{data})$ and stops early as soon as posterior probability crosses `>= 0.95` (win) or `<= 0.05` (loss) — saving GPU cycles vs. fixed-length evals.
    - **Time-Series Regression Detector:** Reads `NumOpsSnapshot` rolling metrics (`avg_ttft_ms`, `avg_tokens_per_sec`, `error_rate`, `refusal_rate`) and optionally queries the `opennn` sidecar for anomaly scores.
    - **Proposal-Only Rollback (Four Laws Law 1):** On detected regression, emits a `cognition.regression.detected` PEP event and writes a **rollback proposal** to NOVA's Lab Proposal queue (never silently rewrites active `providers.json` or `SOUL.md` without Owner approval!).
  - `nod/evals/` — Feeds `eval:capability` outcomes into `evrd`'s `POST /v1/telemetry/outcomes` ledger.
- **Acceptance Gate:** Simulated 20% TTFT regression triggers `cognition.regression.detected` + rollback proposal; simulated model upgrade stops early under Bayesian sequential test with `P(win) >= 0.95`.
