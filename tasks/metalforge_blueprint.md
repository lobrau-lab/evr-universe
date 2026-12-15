# MetalForge-354M-PLE2B Blueprint & Phase 1 Kill-Gate Plan

Status: Active Phase 1 pivot (replaces pure 385M DeltaNet on TinyStories/Alpaca)
Target Hardware: Apple Silicon M5 (10-core GPU, 32 GB Unified Memory, 26.75 GB safe working ceiling)
Target Baseline to Beat: `evr-qwen` (`Qwen2.5-Coder-7B-Instruct` 4-bit MLX) in equal wall-clock latency (~22s/task) on bounded, execution-verified tasks

---

## 1. Strategic Reality & Target Win Zone

- **Unwinnable from scratch on one M5:** Single-pass (`pass@1`) open-domain 92-language coding & broad library trivia (21,000×–90,500× pretraining FLOP deficit vs. Qwen2.5-Coder-7B).
- **Winnable Target Zone (≤22s equal wall clock):**
  1. **Strict JSON & Multi-Turn Tool Calling** (75–85% win probability via `llguidance` JSON-only envelopes + Tool-R0 self-play).
  2. **AST-Grounded Repository Debugging & Patching** (55–70% via Tree-sitter cAST / SQLite symbol graph + 3-turn verified repair).
  3. **Compiler/Test-Verified 5-Language Systems Coding** (50–65% across **Python, Go, C/C++, Swift/Metal, Bash/Zsh** via parallel Best-of-8 + execution verification).

---

## 2. Architecture Spec (`MetalForge-354M-PLE2B`)

- **Active Parameters:** `354.06M` | **Sparse Table Parameters:** `2.00B` | **Total:** `2.35B`
- **Tokenizer & Tied Embeddings:** `32,768` vocab (dependency-pruned Qwen-compatible BPE for 1-to-1 white-box top-K logit distillation + `<50 µs` `llguidance` masks), `d_model = 1024` (`33.55M` active).
- **Backbone (24 Layers):**
  - `18` Gated DeltaNet layers (75%) + `6` Full GQA Attention layers (25%, at layers `4, 8, 12, 16, 20, 24`).
  - `ffn_d = 2816` (SwiGLU), `n_q = 8`, `n_kv = 2`, `head_dim = 128` (triggers MLX fused SDPA), `QK-Norm`, `RoPE` (`theta = 1e6`).
  - `6 KiB/tok` FP16 KV cache (9.3× smaller than `evr-qwen`) + `4.5 MiB/stream` fixed GDN state.
- **Per-Layer N-gram PLE (RAM-Resident Conditional Memory):**
  - Hashed 2-gram + 3-gram tables (`K = 4` hash heads each) injected at all 24 layers via `RMSNorm` context gate + short causal `Conv1D` (`d_ple = 128 -> 1024`).
  - `6.30M` active gate params + `2.00B` sparse table params (`8.0 GB` in training at 4 B/param with Sparse Adagrad; `1.12 GB` at 4-bit inference; `~24 KB/tok` read).
- **Soft-MTP Drafting Head:** 1 shared lightweight layer (`K = 3` lookahead), reusing tied `lm_head`, trained via KL gradient-recovery routing (`13.37M` active).
- **Precision & Optimizers:**
  - `BF16` matmuls/attention + true `FP32` norms/softmax/residuals/master weights (`MLX_ENABLE_TF32=0` for true IEEE FP32 where needed).
  - `Muon` on 2D linear maps, `AdamW` on embeddings/norms/Soft-MTP, `Sparse Adagrad` on PLE tables.
  - Peak training RAM target: **`~15.6 GB`** (well under `26.75 GB` ceiling).

---

## 3. Four-Stage Pipeline (Only After Clearing Phase 1 Gates)

> **Timeline Calibration:** The original 41.5-day estimate assumed 42% HFU of a theoretical 15.4 TFLOPS ceiling across every stage. On measured M5 BF16 silicon (**`11.91 TFLOPS`**) and lower HFU during memory-bound SFT/RLVR/QAT phases, budget **60–75 days** for a full end-to-end run—do not start Stage 0 until the 3-day pilot clears.

1. **Stage 0 (~9–12d):** Offline prefill-only top-32 logit scoring (`1.0B` high-density 5-language code + cAST + WRAP tokens via local 4-bit MoE teacher such as `Qwen3-30B-A3B-4bit`) + `10M–12M` execution-verified multi-turn repair & tool traces.
2. **Stage 1 (~25–35d):** Distilled pretraining + 8K cAST-grounded annealing (`~4.1B–5.3B` tokens, Soft-MTP `K=3` + Top-32 KL decaying `0.7 -> 0.2`).
3. **Stage 2 (~4–6d):** Verified multi-turn compiler-error repair SFT (`OpenCodeInterpreter` format) + `Semi-OPD` on student failure rollouts.
4. **Stage 3 (~8–12d) + Stage 4 (~2–3d):** Entropy-preserving RLVR (`Dr. GRPO + AVSPO` + `FRACT` EMNLP 2026 Findings `2026.findings-emnlp.1720` / `arXiv:2610.11064` mode-collapse mitigation, `MURPHY` multi-turn credit, `Tool-R0` self-play, `Delta_rob < 5%`) strictly after `>= 20–25%` base `pass@1`, followed by `Self-OPD W4A16 QAT` (`~1.47 GB` binary).

---

## 4. Measured Phase 1 Baseline & Tightened 3-Day Pilot Gate

### Empirical M5 Silicon & `evr-qwen` Baseline (Measured Dec 15, 2026)
- **Hardware (`applegpu_g17g`, `MLX 0.32.4`, `macOS 27.2.1`):** `24.96 GiB` working-set limit (`18.72 GiB` max buffer), native `mlx.optimizers.Muon` + `MultiOptimizer` available; measured `4096×4096` GEMM peak = **`11.91 TFLOPS` BF16** / **`13.20 TFLOPS` FP16** / `8.54 TFLOPS` FP32.
- **`evr-qwen` (`Qwen2.5-Coder-7B-Instruct` 4-bit MLX, `models/evals/eval_baseline_evr_qwen.json`):** **`20.83s`** on `2048-in / 512-out` (`24.6 tok/s`); strict JSON tool calling **`5/5`** syntax & semantic; 5-language `pass@1`: Go `2/2`, C++ `2/2`, Bash `2/2`, Python `0/2` (real 1-shot edge-case bugs), Swift pending `/usr/bin/swiftc` re-run.
- **Initial `150m-pilot` Throughput Gate (`B=4, L=1024`, Fused Chunked CE + Soft-MTP):**
  - `100% GQA (hd=128)`: **`4,924 tok/s`** (`0.83 s/step`, **`3.74 TFLOPS`**, **`5.36 GiB`** peak).
  - `75/25 Hybrid GDN+GQA` (MLX autograd): `3,514 tok/s` (`1.17 s/step`, `3.02 TFLOPS`, `6.53 GiB`) — **`1.40×` slower than GQA**, tripping the `<= 1.35×` kill gate. **Active pivot:** adopt **`100% GQA (hd=128) + SWA + N-gram PLE`** unless a custom Metal GDN VJP beats `1.35×` later.
  - `75/25 Hybrid + 500M PLE` (dense AdamW): `2,405 tok/s` (`1.70 s/step`, `11.08 GiB`) — dense sweep added `+0.53s` / `+4.55 GiB`; fix via **touched-row Sparse Adagrad + native `Muon` + `mx.compile`**.

### Tightened 3-Day / 100M-Token Pilot Gate (Replaces 14-Day / 1.5B-Token Gate)

| Step | Experiment | Pass Gate | Kill / Pivot Action |
| --- | --- | --- | --- |
| **Step 1 (Today)** | Complete `/usr/bin/swiftc` baseline on `evr-qwen` + wire **touched-row Sparse Adagrad + `Muon` + `mx.compile`** on `100% GQA (hd=128) + 500M PLE`. | `100% GQA + 500M PLE` hits **`>= 5,500 tok/s`** (`>= 38%` of `11.91 TFLOPS` = `>= 4.5 TFLOPS` raw) under **`< 8 GiB`** peak RAM. | Profile remaining memory/compile bottlenecks before running any multi-hour training. |
| **Step 2 (Days 1–3, ~24h/arm)** | 3-arm **100M-token** ablation at `150M` active (`Dense GQA` vs. `GQA + 500M PLE` vs. `GQA + 500M PLE + Top-32 KL`). | `GQA + PLE` beats `Dense GQA` by **`>= 0.04 nats`** val loss at **matched wall-clock** with zero NaN/OOM, and `Top-32 KL` adds clean measurable gain. | If PLE misses `>= 0.04 nats` at 100M tokens, drop PLE immediately and pivot to fine-grained sparse MoE (`HobbyLM` style) without spending weeks of compute. |

---

## 5. Backbone-Independent Inference-Side Wins

Regardless of any architecture pivot in Phase 1, the following execution harness compounds on top of whichever compact model wins:
- `fusion-mlx[llguidance]` on **JSON tool envelopes and patch headers only** (never raw Python/C++ code bodies per IJCAI 2026 StructureBench).
- Tree-sitter `cAST` + SQLite `Codebase-Memory` symbol graph (`<= 1,500` tokens of exact signatures/callers).
- Parallel `Best-of-8` + trained 3-turn compiler/test repair (`pytest`, `go test`, `clang++`, `swiftc`, `bash -n`, `metal`) inside `evr-qwen`'s single-pass `~22s` wall clock.
