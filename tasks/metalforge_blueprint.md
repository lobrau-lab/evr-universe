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

1. **Stage 0 (~9d):** Offline prefill-only top-32 logit scoring (`1.0B` high-density 5-language code + cAST + WRAP tokens via local 4-bit MoE teacher) + `10M–12M` execution-verified multi-turn repair & tool traces.
2. **Stage 1 (~22d):** Distilled pretraining + 8K cAST-grounded annealing (`~4.1B–5.3B` tokens, Soft-MTP `K=3` + Top-32 KL decaying `0.7 -> 0.2`).
3. **Stage 2 (~3d):** Verified multi-turn compiler-error repair SFT (`OpenCodeInterpreter` format) + `Semi-OPD` on student failure rollouts.
4. **Stage 3 (~6d) + Stage 4 (~1.5d):** Entropy-preserving RLVR (`Dr. GRPO + AVSPO + FRACT` selective KL, `MURPHY` multi-turn credit, `Tool-R0` self-play, `Delta_rob < 5%`) strictly after `>= 20–25%` base `pass@1`, followed by `Self-OPD W4A16 QAT` (`~1.47 GB` binary).

---

## 4. Phase 1 Falsifiable 14-Day Kill-Gate Sequence

| Window | Experiment | Pass Gate | Kill / Pivot Action |
| --- | --- | --- | --- |
| **Days 1–3** | Blind baseline + thermal floor on `evr-qwen` (4-bit MLX) across strict JSON tool calls, AST repo repair, and 5-language systems tasks, plus sustained M5 BF16 thermal check. | Reproducible equal-wall-clock (`~22s/task`) scoreboard saved in `models/evals/` + measured sustained M5 BF16 TFLOPS floor. | Recalibrate 30-day token budget to actual fanless sustained throughput, not peak burst. |
| **Days 4–7** | Kernel & HFU unlock (`150M` pilot): fused chunked CE+KL loss (no `[B, L, V]` FP32 logits) + custom Metal chunk-wise GDN VJP vs. stock MLX fused GQA SDPA. | `>= 38%` HFU (`>= 5.85` raw TFLOPS; `>= 5,500 tok/s` at `150M`) and GDN VJP `<= 1.35x` stock GQA step time. | If GDN VJP misses `<= 1.35x`, drop DeltaNet and pivot immediately to `100% GQA (hd=128) + SWA + 2B N-gram PLE`. |
| **Days 8–14** | PLE + distillation ablation (`150M` Dense vs. `150M + 500M PLE + Top-32 KL` on `1.5B` tokens or scaled pilot). | PLE + distill beats Dense by `>= 0.08` val loss (`>= 0.04` for PLE alone) with zero NaN/OOM under `26.75 GB`. | If PLE misses `>= 0.04` at matched wall time, drop PLE and pivot to fine-grained sparse MoE (`HobbyLM` style). |

---

## 5. Backbone-Independent Inference-Side Wins

Regardless of any architecture pivot in Phase 1, the following execution harness compounds on top of whichever compact model wins:
- `fusion-mlx[llguidance]` on **JSON tool envelopes and patch headers only** (never raw Python/C++ code bodies per IJCAI 2026 StructureBench).
- Tree-sitter `cAST` + SQLite `Codebase-Memory` symbol graph (`<= 1,500` tokens of exact signatures/callers).
- Parallel `Best-of-8` + trained 3-turn compiler/test repair (`pytest`, `go test`, `clang++`, `swiftc`, `bash -n`, `metal`) inside `evr-qwen`'s single-pass `~22s` wall clock.
