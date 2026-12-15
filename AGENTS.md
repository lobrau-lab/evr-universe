# EVR-Universe Agent Handoff & Architecture State (Antigravity / OpenCode / Nova-Claw)

Last updated: 2026-12-15

## 1. Strategic Direction: `evr-qwen` Benchmark vs. From-Nothing EVR

- **`evr-qwen` is the interim workhorse and active benchmark** — a 4-bit MLX build of official `Qwen/Qwen2.5-Coder-7B-Instruct` served through `evrd` (`server/adapters/mlx_provider.py`), with hardened, better-than-default accompanying files:
  - `config.json`: preserves both `"quantization"` and `"quantization_config"` (`group_size: 64`, `bits: 4`, `mode: "affine"`, no extraneous `quant_method`) for `mlx-lm` compatibility, plus clean grouping and `"sliding_window": null` (`use_sliding_window: false`).
  - `tokenizer_config.json`: preserves `"tool_parser_type": "json_tools"` and `"backend": "tokenizers"` for native `<tool_call>` parsing while removing noisy runtime-only flags (`is_local`, `local_files_only`).
  - `generation_config.json`: lowers `repetition_penalty` from `1.1` to `1.05` (less distortion on code/JSON syntax). Note: `mlx-lm` does not auto-apply `generation_config.json`; pass deterministic overrides (`temp=0`, `repetition_penalty=1.0`) explicitly at judge/extraction/JSON call sites.
  - `chat_template.jinja`: null-safe `content` and `tool_calls` (`| default([], true)`), deduplicated system header, and `is string` guard on `tc.arguments` so OpenAI-format serialized JSON arguments are never double-encoded.
- **Continue building and improving the from-nothing EVR models (`evr-v3` Gated DeltaNet and future native EVR architectures)** — weights, corpora, evaluation harness, and accompanying config/tokenizer/template files — until native EVR outperforms `evr-qwen` on real coding, tool-calling, and reasoning benchmarks.
- **Active Phase 1 Architecture & Kill-Gate Blueprint:** See [tasks/metalforge_blueprint.md](tasks/metalforge_blueprint.md) for the `MetalForge-354M-PLE2B` spec (354M active / 2.0B RAM-resident Per-Layer N-gram PLE / 75% Gated DeltaNet + 25% Full GQA `head_dim=128` / 32,768 pruned Qwen BPE / Soft-MTP `K=3`) and the 14-day falsifiable Phase 1 kill gates before any multi-week training run.

## 2. Cleaned-Up `/Users/tk/projects/models/` Inventory

Loose EVR files were grouped into versioned directories so `discover_providers.py`, `evrd`, `Nova-Claw`, and training scripts stay clean:

| Path | Contents | Purpose |
| --- | --- | --- |
| `models/evr-qwen/` | 4-bit MLX `Qwen2.5-Coder-7B-Instruct` + hardened configs & `chat_template.jinja` | Interim daily driver & performance benchmark (`evrd` ID: `evr-qwen`) |
| `models/evr-v3/evr-v3-200m-code/` | `.evrbin`, `.npz`, `.best.npz`, `.opt.npz`, `.meta.json`, `.metrics.jsonl`, `.tokenizer.json`, step checkpoints | Base from-nothing EVRv3 200M Gated DeltaNet (`evrd` ID: `evr/evr-v3-200m-code` / `evr-local`) |
| `models/evr-v3/evr-v3-200m-code-sys/` | Same bundle for systems/code/tools specialist | EVRv3 specialist (`evrd` ID: `evr/evr-v3-200m-code-sys`) |
| `models/evr-v3/evr-v3-200m-code-apple-vr/` | Same bundle for Swift/Metal/C#/UdonSharp specialist | EVRv3 specialist (`evrd` ID: `evr/evr-v3-200m-code-apple-vr`) |
| `models/evr-v3/evr-v3-200m-creative-music/` | Same bundle for creative writing/music specialist | EVRv3 specialist (`evrd` ID: `evr/evr-v3-200m-creative-music`) |
| `models/evr-v3/evr-v3-200m-chat-culture/` | Same bundle for chat/culture specialist | EVRv3 specialist (`evrd` ID: `evr/evr-v3-200m-chat-culture`) |
| `models/evr-v2/` | `evr-model-a-chat.{evrbin,tokenizer.json}`, `evr-model-b-code.{evrbin,tokenizer.json}` | Legacy Stage-5 int8 EVR v2 A/B binaries (~13.6 GB each; wired under `evr/auto`) |
| `models/corpora/` | `base_1_0/` + `corpus.{code-sys,code-apple-vr,creative-music,chat-culture}.jsonl` | Active training corpora for from-nothing EVR & specialists |
| `models/evals/` | `eval_baseline_v3_200m.json` | Saved benchmark snapshots |
| `models/quarantine/` | `corpus.code-sys.quarantined.jsonl`, `corpus.code-apple-vr.quarantined.jsonl` | Quarantined / contaminated records kept out of active training |
| `models/Qwen--Qwen2.5-Coder-7B-Instruct-mlx-4bit/` | Stock 4-bit MLX Qwen2.5-Coder-7B-Instruct | Unmodified baseline reference for diffing against `evr-qwen` |
| `models/Qwen--Qwen2.5-Coder-7B-Instruct-mlx-8bit/` | Stock 8-bit MLX Qwen2.5-Coder-7B-Instruct | Higher-precision local reference / teacher |
| `models/gemma3/` & `models/llamacpp--gemma-3-12b-it-qat-Q4_0/` | Gemma 3 12B QAT GGUF, mmproj, Jinja templates | `llama.cpp` provider (`llamacpp/gemma-3-12b-it-qat-Q4_0`) |
| Symlinks (`lmstudio-community--*`, `prism-ml--*`, `zecanard--*`) | Links to `~/.lmstudio/models` and `~/.omlx/models` | External MLX models kept outside the repo |

## 3. Universal Server (`evrd`) & Nova-Claw Readiness

- `evr-universe/server/server` binary is built and `providers.json` is synchronized with the new paths (`evr-qwen`, all 5 `evr-v3/*` models, `evr/auto`, Qwen 4/8-bit, and Gemma 3 GGUF).
- `evr-universe/evr/specialists.py` writes and reads specialist weights under `models/evr-v3/<specialist>/`.
- `Nova-Claw/scripts/universal` and `Nova-Claw/scripts/claw` resolve native `evr-local` from `models/evr-v3/evr-v3-200m-code/evr-v3-200m-code.evrbin` (fallback `models/evr-v2/evr-model-b-code.evrbin`).
- `Nova-Claw/config.py` registers `evr-qwen` in `MODEL_CATALOG` and `is_evr_model_id()`.

## 4. Hugging Face Disaster-Recovery Backup

Back up `evr-qwen`, `evr-v3`, `evr-v2`, `corpora`, and `evals` to a private Hugging Face repo so a hard-drive wipe never loses progress:

```bash
/Users/tk/projects/Nova-Claw/venv/bin/hf auth login
/Users/tk/projects/Nova-Claw/venv/bin/python /Users/tk/projects/evr-universe/scripts/backup_to_hf.py \
  --repo-id <your-hf-username>/evr-universe-backup --private
```

Use `--dry-run` to preview files first, `--only evr-qwen evr-v3 corpora evals` to skip the 27 GB `evr-v2` binaries, or `--include-optimizer` to include `.opt.npz` Adam/Muon states.
