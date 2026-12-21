# Phase 3B-A Execution Contract: Native MLX `Qwen2ForCausalLM` (`evr-qwen`)

**Status:** Design contract only — native MLX inference is **not** implemented yet (`native_inference: false`).  
**Scope:** Single small text-only MLX architecture (`Qwen2ForCausalLM`) executed natively via `mlx-c` (`libmlxc.dylib`) inside `evrd`, keeping `mlx_provider.py` as the explicit fallback for all other MLX models and architectures.

## Target Model Profile (Verified On-Disk Artifact)

| Field | Value |
| :--- | :--- |
| Model ID | `mlx/evr-qwen` |
| Directory | `/Users/tk/projects/models/evr-qwen` |
| Architecture | `Qwen2ForCausalLM` (`model_type: "qwen2"`) |
| Format | Single-file MLX safetensors (`model.safetensors`, `4,284,346,724` bytes, ~4.0 GB, `__metadata__.format = "mlx"`) |
| Tensor count | `735` tensors |
| Layers (`num_hidden_layers`) | `28` |
| Hidden size (`hidden_size`) | `3584` |
| Intermediate size (`intermediate_size`) | `18944` |
| Attention heads (`num_attention_heads`) | `28` (`head_dim = 128`) |
| KV heads (`num_key_value_heads`) | `4` (GQA ratio `7:1`) |
| Vocabulary size (`vocab_size`) | `152064` |
| Context (`max_position_embeddings`) | `32768` (runtime cap via UMA budget / `EVR_MLX_CTX_SIZE`, default `4096`) |
| RoPE base (`rope_theta`) | `1000000.0` |
| RMSNorm epsilon (`rms_norm_eps`) | `1e-6` |
| Tied embeddings (`tie_word_embeddings`) | `false` (`model.embed_tokens` and `lm_head` are distinct quantized tables) |
| Quantization | Affine 4-bit, `group_size = 64`, `bits = 4`, `mode = "affine"` |
| Special token IDs | `bos_token_id = 151643`, `eos_token_id = [151645, 151643]` (`<|im_end|>`, `<|endoftext|>`) |

## 1. Model Loading Contract

1. **Config parsing & strict validation (`config.json`)**
   - Require `architectures[0] == "Qwen2ForCausalLM"` and `model_type == "qwen2"`.
   - Reject any multimodal keys (`vision_config`, `visual`, `vision_tower`, `mm_projector`, `audio_config`, `image_token_id`).
   - Require `hidden_act == "silu"`, `use_sliding_window == false`, `hidden_size % num_attention_heads == 0`, `num_attention_heads % num_key_value_heads == 0`.
   - Require explicit affine quantization metadata (`bits == 4`, `group_size == 64`, `mode == "affine"`) and verify `hidden_size % group_size == 0` and `intermediate_size % group_size == 0`.
2. **Safetensors validation**
   - Reuse Phase 3A `ValidateSafetensorsFile` (no symlinks, header cap, valid UTF-8/JSON, zero overflow, bounds within `stat.st_size`, non-overlapping byte spans).
   - If `model.safetensors.index.json` is present, verify 1-to-1 consistency with the tensor map.
3. **Exact tensor allowlist (735 tensors total — reject missing or unexpected required tensors)**
   - **Global tensors (7)**:
     - `model.embed_tokens.weight` (`U32`, `[152064, 448]`)
     - `model.embed_tokens.scales` (`BF16`, `[152064, 56]`)
     - `model.embed_tokens.biases` (`BF16`, `[152064, 56]`)
     - `model.norm.weight` (`BF16`, `[3584]`)
     - `lm_head.weight` (`U32`, `[152064, 448]`)
     - `lm_head.scales` (`BF16`, `[152064, 56]`)
     - `lm_head.biases` (`BF16`, `[152064, 56]`)
   - **Per-layer tensors (`i = 0..27`, 26 tensors × 28 = 728)**:
     - `model.layers.{i}.input_layernorm.weight` (`BF16`, `[3584]`)
     - `model.layers.{i}.post_attention_layernorm.weight` (`BF16`, `[3584]`)
     - `model.layers.{i}.self_attn.q_proj.{weight: U32 [3584,448], scales: BF16 [3584,56], biases: BF16 [3584,56], bias: BF16 [3584]}`
     - `model.layers.{i}.self_attn.k_proj.{weight: U32 [512,448], scales: BF16 [512,56], biases: BF16 [512,56], bias: BF16 [512]}`
     - `model.layers.{i}.self_attn.v_proj.{weight: U32 [512,448], scales: BF16 [512,56], biases: BF16 [512,56], bias: BF16 [512]}`
     - `model.layers.{i}.self_attn.o_proj.{weight: U32 [3584,448], scales: BF16 [3584,56], biases: BF16 [3584,56]}`
     - `model.layers.{i}.mlp.gate_proj.{weight: U32 [18944,448], scales: BF16 [18944,56], biases: BF16 [18944,56]}`
     - `model.layers.{i}.mlp.up_proj.{weight: U32 [18944,448], scales: BF16 [18944,56], biases: BF16 [18944,56]}`
     - `model.layers.{i}.mlp.down_proj.{weight: U32 [3584,2368], scales: BF16 [3584,296], biases: BF16 [3584,296]}`
   - Do **not** load arbitrary tensors outside this allowlist.
4. **Weight loading & provenance**
   - Load validated tensors into `mlx_array` handles via `mlx_load_safetensors` (or mmap-backed `mlx_array_new_data`) on the Metal stream only after UMA residency admission succeeds.
   - Install `mlx_set_error_handler` before any `mlx-c` call so load errors return Go errors without aborting `evrd`.
   - Record deterministic `model_sha256` (from `config.json` + safetensors header/file hash) and `tokenizer_sha256` (from `InspectMLXTokenizer`).

## 2. Tokenizer Contract & Path Selection

On-disk inspection of `evr-qwen/tokenizer.json` reveals the exact required Hugging Face pipeline:

- **Normalizer**: `NFC` (`golang.org/x/text/unicode/norm` or Rust `unicode-normalization`).
- **Pre-tokenizer (`Sequence`)**:
  1. `Split` (`behavior: "Isolated"`, `invert: false`) with regex:
     `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
  2. `ByteLevel` (`add_prefix_space: false`, `trim_offsets: true`, `use_regex: false`).
- **Model**: `BPE` (`151,643` vocab entries, `151,387` merge rules).
- **Added / Special tokens**: `22` entries (`<|endoftext|>`, `<|im_start|>`, `<|im_end|>`, etc.), matched with longest-first / exact special-token splitting prior to BPE.
- **Post-processor**: `ByteLevel` (`add_prefix_space: false`, `trim_offsets: false`, `use_regex: false`).
- **Decoder**: `ByteLevel` (`add_prefix_space: true`, `trim_offsets: true`, `use_regex: true`).
- **Chat template**: `chat_template.jinja` (ChatML `<|im_start|>role\ncontent<|im_end|>\n` with `<|im_start|>assistant\n` generation prompt; fail closed on unsupported templates, matching Phase 2 hardening).

### Tokenizer Decision Rule
Notice that the pre-tokenizer regex contains a **negative lookahead** (`\s+(?!\S)`), which Go's standard `regexp` (RE2) does not support.

- **Option A (Preferred only if 100% golden-vector exact):** Pure-Go byte-level BPE + NFC normalizer + explicit hand-coded Qwen2 pre-tokenizer scanner implementing `\s+(?!\S)` and Unicode `\p{L}` / `\p{N}` classes identically to Hugging Face `tokenizers`.
- **Option B (Mandatory fallback if any golden vector diverges):** Statically linked Rust `tokenizers` crate (`libtokenizers_c.a`) behind a 4-function C ABI (`tok_load`, `tok_encode`, `tok_decode`, `tok_free`).

**Gate:** Before writing a single line of transformer generation code, the chosen tokenizer MUST pass **100% bit-exact token ID and decoded-string parity** against Python `transformers.AutoTokenizer.from_pretrained("/Users/tk/projects/models/evr-qwen")` on golden vectors covering:
1. Plain English
2. Unicode (CJK, emoji, combining marks / NFC normalization)
3. Markdown (headings, fenced code blocks, lists)
4. JSON (nested objects, escaped quotes)
5. Rust code
6. Go code
7. Shell commands (pipes, quotes, env vars)
8. Tool-call JSON (`{"name": ..., "arguments": ...}`)
9. Empty input (`""`)
10. Long input (multi-kilobyte prompt near context boundary)
11. Special tokens (`<|im_start|>`, `<|im_end|>`, `<|endoftext|>`)
12. Encode → decode round-trip fidelity (including streaming incremental UTF-8 multi-byte boundary handling)

## 3. Quantized Linear Layers & Embedding Contract

Every quantized projection `W` stores three tensors:
- `weight`: `uint32` packed 4-bit weights (`8` weights per `uint32`), shape `[out_features, in_features / 8]`
- `scales`: `bfloat16`, shape `[out_features, in_features / group_size]` (`group_size = 64`)
- `biases`: `bfloat16`, shape `[out_features, in_features / group_size]` (affine zero-point offset, **not** linear layer bias)

Mapping to `mlx-c`:
- **Linear projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`, `lm_head`)**:
  - Call `mlx_quantized_matmul(x, w.weight, w.scales, w.biases, /*transpose=*/true, /*group_size=*/64, /*bits=*/4, stream)` after verifying `x.shape[-1] == in_features`, `w.weight.shape == [out_features, in_features/8]`, and `w.scales.shape == w.biases.shape == [out_features, in_features/64]`.
  - For `q_proj`, `k_proj`, `v_proj` ONLY, add the separate 1D `BF16` additive bias (`q_proj.bias` `[3584]`, `k_proj.bias` `[512]`, `v_proj.bias` `[512]`) after `mlx_quantized_matmul`.
  - Output dtype: `bfloat16` (matching `scales`/`biases` and `torch_dtype`).
- **Quantized token embeddings (`model.embed_tokens`)**:
  - Gather rows for input token IDs `[B, T]` via `mlx_take` on `weight`, `scales`, `biases` along axis `0`, then call `mlx_dequantize(w_rows, s_rows, b_rows, /*group_size=*/64, /*bits=*/4, stream)` to produce `[B, T, 3584]` in `bfloat16` (never dequantize the full `[152064, 3584]` table).

## 4. Transformer Forward Pass (`Qwen2ForCausalLM`)

For input token IDs `tokens` of shape `[1, T]` at cache offset `pos`:
1. **Embedding**: `h = dequant_embed(tokens)` → `[1, T, 3584]` (`BF16`).
2. **For each layer `i = 0..27`**:
   - **Pre-attention RMSNorm**: `x = rms_norm(h, input_layernorm.weight, eps=1e-6)` (compute variance in `FP32`, cast back to `BF16`).
   - **QKV projections**:
     - `q = qmm(x, q_proj) + q_proj.bias` → reshape `[1, T, 28, 128]` → transpose `[1, 28, T, 128]`
     - `k = qmm(x, k_proj) + k_proj.bias` → reshape `[1, T, 4, 128]` → transpose `[1, 4, T, 128]`
     - `v = qmm(x, v_proj) + v_proj.bias` → reshape `[1, T, 4, 128]` → transpose `[1, 4, T, 128]`
   - **RoPE**: Apply NeoX-style rotary embeddings (`traditional = false`, `dims = 128`, `base = 1000000.0`, `offset = pos`) to `q` and `k` via `mlx_fast_rope`.
   - **KV Cache update**: Append `k, v` at slice `[:, :, pos:pos+T, :]` of layer `i`'s cache.
   - **GQA Scaled Dot-Product Attention**:
     - `scale = 1.0 / sqrt(128.0)`
     - Causal mask for prefill (`T > 1`), no mask needed for single-token decode (`T == 1`).
     - Use `mlx_fast_scaled_dot_product_attention(q, k_cache, v_cache, scale, mask, stream)` (handles `28:4` GQA natively in MLX).
   - **Output projection + residual**: transpose `[1, T, 28, 128]` → reshape `[1, T, 3584]` → `h = h + qmm(attn_out, o_proj)`.
   - **Pre-MLP RMSNorm**: `x = rms_norm(h, post_attention_layernorm.weight, eps=1e-6)`.
   - **SwiGLU MLP + residual**:
     - `gate = qmm(x, gate_proj)` (`[1, T, 18944]`)
     - `up = qmm(x, up_proj)` (`[1, T, 18944]`)
     - `mlp_out = qmm(silu(gate) * up, down_proj)` (`[1, T, 3584]`)
     - `h = h + mlp_out`
3. **Final RMSNorm**: `h = rms_norm(h[:, -1:, :], model.norm.weight, eps=1e-6)` (only last token needed for next-token logits).
4. **LM Head**: `logits = qmm(h, lm_head)` → `[1, 1, 152064]` (`BF16` → cast `FP32` for sampling).
5. **Sampling**: Repetition penalty (window 64), greedy when `temperature <= 0`, otherwise top-k → top-p → temperature softmax → categorical draw; check `eos_token_id` (`151645`, `151643`) and stop strings.

## 5. KV Cache Contract

| Property | Specification |
| :--- | :--- |
| Shape per layer (K and V each) | `[1, 4, capacity, 128]` |
| Layer count | `28` |
| Attention / KV heads / head dim | `28` / `4` / `128` |
| Dtype | `bfloat16` (2 bytes/elem) |
| Memory per 1024 tokens | `2 * 28 * 4 * 128 * 2 * 1024 = 56 MiB` (`224 MiB` at `4096` ctx) |
| Maximum context | `min(config.max_position_embeddings, EVR_MLX_CTX_SIZE)` (default `4096`, hard cap `32768`) |
| Allocation strategy | Step-allocated in `256`-token chunks (pre-allocated slice growth) up to `max_ctx` to avoid O(T²) reallocs and idle-memory bloat |
| Ownership & isolation | Strictly per-request / per-session; **never** shared across unrelated sessions |
| Eviction & reset | Freed immediately on request completion, cancellation, or `Unload()`; reset zeroes `offset = 0` and releases Metal buffers via `mlx_array_free` + `mlx_metal_clear_cache()` |
| Snapshot / Restore | Phase 3B-A snapshots metadata (`model_id`, `sha256`, `loaded`, `memory_mb`, `n_ctx`); raw KV tensor serialization is out of scope for 3B-A |

## 6. `evrd` Backend Interface Contract

`MLXBackend` will satisfy `BackendEngine`, `StreamingBackend`, `SamplingBackend`, `CapabilityProvider`, and `CompatibilityProvider`:

- `Load(ctx context.Context) error` — UMA admission via `ProviderRegistry.AdmitResident`, load validated tensors + tokenizer, fail closed on any contract mismatch.
- `GenerateChatStream(ctx, messages, opts, tools, onChunk) (ChatResult, error)` — emit `StreamChunk{Role, DeltaContent, ToolCalls, Done, FinishReason}` with real `TTFTMS`, `ITLMS`, `PromptTokens`, `CompletionTokens`; check `ctx.Err()` before every decode step.
- `Cancel` — driven by `ctx.Done()`, interrupting decode cleanly between steps and freeing per-request KV arrays.
- `Snapshot() ([]byte, error)` / `Restore([]byte) error` — metadata snapshot/restore matching `GGUFBackend`.
- `Unload() error` — free all 735 weight `mlx_array` handles, clear MLX Metal cache, and release the UMA residency slot.
- `IsLoaded() bool` — reports whether weights are resident in Metal/UMA.
- `Metrics` / `Capabilities` — preserve `native_inference: false` in `/v1/models` until every Section 7 acceptance test passes.

## 7. Phase 3B-A Acceptance Gate

`native_inference` stays `false` until **all 14 checks** pass on `mlx/evr-qwen`:

1. Conservative model discovery via `ScanMLXModelRoot`
2. Safetensors validation (all 735 tensors matched against allowlist, shapes, dtypes)
3. Tokenizer golden-vector suite: 100% exact parity against Python `transformers` across all 12 categories
4. Native load via `mlx-c` under UMA residency admission
5. One-prompt deterministic (`temperature=0`) token generation
6. SSE streaming via `POST /v1/chat/completions` (`text/event-stream`, chunked deltas, final `finish_reason`, `data: [DONE]`)
7. Telemetry JSONL recording non-zero native `ttft_ms` and `itl_ms`
8. Stop-token handling (`151645`, `151643`, `<|im_end|>`)
9. Mid-stream cancellation (`ctx.Cancel`) without crash or Metal leak
10. Clean `Unload()` releasing Metal buffers and UMA slot
11. Clean `Reload()` followed by a second successful generation
12. UMA residency admission rejection when budget is exceeded (`NonFallbackError`)
13. Zero Python process startup during the native path
14. Parity comparison against `mlx_provider.py` on the same greedy (`temperature=0`) prompt (matching coherent output and expected token trajectory)
