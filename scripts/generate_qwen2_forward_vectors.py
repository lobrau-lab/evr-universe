#!/usr/bin/env python3
"""
Offline Python reference forward-pass generator for evr-qwen (Qwen2ForCausalLM,
4-bit affine, group_size=64).

Produces server/testdata/qwen2_forward_golden_v1.json comparing:
  - Quantized embedding output
  - Layer 0 transformer output
  - Final RMSNorm hidden state
  - Final-token logits, top-5 token IDs/logits, and argmax next-token ID
  - Incremental 1-token KV-cache decode step (offset = len(prefill))

Backends:
  --backend auto  (uses mlx_lm on Metal when available, else exact numpy CPU ref)
  --backend mlx   (requires Metal / mlx_lm)
  --backend numpy (pure numpy + safetensors exact 4-bit affine Qwen2 reference)
"""

import argparse
import hashlib
import json
import math
import os
import struct
import sys

import numpy as np


MODEL_DIR_DEFAULT = "/Users/tk/projects/models/evr-qwen"
OUT_DEFAULT = "/Users/tk/projects/evr-universe/server/testdata/qwen2_forward_golden_v1.json"


def sha256_hex(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def read_safetensors_header_sha(weights_path: str) -> str:
    with open(weights_path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = f.read(hdr_len)
    return sha256_hex(hdr)


def bf16_bytes_to_f32(raw_u16: np.ndarray) -> np.ndarray:
    u32 = raw_u16.astype(np.uint32) << 16
    return u32.view(np.float32)


def round_to_bf16_f32(x: np.ndarray) -> np.ndarray:
    """Round float32 array to BF16 precision (round-to-nearest-even) and back to float32."""
    x32 = np.asarray(x, dtype=np.float32)
    u32 = x32.view(np.uint32)
    rounding_bias = ((u32 >> 16) & 1) + np.uint32(0x7FFF)
    bf16_u32 = (u32 + rounding_bias) & np.uint32(0xFFFF0000)
    return bf16_u32.view(np.float32)


def dequantize_affine_4bit(w_u32: np.ndarray, scales: np.ndarray, biases: np.ndarray, group_size: int = 64) -> np.ndarray:
    """Exact MLX affine 4-bit dequantization: w_f32 = q * scale + bias."""
    out_dim, packed_in = w_u32.shape
    # Unpack 8 x 4-bit unsigned nibbles per uint32 (little-endian nibble order)
    shifts = np.arange(0, 32, 4, dtype=np.uint32)
    unpacked = ((w_u32[..., None] >> shifts) & np.uint32(0xF)).reshape(out_dim, packed_in * 8).astype(np.float32)
    n_groups = scales.shape[1]
    unpacked = unpacked.reshape(out_dim, n_groups, group_size)
    deq = unpacked * scales[:, :, None] + biases[:, :, None]
    return deq.reshape(out_dim, packed_in * 8)


def rms_norm(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    x32 = x.astype(np.float32)
    rms = np.sqrt(np.mean(x32 * x32, axis=-1, keepdims=True) + eps)
    return round_to_bf16_f32((x32 / rms) * weight.astype(np.float32))


def apply_rope(x: np.ndarray, offset: int, theta: float) -> np.ndarray:
    """Non-traditional (NeoX / split-half) RoPE matching mlx.fast.rope(..., traditional=False)."""
    # x shape: [1, heads, L, head_dim]
    _, _, seq_len, head_dim = x.shape
    half = head_dim // 2
    inv_freq = 1.0 / (theta ** (np.arange(0, half, dtype=np.float32) * 2.0 / head_dim))
    positions = np.arange(offset, offset + seq_len, dtype=np.float32)
    freqs = np.outer(positions, inv_freq)  # [L, half]
    cos = np.cos(freqs)[None, None, :, :]
    sin = np.sin(freqs)[None, None, :, :]
    x32 = x.astype(np.float32)
    x1 = x32[..., :half]
    x2 = x32[..., half:]
    y1 = x1 * cos - x2 * sin
    y2 = x1 * sin + x2 * cos
    return round_to_bf16_f32(np.concatenate([y1, y2], axis=-1))


def load_sf_tensor_f32(sf_file, hdr, data_offset, name):
    info = hdr[name]
    dtype = info["dtype"]
    shape = info["shape"]
    start, end = info["data_offsets"]
    sf_file.seek(data_offset + start)
    raw = sf_file.read(end - start)
    if dtype == "U32":
        return np.frombuffer(raw, dtype=np.uint32).reshape(shape)
    if dtype == "BF16":
        u16 = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
        return bf16_bytes_to_f32(u16)
    raise ValueError(f"Unsupported dtype {dtype} for {name}")


def run_numpy_reference(model_dir: str, cfg: dict, prefill_ids: list[int]):
    weights_path = os.path.join(model_dir, "model.safetensors")
    with open(weights_path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        data_offset = 8 + hdr_len

        h_size = cfg["hidden_size"]
        n_layers = cfg["num_hidden_layers"]
        n_heads = cfg["num_attention_heads"]
        n_kv = cfg["num_key_value_heads"]
        head_dim = h_size // n_heads
        eps = float(cfg["rms_norm_eps"])
        theta = float(cfg["rope_theta"])
        gs = int(cfg["quantization"]["group_size"])
        n_rep = n_heads // n_kv

        def qlinear(x, prefix, has_bias=False):
            w = load_sf_tensor_f32(f, hdr, data_offset, f"{prefix}.weight")
            sc = load_sf_tensor_f32(f, hdr, data_offset, f"{prefix}.scales")
            bi = load_sf_tensor_f32(f, hdr, data_offset, f"{prefix}.biases")
            wf = dequantize_affine_4bit(w, sc, bi, gs)
            y = x.astype(np.float32) @ wf.T
            if has_bias:
                b = load_sf_tensor_f32(f, hdr, data_offset, f"{prefix}.bias")
                y = y + b
            return round_to_bf16_f32(y)

        def embed_lookup(ids):
            w = load_sf_tensor_f32(f, hdr, data_offset, "model.embed_tokens.weight")[ids]
            sc = load_sf_tensor_f32(f, hdr, data_offset, "model.embed_tokens.scales")[ids]
            bi = load_sf_tensor_f32(f, hdr, data_offset, "model.embed_tokens.biases")[ids]
            emb = dequantize_affine_4bit(w, sc, bi, gs)
            return round_to_bf16_f32(emb[None, :, :])

        kv_k = [None] * n_layers
        kv_v = [None] * n_layers

        def forward(ids, offset, capture_intermediates=False):
            seq_len = len(ids)
            h = embed_lookup(ids)
            emb_last = h[0, -1].astype(np.float32).copy() if capture_intermediates else None
            layer0_last = None

            for li in range(n_layers):
                p = f"model.layers.{li}"
                in_norm_w = load_sf_tensor_f32(f, hdr, data_offset, f"{p}.input_layernorm.weight")
                xn = rms_norm(h, in_norm_w, eps)

                q = qlinear(xn, f"{p}.self_attn.q_proj", has_bias=True)
                k = qlinear(xn, f"{p}.self_attn.k_proj", has_bias=True)
                v = qlinear(xn, f"{p}.self_attn.v_proj", has_bias=True)

                q = q.reshape(1, seq_len, n_heads, head_dim).transpose(0, 2, 1, 3)
                k = k.reshape(1, seq_len, n_kv, head_dim).transpose(0, 2, 1, 3)
                v = v.reshape(1, seq_len, n_kv, head_dim).transpose(0, 2, 1, 3)

                q = apply_rope(q, offset, theta)
                k = apply_rope(k, offset, theta)

                if kv_k[li] is None:
                    kv_k[li] = k
                    kv_v[li] = v
                else:
                    kv_k[li] = np.concatenate([kv_k[li], k], axis=2)
                    kv_v[li] = np.concatenate([kv_v[li], v], axis=2)

                k_rep = np.repeat(kv_k[li], n_rep, axis=1).astype(np.float32)
                v_rep = np.repeat(kv_v[li], n_rep, axis=1).astype(np.float32)

                scores = np.matmul(q.astype(np.float32), k_rep.transpose(0, 1, 3, 2)) / math.sqrt(head_dim)
                total_len = kv_k[li].shape[2]
                if seq_len > 1:
                    # Causal mask for prefill
                    mask = np.triu(np.full((seq_len, total_len), -1e9, dtype=np.float32), k=offset + 1)
                    scores = scores + mask[None, None, :, :]

                scores = scores - np.max(scores, axis=-1, keepdims=True)
                probs = np.exp(scores)
                probs = probs / np.sum(probs, axis=-1, keepdims=True)
                attn = round_to_bf16_f32(np.matmul(probs, v_rep))
                attn = attn.transpose(0, 2, 1, 3).reshape(1, seq_len, h_size)

                o = qlinear(attn, f"{p}.self_attn.o_proj", has_bias=False)
                h = round_to_bf16_f32(h.astype(np.float32) + o.astype(np.float32))

                post_norm_w = load_sf_tensor_f32(f, hdr, data_offset, f"{p}.post_attention_layernorm.weight")
                mn = rms_norm(h, post_norm_w, eps)
                gate = qlinear(mn, f"{p}.mlp.gate_proj", has_bias=False).astype(np.float32)
                up = qlinear(mn, f"{p}.mlp.up_proj", has_bias=False).astype(np.float32)
                silu = gate / (1.0 + np.exp(-gate))
                swiglu = round_to_bf16_f32(silu * up)
                mlp_out = qlinear(swiglu, f"{p}.mlp.down_proj", has_bias=False)
                h = round_to_bf16_f32(h.astype(np.float32) + mlp_out.astype(np.float32))

                if li == 0 and capture_intermediates:
                    layer0_last = h[0, -1].astype(np.float32).copy()

            final_norm_w = load_sf_tensor_f32(f, hdr, data_offset, "model.norm.weight")
            h_norm = rms_norm(h, final_norm_w, eps)
            final_last = h_norm[0, -1].astype(np.float32).copy() if capture_intermediates else None

            last_slice = h_norm[:, -1:, :]
            logits = qlinear(last_slice, "lm_head", has_bias=False)[0, 0].astype(np.float32)
            return emb_last, layer0_last, final_last, logits

        emb0, l0, fh0, logits0 = forward(prefill_ids, offset=0, capture_intermediates=True)
        next_tok_0 = int(np.argmax(logits0))

        _, _, _, logits1 = forward([next_tok_0], offset=len(prefill_ids), capture_intermediates=False)
        next_tok_1 = int(np.argmax(logits1))

        return (emb0, l0, fh0, logits0, next_tok_0), (logits1, next_tok_1)


def run_mlx_reference(model_dir: str, prefill_ids: list[int]):
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.models.cache import make_prompt_cache

    model, _ = load(model_dir)
    cache = make_prompt_cache(model)

    x_ids = mx.array([prefill_ids], dtype=mx.int32)
    h = model.model.embed_tokens(x_ids)
    mx.eval(h)
    emb_last = np.array(h[0, -1].astype(mx.float32))

    layer0_last = None
    mask = "causal" if len(prefill_ids) > 1 else None
    for i, (layer, c) in enumerate(zip(model.model.layers, cache)):
        h = layer(h, mask=mask, cache=c)
        if i == 0:
            mx.eval(h)
            layer0_last = np.array(h[0, -1].astype(mx.float32))

    h = model.model.norm(h)
    mx.eval(h)
    final_last = np.array(h[0, -1].astype(mx.float32))

    logits = model.lm_head(h[:, -1:, :])
    mx.eval(logits)
    logits0 = np.array(logits[0, 0].astype(mx.float32))
    next_tok_0 = int(np.argmax(logits0))

    # Incremental decode step 1 with KV cache
    x_next = mx.array([[next_tok_0]], dtype=mx.int32)
    logits_step1 = model(x_next, cache=cache)
    mx.eval(logits_step1)
    logits1 = np.array(logits_step1[0, 0].astype(mx.float32))
    next_tok_1 = int(np.argmax(logits1))

    return (emb_last, layer0_last, final_last, logits0, next_tok_0), (logits1, next_tok_1)


def summarize_logits(logits: np.ndarray, tokenizer):
    top5_idx = np.argsort(logits)[-5:][::-1]
    next_id = int(top5_idx[0])
    return {
        "next_token_id": next_id,
        "next_token_text": tokenizer.decode([next_id], skip_special_tokens=False),
        "top5_token_ids": [int(i) for i in top5_idx],
        "top5_logits": [float(logits[i]) for i in top5_idx],
        "logits_first_64": [float(v) for v in logits[:64]],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=MODEL_DIR_DEFAULT)
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--backend", choices=["auto", "mlx", "numpy"], default="auto")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    with open(os.path.join(args.model_dir, "config.json"), "rb") as f:
        cfg_bytes = f.read()
    cfg = json.loads(cfg_bytes.decode("utf-8"))

    messages = [{"role": "user", "content": "Write a Python add function."}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    prefill_ids = tokenizer.encode(prompt, add_special_tokens=False)

    backend_used = args.backend
    if args.backend in ("auto", "mlx"):
        try:
            res0, res1 = run_mlx_reference(args.model_dir, prefill_ids)
            backend_used = "mlx-lm-metal"
        except Exception as e:
            if args.backend == "mlx":
                raise
            print(f"mlx_lm unavailable ({e}); falling back to exact numpy CPU reference", file=sys.stderr)
            res0, res1 = run_numpy_reference(args.model_dir, cfg, prefill_ids)
            backend_used = "numpy-bf16-affine-ref"
    else:
        res0, res1 = run_numpy_reference(args.model_dir, cfg, prefill_ids)
        backend_used = "numpy-bf16-affine-ref"

    emb0, l0, fh0, logits0, next_tok_0 = res0
    logits1, next_tok_1 = res1

    # Read tokenizer hash from golden v1 tokenizer fixture if present
    tok_hash = ""
    tok_fixture = os.path.join(os.path.dirname(args.out), "qwen2_tokenizer_golden_v1.json")
    if os.path.exists(tok_fixture):
        with open(tok_fixture) as f:
            tok_hash = json.load(f).get("combined_tokenizer_hash", "")

    payload = {
        "schema_version": "qwen2-forward-golden-v1",
        "model_dir": args.model_dir,
        "oracle_backend": backend_used,
        "config_sha256": sha256_hex(cfg_bytes),
        "weights_header_sha256": read_safetensors_header_sha(os.path.join(args.model_dir, "model.safetensors")),
        "tokenizer_hash": tok_hash,
        "prompt": prompt,
        "prefill": {
            "token_ids": prefill_ids,
            "offset": 0,
            "embedding_first_64": [float(v) for v in emb0[:64]],
            "embedding_l2_norm": float(np.linalg.norm(emb0)),
            "layer0_first_64": [float(v) for v in l0[:64]],
            "layer0_l2_norm": float(np.linalg.norm(l0)),
            "final_hidden_first_64": [float(v) for v in fh0[:64]],
            "final_hidden_l2_norm": float(np.linalg.norm(fh0)),
            **summarize_logits(logits0, tokenizer),
        },
        "decode_step1": {
            "token_ids": [next_tok_0],
            "offset": len(prefill_ids),
            **summarize_logits(logits1, tokenizer),
        },
    }

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(payload, f, indent=2)

    print(f"Wrote {args.out} using {backend_used}")
    print(f"  prefill tokens ({len(prefill_ids)}): next_token_id={next_tok_0} ({payload['prefill']['next_token_text']!r}), top5={payload['prefill']['top5_token_ids']}")
    print(f"  decode step 1 (offset={len(prefill_ids)}): next_token_id={next_tok_1} ({payload['decode_step1']['next_token_text']!r}), top5={payload['decode_step1']['top5_token_ids']}")


if __name__ == "__main__":
    main()
