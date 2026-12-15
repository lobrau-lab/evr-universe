#!/usr/bin/env python3
"""MetalForge Phase 1 prototype: fused chunked CE+KL, Soft-MTP, N-gram PLE, and 75/25 Hybrid GDN+GQA.

Includes the Phase 1 Days 4-7 kill-gate benchmark comparing:
  - 150M 100% Full GQA (head_dim=128, QK-Norm, RoPE, fused MLX SDPA)
  - 150M 75/25 Hybrid Gated DeltaNet + Full GQA
  - 150M + 500M RAM-resident Per-Layer N-gram PLE
"""
from __future__ import annotations

import argparse
import math
import time
from typing import Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map


METALFORGE_PROFILES = {
    "150m-pilot": {
        "vocab_size": 32768,
        "hidden_size": 768,
        "n_layers": 16,
        "n_q_heads": 6,
        "n_kv_heads": 2,
        "head_dim": 128,
        "ffn_hidden_size": 2048,
    },
    "354m-ple2b": {
        "vocab_size": 32768,
        "hidden_size": 1024,
        "n_layers": 24,
        "n_q_heads": 8,
        "n_kv_heads": 2,
        "head_dim": 128,
        "ffn_hidden_size": 2816,
    },
}


def rms_norm(x: mx.array, eps: float = 1e-6) -> mx.array:
    x_f32 = x.astype(mx.float32)
    inv = mx.rsqrt(mx.mean(x_f32 * x_f32, axis=-1, keepdims=True) + eps)
    return (x_f32 * inv).astype(x.dtype)


class RMSNormWeight(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = mx.ones((dim,), dtype=mx.float32)
        self.eps = eps

    def __call__(self, x: mx.array) -> mx.array:
        x_f32 = x.astype(mx.float32)
        inv = mx.rsqrt(mx.mean(x_f32 * x_f32, axis=-1, keepdims=True) + self.eps)
        return ((x_f32 * inv) * self.weight).astype(x.dtype)


class SwiGLUMLP(nn.Module):
    """Fused Gate+Up wide projection for M5 NAX tile utilization."""

    def __init__(self, hidden_size: int, ffn_hidden_size: int):
        super().__init__()
        self.gate_up = nn.Linear(hidden_size, 2 * ffn_hidden_size, bias=False)
        self.down = nn.Linear(ffn_hidden_size, hidden_size, bias=False)
        self.ffn_hidden_size = ffn_hidden_size

    def __call__(self, x: mx.array) -> mx.array:
        gu = self.gate_up(x)
        gate = gu[..., : self.ffn_hidden_size]
        up = gu[..., self.ffn_hidden_size :]
        return self.down(nn.silu(gate) * up)


class GQAAttentionLayer(nn.Module):
    """Full GQA with head_dim=128 (triggers MLX fused SDPA), QK-Norm, and RoPE."""

    def __init__(self, hidden_size: int, n_q_heads: int, n_kv_heads: int, head_dim: int, ffn_hidden_size: int):
        super().__init__()
        self.n_q_heads = n_q_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.q_dim = n_q_heads * head_dim
        self.kv_dim = n_kv_heads * head_dim
        self.scale = head_dim ** -0.5

        self.norm1 = RMSNormWeight(hidden_size)
        self.qkv = nn.Linear(hidden_size, self.q_dim + 2 * self.kv_dim, bias=False)
        self.q_norm = RMSNormWeight(head_dim)
        self.k_norm = RMSNormWeight(head_dim)
        self.rope = nn.RoPE(head_dim, traditional=False, base=1_000_000.0)
        self.o_proj = nn.Linear(self.q_dim, hidden_size, bias=False)
        self.norm2 = RMSNormWeight(hidden_size)
        self.mlp = SwiGLUMLP(hidden_size, ffn_hidden_size)

    def __call__(self, x: mx.array) -> mx.array:
        B, T, _ = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h)
        q = qkv[..., : self.q_dim].reshape(B, T, self.n_q_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = qkv[..., self.q_dim : self.q_dim + self.kv_dim].reshape(B, T, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = qkv[..., self.q_dim + self.kv_dim :].reshape(B, T, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)

        q = self.rope(self.q_norm(q))
        k = self.rope(self.k_norm(k))
        attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask="causal")
        attn = attn.transpose(0, 2, 1, 3).reshape(B, T, self.q_dim)
        x = x + self.o_proj(attn)
        x = x + self.mlp(self.norm2(x))
        return x


class ChunkwiseGDNLayer(nn.Module):
    """Chunk-wise parallel Gated DeltaNet layer (64-token BF16 NAX chunks) with QK-Norm & short causal Conv1d."""

    def __init__(self, hidden_size: int, n_heads: int, head_dim: int, ffn_hidden_size: int, chunk_size: int = 64):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.chunk_size = chunk_size
        self.norm1 = RMSNormWeight(hidden_size)
        # Wide fused projection: q, k, v, gate_out + scalar alpha/beta per head
        self.qkvg = nn.Linear(hidden_size, 4 * hidden_size, bias=False)
        self.ab_proj = nn.Linear(hidden_size, 2 * n_heads, bias=True)
        self.conv_w = mx.ones((4, hidden_size), dtype=mx.float32) * 0.25
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.norm2 = RMSNormWeight(hidden_size)
        self.mlp = SwiGLUMLP(hidden_size, ffn_hidden_size)

    def _short_conv(self, x: mx.array) -> mx.array:
        # Causal depthwise conv k=4
        B, T, D = x.shape
        pad = mx.zeros((B, 3, D), dtype=x.dtype)
        xp = mx.concatenate([pad, x], axis=1)
        w = self.conv_w.astype(x.dtype)
        return (
            xp[:, 0:T, :] * w[0]
            + xp[:, 1 : T + 1, :] * w[1]
            + xp[:, 2 : T + 2, :] * w[2]
            + xp[:, 3 : T + 3, :] * w[3]
        )

    def __call__(self, x: mx.array) -> mx.array:
        B, T, D = x.shape
        H, K = self.n_heads, self.head_dim
        h = self.norm1(x)
        qkvg = self.qkvg(h)
        q = self._short_conv(qkvg[..., :D]).reshape(B, T, H, K).transpose(0, 2, 1, 3)
        k = self._short_conv(qkvg[..., D : 2 * D]).reshape(B, T, H, K).transpose(0, 2, 1, 3)
        v = qkvg[..., 2 * D : 3 * D].reshape(B, T, H, K).transpose(0, 2, 1, 3)
        g_out = nn.silu(qkvg[..., 3 * D :])

        # L2-normalize q and k for DeltaNet stability
        q = q * mx.rsqrt(mx.sum(q * q, axis=-1, keepdims=True) + 1e-6)
        k = k * mx.rsqrt(mx.sum(k * k, axis=-1, keepdims=True) + 1e-6)

        ab = self.ab_proj(h)  # (B, T, 2H)
        alpha = mx.sigmoid(ab[..., :H].transpose(0, 2, 1))  # (B, H, T) decay in (0, 1)
        beta = mx.sigmoid(ab[..., H:].transpose(0, 2, 1))   # (B, H, T) write rate in (0, 1)

        # Chunk-wise parallel recurrence (C=64) using NAX matmuls
        C = self.chunk_size
        pad_t = (C - (T % C)) % C
        if pad_t:
            q = mx.pad(q, [(0, 0), (0, 0), (0, pad_t), (0, 0)])
            k = mx.pad(k, [(0, 0), (0, 0), (0, pad_t), (0, 0)])
            v = mx.pad(v, [(0, 0), (0, 0), (0, pad_t), (0, 0)])
            alpha = mx.pad(alpha, [(0, 0), (0, 0), (0, pad_t)], constant_values=1.0)
            beta = mx.pad(beta, [(0, 0), (0, 0), (0, pad_t)], constant_values=0.0)
        T_pad = q.shape[2]
        n_chunks = T_pad // C

        # Causal mask for intra-chunk quadratic attention
        idx = mx.arange(C)
        causal_mask = (idx[:, None] >= idx[None, :]).astype(q.dtype)  # (C, C)

        state = mx.zeros((B, H, K, K), dtype=q.dtype)
        outs = []
        for ci in range(n_chunks):
            s0, s1 = ci * C, (ci + 1) * C
            qc = q[:, :, s0:s1, :]          # (B, H, C, K)
            kc = k[:, :, s0:s1, :]          # (B, H, C, K)
            vc = v[:, :, s0:s1, :]          # (B, H, C, K)
            ac = alpha[:, :, s0:s1]         # (B, H, C)
            bc = beta[:, :, s0:s1]          # (B, H, C)

            # Log-decay cumulative prefix within chunk
            log_a = mx.log(mx.clip(ac.astype(mx.float32), 1e-4, 1.0))
            cum_log_a = mx.cumsum(log_a, axis=-1)  # (B, H, C)
            decay_from_start = mx.exp(cum_log_a).astype(q.dtype)[..., None]  # (B, H, C, 1)

            # 1) Inter-chunk contribution from recurrent state: (qc * decay) @ state
            inter = (qc * decay_from_start) @ state  # (B, H, C, K)

            # Delta correction: v_corr = beta * (vc - kc @ state)
            pred_v = kc @ state
            v_eff = (bc[..., None].astype(q.dtype)) * (vc - pred_v)

            # 2) Intra-chunk causal linear attention with relative decay
            rel_decay = mx.exp(
                mx.clip(cum_log_a[..., :, None] - cum_log_a[..., None, :], -20.0, 0.0)
            ).astype(q.dtype) * causal_mask
            qk = (qc @ kc.transpose(0, 1, 3, 2)) * rel_decay  # (B, H, C, C)
            intra = qk @ v_eff  # (B, H, C, K)
            outs.append(inter + intra)

            # 3) Update recurrent state at chunk end via single NAX matmul
            chunk_decay = mx.exp(cum_log_a[..., -1]).astype(q.dtype)[..., None, None]
            to_end_decay = mx.exp(
                mx.clip(cum_log_a[..., -1:] - cum_log_a, -20.0, 0.0)
            ).astype(q.dtype)[..., None]
            state = state * chunk_decay + (kc * to_end_decay).transpose(0, 1, 3, 2) @ v_eff

        out = mx.concatenate(outs, axis=2)[:, :, :T, :]
        out = out.transpose(0, 2, 1, 3).reshape(B, T, D)
        x = x + self.o_proj(out * g_out)
        x = x + self.mlp(self.norm2(x))
        return x


class PerLayerNgramPLE(nn.Module):
    """Per-Layer N-gram Embedding (2-gram + 3-gram hashed tables) with RMSNorm context gate."""

    def __init__(self, hidden_size: int, n_slots: int, d_ple: int = 128, n_hashes: int = 4):
        super().__init__()
        self.n_slots = n_slots
        self.d_ple = d_ple
        self.n_hashes = n_hashes
        # RAM-resident sparse table (BF16)
        self.table = mx.random.normal((n_slots, d_ple), scale=0.01).astype(mx.bfloat16)
        self.wk = nn.Linear(d_ple, hidden_size, bias=False)
        self.wv = nn.Linear(d_ple, hidden_size, bias=False)
        self.inv_sqrt_d = hidden_size ** -0.5

    def __call__(self, h: mx.array, ngram_idx: mx.array) -> mx.array:
        # ngram_idx: (B, T, n_hashes) int32
        gathered = mx.mean(self.table[ngram_idx], axis=2).astype(h.dtype)  # (B, T, d_ple)
        k = rms_norm(self.wk(gathered))
        hn = rms_norm(h)
        gate = mx.sigmoid(mx.sum(hn * k, axis=-1, keepdims=True) * self.inv_sqrt_d)
        return h + gate * self.wv(gathered)


def compute_ngram_hashes(tokens: mx.array, n_slots: int, n_hashes: int = 4) -> mx.array:
    """Deterministic multiplicative-XOR 2-gram + 3-gram hashing into [0, n_slots)."""
    B, T = tokens.shape
    t0 = tokens.astype(mx.uint32)
    t1 = mx.concatenate([mx.zeros((B, 1), dtype=mx.uint32), t0[:, :-1]], axis=1)
    t2 = mx.concatenate([mx.zeros((B, 2), dtype=mx.uint32), t0[:, :-2]], axis=1)
    primes = (2654435761, 2246822519, 3266489917, 668265263)
    hashes = []
    for i in range(n_hashes):
        p = primes[i % len(primes)]
        if i % 2 == 0:
            hv = (t0 * p) ^ (t1 * 374761393)
        else:
            hv = (t0 * p) ^ (t1 * 374761393) ^ (t2 * 668265263)
        hashes.append((hv % n_slots).astype(mx.int32))
    return mx.stack(hashes, axis=-1)  # (B, T, n_hashes)


class MetalForgeModel(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        n_layers: int,
        n_q_heads: int,
        n_kv_heads: int,
        head_dim: int,
        ffn_hidden_size: int,
        backbone: str = "hybrid_gdn_gqa",
        ple_slots_per_layer: int = 0,
        d_ple: int = 128,
        use_soft_mtp: bool = True,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.n_layers = n_layers
        self.backbone = backbone
        self.ple_slots_per_layer = ple_slots_per_layer
        self.use_soft_mtp = use_soft_mtp

        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.layers = []
        self.ples = []
        for idx in range(n_layers):
            is_gqa = (backbone == "gqa_only") or ((idx + 1) % 4 == 0)
            if is_gqa:
                self.layers.append(GQAAttentionLayer(hidden_size, n_q_heads, n_kv_heads, head_dim, ffn_hidden_size))
            else:
                self.layers.append(ChunkwiseGDNLayer(hidden_size, n_q_heads, head_dim, ffn_hidden_size))
            if ple_slots_per_layer > 0:
                self.ples.append(PerLayerNgramPLE(hidden_size, ple_slots_per_layer, d_ple=d_ple))
        self.final_norm = RMSNormWeight(hidden_size)
        self.mtp_proj = nn.Linear(hidden_size, hidden_size, bias=False) if use_soft_mtp else None

    def encode_hidden(self, tokens: mx.array) -> mx.array:
        h = self.embed(tokens)
        ngram_idx = compute_ngram_hashes(tokens, self.ple_slots_per_layer) if self.ple_slots_per_layer > 0 else None
        for idx, layer in enumerate(self.layers):
            if ngram_idx is not None:
                h = self.ples[idx](h, ngram_idx)
            h = layer(h)
        return self.final_norm(h)


def chunked_ce_kl_loss(
    model: MetalForgeModel,
    tokens: mx.array,
    targets: mx.array,
    chunk_tokens: int = 512,
    soft_mtp_weight: float = 0.25,
    teacher_top_ids: Optional[mx.array] = None,
    teacher_top_logp: Optional[mx.array] = None,
    distill_alpha: float = 0.0,
) -> mx.array:
    """Fused chunked Cross-Entropy + Soft-MTP + Top-K Teacher KL without full [B, L, V] FP32 logits."""
    hidden = model.encode_hidden(tokens)  # (B, T, D)
    B, T, D = hidden.shape
    w_t = model.embed.weight.T  # Tied embeddings (D, V)

    flat_h = hidden.reshape(B * T, D)
    flat_y = targets.reshape(B * T)
    n_total = B * T

    total_ce = mx.array(0.0, dtype=mx.float32)
    total_kd = mx.array(0.0, dtype=mx.float32)

    for start in range(0, n_total, chunk_tokens):
        end = min(start + chunk_tokens, n_total)
        hc = flat_h[start:end]
        yc = flat_y[start:end]
        logits = (hc @ w_t).astype(mx.float32)  # Only [chunk_tokens, V]
        ce = nn.losses.cross_entropy(logits, yc, reduction="sum")
        total_ce = total_ce + ce

        if teacher_top_ids is not None and teacher_top_logp is not None and distill_alpha > 0.0:
            t_ids = teacher_top_ids.reshape(n_total, -1)[start:end]
            t_lp = teacher_top_logp.reshape(n_total, -1)[start:end].astype(mx.float32)
            lse = mx.logsumexp(logits, axis=-1, keepdims=True)
            s_top_lp = mx.take_along_axis(logits, t_ids, axis=-1) - lse
            t_probs = mx.exp(t_lp)
            kl = mx.sum(t_probs * (t_lp - s_top_lp))
            total_kd = total_kd + kl

    loss = total_ce / float(n_total)
    if teacher_top_ids is not None and teacher_top_logp is not None and distill_alpha > 0.0:
        loss = (1.0 - distill_alpha) * loss + distill_alpha * (total_kd / float(n_total))

    # Soft-MTP (K=3 straight-through KL recovery routing on shifted targets)
    if soft_mtp_weight > 0.0 and model.mtp_proj is not None and T > 2:
        mtp_h = rms_norm(hidden[:, :-1, :] + model.mtp_proj(hidden[:, :-1, :]))
        mtp_flat = mtp_h.reshape(B * (T - 1), D)
        mtp_y = targets[:, 1:].reshape(B * (T - 1))
        mtp_ce = mx.array(0.0, dtype=mx.float32)
        for start in range(0, B * (T - 1), chunk_tokens):
            end = min(start + chunk_tokens, B * (T - 1))
            logits_m = (mtp_flat[start:end] @ w_t).astype(mx.float32)
            mtp_ce = mtp_ce + nn.losses.cross_entropy(logits_m, mtp_y[start:end], reduction="sum")
        loss = loss + soft_mtp_weight * (mtp_ce / float(B * (T - 1)))

    return loss


def count_params(model: MetalForgeModel) -> Tuple[int, int]:
    active = 0
    sparse = 0
    for name, arr in tree_flatten(model.parameters()):
        if "ples." in name and name.endswith(".table"):
            sparse += arr.size
        else:
            active += arr.size
    return active, sparse


def run_kill_gate_benchmark(profile_name: str = "150m-pilot", seq_len: int = 1024, batch_size: int = 4, steps: int = 5) -> None:
    cfg = METALFORGE_PROFILES[profile_name]
    configs = [
        ("100%_GQA_hd128", "gqa_only", 0),
        ("75_25_Hybrid_GDN_GQA", "hybrid_gdn_gqa", 0),
        ("75_25_Hybrid_GDN_GQA_PLE500M", "hybrid_gdn_gqa", 244140),  # 16 * 244140 * 128 = ~500M PLE params
    ]
    x = mx.random.randint(0, cfg["vocab_size"], (batch_size, seq_len), dtype=mx.int32)
    y = mx.random.randint(0, cfg["vocab_size"], (batch_size, seq_len), dtype=mx.int32)
    mx.eval(x, y)

    results = {}
    for label, backbone, ple_slots in configs:
        mx.random.seed(7)
        model = MetalForgeModel(
            vocab_size=cfg["vocab_size"],
            hidden_size=cfg["hidden_size"],
            n_layers=cfg["n_layers"],
            n_q_heads=cfg["n_q_heads"],
            n_kv_heads=cfg["n_kv_heads"],
            head_dim=cfg["head_dim"],
            ffn_hidden_size=cfg["ffn_hidden_size"],
            backbone=backbone,
            ple_slots_per_layer=ple_slots,
            use_soft_mtp=True,
        )
        model.update(tree_map(lambda p: p.astype(mx.bfloat16), model.parameters()))
        active_p, sparse_p = count_params(model)
        opt = optim.AdamW(learning_rate=3e-4)
        vag = nn.value_and_grad(model, lambda m, xi, yi: chunked_ce_kl_loss(m, xi, yi, chunk_tokens=512, soft_mtp_weight=0.25))

        mx.reset_peak_memory()
        # Warmup
        l0, g0 = vag(model, x, y)
        opt.update(model, g0)
        mx.eval(l0, model.parameters(), opt.state)

        times = []
        for _ in range(steps):
            t0 = time.perf_counter()
            loss, grads = vag(model, x, y)
            opt.update(model, grads)
            mx.eval(loss, model.parameters(), opt.state)
            times.append(time.perf_counter() - t0)
        mean_dt = sum(times) / len(times)
        tok_s = (batch_size * seq_len) / mean_dt
        eff_tflops = (6.0 * active_p * tok_s) / 1e12
        peak_gib = mx.get_peak_memory() / (1 << 30)
        results[label] = {"dt": mean_dt, "tok_s": tok_s, "tflops": eff_tflops, "peak_gib": peak_gib, "active_m": active_p / 1e6, "sparse_m": sparse_p / 1e6}
        print(
            f"{label:30s} active={active_p/1e6:6.1f}M sparse={sparse_p/1e6:6.1f}M "
            f"dt={mean_dt:5.2f}s tok/s={tok_s:6.0f} eff_6ND={eff_tflops:4.2f}TFLOPS "
            f"peak={peak_gib:5.2f}GiB",
            flush=True,
        )

    ratio = results["75_25_Hybrid_GDN_GQA"]["dt"] / results["100%_GQA_hd128"]["dt"]
    verdict = "PASS (keep 75/25 Hybrid GDN+GQA)" if ratio <= 1.35 else "KILL GDN -> PIVOT to 100% GQA + SWA + N-gram PLE"
    print(f"\nPhase 1 Kill-Gate Ratio (GDN / GQA): {ratio:.2f}x (limit <= 1.35x) -> {verdict}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cmd", choices=("bench",), default="bench")
    parser.add_argument("--profile", choices=sorted(METALFORGE_PROFILES), default="150m-pilot")
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--steps", type=int, default=4)
    args = parser.parse_args()
    run_kill_gate_benchmark(args.profile, seq_len=args.seq_len, batch_size=args.batch_size, steps=args.steps)


if __name__ == "__main__":
    main()
