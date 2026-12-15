#!/usr/bin/env python3
"""Train a small random-initialized EVRv2 recurrent model with Apple MLX."""

import argparse
import hashlib
import json
import math
import os
import random
import sys
import tempfile
import uuid
from pathlib import Path

import numpy as np

try:
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten, tree_map, tree_unflatten
except ImportError as error:
    mx = None
    nn = None
    optim = None
    tree_flatten = None
    tree_map = None
    tree_unflatten = None
    MLX_AVAILABLE = False
    MLX_IMPORT_ERROR = error
else:
    MLX_AVAILABLE = True
    MLX_IMPORT_ERROR = None

from evr.corpus import is_safe_text
from evr.tokenizer import ByteBPETokenizer, atomic_write_text as _atomic_write_text

MAX_CORPUS_BYTES = 256 << 20
MAX_CORPUS_RECORDS = 200000
MAX_RECORD_BYTES = 64 << 10

MODEL_PROFILES = {
    "27m": {"vocab_size": 8192, "hidden_size": 384, "n_layers": 8, "n_heads": 8, "ffn_hidden_size": 1536},
    "200m": {"vocab_size": 16384, "hidden_size": 768, "n_layers": 12, "n_heads": 12, "ffn_hidden_size": 3072},
    "385m": {"vocab_size": 32768, "hidden_size": 1024, "n_layers": 16, "n_heads": 16, "ffn_hidden_size": 4096},
    "385m-en": {"vocab_size": 16384, "hidden_size": 1024, "n_layers": 18, "n_heads": 16, "ffn_hidden_size": 4096},
    "500m-en": {"vocab_size": 16384, "hidden_size": 1280, "n_layers": 16, "n_heads": 16, "ffn_hidden_size": 5120},
}

_DTYPE_ALIASES = {"fp32": "fp32", "float32": "fp32", "bf16": "bf16", "bfloat16": "bf16", "fp16": "fp16", "float16": "fp16"}


_MLXModule = nn.Module if MLX_AVAILABLE else object


class EVRLayer(_MLXModule):
    def __init__(self, hidden_size, n_heads, ffn_hidden_size=None):
        require_mlx()
        super().__init__()
        self.n_heads = n_heads
        self.head_size = hidden_size // n_heads
        self.base_hidden_size = None
        self.ffn_hidden_size = ffn_hidden_size if ffn_hidden_size is not None else 4 * hidden_size
        self.query = nn.Linear(hidden_size, hidden_size)
        self.key = nn.Linear(hidden_size, hidden_size)
        self.value = nn.Linear(hidden_size, hidden_size)
        self.write_gate = nn.Linear(hidden_size, hidden_size)
        self.time_constant = nn.Linear(hidden_size, hidden_size)
        self.write_rate = nn.Linear(hidden_size, hidden_size)
        self.output = nn.Linear(hidden_size, hidden_size)
        self.mlp_gate = nn.Linear(hidden_size, self.ffn_hidden_size, bias=False)
        self.mlp_up = nn.Linear(hidden_size, self.ffn_hidden_size, bias=False)
        self.mlp_down = nn.Linear(self.ffn_hidden_size, hidden_size, bias=False)

    def _norm(self, x):
        if self.base_hidden_size is None:
            return rms_norm(x)
        b = self.base_hidden_size
        return mx.concatenate([rms_norm(x[..., :b]), rms_norm(x[..., b:])], axis=-1)

    def __call__(self, value, state, previous):
        unbatched = value.ndim == 1
        if unbatched:
            value = value[None, :]
            state = state[None, :, :, :]
            previous = previous[None, :]
        batch_size = value.shape[0]
        hidden_size = self.n_heads * self.head_size
        normalized = self._norm(value)
        shape = (batch_size, self.n_heads, self.head_size)
        query = self.query(normalized).reshape(shape)
        key = self.key(normalized).reshape(shape)
        candidate = self.value(normalized).reshape(shape)
        read = mx.sum(state * query[:, :, None, :], axis=-1)
        if self.base_hidden_size is None:
            surprise = mx.clip(mx.mean(mx.abs(normalized - previous), axis=-1, keepdims=True), 0.0, 1.0)
        else:
            b = self.base_hidden_size
            surprise = mx.clip(mx.mean(mx.abs(normalized[..., :b] - previous[..., :b]), axis=-1, keepdims=True), 0.0, 1.0)
        write = mx.sigmoid(self.write_gate(normalized)).reshape(shape) * (0.1 + 0.9 * surprise[:, :, None])
        tau = nn.softplus(self.time_constant(normalized)).reshape(shape) + 0.1
        decay = mx.exp(-1.0 / tau)
        delta = write * (candidate - read)
        rate = 0.1 * mx.sigmoid(self.write_rate(normalized)).reshape(shape)
        next_state = mx.clip(
            decay[:, :, :, None] * state + rate[:, :, :, None] * delta[:, :, :, None] * key[:, :, None, :],
            -1.0,
            1.0,
        )
        recurrent_out = self.output(read.reshape((batch_size, hidden_size)))
        residual = value + recurrent_out
        mlp_in = self._norm(residual)
        mlp_out = self.mlp_down(nn.silu(self.mlp_gate(mlp_in)) * self.mlp_up(mlp_in))
        out = residual + mlp_out
        if unbatched:
            return out[0], next_state[0], normalized[0]
        return out, next_state, normalized


def _l2_normalize(x, eps=1e-6):
    return x * mx.rsqrt(mx.sum(x * x, axis=-1, keepdims=True) + eps)


def _causal_conv1d_k4(x, weight):
    """Causal depthwise Conv1d (k=4) over (B, T, H) with weight (H, 4) followed by SiLU."""
    seq_len = x.shape[1]
    padded = mx.pad(x, [(0, 0), (3, 0), (0, 0)])
    y = (
        padded[:, 0:seq_len, :] * weight[:, 0]
        + padded[:, 1:seq_len + 1, :] * weight[:, 1]
        + padded[:, 2:seq_len + 2, :] * weight[:, 2]
        + padded[:, 3:seq_len + 3, :] * weight[:, 3]
    )
    return nn.silu(y)


def _invert_unit_lower_triangular(a_strict):
    """Exact inverse of (I + A) where A is strictly lower triangular of size C <= 64.

    Because A is nilpotent (A^C = 0), (I + A)^{-1} = (I - A)(I + A^2)(I + A^4)...
    converges identically in ceil(log2(C)) batched matmuls with zero Python token loops.
    """
    c = a_strict.shape[-1]
    eye = mx.eye(c, dtype=a_strict.dtype)
    inv = eye - a_strict
    power = a_strict @ a_strict
    step = 2
    while step < c:
        inv = inv @ (eye + power)
        step *= 2
        if step < c:
            power = power @ power
    return inv


class GatedDeltaNetLayer(_MLXModule):
    """EVRv3 Gated DeltaNet layer with depthwise Conv1d(k=4), L2-normalized q/k,
    orthogonalized delta rule, and exact chunkwise parallel WY training."""

    def __init__(self, hidden_size, n_heads, ffn_hidden_size=None, chunk_size=32):
        require_mlx()
        super().__init__()
        self.hidden_size = hidden_size
        self.n_heads = n_heads
        self.head_size = hidden_size // n_heads
        self.base_hidden_size = None
        self.chunk_size = chunk_size
        self.ffn_hidden_size = ffn_hidden_size if ffn_hidden_size is not None else 4 * hidden_size
        self.query = nn.Linear(hidden_size, hidden_size, bias=False)
        self.key = nn.Linear(hidden_size, hidden_size, bias=False)
        self.value = nn.Linear(hidden_size, hidden_size, bias=False)
        self.alpha_proj = nn.Linear(hidden_size, n_heads, bias=True)
        self.beta_proj = nn.Linear(hidden_size, n_heads, bias=True)
        # Initialize decay bias positive (high retention ~0.92) and write rate moderate (~0.27).
        self.alpha_proj.bias = mx.full((n_heads,), 2.5, dtype=mx.float32)
        self.beta_proj.bias = mx.full((n_heads,), -1.0, dtype=mx.float32)
        # Causal depthwise conv1d(k=4) weights initialized near identity [0, 0, 0, 1].
        init_conv = np.zeros((hidden_size, 4), dtype=np.float32)
        init_conv[:, 3] = 1.0
        self.conv_q = mx.array(init_conv)
        self.conv_k = mx.array(init_conv)
        self.conv_v = mx.array(init_conv)
        self.output = nn.Linear(hidden_size, hidden_size, bias=False)
        self.mlp_gate = nn.Linear(hidden_size, self.ffn_hidden_size, bias=False)
        self.mlp_up = nn.Linear(hidden_size, self.ffn_hidden_size, bias=False)
        self.mlp_down = nn.Linear(self.ffn_hidden_size, hidden_size, bias=False)

    def forward_sequence(self, x, tbptt_chunk: int = 0):
        """Chunkwise parallel Gated DeltaNet forward over x of shape (B, T, H)."""
        batch_size, seq_len, hidden_size = x.shape
        compute_dtype = x.dtype
        u = rms_norm(x)
        q_seq = _causal_conv1d_k4(self.query(u), self.conv_q)
        k_seq = _causal_conv1d_k4(self.key(u), self.conv_k)
        v_seq = _causal_conv1d_k4(self.value(u), self.conv_v)
        # (B, n_heads, T, head_size) in fp32 for stable WY recurrence
        q = _l2_normalize(
            q_seq.reshape((batch_size, seq_len, self.n_heads, self.head_size)).transpose(0, 2, 1, 3).astype(mx.float32)
        )
        k = _l2_normalize(
            k_seq.reshape((batch_size, seq_len, self.n_heads, self.head_size)).transpose(0, 2, 1, 3).astype(mx.float32)
        )
        v = v_seq.reshape((batch_size, seq_len, self.n_heads, self.head_size)).transpose(0, 2, 1, 3).astype(mx.float32)
        alpha = mx.clip(mx.sigmoid(self.alpha_proj(u).transpose(0, 2, 1).astype(mx.float32)), 1e-4, 1.0 - 1e-6)
        beta = mx.sigmoid(self.beta_proj(u).transpose(0, 2, 1).astype(mx.float32))
        log_alpha = mx.log(alpha)

        chunk_size = self.chunk_size
        state = mx.zeros((batch_size, self.n_heads, self.head_size, self.head_size), dtype=mx.float32)
        out_chunks = []
        for start in range(0, seq_len, chunk_size):
            if tbptt_chunk > 0 and start > 0 and start % tbptt_chunk == 0:
                state = mx.stop_gradient(state)
            end = min(seq_len, start + chunk_size)
            c = end - start
            qc = q[:, :, start:end, :]          # (B, H, C, d)
            kc = k[:, :, start:end, :]          # (B, H, C, d)
            vc = v[:, :, start:end, :]          # (B, H, C, d)
            bc = beta[:, :, start:end]          # (B, H, C)
            gc = mx.cumsum(log_alpha[:, :, start:end], axis=-1)  # (B, H, C)

            # Decay ratio matrix exp(G_i - G_j) for j <= i (masked strictly below diag for A)
            idx = mx.arange(c)
            strict_lower = (idx[:, None] > idx[None, :]).astype(mx.float32)
            causal_lower = (idx[:, None] >= idx[None, :]).astype(mx.float32)
            g_diff = mx.clip(gc[:, :, :, None] - gc[:, :, None, :], -30.0, 0.0)
            decay_mat = mx.exp(g_diff)

            # A[i, j] = beta_i * exp(G_i - G_j) * (k_i . k_j) for j < i
            kk = kc @ kc.swapaxes(-1, -2)
            a_strict = (bc[:, :, :, None] * decay_mat * kk) * strict_lower
            t_mat = _invert_unit_lower_triangular(a_strict)

            exp_g = mx.exp(gc)[:, :, :, None]
            u_tilde = t_mat @ (bc[:, :, :, None] * vc)
            w_mat = t_mat @ (bc[:, :, :, None] * exp_g * kc)
            # U = U_tilde - W @ S_0^T  (S_0 has shape (B, H, d_v, d_k))
            u_chunk = u_tilde - w_mat @ state.swapaxes(-1, -2)

            # Outputs: O = (exp(G) * Q) @ S_0^T + (causal(exp(G_i-G_j) * (Q K^T))) @ U
            qk = qc @ kc.swapaxes(-1, -2)
            m_mat = (decay_mat * qk) * causal_lower
            o_chunk = (exp_g * qc) @ state.swapaxes(-1, -2) + m_mat @ u_chunk
            out_chunks.append(o_chunk)

            # Update state: S_end = exp(G_{C-1}) * S_0 + U^T @ (exp(G_{C-1} - G) * K)
            g_last = gc[:, :, -1:]
            k_decay = mx.exp(mx.clip(g_last - gc, -30.0, 0.0))[:, :, :, None] * kc
            state = mx.exp(g_last)[:, :, :, None] * state + u_chunk.swapaxes(-1, -2) @ k_decay

        o = mx.concatenate(out_chunks, axis=2)  # (B, n_heads, T, head_size)
        o = rms_norm(o)
        o = o.transpose(0, 2, 1, 3).reshape((batch_size, seq_len, hidden_size)).astype(compute_dtype)
        residual = x + self.output(o)
        mlp_in = rms_norm(residual)
        mlp_out = self.mlp_down(nn.silu(self.mlp_gate(mlp_in)) * self.mlp_up(mlp_in))
        return residual + mlp_out

    def step_recurrent(self, x_t, state, conv_q_buf, conv_k_buf, conv_v_buf):
        """Exact single-token recurrent step for parity testing and native kernel reference."""
        unbatched = x_t.ndim == 1
        if unbatched:
            x_t = x_t[None, :]
            state = state[None, :, :, :]
            conv_q_buf = conv_q_buf[None, :, :]
            conv_k_buf = conv_k_buf[None, :, :]
            conv_v_buf = conv_v_buf[None, :, :]
        batch_size = x_t.shape[0]
        compute_dtype = x_t.dtype
        u = rms_norm(x_t)

        def _conv_step(raw, buf, w):
            window = mx.concatenate([buf, raw[:, :, None]], axis=-1)  # (B, H, 4)
            y = mx.sum(window * w[None, :, :], axis=-1)
            return nn.silu(y), window[:, :, 1:]

        q_vec, next_cq = _conv_step(self.query(u), conv_q_buf, self.conv_q)
        k_vec, next_ck = _conv_step(self.key(u), conv_k_buf, self.conv_k)
        v_vec, next_cv = _conv_step(self.value(u), conv_v_buf, self.conv_v)

        q = _l2_normalize(q_vec.reshape((batch_size, self.n_heads, self.head_size)).astype(mx.float32))
        k = _l2_normalize(k_vec.reshape((batch_size, self.n_heads, self.head_size)).astype(mx.float32))
        v = v_vec.reshape((batch_size, self.n_heads, self.head_size)).astype(mx.float32)
        alpha = mx.clip(mx.sigmoid(self.alpha_proj(u).astype(mx.float32)), 1e-4, 1.0 - 1e-6)
        beta = mx.sigmoid(self.beta_proj(u).astype(mx.float32))

        s_decayed = alpha[:, :, None, None] * state.astype(mx.float32)
        v_old = mx.sum(s_decayed * k[:, :, None, :], axis=-1)
        delta = beta[:, :, None] * (v - v_old)
        next_state = s_decayed + delta[:, :, :, None] * k[:, :, None, :]
        read = mx.sum(next_state * q[:, :, None, :], axis=-1)
        o = rms_norm(read).reshape((batch_size, self.hidden_size)).astype(compute_dtype)
        residual = x_t + self.output(o)
        mlp_in = rms_norm(residual)
        mlp_out = self.mlp_down(nn.silu(self.mlp_gate(mlp_in)) * self.mlp_up(mlp_in))
        out = residual + mlp_out
        if unbatched:
            return out[0], next_state[0], next_cq[0], next_ck[0], next_cv[0]
        return out, next_state, next_cq, next_ck, next_cv


def _newton_schulz5(g, steps=5, eps=1e-7):
    """5-step quintic Newton-Schulz orthogonalization for Muon optimizer."""
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.astype(mx.float32)
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    x = x / (mx.sqrt(mx.sum(x * x)) + eps)
    for _ in range(steps):
        aa = x @ x.T
        bb = b * aa + c * (aa @ aa)
        x = a * x + bb @ x
    if transposed:
        x = x.T
    return x


class MuonAdamW:
    """Hybrid Muon (Newton-Schulz orthogonalized momentum on 2D hidden weights)
    + AdamW (embeddings, lm_head, 1D/conv/bias parameters)."""

    def __init__(self, learning_rate=1e-3, momentum=0.95, weight_decay=0.01,
                 adam_lr_scale=0.3, betas=(0.9, 0.95), eps=1e-8, ns_steps=5):
        require_mlx()
        self._lr = float(learning_rate)
        self.momentum = float(momentum)
        self.weight_decay = float(weight_decay)
        self.adam_lr_scale = float(adam_lr_scale)
        self.beta1, self.beta2 = betas
        self.eps = float(eps)
        self.ns_steps = int(ns_steps)
        self.state = {"step": mx.array(0, dtype=mx.float32)}

    @property
    def learning_rate(self):
        return self._lr

    @learning_rate.setter
    def learning_rate(self, value):
        self._lr = float(value)

    @staticmethod
    def _is_muon_param(name, param):
        if param.ndim != 2:
            return False
        if name.startswith(("embedding.", "lm_head.", "mtp_proj.")):
            return False
        if ".conv_" in name:
            return False
        return True

    def update(self, model, gradients):
        step = float(np.asarray(self.state.get("step", mx.array(0.0)))) + 1.0
        self.state["step"] = mx.array(step, dtype=mx.float32)
        params = dict(tree_flatten(model.parameters()))
        grads = dict(tree_flatten(gradients))
        updated = []
        lr = self._lr
        adam_lr = lr * self.adam_lr_scale
        bc1 = 1.0 - (self.beta1 ** step)
        bc2 = 1.0 - (self.beta2 ** step)

        for name, grad in grads.items():
            if name not in params:
                continue
            p = params[name]
            p_dtype = p.dtype
            p_f32 = p.astype(mx.float32)
            g_f32 = grad.astype(mx.float32)
            st = self.state.setdefault(name, {})

            if self._is_muon_param(name, p):
                buf = st.get("m")
                if buf is None:
                    buf = mx.zeros_like(g_f32)
                buf = self.momentum * buf + g_f32
                # Nesterov lookahead before orthogonalization
                ortho = _newton_schulz5(g_f32 + self.momentum * buf, steps=self.ns_steps)
                scale = math.sqrt(max(1.0, float(p.shape[0]) / float(p.shape[1])))
                new_p = p_f32 * (1.0 - lr * self.weight_decay) - (lr * scale) * ortho
                st["m"] = buf
            else:
                m = st.get("m")
                v = st.get("v")
                if m is None:
                    m = mx.zeros_like(g_f32)
                    v = mx.zeros_like(g_f32)
                m = self.beta1 * m + (1.0 - self.beta1) * g_f32
                v = self.beta2 * v + (1.0 - self.beta2) * (g_f32 * g_f32)
                m_hat = m / bc1
                v_hat = v / bc2
                wd = self.weight_decay if p.ndim >= 2 else 0.0
                new_p = p_f32 * (1.0 - adam_lr * wd) - adam_lr * m_hat / (mx.sqrt(v_hat) + self.eps)
                st["m"] = m
                st["v"] = v

            updated.append((name, new_p.astype(p_dtype)))
        model.update(tree_unflatten(updated))


class SCALELinear(_MLXModule):
    """Function-preserving width-expanded linear layer: W and W12=0 frozen, W21/W22 trainable."""

    def __init__(self, base_linear, in_new: int, out_new: int):
        require_mlx()
        super().__init__()
        out_old, in_old = base_linear.weight.shape
        self.in_old = in_old
        self.out_old = out_old
        self.in_new = in_new
        self.out_new = out_new
        dtype = base_linear.weight.dtype
        self.w_old = base_linear.weight
        self.w12 = mx.zeros((out_old, in_new), dtype=dtype)
        scale = 0.02
        self.w21 = mx.random.normal((out_new, in_old), dtype=dtype) * scale if out_new > 0 else mx.zeros((0, in_old), dtype=dtype)
        self.w22 = mx.random.normal((out_new, in_new), dtype=dtype) * scale if (out_new > 0 and in_new > 0) else mx.zeros((out_new, in_new), dtype=dtype)
        self.has_bias = hasattr(base_linear, "bias") and base_linear.bias is not None
        if self.has_bias:
            self.bias_old = base_linear.bias
            self.bias_new = mx.zeros((out_new,), dtype=dtype)
            self.freeze(keys=["w_old", "w12", "bias_old"], recurse=False)
        else:
            self.freeze(keys=["w_old", "w12"], recurse=False)

    def __call__(self, x):
        x_old = x[..., :self.in_old]
        x_new = x[..., self.in_old:]
        y_old = x_old @ mx.stop_gradient(self.w_old).T
        if self.in_new > 0:
            y_old = y_old + x_new @ mx.stop_gradient(self.w12).T
        if self.has_bias:
            y_old = y_old + mx.stop_gradient(self.bias_old)
        if self.out_new == 0:
            return y_old
        y_new = x_old @ self.w21.T
        if self.in_new > 0:
            y_new = y_new + x_new @ self.w22.T
        if self.has_bias:
            y_new = y_new + self.bias_new
        return mx.concatenate([y_old, y_new], axis=-1)


def expand_model_width(model: "EVRModel", expand_factor: float) -> "EVRModel":
    """Expands EVRModel hidden/FFN widths using SCALELinear while preserving exact initial outputs."""
    require_mlx()
    if expand_factor <= 1.0:
        return model
    old_h = model.hidden_size
    head_size = model.head_size
    new_heads = max(model.n_heads + 1, int(math.ceil(model.n_heads * expand_factor)))
    new_h = new_heads * head_size
    d_h = new_h - old_h
    old_ffn = model.ffn_hidden_size
    new_ffn = max(old_ffn + 1, int(round(old_ffn * expand_factor)))
    d_ffn = new_ffn - old_ffn

    old_emb = model.embedding.weight
    pad_emb = mx.zeros((old_emb.shape[0], d_h), dtype=old_emb.dtype)
    new_emb = nn.Embedding(old_emb.shape[0], new_h)
    new_emb.weight = mx.concatenate([old_emb, pad_emb], axis=-1)
    model.embedding = new_emb

    for layer in model.layers:
        for attr in ("query", "key", "value", "write_gate", "time_constant", "write_rate", "output"):
            setattr(layer, attr, SCALELinear(getattr(layer, attr), d_h, d_h))
        layer.mlp_gate = SCALELinear(layer.mlp_gate, d_h, d_ffn)
        layer.mlp_up = SCALELinear(layer.mlp_up, d_h, d_ffn)
        layer.mlp_down = SCALELinear(layer.mlp_down, d_ffn, d_h)
        layer.base_hidden_size = old_h
        layer.n_heads = new_heads
        layer.head_size = head_size
        layer.ffn_hidden_size = new_ffn

    model.lm_head = SCALELinear(model.lm_head, d_h, 0)
    model.hidden_size = new_h
    model.n_heads = new_heads
    model.head_size = head_size
    model.ffn_hidden_size = new_ffn
    return model


def expand_model_depth(model: "EVRModel", target_layers: int) -> "EVRModel":
    """Adds residual-preserving EVRLayer blocks (zero-init output and mlp_down) up to target_layers."""
    require_mlx()
    if target_layers <= model.n_layers:
        return model
    for _ in range(target_layers - model.n_layers):
        layer = EVRLayer(model.hidden_size, model.n_heads, model.ffn_hidden_size)
        layer.output.weight = mx.zeros_like(layer.output.weight)
        if hasattr(layer.output, "bias") and layer.output.bias is not None:
            layer.output.bias = mx.zeros_like(layer.output.bias)
        layer.mlp_down.weight = mx.zeros_like(layer.mlp_down.weight)
        model.layers.append(layer)
    model.n_layers = target_layers
    return model


class EVRModel(_MLXModule):
    def __init__(self, vocab_size, hidden_size, n_layers=1, n_heads=1, ffn_hidden_size=None,
                 arch="v2", mtp_weight=0.0):
        require_mlx()
        super().__init__()
        if hidden_size <= 0 or n_layers <= 0 or n_heads <= 0 or hidden_size % n_heads:
            raise ValueError("hidden size must be divisible by positive layer and head counts")
        if arch not in ("v2", "deltanet"):
            raise ValueError(f"unsupported arch {arch!r}; expected 'v2' or 'deltanet'")
        self.arch = arch
        self.hidden_size = hidden_size
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.head_size = hidden_size // n_heads
        self.ffn_hidden_size = ffn_hidden_size if ffn_hidden_size is not None else 4 * hidden_size
        self.embedding = nn.Embedding(vocab_size, hidden_size)
        if arch == "deltanet":
            self.layers = [GatedDeltaNetLayer(hidden_size, n_heads, self.ffn_hidden_size) for _ in range(n_layers)]
        else:
            self.layers = [EVRLayer(hidden_size, n_heads, self.ffn_hidden_size) for _ in range(n_layers)]
        self.lm_head = nn.Linear(hidden_size, vocab_size)
        self.mtp_proj = nn.Linear(hidden_size, hidden_size, bias=False) if mtp_weight > 0 else None

    def encode_hidden(self, token_ids, tbptt_chunk: int = 0):
        unbatched = token_ids.ndim == 1
        if unbatched:
            token_ids = token_ids[None, :]
        batch_size, seq_len = token_ids.shape
        embedded = self.embedding(token_ids)
        if self.arch == "deltanet":
            current = embedded
            for layer in self.layers:
                current = layer.forward_sequence(current, tbptt_chunk=tbptt_chunk)
            return current[0] if unbatched else current
        compute_dtype = embedded.dtype
        states = [mx.zeros((batch_size, self.n_heads, self.head_size, self.head_size), dtype=compute_dtype) for _ in self.layers]
        previous = [mx.zeros((batch_size, self.hidden_size), dtype=compute_dtype) for _ in self.layers]
        hidden_steps = []
        for index in range(seq_len):
            if tbptt_chunk > 0 and index > 0 and index % tbptt_chunk == 0:
                states = [mx.stop_gradient(s) for s in states]
                previous = [mx.stop_gradient(p) for p in previous]
            current = embedded[:, index, :]
            for layer_index, layer in enumerate(self.layers):
                current, states[layer_index], previous[layer_index] = layer(
                    current, states[layer_index], previous[layer_index]
                )
            hidden_steps.append(current)
        hidden = mx.stack(hidden_steps, axis=1)
        return hidden[0] if unbatched else hidden

    def __call__(self, token_ids, tbptt_chunk: int = 0):
        return self.lm_head(self.encode_hidden(token_ids, tbptt_chunk=tbptt_chunk))


class TrainingRejected(ValueError):
    """The bounded resume update exceeded its accepted loss delta."""


def resolve_dtype(name):
    key = _DTYPE_ALIASES.get((name or "fp32").strip().lower())
    if not key:
        raise ValueError(f"unsupported dtype {name!r}; expected fp32, bf16, or fp16")
    return key


def _mlx_dtype(name):
    require_mlx()
    key = resolve_dtype(name)
    if key == "bf16":
        return mx.bfloat16
    if key == "fp16":
        return mx.float16
    return mx.float32


def estimated_training_bytes(vocab_size, hidden_size, n_layers, n_heads, block_size, batch_size=1, ffn_hidden_size=None, dtype="fp32", train_last_layers=0):
    key = resolve_dtype(dtype)
    head_size = hidden_size // n_heads
    ffn = ffn_hidden_size if ffn_hidden_size is not None else 4 * hidden_size
    layer_params = 7 * hidden_size * hidden_size + 7 * hidden_size + 3 * hidden_size * ffn
    if train_last_layers and 0 < train_last_layers < n_layers:
        frozen_layers = n_layers - train_last_layers
        frozen_params = vocab_size * hidden_size + frozen_layers * layer_params
        trainable_params = vocab_size * hidden_size + train_last_layers * layer_params
    else:
        frozen_params = 0
        trainable_params = 2 * vocab_size * hidden_size + n_layers * layer_params
    recurrent_activations = batch_size * block_size * n_layers * n_heads * head_size * head_size
    weight_bytes = 2 if key in ("bf16", "fp16") else 4
    bytes_per_param = 12 if key in ("bf16", "fp16") else 16
    act_bytes = 4 if key in ("bf16", "fp16") else 8
    return frozen_params * weight_bytes + trainable_params * bytes_per_param + recurrent_activations * act_bytes


def rms_norm(values):
    require_mlx()
    return values * mx.rsqrt(mx.mean(values * values, axis=-1, keepdims=True) + 1e-5)


def require_mlx():
    if not MLX_AVAILABLE:
        raise RuntimeError(f"MLX training is unavailable: {MLX_IMPORT_ERROR}")


def learning_rate_for_step(step, total_steps, base_lr, warmup_steps):
    if total_steps <= 0:
        return base_lr
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * float(step + 1) / float(warmup_steps)
    decay_steps = max(1, total_steps - warmup_steps)
    progress = min(1.0, float(max(0, step - warmup_steps)) / float(decay_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (0.1 + 0.9 * cosine)


def iter_corpus_texts(path):
    path = Path(path)
    if path.stat().st_size > MAX_CORPUS_BYTES:
        raise ValueError("corpus exceeds the size limit")
    count = 0
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if line_number > MAX_CORPUS_RECORDS:
                raise ValueError("corpus exceeds the record limit")
            if len(line.encode("utf-8")) > MAX_RECORD_BYTES:
                raise ValueError(f"corpus record exceeds size limit at line {line_number}")
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                text = row["text"]
            except (json.JSONDecodeError, KeyError, TypeError) as error:
                raise ValueError(f"invalid corpus record at line {line_number}") from error
            if not isinstance(text, str) or not text:
                raise ValueError(f"empty or non-text corpus record at line {line_number}")
            if not is_safe_text(text):
                raise ValueError(f"privacy filter rejected corpus record at line {line_number}")
            count += 1
            yield text
    if count == 0:
        raise ValueError("corpus has no usable records")


def load_corpus(path):
    return list(iter_corpus_texts(path))


def make_batches(texts, tokenizer, block_size):
    require_mlx()
    batches = []
    buf = []
    for text in texts:
        buf.extend(tokenizer.encode(text + "<|eom|>"))
        while len(buf) >= block_size + 1:
            inputs = buf[:block_size]
            targets = buf[1:block_size + 1]
            batches.append((mx.array(inputs, dtype=mx.int32), mx.array(targets, dtype=mx.int32)))
            buf = buf[block_size:]
    if not batches and len(buf) >= 2:
        batches.append((mx.array(buf[:-1], dtype=mx.int32), mx.array(buf[1:], dtype=mx.int32)))
    if not batches:
        raise ValueError("corpus is too short to create a next-token training batch")
    return batches


def split_documents(texts, val_split, seed):
    """Split source documents deterministically by content hash so no document spans train and val."""
    if val_split <= 0 or len(texts) < 2:
        return list(texts), list(texts)
    keyed = sorted(
        range(len(texts)),
        key=lambda i: hashlib.sha256(f"{seed}:{texts[i]}".encode("utf-8")).hexdigest(),
    )
    val_count = max(1, min(len(texts) - 1, int(round(len(texts) * val_split))))
    val_set = set(keyed[:val_count])
    train_texts = [t for i, t in enumerate(texts) if i not in val_set]
    val_texts = [t for i, t in enumerate(texts) if i in val_set]
    return train_texts, val_texts


def split_train_val(batches, val_split, seed):
    if val_split <= 0 or len(batches) < 2:
        return list(batches), list(batches)
    indices = list(range(len(batches)))
    random.Random(seed).shuffle(indices)
    val_count = max(1, min(len(batches) - 1, int(round(len(batches) * val_split))))
    val_set = set(indices[:val_count])
    train_batches = [batch for idx, batch in enumerate(batches) if idx not in val_set]
    val_batches = [batch for idx, batch in enumerate(batches) if idx in val_set]
    return train_batches, val_batches


def pack_minibatches(examples, batch_size):
    minibatches = []
    for start in range(0, len(examples), batch_size):
        chunk = examples[start:start + batch_size]
        min_len = min(x.shape[0] for x, _ in chunk)
        xs = mx.stack([x[:min_len] for x, _ in chunk], axis=0)
        ys = mx.stack([y[:min_len] for _, y in chunk], axis=0)
        minibatches.append((xs, ys))
    return minibatches


def _atomic_save_npz(path, arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.stem}-", delete=False) as file:
            temporary = Path(file.name)
            np.savez(file, **arrays)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def _file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def dense_weights_dict(model, dtype_name="fp32"):
    """Flatten model parameters, materializing any SCALELinear blocks into dense weight/bias tensors."""
    require_mlx()
    np_dtype = np.float16 if resolve_dtype(dtype_name) != "fp32" else np.float32
    raw = dict(tree_flatten(model.parameters()))
    scale_groups = {}
    out = {}
    scale_keys = ("w_old", "w12", "w21", "w22", "bias_old", "bias_new")
    for name, value in raw.items():
        arr = np.asarray(value.astype(mx.float32), dtype=np_dtype)
        prefix, sep, leaf = name.rpartition(".")
        if sep and leaf in scale_keys:
            scale_groups.setdefault(prefix, {})[leaf] = arr
        else:
            out[name] = arr
    for prefix, parts in scale_groups.items():
        top = np.concatenate([parts["w_old"], parts["w12"]], axis=1) if parts["w12"].shape[1] > 0 else parts["w_old"]
        if parts["w21"].shape[0] > 0:
            bottom = np.concatenate([parts["w21"], parts["w22"]], axis=1) if parts["w22"].shape[1] > 0 else parts["w21"]
            out[f"{prefix}.weight"] = np.concatenate([top, bottom], axis=0)
        else:
            out[f"{prefix}.weight"] = top
        if "bias_old" in parts:
            out[f"{prefix}.bias"] = np.concatenate([parts["bias_old"], parts["bias_new"]], axis=0) if parts["bias_new"].shape[0] > 0 else parts["bias_old"]
    return out


def save_weights(model, path, dtype_name="fp32"):
    require_mlx()
    _atomic_save_npz(path, dense_weights_dict(model, dtype_name=dtype_name))


def _companion_paths(weights_path):
    p = Path(weights_path)
    return {
        "opt": p.with_suffix(".opt.npz"),
        "meta": p.with_suffix(".meta.json"),
        "best": p.with_suffix(".best.npz"),
        "metrics": p.with_suffix(".metrics.jsonl"),
    }


def save_optimizer_state(optimizer, path):
    require_mlx()
    flat = tree_flatten(optimizer.state)
    arrays = {}
    for key, val in flat:
        if isinstance(val, mx.array):
            arrays[key] = np.asarray(val.astype(mx.float32), dtype=np.float32)
        elif isinstance(val, (int, float)):
            arrays[key] = np.asarray(val, dtype=np.float32)
    if arrays:
        _atomic_save_npz(path, arrays)


def load_optimizer_state(optimizer, path, target_dtype=None, model=None):
    require_mlx()
    p = Path(path)
    if not p.is_file():
        return False
    with np.load(p, allow_pickle=False) as archive:
        pairs = []
        for name in archive.files:
            arr = mx.array(archive[name])
            if target_dtype is not None and arr.ndim > 0:
                arr = arr.astype(target_dtype)
            pairs.append((name, arr))
    if not pairs:
        return False
    if model is not None:
        trainable = dict(tree_flatten(model.trainable_parameters()))
        loaded_params = set()
        for name, arr in pairs:
            if name in ("step", "learning_rate"):
                continue
            param_name, sep, _ = name.rpartition(".")
            if not sep or param_name not in trainable or tuple(arr.shape) != tuple(trainable[param_name].shape):
                return False
            loaded_params.add(param_name)
        if loaded_params != set(trainable.keys()):
            return False
    try:
        optimizer.state = tree_unflatten(pairs)
        return True
    except Exception:
        return False


def rotate_checkpoints(weights_path, model, optimizer, step, meta, keep=3):
    p = Path(weights_path)
    step_path = p.with_name(f"{p.stem}.step-{step:06d}{p.suffix}")
    save_weights(model, step_path)
    save_optimizer_state(optimizer, step_path.with_suffix(".opt.npz"))
    _atomic_write_text(step_path.with_suffix(".meta.json"), json.dumps(meta, indent=2))
    if keep > 0:
        pattern = f"{p.stem}.step-*{p.suffix}"
        existing = sorted(
            p for p in p.parent.glob(pattern)
            if ".opt." not in p.name and ".meta." not in p.name
        )
        for old in existing[:-keep]:
            old.unlink(missing_ok=True)
            old.with_suffix(".opt.npz").unlink(missing_ok=True)
            old.with_suffix(".meta.json").unlink(missing_ok=True)


def append_metric(metrics_path, record):
    path = Path(metrics_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


def apply_profile(args):
    profile_name = getattr(args, "profile", None)
    if not profile_name:
        return
    if profile_name not in MODEL_PROFILES:
        raise ValueError(f"unknown profile {profile_name!r}; expected one of {sorted(MODEL_PROFILES)}")
    for k, v in MODEL_PROFILES[profile_name].items():
        setattr(args, k, v)


def train(args):
    require_mlx()
    apply_profile(args)
    resume = getattr(args, "resume", False)
    n_layers = getattr(args, "n_layers", 1)
    n_heads = getattr(args, "n_heads", 1)
    batch_size = getattr(args, "batch_size", 1)
    ffn_hidden_size = getattr(args, "ffn_hidden_size", None)
    val_split = getattr(args, "val_split", 0.1)
    warmup_steps = getattr(args, "warmup_steps", None)
    dtype_name = resolve_dtype(getattr(args, "dtype", "fp32"))
    memory_budget_gb = float(getattr(args, "memory_budget_gb", 8.0))
    save_every = int(getattr(args, "save_every", 0))
    eval_every = int(getattr(args, "eval_every", 10))
    final_eval_full = bool(getattr(args, "final_eval_full", False))
    keep_checkpoints = int(getattr(args, "keep_checkpoints", 3))
    companion = _companion_paths(args.weights)
    metrics_path = getattr(args, "metrics_file", None) or companion["metrics"]

    target_layers = getattr(args, "target_layers", None) or n_layers
    expand_factor = float(getattr(args, "expand_factor", 1.0))
    tbptt_chunk = int(getattr(args, "tbptt_chunk", 0))
    train_last_layers = int(getattr(args, "train_last_layers", 0))
    if (not 1 <= args.hidden_size <= 4096 or not 1 <= n_layers <= 48 or not 1 <= target_layers <= 48 or
            not 1 <= n_heads <= args.hidden_size or args.hidden_size % n_heads):
        raise ValueError("hidden size must be divisible by positive layer/head counts")
    if ffn_hidden_size is not None and not 1 <= ffn_hidden_size <= 16384:
        raise ValueError("ffn_hidden_size is outside the supported bound")
    if resume and (not args.weights.is_file() or not args.tokenizer.is_file()):
        raise FileNotFoundError("resume requires an existing checkpoint and tokenizer")
    if not resume and not args.force and (args.weights.exists() or args.tokenizer.exists()):
        raise FileExistsError("weights or tokenizer already exists; pass --force to replace them")
    if not resume and not 262 <= args.vocab_size <= 1 << 20:
        raise ValueError("requested vocabulary is outside the supported bound")
    if not 1 <= batch_size <= 64:
        raise ValueError("batch size is outside the supported bound")
    if memory_budget_gb <= 0:
        raise ValueError("memory_budget_gb must be positive")
    if eval_every <= 0:
        raise ValueError("eval_every must be positive")

    texts = load_corpus(args.corpus)
    tokenizer = ByteBPETokenizer.load(args.tokenizer) if resume else ByteBPETokenizer().train(texts, args.vocab_size)
    if not resume and getattr(args, "strict_vocab", False) and tokenizer.vocab_size != args.vocab_size:
        raise ValueError(f"tokenizer produced {tokenizer.vocab_size} tokens; expected {args.vocab_size}")
    if not 262 <= tokenizer.vocab_size <= 1 << 20:
        raise ValueError("tokenizer vocabulary is outside the supported bound")

    loaded_weights = None
    prev_meta = {}
    base_hidden_size = args.hidden_size
    base_n_layers = n_layers
    base_n_heads = n_heads
    base_ffn = ffn_hidden_size
    arch = getattr(args, "arch", "v2")
    optimizer_name = getattr(args, "optimizer", "adam")
    mtp_weight = float(getattr(args, "mtp_weight", 0.0))
    distill_alpha = float(getattr(args, "distill_alpha", 0.0))
    distill_temp = float(getattr(args, "distill_temp", 2.0))
    teacher_logits_path = getattr(args, "teacher_logits", None)
    if resume:
        if companion["meta"].is_file():
            prev_meta = json.loads(companion["meta"].read_text(encoding="utf-8"))
            base_hidden_size = int(prev_meta.get("hidden_size", base_hidden_size))
            base_n_layers = int(prev_meta.get("n_layers", base_n_layers))
            base_n_heads = int(prev_meta.get("n_heads", base_n_heads))
            arch = str(prev_meta.get("arch", arch))
            if base_ffn is None and "ffn_hidden_size" in prev_meta:
                base_ffn = int(prev_meta["ffn_hidden_size"])
        with np.load(args.weights, allow_pickle=False) as archive:
            loaded_weights = [(name, mx.array(archive[name])) for name in archive.files]
            if "layers.0.alpha_proj.weight" in archive:
                arch = "deltanet"
            if base_ffn is None and "layers.0.mlp_gate.weight" in archive:
                base_ffn = int(archive["layers.0.mlp_gate.weight"].shape[0])

    eff_ffn = base_ffn if base_ffn is not None else 4 * base_hidden_size
    target_heads = max(base_n_heads + 1, int(math.ceil(base_n_heads * expand_factor))) if expand_factor > 1.0 else base_n_heads
    target_h = target_heads * (base_hidden_size // base_n_heads) if expand_factor > 1.0 else base_hidden_size
    target_ffn = max(eff_ffn + 1, int(round(eff_ffn * expand_factor))) if expand_factor > 1.0 else eff_ffn
    est_bytes = estimated_training_bytes(
        tokenizer.vocab_size, target_h, max(base_n_layers, target_layers), target_heads, args.block_size, batch_size, target_ffn, dtype=dtype_name, train_last_layers=train_last_layers
    )
    if est_bytes > int(memory_budget_gb * (1 << 30)):
        raise ValueError(f"estimated memory ({est_bytes / (1 << 30):.2f} GiB) exceeds the {memory_budget_gb:.1f} GiB training budget")

    train_texts, val_texts = split_documents(texts, val_split, args.seed)
    train_examples = make_batches(train_texts, tokenizer, args.block_size)
    val_examples = make_batches(val_texts, tokenizer, args.block_size)
    mx.random.seed(args.seed)
    randomizer = random.Random(args.seed)

    model = EVRModel(
        tokenizer.vocab_size, base_hidden_size,
        n_layers=base_n_layers, n_heads=base_n_heads, ffn_hidden_size=base_ffn,
        arch=arch, mtp_weight=mtp_weight,
    )
    if loaded_weights is not None:
        has_mtp_in_ckpt = any(k.startswith("mtp_proj.") for k, _ in loaded_weights)
        if mtp_weight > 0 and not has_mtp_in_ckpt:
            model.load_weights(loaded_weights, strict=False)
        else:
            model.load_weights(loaded_weights, strict=True)
        # Split-norm is part of the trained function: without restoring it, a
        # resumed chunk computes something else with the same weights.
        sizes = prev_meta.get("base_hidden_sizes") or []
        for layer, size in zip(model.layers, sizes):
            layer.base_hidden_size = size
    if expand_factor > 1.0:
        model = expand_model_width(model, expand_factor)
    if target_layers > model.n_layers:
        model = expand_model_depth(model, target_layers)
    if getattr(args, "reset_norm_width", False):
        for layer in model.layers:
            layer.base_hidden_size = None
        print("reset_norm_width: all layers now normalize on the full hidden size "
              "(matches what libevr computes)", file=sys.stderr)
    compute_dtype = _mlx_dtype(dtype_name)
    if dtype_name != "fp32":
        model.update(tree_map(lambda p: p.astype(compute_dtype), model.parameters()))
    if train_last_layers > 0 and train_last_layers < model.n_layers:
        model.embedding.freeze(recurse=True)
        for layer in model.layers[:-train_last_layers]:
            layer.freeze(recurse=True)

    anchors = dict(tree_flatten(model.parameters()))
    if optimizer_name == "muon":
        optimizer = MuonAdamW(learning_rate=args.learning_rate)
    else:
        optimizer = optim.Adam(learning_rate=args.learning_rate)
    if resume and expand_factor <= 1.0 and model.n_layers == base_n_layers:
        load_optimizer_state(
            optimizer, companion["opt"], target_dtype=compute_dtype if dtype_name != "fp32" else None, model=model
        )

    teacher_logits_arr = None
    if teacher_logits_path and distill_alpha > 0:
        with np.load(teacher_logits_path, allow_pickle=False) as t_arc:
            if "logits" in t_arc:
                teacher_logits_arr = mx.array(t_arc["logits"], dtype=mx.float32)

    run_id = getattr(args, "run_id", None) or prev_meta.get("run_id") or uuid.uuid4().hex[:12]
    stage_id = getattr(args, "stage_id", None) or prev_meta.get("stage_id")
    corpus_sha = _file_sha256(args.corpus)

    value_and_grad = nn.value_and_grad(
        model,
        lambda current, x, y, t_logits=None: loss_for(
            current, x, y, anchors, args.anchor_strength,
            tbptt_chunk=tbptt_chunk, mtp_weight=mtp_weight,
            teacher_logits=t_logits, distill_alpha=distill_alpha, distill_temp=distill_temp,
        ),
    )
    val_limit = len(val_examples) if args.eval_batches <= 0 else min(args.eval_batches * batch_size, len(val_examples))
    eval_batches = pack_minibatches(val_examples[:val_limit], batch_size)
    initial_loss = evaluate(model, eval_batches) if resume else None
    if initial_loss is not None:
        print(f"initial evaluation loss={initial_loss:.4f} perplexity={math.exp(min(initial_loss, 20)):.2f}")

    start_step = int(prev_meta.get("step", 0)) if resume else 0
    steps_per_epoch = max(1, math.ceil(len(train_examples) / batch_size))
    burst_steps = args.max_steps if args.max_steps else args.epochs * steps_per_epoch
    target_step = start_step + burst_steps if args.max_steps else None
    total_steps = max(int(prev_meta.get("total_steps", 0)), target_step or (start_step + burst_steps))
    grad_accum = getattr(args, "grad_accum", 1)
    if not 1 <= grad_accum <= 64:
        raise ValueError("grad_accum is outside the supported bound")
    if warmup_steps is None:
        warmup_steps = min(50, max(1, total_steps // 10)) if total_steps >= 10 else 0

    best_val_loss = float(prev_meta.get("best_val_loss", initial_loss if initial_loss is not None else float("inf")))
    if resume and initial_loss is not None and not math.isfinite(best_val_loss):
        best_val_loss = initial_loss
    best_weights = None
    step = start_step
    epoch = 0
    accum_count = 0
    accum_loss = 0.0
    accum_grads = None
    while (step < target_step) if target_step is not None else (epoch < args.epochs):
        randomizer.shuffle(train_examples)
        for batch_idx, (xs, ys) in enumerate(pack_minibatches(train_examples, batch_size)):
            t_slice = None
            if teacher_logits_arr is not None and teacher_logits_arr.shape[0] > batch_idx:
                t_slice = teacher_logits_arr[batch_idx:batch_idx + xs.shape[0], :xs.shape[1], :]
                if t_slice.shape[:2] != xs.shape:
                    t_slice = None
            loss, gradients = value_and_grad(model, xs, ys, t_slice)
            loss_value = float(np.asarray(loss.astype(mx.float32)))
            if not math.isfinite(loss_value):
                raise FloatingPointError("training loss became non-finite; no checkpoint was written")
            mx.eval(loss, gradients)
            accum_loss += loss_value
            accum_grads = gradients if accum_grads is None else tree_map(
                lambda total, current: total + current, accum_grads, gradients
            )
            accum_count += 1
            if accum_count < grad_accum:
                continue
            optimizer.learning_rate = learning_rate_for_step(step, total_steps, args.learning_rate, warmup_steps)
            mean_loss = accum_loss / accum_count
            mean_grads = tree_map(lambda g: g / accum_count, accum_grads) if accum_count > 1 else accum_grads
            mean_grads, _ = optim.clip_grad_norm(mean_grads, args.max_grad_norm)
            optimizer.update(model, mean_grads)
            mx.eval(model.parameters(), optimizer.state)
            accum_count = 0
            accum_loss = 0.0
            accum_grads = None
            step += 1
            if step % eval_every == 0 or (not resume and step == start_step + 1):
                val_loss = evaluate(model, eval_batches)
                train_ppl = math.exp(min(mean_loss, 20))
                val_ppl = math.exp(min(val_loss, 20))
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    # Both consumers of this snapshot (reload and best-save) are gated
                    # on not resume, so copying ~hidden*vocab weights on a resumed
                    # chunk only spends RAM the memory budget never counts.
                    if not resume:
                        best_weights = list(dense_weights_dict(model).items())
                    if save_every > 0:
                        save_weights(model, companion["best"])
                append_metric(metrics_path, {
                    "step": step,
                    "run_id": run_id,
                    "stage_id": stage_id,
                    "lr": float(optimizer.learning_rate),
                    "train_loss": round(mean_loss, 6),
                    "train_ppl": round(train_ppl, 4),
                    "val_loss": round(val_loss, 6),
                    "val_ppl": round(val_ppl, 4),
                    "dtype": dtype_name,
                })
                print(
                    f"step={step} lr={float(optimizer.learning_rate):.2e} "
                    f"train_loss={mean_loss:.4f} train_ppl={train_ppl:.2f} "
                    f"val_loss={val_loss:.4f} val_ppl={val_ppl:.2f}"
                )
            if save_every > 0 and step % save_every == 0:
                meta_snap = {
                    "step": step,
                    "total_steps": total_steps,
                    "best_val_loss": best_val_loss,
                    "arch": model.arch,
                    "optimizer": optimizer_name,
                    "dtype": dtype_name,
                    "vocab_size": tokenizer.vocab_size,
                    "hidden_size": model.hidden_size,
                    "n_layers": model.n_layers,
                    "n_heads": model.n_heads,
                    "ffn_hidden_size": model.ffn_hidden_size,
                    "base_hidden_sizes": [layer.base_hidden_size for layer in model.layers],
                    "run_id": run_id,
                    "stage_id": stage_id,
                    "corpus_sha256": corpus_sha,
                }
                rotate_checkpoints(args.weights, model, optimizer, step, meta_snap, keep=keep_checkpoints)
            if target_step is not None and step >= target_step:
                break
        epoch += 1

    if accum_count > 0 and (target_step is None or step < target_step):
        optimizer.learning_rate = learning_rate_for_step(step, total_steps, args.learning_rate, warmup_steps)
        mean_grads = tree_map(lambda g: g / accum_count, accum_grads) if accum_count > 1 else accum_grads
        mean_grads, _ = optim.clip_grad_norm(mean_grads, args.max_grad_norm)
        optimizer.update(model, mean_grads)
        mx.eval(model.parameters(), optimizer.state)
        step += 1

    final_loss = evaluate(model, eval_batches)
    if best_weights is not None and best_val_loss < final_loss and not resume:
        model.load_weights([(name, mx.array(arr, dtype=compute_dtype)) for name, arr in best_weights], strict=True)
        final_loss = best_val_loss
    print(f"evaluation loss={final_loss:.4f} perplexity={math.exp(min(final_loss, 20)):.2f}")
    final_full_loss = final_loss if args.eval_batches <= 0 else None
    if final_eval_full and args.eval_batches > 0:
        full_eval_batches = pack_minibatches(val_examples, batch_size)
        final_full_loss = evaluate(model, full_eval_batches)
        print(f"full evaluation loss={final_full_loss:.4f} perplexity={math.exp(min(final_full_loss, 20)):.2f}")
    max_loss_increase = getattr(args, "max_loss_increase", None)
    if resume and max_loss_increase is not None and final_loss > initial_loss + max_loss_increase:
        raise TrainingRejected("resume update exceeded the configured loss-increase bound")
    args.tokenizer.parent.mkdir(parents=True, exist_ok=True)
    args.weights.parent.mkdir(parents=True, exist_ok=True)
    if not resume:
        tokenizer.save(args.tokenizer)
    tokenizer_sha = _file_sha256(args.tokenizer)
    save_weights(model, args.weights, dtype_name=dtype_name)
    if best_weights is not None and not resume:
        save_weights(model, companion["best"], dtype_name=dtype_name)
    save_optimizer_state(optimizer, companion["opt"])
    _atomic_write_text(companion["meta"], json.dumps({
        "step": step,
        "total_steps": total_steps,
        "best_val_loss": best_val_loss,
        "final_val_loss": final_loss,
        "final_full_val_loss": final_full_loss,
        "arch": model.arch,
        "optimizer": optimizer_name,
        "dtype": dtype_name,
        "vocab_size": tokenizer.vocab_size,
        "hidden_size": model.hidden_size,
        "n_layers": model.n_layers,
        "n_heads": model.n_heads,
        "ffn_hidden_size": model.ffn_hidden_size,
        "base_hidden_sizes": [layer.base_hidden_size for layer in model.layers],
        "run_id": run_id,
        "stage_id": stage_id,
        "parent_checkpoint": str(args.weights) if resume else None,
        "corpus_sha256": corpus_sha,
        "tokenizer_sha256": tokenizer_sha,
    }, indent=2))
    origin = "resumed" if resume else "random-initialized prototype"
    print(f"saved {origin} weights to {args.weights}")
    return step


def kl_distillation_loss(student_logits, teacher_logits, temperature: float = 2.0):
    """KL(softmax(teacher/T) || softmax(student/T)) * T^2."""
    t = max(float(temperature), 1e-3)
    s_log_probs = nn.log_softmax(student_logits.astype(mx.float32) / t, axis=-1)
    t_log_probs = nn.log_softmax(teacher_logits.astype(mx.float32) / t, axis=-1)
    t_probs = mx.exp(t_log_probs)
    kl = mx.sum(t_probs * (t_log_probs - s_log_probs), axis=-1)
    return mx.mean(kl) * (t * t)


def loss_for(model, inputs, targets, anchors, anchor_strength, tbptt_chunk: int = 0,
             mtp_weight: float = 0.0, teacher_logits=None, distill_alpha: float = 0.0,
             distill_temp: float = 2.0):
    hidden = model.encode_hidden(inputs, tbptt_chunk=tbptt_chunk)
    logits = model.lm_head(hidden).astype(mx.float32)
    next_token_loss = nn.losses.cross_entropy(logits, targets, reduction="mean")
    if teacher_logits is not None and distill_alpha > 0.0:
        kl = kl_distillation_loss(logits, teacher_logits, temperature=distill_temp)
        total_loss = (1.0 - distill_alpha) * next_token_loss + distill_alpha * kl
    else:
        total_loss = next_token_loss
    if mtp_weight > 0.0 and getattr(model, "mtp_proj", None) is not None and hidden.shape[-2] > 1:
        mtp_h = rms_norm(hidden[..., :-1, :] + model.mtp_proj(hidden[..., :-1, :]))
        mtp_logits = model.lm_head(mtp_h).astype(mx.float32)
        mtp_loss = nn.losses.cross_entropy(mtp_logits, targets[..., 1:], reduction="mean")
        total_loss = total_loss + mtp_weight * mtp_loss
    if anchor_strength <= 0:
        return total_loss
    current = dict(tree_flatten(model.parameters()))
    anchor_loss = sum(mx.sum((current[name].astype(mx.float32) - initial.astype(mx.float32)) ** 2) for name, initial in anchors.items())
    return total_loss + anchor_strength * anchor_loss / len(anchors)


def evaluate(model, batches):
    losses = []
    for inputs, targets in batches:
        loss = nn.losses.cross_entropy(model(inputs).astype(mx.float32), targets, reduction="mean")
        mx.eval(loss)
        losses.append(float(np.asarray(loss)))
    return sum(losses) / len(losses)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=sorted(MODEL_PROFILES), default=None, help="named architecture preset (27m, 200m, 385m)")
    parser.add_argument("--arch", choices=("v2", "deltanet"), default="v2", help="layer architecture: v2 (legacy EVR) or deltanet (EVRv3 Gated DeltaNet)")
    parser.add_argument("--optimizer", choices=("adam", "muon"), default="adam", help="optimizer: adam or muon (Newton-Schulz + AdamW)")
    parser.add_argument("--mtp-weight", type=float, default=0.0, help="Multi-Token Prediction (t+2) auxiliary loss weight (0 disables)")
    parser.add_argument("--distill-alpha", type=float, default=0.0, help="KL teacher distillation blend weight in [0, 1]")
    parser.add_argument("--distill-temp", type=float, default=2.0, help="KL distillation softmax temperature")
    parser.add_argument("--teacher-logits", type=Path, default=None, help="optional .npz file containing teacher logits array")
    parser.add_argument("--corpus", type=Path, default=Path("evr/corpus.generated.jsonl"))
    parser.add_argument("--tokenizer", type=Path, default=Path("evr/tokenizer.json"))
    parser.add_argument("--weights", type=Path, default=Path("evr/model.npz"))
    parser.add_argument("--metrics-file", type=Path, default=None)
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--n-layers", type=int, default=6)
    parser.add_argument("--n-heads", type=int, default=8)
    parser.add_argument("--ffn-hidden-size", type=int, default=None)
    parser.add_argument("--dtype", choices=("fp32", "bf16", "fp16"), default="fp32")
    parser.add_argument("--memory-budget-gb", type=float, default=8.0)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--val-split", type=float, default=0.1)
    parser.add_argument("--eval-batches", type=int, default=0, help="0 evaluates full validation set")
    parser.add_argument("--eval-every", type=int, default=10, help="run validation evaluation every N optimizer steps")
    parser.add_argument("--final-eval-full", action="store_true", help="also evaluate the full validation split once at the end when --eval-batches > 0")
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--keep-checkpoints", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--anchor-strength", type=float, default=1e-5)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--resume", action="store_true", help="continue from an existing matching checkpoint")
    parser.add_argument("--expand-factor", type=float, default=1.0, help="SCALE width expansion factor (>1.0 freezes old W and W12=0)")
    parser.add_argument("--reset-norm-width", action="store_true", help="after resuming, normalize on the full hidden size (what libevr computes) instead of the pre-expansion slice; required before a grown checkpoint can be exported")
    parser.add_argument("--target-layers", type=int, default=None, help="residual-preserving depth expansion target layers")
    parser.add_argument("--run-id", type=str, default=None, help="lineage run identifier")
    parser.add_argument("--stage-id", type=str, default=None, help="lineage stage identifier")
    parser.add_argument("--tbptt-chunk", type=int, default=0, help="truncate BPTT gradients every N tokens (0 disables)")
    parser.add_argument("--train-last-layers", type=int, default=0, help="freeze embedding and earlier layers, training only the last N layers + lm_head (0 trains all)")
    parser.add_argument("--max-loss-increase", type=float, default=0.05)
    parser.add_argument("--strict-vocab", action="store_true", help="fail early if tokenizer does not reach --vocab-size")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    apply_profile(args)
    if (not 262 <= args.vocab_size <= 1 << 20 or not 1 <= args.hidden_size <= 4096 or
            not 1 <= args.n_layers <= 48 or not 1 <= args.n_heads <= args.hidden_size or
            args.hidden_size % args.n_heads or args.block_size <= 0 or args.epochs <= 0 or
            args.eval_batches < 0 or args.eval_every <= 0 or args.max_steps < 0 or not 1 <= args.batch_size <= 64):
        parser.error("hidden size, block size, epochs, and eval-every must be positive; eval batches and max steps cannot be negative")
    if not all(math.isfinite(value) for value in (args.anchor_strength, args.learning_rate, args.max_grad_norm, args.max_loss_increase, args.val_split, args.memory_budget_gb)):
        parser.error("training rates must be finite")
    if args.anchor_strength < 0 or args.learning_rate <= 0 or args.max_grad_norm <= 0 or args.max_loss_increase < 0 or not 0.0 <= args.val_split < 1.0 or args.memory_budget_gb <= 0:
        parser.error("training rates, memory budget, and gradient bound must be positive")
    try:
        train(args)
    except (OSError, ValueError, FloatingPointError, FileExistsError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
