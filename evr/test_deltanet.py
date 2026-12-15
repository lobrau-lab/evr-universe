#!/usr/bin/env python3
"""Tests for EVRv3 Gated DeltaNet, MuonAdamW, MTP, KL distillation, and native libevr parity."""
from __future__ import annotations

import contextlib
import ctypes
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from evr.corpus import write_corpus
from evr.export_evrbin import export_model, load_evrbin
from evr.tokenizer import ByteBPETokenizer
from evr.train import (
    MLX_AVAILABLE,
    EVRModel,
    GatedDeltaNetLayer,
    MuonAdamW,
    kl_distillation_loss,
    loss_for,
    save_weights,
    train,
)

if MLX_AVAILABLE:
    import mlx.core as mx
    import mlx.nn as nn


@unittest.skipUnless(MLX_AVAILABLE, "MLX/Metal unavailable")
class DeltaNetArchitectureTests(unittest.TestCase):
    def test_chunkwise_parallel_matches_step_recurrent_exactly(self) -> None:
        mx.random.seed(42)
        layer = GatedDeltaNetLayer(hidden_size=32, n_heads=4, ffn_hidden_size=64, chunk_size=8)
        x = mx.random.normal((2, 20, 32), dtype=mx.float32) * 0.5
        parallel_out = layer.forward_sequence(x)
        mx.eval(parallel_out)

        state = mx.zeros((2, 4, 8, 8), dtype=mx.float32)
        cq = mx.zeros((2, 32, 3), dtype=mx.float32)
        ck = mx.zeros((2, 32, 3), dtype=mx.float32)
        cv = mx.zeros((2, 32, 3), dtype=mx.float32)
        steps = []
        for t in range(20):
            y_t, state, cq, ck, cv = layer.step_recurrent(x[:, t, :], state, cq, ck, cv)
            steps.append(y_t)
        recurrent_out = mx.stack(steps, axis=1)
        mx.eval(recurrent_out)

        max_diff_gpu = float(np.max(np.abs(np.asarray(parallel_out) - np.asarray(recurrent_out))))
        self.assertLess(max_diff_gpu, 5e-3, f"GPU chunkwise vs recurrent max_diff={max_diff_gpu}")

        with mx.stream(mx.cpu):
            parallel_cpu = layer.forward_sequence(x)
            mx.eval(parallel_cpu)
            state = mx.zeros((2, 4, 8, 8), dtype=mx.float32)
            cq = mx.zeros((2, 32, 3), dtype=mx.float32)
            ck = mx.zeros((2, 32, 3), dtype=mx.float32)
            cv = mx.zeros((2, 32, 3), dtype=mx.float32)
            cpu_steps = []
            for t in range(20):
                y_t, state, cq, ck, cv = layer.step_recurrent(x[:, t, :], state, cq, ck, cv)
                cpu_steps.append(y_t)
            recurrent_cpu = mx.stack(cpu_steps, axis=1)
            mx.eval(recurrent_cpu)
        max_diff_cpu = float(np.max(np.abs(np.asarray(parallel_cpu) - np.asarray(recurrent_cpu))))
        self.assertLess(max_diff_cpu, 1e-5, f"CPU chunkwise vs recurrent max_diff={max_diff_cpu}")

    def test_muon_mtp_and_kl_distillation_train_cleanly(self) -> None:
        mx.random.seed(7)
        model = EVRModel(vocab_size=64, hidden_size=32, n_layers=2, n_heads=4, arch="deltanet", mtp_weight=0.3)
        inputs = mx.array([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=mx.int32)
        targets = mx.array([[2, 3, 4, 5, 6, 7, 8, 9]], dtype=mx.int32)
        teacher_logits = mx.random.normal((1, 8, 64), dtype=mx.float32)
        opt = MuonAdamW(learning_rate=5e-3)

        def _loss(m, x, y):
            return loss_for(
                m, x, y, {}, 0.0, mtp_weight=0.3,
                teacher_logits=teacher_logits, distill_alpha=0.5, distill_temp=2.0,
            )

        vg = nn.value_and_grad(model, _loss)
        losses = []
        for _ in range(5):
            loss, grads = vg(model, inputs, targets)
            opt.update(model, grads)
            mx.eval(loss, model.parameters(), opt.state)
            losses.append(float(np.asarray(loss)))
        self.assertTrue(all(np.isfinite(v) for v in losses))
        self.assertLess(losses[-1], losses[0])

    def test_end_to_end_deltanet_train_export_and_libevr_parity(self) -> None:
        lib_path = Path(__file__).resolve().parent / "libevr.dylib"
        if not lib_path.is_file():
            self.skipTest("libevr.dylib not built")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            corpus = root / "corpus.jsonl"
            weights = root / "model.npz"
            tok_path = root / "tokenizer.json"
            evrbin = root / "model.evrbin"
            evrbin_i8 = root / "model-i8.evrbin"
            write_corpus([
                "<|usr|>Write hello<|evr|>print('hello')<|verify|>PASS",
                "<|usr|>Add 1+2<|evr|>3<|verify|>PASS",
            ], corpus)
            args = SimpleNamespace(
                corpus=corpus, weights=weights, tokenizer=tok_path, vocab_size=262,
                hidden_size=32, n_layers=2, n_heads=4, ffn_hidden_size=64,
                block_size=16, batch_size=1, epochs=1, max_steps=3, eval_batches=1,
                learning_rate=3e-3, anchor_strength=0.0, max_grad_norm=1.0,
                seed=7, force=False, resume=False, max_loss_increase=1.0,
                arch="deltanet", optimizer="muon", mtp_weight=0.3,
            )
            with contextlib.redirect_stdout(io.StringIO()):
                train(args)

            state_size = 2 * 4 * 8 * 8
            export_model(weights, tok_path, evrbin, 32, state_size, num_layers=2, num_heads=4, force=True, quantize="fp32")
            export_model(weights, tok_path, evrbin_i8, 32, state_size, num_layers=2, num_heads=4, force=True, quantize="int8")

            loaded = load_evrbin(evrbin)
            self.assertEqual(loaded["metadata"]["architecture"]["arch_version"], 3)
            self.assertEqual(loaded["metadata"]["architecture"]["arch"], "deltanet")
            self.assertFalse(any(k.startswith("mtp_proj.") for k in loaded["tensors"]))

            # Reload into MLX and compare logits token-by-token against native libevr.dylib
            tok = ByteBPETokenizer.load(tok_path)
            model = EVRModel(tok.vocab_size, 32, n_layers=2, n_heads=4, ffn_hidden_size=64, arch="deltanet")
            with np.load(weights, allow_pickle=False) as arc:
                model.load_weights([(k, mx.array(arc[k])) for k in arc.files if not k.startswith("mtp_proj.")], strict=True)
            seq = [257, 65, 66, 67, 68, 69]
            with mx.stream(mx.cpu):
                mlx_logits = np.asarray(model(mx.array(seq, dtype=mx.int32)))

            lib = ctypes.CDLL(str(lib_path))
            lib.evr_init.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
            lib.evr_init.restype = ctypes.c_void_p
            lib.evr_step.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float)]
            lib.evr_step.restype = ctypes.c_int
            lib.evr_free.argtypes = [ctypes.c_void_p]

            err = ctypes.create_string_buffer(512)
            handle = lib.evr_init(str(evrbin).encode(), err, 512)
            self.assertTrue(handle, f"evr_init failed: {err.value.decode()}")
            try:
                out_buf = (ctypes.c_float * tok.vocab_size)()
                ent = ctypes.c_float()
                conf = ctypes.c_float()
                for idx, tid in enumerate(seq):
                    rc = lib.evr_step(handle, tid, out_buf, tok.vocab_size, ctypes.byref(ent), ctypes.byref(conf))
                    self.assertEqual(rc, 0)
                    c_logits = np.ctypeslib.as_array(out_buf)
                    max_diff = float(np.max(np.abs(c_logits - mlx_logits[idx])))
                    self.assertLess(max_diff, 1e-4, f"step {idx} libevr vs MLX max_diff={max_diff}")
            finally:
                lib.evr_free(handle)


if __name__ == "__main__":
    unittest.main()
