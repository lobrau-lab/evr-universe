import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from evr.corpus import write_corpus
from evr.train import MLX_AVAILABLE, EVRModel, TrainingRejected, rms_norm, train

if MLX_AVAILABLE:
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten


class BurstTrainerUnitTests(unittest.TestCase):
    def test_profiles_dtype_and_memory_budget(self):
        from evr.train import MODEL_PROFILES, estimated_training_bytes, iter_corpus_texts, resolve_dtype

        self.assertEqual(set(MODEL_PROFILES), {"27m", "200m", "385m", "385m-en", "500m-en"})
        self.assertEqual(MODEL_PROFILES["385m-en"]["vocab_size"], 16384)
        self.assertEqual(MODEL_PROFILES["385m-en"]["n_layers"], 18)
        self.assertEqual(MODEL_PROFILES["500m-en"]["vocab_size"], 16384)
        self.assertEqual(resolve_dtype("bfloat16"), "bf16")
        with self.assertRaises(ValueError):
            resolve_dtype("int4")

        fp32_bytes = estimated_training_bytes(16384, 768, 12, 12, 256, batch_size=2, dtype="fp32")
        bf16_bytes = estimated_training_bytes(16384, 768, 12, 12, 256, batch_size=2, dtype="bf16")
        self.assertLess(bf16_bytes, fp32_bytes)

        stage5_full = estimated_training_bytes(32768, 4096, 42, 32, 8, batch_size=1, dtype="bf16")
        stage5_last1 = estimated_training_bytes(32768, 4096, 42, 32, 8, batch_size=1, dtype="bf16", train_last_layers=1)
        self.assertLess(stage5_last1, stage5_full)
        self.assertLess(stage5_last1, 31 * (1 << 30))

        with tempfile.TemporaryDirectory() as directory:
            corpus = Path(directory) / "corpus.jsonl"
            write_corpus(["<|usr|>hello<|evr|>world", "<|usr|>second<|evr|>ok"], corpus)
            self.assertEqual(len(list(iter_corpus_texts(corpus))), 2)


@unittest.skipUnless(MLX_AVAILABLE, "MLX/Metal unavailable")
class TrainingModelTests(unittest.TestCase):
    def test_forward_returns_finite_logits_for_each_input_token(self):
        model = EVRModel(vocab_size=16, hidden_size=4)
        logits = model(mx.array([1, 2, 3], dtype=mx.int32))
        mx.eval(logits)
        self.assertEqual(logits.shape, (3, 16))
        self.assertTrue(np.isfinite(np.asarray(logits)).all())

    def test_one_clipped_training_step_updates_parameters(self):
        model = EVRModel(vocab_size=16, hidden_size=4)
        inputs = mx.array([1, 2], dtype=mx.int32)
        targets = mx.array([2, 3], dtype=mx.int32)
        value_and_grad = nn.value_and_grad(
            model, lambda current, x, y: nn.losses.cross_entropy(current(x), y, reduction="mean")
        )
        loss, gradients = value_and_grad(model, inputs, targets)
        gradients, _ = optim.clip_grad_norm(gradients, 1.0)
        optimizer = optim.Adam(learning_rate=1e-3)
        optimizer.update(model, gradients)
        mx.eval(loss, model.parameters(), optimizer.state)
        self.assertTrue(np.isfinite(np.asarray(loss)).all())

    def test_rms_norm_returns_unit_root_mean_square(self):
        values = mx.array([1.0, 2.0, 3.0], dtype=mx.float32)
        normalized = rms_norm(values)
        mx.eval(normalized)
        self.assertAlmostEqual(float(np.mean(np.asarray(normalized) ** 2)), 1.0, places=4)

    def test_six_layer_eight_head_model_has_recurrent_state_and_finite_logits(self):
        model = EVRModel(vocab_size=64, hidden_size=32, n_layers=6, n_heads=8)
        logits = model(mx.array([1, 2], dtype=mx.int32))
        mx.eval(logits)
        self.assertEqual(logits.shape, (2, 64))
        self.assertTrue(np.isfinite(np.asarray(logits)).all())
        params = dict(tree_flatten(model.parameters()))
        self.assertIn("layers.5.query.weight", params)
        self.assertIn("layers.5.mlp_gate.weight", params)

    def test_batched_forward_matches_unbatched_and_tracks_lr_warmup(self):
        from evr.train import learning_rate_for_step, split_train_val

        model = EVRModel(vocab_size=32, hidden_size=8, n_layers=2, n_heads=2)
        seq = mx.array([1, 2, 3, 4], dtype=mx.int32)
        batched = model(mx.stack([seq, seq], axis=0))
        single = model(seq)
        mx.eval(batched, single)
        self.assertEqual(batched.shape, (2, 4, 32))
        # Batched GEMM and unbatched GEMV can use different reduction orders
        # across CPU/Metal backends; preserve a tight but backend-portable tolerance.
        self.assertTrue(np.allclose(np.asarray(batched[0]), np.asarray(single), atol=5e-3, rtol=1e-4))
        self.assertLess(learning_rate_for_step(0, 100, 1e-3, 10), 1e-3)
        self.assertAlmostEqual(learning_rate_for_step(9, 100, 1e-3, 10), 1e-3, places=6)
        train_ex, val_ex = split_train_val(list(range(10)), 0.2, seed=7)
        self.assertEqual((len(train_ex), len(val_ex)), (8, 2))

    def test_resume_rejection_keeps_the_previous_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = root / "corpus.jsonl"
            weights = root / "model.npz"
            tokenizer = root / "tokenizer.json"
            write_corpus(["<|usr|>Compute 2 + 2.<|evr|>4<|verify|>PASS"], corpus)
            args = SimpleNamespace(
                corpus=corpus, weights=weights, tokenizer=tokenizer, vocab_size=262,
                hidden_size=4, block_size=8, epochs=1, max_steps=1, eval_batches=1,
                learning_rate=1e-3, anchor_strength=1e-5, max_grad_norm=1.0,
                seed=7, force=False, resume=False, max_loss_increase=0.0,
            )
            with contextlib.redirect_stdout(io.StringIO()):
                train(args)
            previous = weights.read_bytes()
            args.resume = True
            args.force = True
            with patch("evr.train.evaluate", side_effect=[1.0, 2.0]):
                with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(TrainingRejected):
                    train(args)
            self.assertEqual(weights.read_bytes(), previous)

    def test_max_steps_is_exact_even_when_corpus_has_fewer_batches(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = root / "corpus.jsonl"
            weights = root / "model.npz"
            tokenizer = root / "tokenizer.json"
            write_corpus([
                "<|usr|>A short deterministic sample.<|eom|>",
                "<|usr|>A second short sample.<|eom|>",
            ], corpus)
            args = SimpleNamespace(
                corpus=corpus, weights=weights, tokenizer=tokenizer, vocab_size=262,
                hidden_size=4, n_layers=1, n_heads=1, block_size=1024, batch_size=2, epochs=1,
                max_steps=3, eval_batches=1, learning_rate=1e-3,
                anchor_strength=0.0, max_grad_norm=1.0, seed=7, force=False,
                resume=False, max_loss_increase=0.0,
            )
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(train(args), 3)


    def test_burst_resume_restores_step_optimizer_and_rotates_checkpoints(self):
        import json as _json

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = root / "corpus.jsonl"
            weights = root / "model.npz"
            tokenizer = root / "tokenizer.json"
            write_corpus([
                "<|usr|>Compute 2 + 2.<|evr|>4<|verify|>PASS",
                "<|usr|>Compute 3 + 3.<|evr|>6<|verify|>PASS",
            ], corpus)
            args = SimpleNamespace(
                corpus=corpus, weights=weights, tokenizer=tokenizer, vocab_size=262,
                hidden_size=4, n_layers=1, n_heads=1, block_size=8, batch_size=1, epochs=1,
                max_steps=2, eval_batches=1, learning_rate=1e-3, anchor_strength=0.0,
                max_grad_norm=1.0, seed=7, force=False, resume=False,
                max_loss_increase=1.0, dtype="bf16", memory_budget_gb=4.0,
                save_every=2, keep_checkpoints=1,
            )
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(train(args), 2)
            self.assertTrue(weights.with_suffix(".opt.npz").is_file())
            self.assertTrue(weights.with_suffix(".meta.json").is_file())
            self.assertTrue(weights.with_suffix(".metrics.jsonl").is_file())
            self.assertTrue((root / "model.step-000002.npz").is_file())

            args.resume = True
            args.force = True
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(train(args), 4)
            meta = _json.loads(weights.with_suffix(".meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["step"], 4)
            self.assertEqual(meta["dtype"], "bf16")
            self.assertFalse((root / "model.step-000002.npz").exists())
            self.assertTrue((root / "model.step-000004.npz").is_file())


    def test_scale_expansion_preserves_function_and_freezes_base_weights(self):
        from evr.train import expand_model_width

        model = EVRModel(vocab_size=32, hidden_size=8, n_layers=1, n_heads=2)
        seq = mx.array([1, 2, 3, 4], dtype=mx.int32)
        before_logits = model(seq)
        mx.eval(before_logits)

        expand_model_width(model, 1.5)
        self.assertEqual(model.hidden_size, 12)
        after_logits = model(seq)
        mx.eval(after_logits)
        self.assertTrue(np.allclose(np.asarray(before_logits), np.asarray(after_logits), atol=1e-5))

        w_old_before = np.array(model.layers[0].query.w_old)
        value_and_grad = nn.value_and_grad(
            model, lambda m, x, y: nn.losses.cross_entropy(m(x, tbptt_chunk=2), y, reduction="mean")
        )
        loss, grads = value_and_grad(model, seq, mx.array([2, 3, 4, 5], dtype=mx.int32))
        optimizer = optim.Adam(learning_rate=1e-2)
        optimizer.update(model, grads)
        mx.eval(loss, model.parameters(), optimizer.state)
        self.assertTrue(np.isfinite(float(np.asarray(loss))))
        self.assertTrue(np.allclose(np.asarray(model.layers[0].query.w_old), w_old_before))

    def test_depth_expansion_preserves_function_and_materializes_scale_weights(self):
        import json as _json
        from evr.export_evrbin import export_model, load_evrbin
        from evr.train import dense_weights_dict, expand_model_depth, expand_model_width

        model = EVRModel(vocab_size=32, hidden_size=8, n_layers=1, n_heads=2)
        seq = mx.array([1, 2, 3, 4], dtype=mx.int32)
        before_logits = model(seq)
        mx.eval(before_logits)

        expand_model_width(model, 1.5)
        expand_model_depth(model, 3)
        self.assertEqual(model.n_layers, 3)
        after_logits = model(seq)
        mx.eval(after_logits)
        self.assertTrue(np.allclose(np.asarray(before_logits), np.asarray(after_logits), atol=1e-5))

        dense = dense_weights_dict(model)
        self.assertIn("layers.0.query.weight", dense)
        self.assertIn("layers.2.mlp_down.weight", dense)
        self.assertEqual(dense["layers.0.query.weight"].shape, (12, 12))
        self.assertEqual(dense["lm_head.weight"].shape, (32, 12))

        reloaded = EVRModel(vocab_size=32, hidden_size=12, n_layers=3, n_heads=3)
        reloaded.load_weights([(k, mx.array(v)) for k, v in dense.items()], strict=True)
        # Verify exact equivalence with SCALELinear split-norm state, and finite logits under standard full-width norm
        reloaded.layers[0].base_hidden_size = 8
        reloaded_logits = reloaded(seq)
        mx.eval(reloaded_logits)
        self.assertTrue(np.allclose(np.asarray(after_logits), np.asarray(reloaded_logits), atol=1e-5))
        reloaded.layers[0].base_hidden_size = None
        std_logits = reloaded(seq)
        mx.eval(std_logits)
        self.assertTrue(np.isfinite(np.asarray(std_logits)).all())

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = root / "corpus.jsonl"
            weights = root / "model.npz"
            tokenizer = root / "tokenizer.json"
            write_corpus([
                "<|usr|>Compute 2 + 2.<|evr|>4<|verify|>PASS",
                "<|usr|>Compute 3 + 3.<|evr|>6<|verify|>PASS",
            ], corpus)
            args = SimpleNamespace(
                corpus=corpus, weights=weights, tokenizer=tokenizer, vocab_size=262,
                hidden_size=4, n_layers=1, n_heads=1, block_size=8, batch_size=1, epochs=1,
                max_steps=1, eval_batches=1, learning_rate=1e-3, anchor_strength=0.0,
                max_grad_norm=1.0, seed=7, force=False, resume=False,
                max_loss_increase=1.0, dtype="fp32", memory_budget_gb=4.0,
                save_every=0, keep_checkpoints=1, run_id="run-1", stage_id="stage-1",
            )
            with contextlib.redirect_stdout(io.StringIO()):
                train(args)
            args.resume = True
            args.force = True
            args.expand_factor = 2.0
            args.target_layers = 2
            args.stage_id = "stage-2"
            with contextlib.redirect_stdout(io.StringIO()):
                train(args)
            meta = _json.loads(weights.with_suffix(".meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["hidden_size"], 8)
            self.assertEqual(meta["n_layers"], 2)
            self.assertEqual(meta["n_heads"], 2)
            self.assertEqual(meta["run_id"], "run-1")
            self.assertEqual(meta["stage_id"], "stage-2")
            self.assertTrue(meta["corpus_sha256"])
            self.assertTrue(meta["tokenizer_sha256"])
            # Width growth leaves layers normalizing on the pre-expansion slice, and
            # that has to survive the resume boundary instead of silently changing.
            self.assertEqual(meta["base_hidden_sizes"], [4, None])
            evrbin = root / "model.evrbin"
            with self.assertRaisesRegex(ValueError, "split RMSNorm widths"):
                export_model(weights, tokenizer, evrbin, 8, 2 * 2 * 4 * 4, 2, 2, force=True)
            args.reset_norm_width = True
            args.expand_factor = 1.0
            args.target_layers = None
            with contextlib.redirect_stdout(io.StringIO()):
                train(args)
            meta = _json.loads(weights.with_suffix(".meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["base_hidden_sizes"], [None, None])
            export_model(weights, tokenizer, evrbin, 8, 2 * 2 * 4 * 4, 2, 2, force=True)
            loaded = load_evrbin(evrbin)
            self.assertEqual(loaded["header"]["hidden_size"], 8)
            self.assertEqual(loaded["header"]["num_layers"], 2)


    def test_load_optimizer_state_rejects_mismatched_model_shape_or_layers(self):
        from evr.train import load_optimizer_state, save_optimizer_state

        with tempfile.TemporaryDirectory() as directory:
            opt_path = Path(directory) / "model.opt.npz"
            small = EVRModel(vocab_size=32, hidden_size=8, n_layers=1, n_heads=2)
            opt = optim.Adam(learning_rate=1e-3)
            loss_fn = lambda m, x, y: nn.losses.cross_entropy(m(x), y, reduction="mean")
            _, grads = nn.value_and_grad(small, loss_fn)(
                small, mx.array([1, 2], dtype=mx.int32), mx.array([2, 3], dtype=mx.int32)
            )
            opt.update(small, grads)
            mx.eval(small.parameters(), opt.state)
            save_optimizer_state(opt, opt_path)

            larger = EVRModel(vocab_size=32, hidden_size=8, n_layers=2, n_heads=2)
            fresh_opt = optim.Adam(learning_rate=1e-3)
            self.assertFalse(load_optimizer_state(fresh_opt, opt_path, model=larger))

            frozen = EVRModel(vocab_size=32, hidden_size=8, n_layers=2, n_heads=2)
            frozen.embedding.freeze(recurse=True)
            frozen.layers[0].freeze(recurse=True)
            self.assertFalse(load_optimizer_state(fresh_opt, opt_path, model=frozen))

            matching = EVRModel(vocab_size=32, hidden_size=8, n_layers=1, n_heads=2)
            self.assertTrue(load_optimizer_state(fresh_opt, opt_path, model=matching))

    def test_eval_every_and_final_eval_full(self):
        import json as _json

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = root / "corpus.jsonl"
            weights = root / "model.npz"
            tokenizer = root / "tokenizer.json"
            write_corpus([f"<|usr|>item {i} alpha beta gamma delta<|evr|>ok {i}" for i in range(40)], corpus)
            args = SimpleNamespace(
                corpus=corpus, weights=weights, tokenizer=tokenizer, vocab_size=262,
                hidden_size=4, block_size=8, batch_size=2, epochs=1, max_steps=6,
                eval_batches=1, eval_every=3, final_eval_full=True,
                learning_rate=1e-3, anchor_strength=1e-5, max_grad_norm=1.0,
                seed=7, force=True, resume=False, max_loss_increase=0.05,
            )
            with contextlib.redirect_stdout(io.StringIO()):
                train(args)
            metrics_lines = [
                _json.loads(line)
                for line in weights.with_suffix(".metrics.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual([m["step"] for m in metrics_lines], [1, 3, 6])
            meta = _json.loads(weights.with_suffix(".meta.json").read_text(encoding="utf-8"))
            self.assertIsNotNone(meta["final_full_val_loss"])
            self.assertGreater(meta["final_full_val_loss"], 0.0)


if __name__ == "__main__":
    unittest.main()
