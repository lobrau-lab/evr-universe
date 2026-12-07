import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from evr.corpus import write_corpus
from evr.train import EVRModel, TrainingRejected, rms_norm, train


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

    def test_resume_rejection_keeps_the_previous_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = root / "corpus.jsonl"
            weights = root / "model.npz"
            tokenizer = root / "tokenizer.json"
            write_corpus(["<|usr|>Compute 2 + 2.<|evr|>4<|verify|>PASS"], corpus)
            args = SimpleNamespace(
                corpus=corpus, weights=weights, tokenizer=tokenizer, vocab_size=270,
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


if __name__ == "__main__":
    unittest.main()
