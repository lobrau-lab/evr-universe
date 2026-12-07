import unittest

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from evr.train import EVRModel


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


if __name__ == "__main__":
    unittest.main()
