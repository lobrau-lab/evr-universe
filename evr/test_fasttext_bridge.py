"""Unit tests for evr.fasttext_bridge using the compiled native fastText binary."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from evr.fasttext_bridge import FastTextBridge, write_labeled_corpus


class FastTextBridgeTests(unittest.TestCase):
    def test_supervised_route_classification_roundtrip(self) -> None:
        bridge = FastTextBridge()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train_path = write_labeled_corpus(
                [
                    ("code", "fix python unittest assertion error in router.py"),
                    ("code", "compile swift package and debug metal shader kernel"),
                    ("code", "write go http handler with bearer auth token"),
                    ("code", "refactor sql query and run pytest suite"),
                    ("chat", "write a short bedtime story about a friendly fox"),
                    ("chat", "brainstorm chorus lyrics for a summer synthwave song"),
                    ("chat", "explain how rainbows form in simple conversational terms"),
                    ("chat", "hello how are you doing today let us chat"),
                ],
                root / "train.txt",
            )
            model_path = bridge.train_supervised(
                train_path,
                root / "route_model",
                dim=16,
                epoch=50,
                lr=0.8,
            )
            preds = bridge.predict(
                model_path,
                [
                    "debug python pytest failure in server",
                    "write a short story about a fox",
                ],
                k=1,
            )
            self.assertEqual(len(preds), 2)
            self.assertEqual(preds[0][0].label, "code")
            self.assertEqual(preds[1][0].label, "chat")
            self.assertGreater(preds[0][0].probability, 0.5)
            self.assertGreater(preds[1][0].probability, 0.5)


if __name__ == "__main__":
    unittest.main()
