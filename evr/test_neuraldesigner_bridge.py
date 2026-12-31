"""Unit tests for evr.neuraldesigner_bridge."""
from __future__ import annotations

import unittest

from evr.neuraldesigner_bridge import list_examples, search_examples


class NeuralDesignerBridgeTests(unittest.TestCase):
    def test_list_and_search_models(self) -> None:
        examples = list_examples()
        self.assertGreaterEqual(len(examples), 50)
        hits = search_examples("cancer")
        self.assertGreaterEqual(len(hits), 2)
        self.assertTrue(any(len(h.model_files) > 0 for h in hits))


if __name__ == "__main__":
    unittest.main()
