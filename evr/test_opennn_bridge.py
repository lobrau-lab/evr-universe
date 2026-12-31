"""Unit tests for evr.opennn_bridge discovery and metadata inspection."""
from __future__ import annotations

import unittest

from evr.opennn_bridge import inspect_opennn


class OpenNNBridgeTests(unittest.TestCase):
    def test_inspect_local_opennn_checkout(self) -> None:
        st = inspect_opennn()
        self.assertEqual(st.root, "/Users/tk/projects/opennn")
        self.assertEqual(st.version, "26.0.3")
        self.assertEqual(st.license, "AGPL-3.0-only")
        self.assertGreater(st.header_count, 0)
        self.assertGreater(len(st.examples), 0)


if __name__ == "__main__":
    unittest.main()
