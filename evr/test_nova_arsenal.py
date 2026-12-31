import tempfile
import unittest
from pathlib import Path

from evr.nova_arsenal import (
    authorized_nmap_audit,
    file_forensics,
    identify_magic,
    inventory,
    shannon_entropy,
)
from evr.web_safety_tools import emoji_encode


class TestNovaArsenal(unittest.TestCase):
    def test_inventory_discovers_real_tools(self):
        inv = inventory()
        self.assertGreater(inv["installed_count"], 5)
        self.assertIn("network_audit", inv["categories"])
        self.assertIn("binary_forensics", inv["categories"])

    def test_file_forensics_hashes_magic_and_stego_detection(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "sample.sh"
            hidden = emoji_encode("sneaky payload", carrier="🦊")["encoded"]
            p.write_text(f"#!/bin/sh\necho '{hidden}'\n", encoding="utf-8")

            res = file_forensics(str(p))
            self.assertEqual(res["magic_type"], "Executable script (shebang)")
            self.assertEqual(len(res["sha256"]), 64)
            self.assertTrue(res["hidden_unicode_smuggling_detected"])
            self.assertEqual(res["hidden_payload_count"], 1)

    def test_entropy_and_magic_helpers(self):
        self.assertEqual(shannon_entropy(b"AAAAAAAA"), 0.0)
        self.assertEqual(identify_magic(b"\x7fELF\x02\x01"), "ELF binary")
        self.assertEqual(identify_magic(b"IKMOD2\x00\x00"), "EVR IKMOD2 knowledge module")

    def test_nmap_refuses_external_without_authorization(self):
        res = authorized_nmap_audit(target="192.0.2.1", authorized=False)
        self.assertFalse(res["executed"])
        self.assertIn("Refused non-loopback", res["error"])


if __name__ == "__main__":
    unittest.main()
