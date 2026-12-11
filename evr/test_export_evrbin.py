import json
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from evr.export_evrbin import HEADER, TENSOR, export_model
from evr.tokenizer import ByteBPETokenizer


class ExportTests(unittest.TestCase):
    def test_export_writes_aligned_header_directory_and_float_tensors(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tokenizer_path = root / "tokenizer.json"
            tokenizer = ByteBPETokenizer().train(["small sample"], vocab_size=270)
            tokenizer.save(tokenizer_path)
            weights_path = root / "weights.npz"
            np.savez(weights_path, projection=np.ones((2, 2), dtype=np.float32))
            output = root / "model.evrbin"

            export_model(weights_path, tokenizer_path, output, hidden_size=2, state_size=4)

            data = output.read_bytes()
            fields = HEADER.unpack_from(data)
            self.assertEqual(fields[0], b"EVR\x01")
            self.assertEqual(fields[1], HEADER.size)
            self.assertEqual(fields[3], tokenizer.vocab_size)
            metadata_bytes = fields[-2]
            metadata_start = HEADER.size
            metadata = json.loads(data[metadata_start:metadata_start + metadata_bytes])
            directory_start = (metadata_start + metadata_bytes + 63) & ~63
            name, dtype, rank, d0, d1, d2, d3, offset, size = TENSOR.unpack_from(data, directory_start)
            self.assertEqual(name.rstrip(b"\0"), b"projection")
            self.assertEqual((dtype, rank, d0, d1, d2, d3), (1, 2, 2, 2, 0, 0))
            self.assertEqual(offset % 64, 0)
            self.assertEqual(size, 16)
            self.assertEqual(metadata["architecture"]["hidden_size"], 2)

    def test_export_refuses_to_replace_existing_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tokenizer_path = root / "tokenizer.json"
            ByteBPETokenizer().train(["small sample"], vocab_size=270).save(tokenizer_path)
            weights_path = root / "weights.npz"
            np.savez(weights_path, projection=np.ones((2, 2), dtype=np.float32))
            output = root / "model.evrbin"
            output.write_bytes(b"keep")
            with self.assertRaises(FileExistsError):
                export_model(weights_path, tokenizer_path, output, hidden_size=2, state_size=4)
            self.assertEqual(output.read_bytes(), b"keep")

    def test_export_rejects_hidden_size_above_loader_cap(self):
        # Model A/B artifacts were written with hidden=4128 while both loaders
        # cap at 4096, producing unloadable files. Export must refuse early.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tokenizer_path = root / "tokenizer.json"
            ByteBPETokenizer().train(["small sample"], vocab_size=270).save(tokenizer_path)
            weights_path = root / "weights.npz"
            np.savez(weights_path, projection=np.ones((2, 2), dtype=np.float32))
            with self.assertRaisesRegex(ValueError, "4096"):
                export_model(weights_path, tokenizer_path, root / "model.evrbin",
                             hidden_size=4128, state_size=4128, num_layers=1, num_heads=1)

    def test_export_rejects_inconsistent_recurrent_state_dimensions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tokenizer_path = root / "tokenizer.json"
            ByteBPETokenizer().train(["small sample"], vocab_size=270).save(tokenizer_path)
            weights_path = root / "weights.npz"
            np.savez(weights_path, projection=np.ones((2, 2), dtype=np.float32))
            with self.assertRaisesRegex(ValueError, "state_size"):
                export_model(weights_path, tokenizer_path, root / "model.evrbin", hidden_size=2, state_size=3)


if __name__ == "__main__":
    unittest.main()
