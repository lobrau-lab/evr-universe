#!/usr/bin/env python3
"""Create a tiny random-only .evrbin fixture for the native smoke test."""

import argparse
import tempfile
from pathlib import Path

import numpy as np

from evr.export_evrbin import export_model
from evr.tokenizer import ByteBPETokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("evr/test-fixture.evrbin"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.output.exists() and not args.force:
        parser.error(f"{args.output} exists; pass --force to replace it")
    hidden = 2
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        tokenizer_path = root / "tokenizer.json"
        ByteBPETokenizer().train(["random smoke fixture", "random smoke fixture"], vocab_size=280).save(tokenizer_path)
        vocab = ByteBPETokenizer.load(tokenizer_path).vocab_size
        rng = np.random.default_rng(7)
        weights = {"embedding.weight": rng.normal(0, 0.05, (vocab, hidden)).astype(np.float32)}
        for layer in ("query", "key", "value", "write_gate", "time_constant", "write_rate"):
            weights[f"{layer}.weight"] = rng.normal(0, 0.05, (hidden, hidden)).astype(np.float32)
            weights[f"{layer}.bias"] = np.zeros(hidden, dtype=np.float32)
        weights["output.weight"] = rng.normal(0, 0.05, (vocab, hidden)).astype(np.float32)
        weights["output.bias"] = np.zeros(vocab, dtype=np.float32)
        weights_path = root / "weights.npz"
        np.savez(weights_path, **weights)
        export_model(weights_path, tokenizer_path, args.output, hidden, hidden * hidden, force=args.force)
    print(f"wrote random-only native test fixture to {args.output}")


if __name__ == "__main__":
    main()
