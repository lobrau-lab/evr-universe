#!/usr/bin/env python3
"""Create a tiny random-only .evrbin fixture for the native smoke test."""

import argparse
import tempfile
from pathlib import Path

from evr.export_evrbin import export_model
from evr.tokenizer import ByteBPETokenizer
from evr.train import EVRModel, save_weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("evr/test-fixture.evrbin"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.output.exists() and not args.force:
        parser.error(f"{args.output} exists; pass --force to replace it")
    hidden = 4
    layers = 2
    heads = 2
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        tokenizer_path = root / "tokenizer.json"
        ByteBPETokenizer().train(["random smoke fixture", "random smoke fixture"], vocab_size=280).save(tokenizer_path)
        import mlx.core as mx

        vocab = ByteBPETokenizer.load(tokenizer_path).vocab_size
        mx.random.seed(7)
        model = EVRModel(vocab, hidden, n_layers=layers, n_heads=heads)
        weights_path = root / "weights.npz"
        save_weights(model, weights_path)
        export_model(
            weights_path, tokenizer_path, args.output,
            hidden, layers * heads * (hidden // heads) ** 2,
            num_layers=layers, num_heads=heads, force=args.force,
        )
    print(f"wrote random-only native test fixture to {args.output}")


if __name__ == "__main__":
    main()
