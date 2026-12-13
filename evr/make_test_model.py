#!/usr/bin/env python3
"""Create a tiny random-only .evrbin fixture for the native smoke test."""

import argparse
import tempfile
from pathlib import Path

import numpy as np

from evr.export_evrbin import export_model
from evr.tokenizer import ByteBPETokenizer
from evr.train import MLX_AVAILABLE, EVRModel, mx, save_weights


def _write_numpy_fixture(vocab, hidden, layers, heads, ffn_hidden, weights_path):
    rng = np.random.default_rng(7)
    scale = np.float32(0.02)
    weights = {
        "embedding.weight": (rng.standard_normal((vocab, hidden)) * scale).astype(np.float32),
        "lm_head.weight": (rng.standard_normal((vocab, hidden)) * scale).astype(np.float32),
        "lm_head.bias": np.zeros((vocab,), dtype=np.float32),
    }
    for layer in range(layers):
        prefix = f"layers.{layer}."
        for name in ("query", "key", "value", "write_gate", "time_constant", "write_rate", "output"):
            weights[f"{prefix}{name}.weight"] = (rng.standard_normal((hidden, hidden)) * scale).astype(np.float32)
            weights[f"{prefix}{name}.bias"] = np.zeros((hidden,), dtype=np.float32)
        weights[f"{prefix}mlp_gate.weight"] = (rng.standard_normal((ffn_hidden, hidden)) * scale).astype(np.float32)
        weights[f"{prefix}mlp_up.weight"] = (rng.standard_normal((ffn_hidden, hidden)) * scale).astype(np.float32)
        weights[f"{prefix}mlp_down.weight"] = (rng.standard_normal((hidden, ffn_hidden)) * scale).astype(np.float32)
    np.savez(weights_path, **weights)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("evr/test-fixture.evrbin"))
    parser.add_argument("--int8-output", type=Path, default=None,
                        help="also export the same weights as int8 so the native quantized path is tested")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    for path in (args.output, args.int8_output):
        if path is not None and path.exists() and not args.force:
            parser.error(f"{path} exists; pass --force to replace it")
    hidden = 4
    layers = 2
    heads = 2
    ffn_hidden = 4 * hidden
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        tokenizer_path = root / "tokenizer.json"
        ByteBPETokenizer().train(["random smoke fixture", "random smoke fixture"], vocab_size=280).save(tokenizer_path)
        vocab = ByteBPETokenizer.load(tokenizer_path).vocab_size
        weights_path = root / "weights.npz"
        if MLX_AVAILABLE and mx is not None:
            mx.random.seed(7)
            model = EVRModel(vocab, hidden, n_layers=layers, n_heads=heads, ffn_hidden_size=ffn_hidden)
            save_weights(model, weights_path)
        else:
            _write_numpy_fixture(vocab, hidden, layers, heads, ffn_hidden, weights_path)
        state_size = layers * heads * (hidden // heads) ** 2
        export_model(
            weights_path, tokenizer_path, args.output,
            hidden, state_size,
            num_layers=layers, num_heads=heads, force=args.force,
        )
        if args.int8_output:
            export_model(
                weights_path, tokenizer_path, args.int8_output,
                hidden, state_size,
                num_layers=layers, num_heads=heads, force=args.force, quantize="int8",
            )
    print(f"wrote random-only native test fixture to {args.output}"
          + (f" and {args.int8_output}" if args.int8_output else ""))


if __name__ == "__main__":
    main()
