#!/usr/bin/env python3
"""Export EVRRouteClassifier (evr/router.npz) to CoreML (.mlmodelc) for M5 Apple Neural Engine.

Run inside the isolated Python 3.12 conversion venv (/Users/tk/projects/evr-universe/.venv-coreml):
  .venv-coreml/bin/python scripts/export_ane_router.py --weights evr/router.npz --out-dir /Users/tk/projects/models/ane
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

import coremltools as ct
import numpy as np
import torch
import torch.nn as nn


class EVRRouterCoreML(nn.Module):
    """Static-shape [1, 128] int32 indices + [1, 128] float32 normalized mask -> [1, 2] softmax probs."""

    def __init__(self, emb: np.ndarray, w1: np.ndarray, b1: np.ndarray, w2: np.ndarray, b2: np.ndarray) -> None:
        super().__init__()
        self.embedding = nn.Embedding.from_pretrained(torch.from_numpy(emb.astype(np.float32)), freeze=True)
        self.fc1 = nn.Linear(emb.shape[1], w1.shape[1])
        self.fc2 = nn.Linear(w1.shape[1], w2.shape[1])
        with torch.no_grad():
            self.fc1.weight.copy_(torch.from_numpy(w1.T.astype(np.float32)))
            self.fc1.bias.copy_(torch.from_numpy(b1.astype(np.float32)))
            self.fc2.weight.copy_(torch.from_numpy(w2.T.astype(np.float32)))
            self.fc2.bias.copy_(torch.from_numpy(b2.astype(np.float32)))

    def forward(self, indices: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(indices)  # [1, L, 128]
        pooled = (embedded * mask.unsqueeze(-1)).sum(dim=1)  # [1, 128]
        h1 = torch.relu(self.fc1(pooled))
        logits = self.fc2(h1)
        return torch.softmax(logits, dim=-1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export evr/router.npz to CoreML ANE (.mlmodelc)")
    parser.add_argument("--weights", default="/Users/tk/projects/evr-universe/evr/router.npz")
    parser.add_argument("--max-len", type=int, default=128)
    parser.add_argument("--out-dir", default="/Users/tk/projects/models/ane")
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    mlmodelc_path = out_dir / "router.mlmodelc"

    data = np.load(args.weights)
    model = EVRRouterCoreML(data["emb"], data["w1"], data["b1"], data["w2"], data["b2"]).eval()

    dummy_idx = torch.zeros((1, args.max_len), dtype=torch.int32)
    dummy_mask = torch.zeros((1, args.max_len), dtype=torch.float32)
    dummy_mask[0, 0] = 1.0
    with torch.no_grad():
        traced = torch.jit.trace(model, (dummy_idx, dummy_mask))

    mlmodel = ct.convert(
        traced,
        inputs=[
            ct.TensorType(name="indices", shape=(1, args.max_len), dtype=int),
            ct.TensorType(name="mask", shape=(1, args.max_len), dtype=np.float32),
        ],
        outputs=[ct.TensorType(name="probs")],
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        compute_units=ct.ComputeUnit.CPU_AND_NE,
        minimum_deployment_target=ct.target.macOS15,
    )

    with tempfile.TemporaryDirectory() as tmp:
        pkg = Path(tmp) / "router.mlpackage"
        mlmodel.save(str(pkg))
        if mlmodelc_path.exists():
            shutil.rmtree(mlmodelc_path)
        subprocess.run(
            ["xcrun", "coremlcompiler", "compile", str(pkg), str(out_dir)],
            check=True,
        )

    print(f"Exported ANE router model -> {mlmodelc_path} (max_len={args.max_len})")


if __name__ == "__main__":
    main()
