#!/usr/bin/env python3
"""Export a static-shape FP16 sentence embedding model to CoreML (.mlmodelc) for Apple Neural Engine.

Run inside the isolated Python 3.12 conversion venv (/Users/tk/projects/evr-universe/.venv-coreml):
  .venv-coreml/bin/python scripts/export_ane_embed.py --model BAAI/bge-small-en-v1.5 --seq-len 128
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import coremltools as ct
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


class MeanPoolNormalizedEncoder(nn.Module):
    def __init__(self, encoder: nn.Module) -> None:
        super().__init__()
        self.encoder = encoder

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        hidden = out.last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        summed = (hidden * mask).sum(dim=1)
        denom = mask.sum(dim=1).clamp(min=1e-6)
        pooled = summed / denom
        return F.normalize(pooled, p=2, dim=-1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export FP16 CoreML ANE embedding model (.mlmodelc)")
    parser.add_argument("--model", default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--out-dir", default="/Users/tk/projects/models/ane")
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    mlmodelc_path = out_dir / "embed.mlmodelc"
    vocab_path = out_dir / "embed.vocab.json"

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    base_model = AutoModel.from_pretrained(args.model)
    base_model.eval()
    wrapped = MeanPoolNormalizedEncoder(base_model).eval()

    dummy_ids = torch.zeros((1, args.seq_len), dtype=torch.int32)
    dummy_mask = torch.ones((1, args.seq_len), dtype=torch.int32)
    with torch.no_grad():
        traced = torch.jit.trace(wrapped, (dummy_ids, dummy_mask))

    mlmodel = ct.convert(
        traced,
        inputs=[
            ct.TensorType(name="input_ids", shape=(1, args.seq_len), dtype=int),
            ct.TensorType(name="attention_mask", shape=(1, args.seq_len), dtype=int),
        ],
        outputs=[ct.TensorType(name="embedding")],
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        compute_units=ct.ComputeUnit.CPU_AND_NE,
        minimum_deployment_target=ct.target.macOS15,
    )

    with tempfile.TemporaryDirectory() as tmp:
        pkg = Path(tmp) / "embed.mlpackage"
        mlmodel.save(str(pkg))
        if mlmodelc_path.exists():
            shutil.rmtree(mlmodelc_path)
        subprocess.run(
            ["xcrun", "coremlcompiler", "compile", str(pkg), str(out_dir)],
            check=True,
        )

    vocab_cfg = {
        "vocab": tokenizer.get_vocab(),
        "cls_id": int(tokenizer.cls_token_id or 101),
        "sep_id": int(tokenizer.sep_token_id or 102),
        "unk_id": int(tokenizer.unk_token_id or 100),
        "pad_id": int(tokenizer.pad_token_id or 0),
        "seq_len": args.seq_len,
        "do_lower_case": bool(getattr(tokenizer, "do_lower_case", True)),
        "source_model": args.model,
    }
    vocab_path.write_text(json.dumps(vocab_cfg, ensure_ascii=False), encoding="utf-8")
    print(f"Exported ANE embedding model -> {mlmodelc_path}")
    print(f"Exported tokenizer vocab -> {vocab_path} ({len(vocab_cfg['vocab'])} tokens)")


if __name__ == "__main__":
    main()
