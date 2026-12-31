#!/usr/bin/env python3
"""Lightweight Python bridge to the vendored native fastText binary in evr-universe.

Uses `third_party/fastText/fasttext` directly via subprocess so Apple Silicon /
Python 3.13+ environments get native C++ speed for supervised text classification
(e.g., prompt routing, intent/language ID) and subword embeddings without requiring
C++ Python wheel compilation.
"""
from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

DEFAULT_FASTTEXT_BIN = (
    Path(__file__).resolve().parent.parent / "third_party" / "fastText" / "fasttext"
)


@dataclass(frozen=True)
class Prediction:
    label: str
    probability: float


def find_fasttext_binary(explicit: Path | str | None = None) -> Path:
    if explicit is not None:
        p = Path(explicit).expanduser().resolve()
        if p.is_file():
            return p
        raise FileNotFoundError(f"fastText binary not found at {p}")
    if DEFAULT_FASTTEXT_BIN.is_file():
        return DEFAULT_FASTTEXT_BIN
    which = shutil.which("fasttext")
    if which:
        return Path(which)
    raise FileNotFoundError(
        f"fastText binary not found at {DEFAULT_FASTTEXT_BIN}. "
        "Build it with: make -C third_party/fastText"
    )


class FastTextBridge:
    """Wrapper around the native `fasttext` CLI binary."""

    def __init__(self, binary_path: Path | str | None = None) -> None:
        self.binary = find_fasttext_binary(binary_path)

    def train_supervised(
        self,
        train_file: Path | str,
        output_prefix: Path | str,
        *,
        dim: int = 32,
        epoch: int = 25,
        lr: float = 0.5,
        word_ngrams: int = 2,
        min_count: int = 1,
        label_prefix: str = "__label__",
    ) -> Path:
        """Train a supervised classifier and return the resulting `.bin` model path."""
        cmd = [
            str(self.binary),
            "supervised",
            "-input",
            str(train_file),
            "-output",
            str(output_prefix),
            "-dim",
            str(dim),
            "-epoch",
            str(epoch),
            "-lr",
            str(lr),
            "-wordNgrams",
            str(word_ngrams),
            "-minCount",
            str(min_count),
            "-label",
            label_prefix,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"fastText supervised training failed: {res.stderr.strip()}")
        model_path = Path(f"{output_prefix}.bin")
        if not model_path.is_file():
            raise RuntimeError(f"fastText did not produce expected model file: {model_path}")
        return model_path

    def predict(
        self,
        model_path: Path | str,
        texts: Sequence[str],
        *,
        k: int = 1,
        label_prefix: str = "__label__",
    ) -> list[list[Prediction]]:
        """Predict top-k `(label, probability)` pairs for each input text."""
        if not texts:
            return []
        payload = "\n".join(" ".join(t.splitlines()).strip() for t in texts) + "\n"
        cmd = [str(self.binary), "predict-prob", str(model_path), "-", str(max(1, k))]
        res = subprocess.run(cmd, input=payload, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"fastText predict-prob failed: {res.stderr.strip()}")
        results: list[list[Prediction]] = []
        for line in res.stdout.splitlines():
            tokens = line.strip().split()
            row: list[Prediction] = []
            for idx in range(0, len(tokens) - 1, 2):
                raw_label = tokens[idx]
                clean_label = raw_label[len(label_prefix):] if raw_label.startswith(label_prefix) else raw_label
                row.append(Prediction(label=clean_label, probability=float(tokens[idx + 1])))
            results.append(row)
        return results


def write_labeled_corpus(rows: Iterable[tuple[str, str]], target: Path | str, label_prefix: str = "__label__") -> Path:
    """Write `(label, text)` pairs into fastText's `__label__<name> <text>` format."""
    path = Path(target)
    lines = [f"{label_prefix}{label} {' '.join(text.splitlines()).strip()}" for label, text in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
