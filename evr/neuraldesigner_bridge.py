#!/usr/bin/env python3
"""Discovery bridge for Neural Designer example models & datasets (/Users/tk/projects/neuraldesigner-models)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_ND_MODELS_DIR = Path("/Users/tk/projects/neuraldesigner-models")
_SKIP_DIRS = {".git", "licenses", "tools"}


@dataclass(frozen=True)
class NeuralDesignerExample:
    name: str
    path: str
    model_files: tuple[str, ...]
    data_files: tuple[str, ...]


def resolve_models_root(explicit: Path | str | None = None) -> Path:
    if explicit is not None:
        root = Path(explicit).expanduser().resolve()
    elif os.environ.get("EVR_NEURALDESIGNER_MODELS_DIR"):
        root = Path(os.environ["EVR_NEURALDESIGNER_MODELS_DIR"]).expanduser().resolve()
    else:
        root = DEFAULT_ND_MODELS_DIR
    if not root.is_dir():
        raise FileNotFoundError(f"neuraldesigner-models directory not found at {root}")
    return root


def list_examples(explicit_root: Path | str | None = None) -> list[NeuralDesignerExample]:
    root = resolve_models_root(explicit_root)
    out: list[NeuralDesignerExample] = []
    for p in sorted(root.iterdir()):
        if not p.is_dir() or p.name.startswith(".") or p.name in _SKIP_DIRS:
            continue
        models = tuple(sorted(f.name for f in p.iterdir() if f.is_file() and f.suffix.lower() == ".nd"))
        data = tuple(
            sorted(
                f.name
                for f in p.iterdir()
                if f.is_file() and f.suffix.lower() in {".csv", ".tsv", ".txt", ".json", ".dat", ".xlsx"}
            )
        )
        out.append(NeuralDesignerExample(name=p.name, path=str(p), model_files=models, data_files=data))
    return out


def search_examples(query: str, explicit_root: Path | str | None = None) -> list[NeuralDesignerExample]:
    q = query.strip().lower()
    return [ex for ex in list_examples(explicit_root) if q in ex.name.lower()]
