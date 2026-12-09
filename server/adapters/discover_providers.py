#!/usr/bin/env python3
"""Consolidate all system model files into /Users/tk/projects/models and register them for evrd."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List


ADAPTER_DIR = Path(__file__).resolve().parent
REPO_ROOT = ADAPTER_DIR.parent.parent
PROJECTS_ROOT = REPO_ROOT.parent
DEFAULT_MODELS_DIR = PROJECTS_ROOT / "models"
DEFAULT_PROVIDERS_FILE = REPO_ROOT / "providers.json"
MLX_ADAPTER = ADAPTER_DIR / "mlx_provider.py"

MODEL_TOKENS = ("qwen", "gemma", "deepseek", "gpt-oss", "llama", "mlx", "mistral", "phi", "evr", "codellama", "yi")


def _resolve_snapshot_dir(path: Path) -> Path:
    snaps = path / "snapshots"
    if snaps.is_dir():
        dirs = sorted([p for p in snaps.iterdir() if p.is_dir()])
        if dirs:
            return dirs[-1]
    return path


def _clean_model_id(raw_name: str) -> str:
    if raw_name.startswith("models--"):
        parts = raw_name[len("models--"):].split("--", 1)
        return f"{parts[0]}/{parts[1]}" if len(parts) == 2 else raw_name
    return raw_name.replace("--", "/")


def _place_model(src: Path, dest: Path, mode: str) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() or dest.is_symlink():
        return dest
    if mode == "copy":
        shutil.copytree(src, dest, symlinks=True)
    elif mode == "move":
        shutil.move(str(src), str(dest))
    else:
        os.symlink(str(src.resolve()), str(dest))
    return dest


def _place_file(src: Path, dest: Path, mode: str) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() or dest.is_symlink():
        return dest
    if mode == "copy":
        shutil.copy2(src, dest)
    elif mode == "move":
        shutil.move(str(src), str(dest))
    else:
        os.symlink(str(src.resolve()), str(dest))
    return dest


def collect_hf_and_mlx_models(models_dir: Path, mode: str) -> List[Dict[str, Any]]:
    search_roots = [
        models_dir,
        Path.home() / "Desktop" / "DeepClaw_Models",
        Path.home() / ".cache" / "huggingface" / "hub",
        Path.home() / ".omlx" / "models",
        Path.home() / ".lmstudio" / "models",
        Path.home() / ".cache" / "lm-studio" / "models",
    ]
    found: List[Dict[str, Any]] = []
    seen_ids = set()

    for root in search_roots:
        if not root.is_dir():
            continue
        try:
            entries = sorted(root.iterdir())
        except OSError:
            continue
        for entry in entries:
            if not entry.is_dir() or entry.name.startswith("."):
                continue
            model_id = _clean_model_id(entry.name)
            low = model_id.lower()
            if not any(tok in low for tok in MODEL_TOKENS):
                continue
            snap = _resolve_snapshot_dir(entry)
            if not (snap / "config.json").is_file():
                continue
            if model_id in seen_ids:
                continue
            seen_ids.add(model_id)
            folder_name = model_id.replace("/", "--")
            target = models_dir / folder_name
            if root != models_dir:
                _place_model(snap, target, mode)
            found.append({"id": model_id, "path": target})
    return found


def collect_ollama_models(models_dir: Path, mode: str) -> List[Dict[str, Any]]:
    ollama_root = Path.home() / ".ollama" / "models"
    manifests_dir = ollama_root / "manifests"
    blobs_dir = ollama_root / "blobs"
    if not manifests_dir.is_dir() or not blobs_dir.is_dir():
        return []

    found: List[Dict[str, Any]] = []
    for manifest_file in sorted(manifests_dir.rglob("*")):
        if not manifest_file.is_file() or manifest_file.name.startswith("."):
            continue
        try:
            data = json.loads(manifest_file.read_text(encoding="utf-8"))
        except Exception:
            continue
        layers = data.get("layers") or []
        model_layer = next(
            (l for l in layers if isinstance(l, dict) and l.get("mediaType") == "application/vnd.ollama.image.model"),
            None,
        )
        if not model_layer or not model_layer.get("digest"):
            continue
        digest = str(model_layer["digest"]).replace(":", "-")
        blob_path = blobs_dir / digest
        if not blob_path.is_file():
            continue
        rel = manifest_file.relative_to(manifests_dir)
        parts = rel.parts
        name = f"{parts[-2]}-{parts[-1]}" if len(parts) >= 2 else manifest_file.name
        dest_dir = models_dir / f"ollama--{name}"
        dest_file = dest_dir / "model.gguf"
        _place_file(blob_path, dest_file, mode)
        found.append({"id": f"ollama/{name}", "path": dest_file, "format": "gguf"})
    return found


def sync_models(
    models_dir: Path,
    providers_file: Path,
    python_bin: str,
    mode: str = "symlink",
) -> Dict[str, Any]:
    models_dir.mkdir(parents=True, exist_ok=True)
    mlx_models = collect_hf_and_mlx_models(models_dir, mode=mode)
    ollama_models = collect_ollama_models(models_dir, mode=mode)

    providers: List[Dict[str, Any]] = []
    for item in mlx_models:
        providers.append({
            "id": item["id"],
            "kind": "command",
            "command": python_bin,
            "args": [str(MLX_ADAPTER), "--model", str(item["path"])],
            "timeout_seconds": 300,
        })

    payload = {"providers": providers}
    providers_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return {
        "models_dir": str(models_dir),
        "providers_file": str(providers_file),
        "mode": mode,
        "mlx_models_registered": [m["id"] for m in mlx_models],
        "ollama_gguf_collected": [m["id"] for m in ollama_models],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Consolidate system models into /Users/tk/projects/models for evrd")
    parser.add_argument("--models-dir", default=str(DEFAULT_MODELS_DIR))
    parser.add_argument("--providers-file", default=str(DEFAULT_PROVIDERS_FILE))
    parser.add_argument("--python", default="/Users/tk/projects/Nova-Claw/venv/bin/python")
    parser.add_argument("--mode", choices=("symlink", "move", "copy"), default="symlink")
    args = parser.parse_args()
    py = args.python if Path(args.python).is_file() else sys.executable
    res = sync_models(Path(args.models_dir), Path(args.providers_file), py, mode=args.mode)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
