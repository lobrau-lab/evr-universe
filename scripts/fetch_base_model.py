#!/usr/bin/env python3
"""Download an official Hugging Face base model into /Users/tk/projects/models
and convert it locally to MLX format for evr-universe.
"""
from __future__ import annotations

import argparse
import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

DEFAULT_REPO = "Qwen/Qwen2.5-Coder-7B-Instruct"
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODELS_DIR = REPO_ROOT.parent / "models"
DISCOVER_SCRIPT = REPO_ROOT / "server" / "adapters" / "discover_providers.py"
PROVIDERS_FILE = REPO_ROOT / "providers.json"


def _run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def _ensure_package(import_name: str, pip_name: str, allow_install: bool) -> None:
    if importlib.util.find_spec(import_name) is not None:
        return
    if not allow_install:
        raise SystemExit(f"Missing {pip_name}. Install it with: {sys.executable} -m pip install {pip_name}")
    _run([sys.executable, "-m", "pip", "install", "-q", pip_name])


def _copy_license_if_present(repo_id: str, dest: Path) -> None:
    cache_dir = Path.home() / ".cache" / "huggingface" / "hub" / f"models--{repo_id.replace('/', '--')}"
    snaps = cache_dir / "snapshots"
    if not snaps.is_dir():
        return
    snap_dirs = sorted(p for p in snaps.iterdir() if p.is_dir())
    if not snap_dirs:
        return
    for name in ("LICENSE", "LICENSE.txt", "LICENSE.md", "NOTICE"):
        src = snap_dirs[-1] / name
        if src.is_file() and not (dest / name).exists():
            shutil.copy2(src, dest / name)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default=DEFAULT_REPO, help="Official Hugging Face repo ID")
    parser.add_argument("--name", default="", help="Custom local folder and provider ID name (e.g. evr-qwen)")
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR, help="Target models directory")
    parser.add_argument("--bits", type=int, choices=(0, 4, 8), default=4, help="MLX quantization bits (4, 8, or 0 for raw bf16)")
    parser.add_argument("--clean-hf-cache", action="store_true", help="Delete the temporary HF hub cache copy after MLX conversion")
    parser.add_argument("--no-install", action="store_true", help="Do not auto-install mlx-lm / huggingface_hub if missing")
    parser.add_argument("--skip-register", action="store_true", help="Skip refreshing evr-universe/providers.json")
    args = parser.parse_args()

    slug = args.repo.replace("/", "--")
    custom_name = args.name.strip().replace("/", "--")
    args.models_dir.mkdir(parents=True, exist_ok=True)

    if args.bits == 0:
        _ensure_package("huggingface_hub", "huggingface_hub", not args.no_install)
        dest = args.models_dir / (custom_name or slug)
        from huggingface_hub import snapshot_download

        print(f"Downloading official {args.repo} (raw bf16) -> {dest}", flush=True)
        snapshot_download(repo_id=args.repo, local_dir=str(dest))
    else:
        _ensure_package("mlx_lm", "mlx-lm", not args.no_install)
        dest = args.models_dir / (custom_name or f"{slug}-mlx-{args.bits}bit")
        if dest.exists() and any(dest.glob("*.safetensors")):
            print(f"Already exists: {dest}", flush=True)
        else:
            if dest.exists():
                shutil.rmtree(dest)
            _run([
                sys.executable, "-m", "mlx_lm", "convert",
                "--hf-path", args.repo,
                "--mlx-path", str(dest),
                "-q", "--q-bits", str(args.bits),
            ])
            _copy_license_if_present(args.repo, dest)
        if args.clean_hf_cache:
            cache_dir = Path.home() / ".cache" / "huggingface" / "hub" / f"models--{slug}"
            if cache_dir.is_dir():
                shutil.rmtree(cache_dir)
                print(f"Removed temporary HF cache: {cache_dir}", flush=True)

    if not args.skip_register and DISCOVER_SCRIPT.is_file():
        _run([
            sys.executable, str(DISCOVER_SCRIPT),
            "--models-dir", str(args.models_dir),
            "--providers-file", str(PROVIDERS_FILE),
            "--python", sys.executable,
        ])

    print(f"Ready: {dest}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
