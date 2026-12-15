#!/usr/bin/env python3
"""Back up EVR models, hardened evr-qwen configs, corpora, and evals to Hugging Face."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODELS_DIR = REPO_ROOT.parent / "models"
DEFAULT_TARGETS = ("evr-qwen", "evr-v3", "corpora", "evals", "evr-v2")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", required=True, help="Target HF repo ID (e.g. lobrau-lab/evr-universe-backup)")
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument(
        "--only",
        nargs="+",
        default=list(DEFAULT_TARGETS),
        help="Subfolders under models/ to back up (default: evr-qwen evr-v3 corpora evals evr-v2)",
    )
    parser.add_argument("--private", action="store_true", default=True, help="Create repo as private (default: True)")
    parser.add_argument("--public", action="store_true", help="Create repo as public")
    parser.add_argument("--include-optimizer", action="store_true", help="Also upload *.opt.npz optimizer states")
    parser.add_argument("--dry-run", action="store_true", help="List folders/files without uploading")
    args = parser.parse_args()

    ignore_patterns = [".DS_Store", "**/.DS_Store", ".git/**", "**/__pycache__/**"]
    if not args.include_optimizer:
        ignore_patterns.append("**/*.opt.npz")

    targets = [args.models_dir / name for name in args.only]
    missing = [str(p) for p in targets if not p.exists()]
    if missing:
        print(f"Missing target folder(s): {', '.join(missing)}", file=sys.stderr)
        return 1

    if args.dry_run:
        for t in targets:
            files = [f for f in t.rglob("*") if f.is_file() and f.name != ".DS_Store" and (args.include_optimizer or not f.name.endswith(".opt.npz"))]
            total_mb = sum(f.stat().st_size for f in files) / (1024 * 1024)
            print(f"[DRY RUN] {t.name}: {len(files)} files ({total_mb:.1f} MB) -> {args.repo_id}/{t.name}")
        return 0

    from huggingface_hub import HfApi

    api = HfApi()
    user = api.whoami()
    print(f"Authenticated to Hugging Face as: {user.get('name')}")
    api.create_repo(repo_id=args.repo_id, repo_type="model", private=not args.public, exist_ok=True)

    for t in targets:
        print(f"Uploading {t} -> {args.repo_id}/{t.name} ...")
        api.upload_folder(
            folder_path=str(t),
            path_in_repo=t.name,
            repo_id=args.repo_id,
            repo_type="model",
            ignore_patterns=ignore_patterns,
            commit_message=f"Backup {t.name} from local EVR workspace",
        )
    print(f"Backup complete: https://huggingface.co/{args.repo_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
