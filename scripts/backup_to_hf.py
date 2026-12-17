#!/usr/bin/env python3
"""Back up EVR models, hardened evr-qwen configs, corpora, and evals to Hugging Face."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODELS_DIR = REPO_ROOT.parent / "models"
DEFAULT_TARGETS = (
    "evr-v3",
    "evr-qwen",
    "evr-qwen-3.5",
    "evr-qwen-3-coder",
    "EVR-LUNI",
    "EvrQwenHeretic",
    "ifllm",
    "corpora",
    "evals",
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-id",
        default="",
        help="Target HF repo ID (default: <your-hf-username>/evr-universe-backup)",
    )
    parser.add_argument("--repo-name", default="evr-universe-backup", help="Repo name when --repo-id is omitted")
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument(
        "--only",
        nargs="+",
        default=list(DEFAULT_TARGETS),
        help="Subfolders under models/ to back up (default: active EVR/Qwen/LUNI/Heretic/ifllm/corpora/evals)",
    )
    parser.add_argument("--private", action="store_true", default=True, help="Create repo as private (default: True)")
    parser.add_argument("--public", action="store_true", help="Create repo as public")
    parser.add_argument("--include-optimizer", action="store_true", help="Also upload *.opt.npz optimizer states")
    parser.add_argument("--dry-run", action="store_true", help="List folders/files without uploading")
    args = parser.parse_args()

    ignore_patterns = [
        ".DS_Store",
        "**/.DS_Store",
        ".git/**",
        "**/.git/**",
        ".cache/**",
        "**/.cache/**",
        "**/__pycache__/**",
        "**/*.pyc",
    ]
    if not args.include_optimizer:
        ignore_patterns.append("**/*.opt.npz")

    targets = [args.models_dir / name for name in args.only]
    missing = [str(p) for p in targets if not p.exists()]
    if missing:
        print(f"Missing target folder(s): {', '.join(missing)}", file=sys.stderr, flush=True)
        return 1

    if args.dry_run:
        repo_label = args.repo_id or f"<hf-user>/{args.repo_name}"
        grand_files = 0
        grand_mb = 0.0
        for t in targets:
            files = [
                f for f in t.rglob("*")
                if f.is_file()
                and f.name != ".DS_Store"
                and ".cache" not in f.relative_to(t).parts
                and ".git" not in f.relative_to(t).parts
                and "__pycache__" not in f.relative_to(t).parts
                and not f.name.endswith(".pyc")
                and (args.include_optimizer or not f.name.endswith(".opt.npz"))
            ]
            total_mb = sum(f.stat().st_size for f in files) / (1024 * 1024)
            grand_files += len(files)
            grand_mb += total_mb
            print(f"[DRY RUN] {t.name}: {len(files)} files ({total_mb:.1f} MB) -> {repo_label}/{t.name}", flush=True)
        print(f"[DRY RUN] TOTAL: {grand_files} files ({grand_mb / 1024:.2f} GB)", flush=True)
        return 0

    from huggingface_hub import HfApi

    api = HfApi()
    user = api.whoami()
    username = user.get("name", "")
    token_role = (user.get("auth") or {}).get("accessToken", {}).get("role", "unknown")
    print(f"Authenticated to Hugging Face as: {username} (token role: {token_role})", flush=True)
    if token_role == "read":
        print("ERROR: Your Hugging Face token is read-only. Create a Write token and run `hf auth login`.", file=sys.stderr, flush=True)
        return 1

    repo_id = args.repo_id.strip() or f"{username}/{args.repo_name}"
    if "/" not in repo_id:
        repo_id = f"{username}/{repo_id}"
    print(f"Target repo: https://huggingface.co/{repo_id} (private={not args.public})", flush=True)
    api.create_repo(repo_id=repo_id, repo_type="model", private=not args.public, exist_ok=True)

    for t in targets:
        print(f"Uploading {t} -> {repo_id}/{t.name} (hashing large weights may take a minute before progress moves)...", flush=True)
        api.upload_folder(
            folder_path=str(t),
            path_in_repo=t.name,
            repo_id=repo_id,
            repo_type="model",
            ignore_patterns=ignore_patterns,
            commit_message=f"Backup {t.name} from local EVR workspace",
        )
    print(f"Backup complete: https://huggingface.co/{repo_id}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
