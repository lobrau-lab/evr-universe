#!/usr/bin/env python3
"""Consolidate local model files into the sibling models directory and register them for evrd."""
from __future__ import annotations

import argparse
import http.client
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple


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


_CANONICAL_MODEL_IDS = {
    "evr-qwen-3-coder": "evr-qwen:3-coder",
    "evr-qwen-3.5": "evr-qwen:3.5",
}


def _clean_model_id(raw_name: str) -> str:
    if raw_name in _CANONICAL_MODEL_IDS:
        return _CANONICAL_MODEL_IDS[raw_name]
    if raw_name.startswith("models--"):
        parts = raw_name[len("models--"):].split("--", 1)
        return f"{parts[0]}/{parts[1]}" if len(parts) == 2 else raw_name
    return raw_name.replace("--", "/")


def _place_model(src: Path, dest: Path, mode: str) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_symlink() and not dest.exists():
        dest.unlink()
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
    if dest.is_symlink() and not dest.exists():
        dest.unlink()
    if dest.exists() or dest.is_symlink():
        return dest
    if mode == "copy":
        shutil.copy2(src, dest)
    elif mode == "move":
        shutil.move(str(src), str(dest))
    else:
        os.symlink(str(src.resolve()), str(dest))
    return dest


def prune_broken_links(models_dir: Path) -> List[str]:
    """Remove dangling symlinks in models_dir and empty wrapper dirs left behind."""
    removed: List[str] = []
    if not models_dir.is_dir():
        return removed
    for entry in sorted(models_dir.iterdir()):
        if entry.name.startswith("."):
            continue
        if entry.is_symlink() and not entry.exists():
            entry.unlink()
            removed.append(str(entry))
            continue
        if entry.is_dir() and not entry.is_symlink():
            for child in sorted(entry.iterdir()):
                if child.is_symlink() and not child.exists():
                    child.unlink()
                    removed.append(str(child))
            if entry.name.startswith(("ollama--", "llamacpp--")):
                remaining = [c for c in entry.iterdir() if c.name != ".DS_Store"]
                if not remaining:
                    shutil.rmtree(entry, ignore_errors=True)
                    removed.append(str(entry))
    return removed


def _has_tokenizer(snap: Path) -> bool:
    return any(
        (snap / name).is_file()
        for name in ("tokenizer.json", "tokenizer_config.json", "tokenizer.model")
    )


def _iter_mlx_candidates(root: Path, models_dir: Path) -> List[Tuple[str, Path]]:
    """Yield (model_id, snapshot_path) pairs from 1-level or 2-level owner/repo roots."""
    candidates: List[Tuple[str, Path]] = []
    try:
        entries = sorted(root.iterdir())
    except OSError:
        return candidates
    for entry in entries:
        if entry.name.startswith(".") or not entry.is_dir():
            continue
        snap = _resolve_snapshot_dir(entry)
        if (snap / "config.json").is_file():
            candidates.append((_clean_model_id(entry.name), snap))
            continue
        # Support 2-level owner/repo layouts (e.g. ~/.omlx/models/org/repo, ~/.lmstudio/models/org/repo).
        if root == models_dir:
            continue
        try:
            children = sorted(entry.iterdir())
        except OSError:
            continue
        for child in children:
            if child.name.startswith(".") or not child.is_dir():
                continue
            child_snap = _resolve_snapshot_dir(child)
            if (child_snap / "config.json").is_file():
                candidates.append((f"{entry.name}/{child.name}", child_snap))
    return candidates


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
        for model_id, snap in _iter_mlx_candidates(root, models_dir):
            low = model_id.lower()
            if any(tok in low for tok in ("embed", "bge-", "mmproj", "whisper", "tts", "rerank")):
                continue
            # A snapshot with no shards or tokenizer is a partial download: advertising it
            # creates a provider that can only fail, and a 0 MB residency charge.
            if not any(snap.glob("*.safetensors")) or not _has_tokenizer(snap):
                continue
            if model_id in seen_ids:
                continue
            seen_ids.add(model_id)
            if root == models_dir:
                target = snap
            else:
                folder_name = model_id.replace("/", "--").replace(":", "-")
                target = models_dir / folder_name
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
        parts = list(rel.parts)
        name = f"{parts[-2]}-{parts[-1]}" if len(parts) >= 2 else manifest_file.name
        # Preserve Ollama's canonical model tag (for example gpt-oss:20b) in
        # the EVR model ID. The on-disk wrapper remains colon-free because it
        # must be a portable directory name.
        model_tag = f"{parts[-2]}:{parts[-1]}" if len(parts) >= 2 else manifest_file.name
        dest_dir = models_dir / f"ollama--{name}"
        dest_file = dest_dir / "model.gguf"
        _place_file(blob_path, dest_file, mode)
        found.append({"id": f"ollama/{model_tag}", "path": dest_file, "format": "gguf"})
    return found


def collect_gguf_models(models_dir: Path, mode: str) -> List[Dict[str, Any]]:
    roots = [models_dir, Path.home() / "models"]
    for env_key in ("LLAMA_MODELS_DIR", "LMSTUDIO_MODELS_DIR", "LEMONADE_MODELS_DIR", "NOVA_MODELS_DIR"):
        val = os.getenv(env_key, "").strip()
        if val:
            roots.append(Path(val).expanduser())
    found: List[Dict[str, Any]] = []
    seen = set()
    for root in roots:
        if not root.is_dir():
            continue
        for gguf in sorted(root.rglob("*.gguf")):
            if not gguf.is_file() or gguf.parent.name.startswith("ollama--"):
                continue
            low = gguf.name.lower()
            if any(tok in low for tok in ("embed", "bge-", "mmproj", "whisper", "tts")):
                continue
            resolved = str(gguf.resolve())
            if resolved in seen:
                continue
            seen.add(resolved)
            dest = models_dir / f"llamacpp--{gguf.stem}" / gguf.name
            _place_file(gguf, dest, mode)
            if not dest.is_file():
                continue
            found.append({"id": f"llamacpp/{gguf.stem}", "path": dest})
    return found


def collect_evr_models(models_dir: Path) -> List[Dict[str, Any]]:
    # Production EVR models have stable names and live in the shared model
    # directory.  Do not advertise checkpoints or repo-local fixtures.
    roots = [models_dir]
    evr_dir = os.getenv("EVR_MODELS_DIR", "").strip()
    if evr_dir:
        roots.insert(0, Path(evr_dir).expanduser())
    found: List[Dict[str, Any]] = []
    seen_inodes = set()
    seen_ids = set()
    skip_parts = {"hf-staging", "stage1-seeds", ".git", "__pycache__"}
    production_names = {"evr-model-a-chat", "evr-model-b-code"}
    for root in roots:
        if not root.is_dir():
            continue
        candidates = sorted(root.glob("*.evrbin")) + sorted(root.rglob("*.evrbin"))
        for evrbin in candidates:
            if not evrbin.is_file():
                continue
            if evrbin.stem not in production_names and not evrbin.stem.startswith("evr-v3-"):
                continue
            if any(part in skip_parts or part.startswith("hf-") for part in evrbin.parts):
                continue
            evrbin = evrbin.resolve()
            mid = f"evr/{evrbin.stem}"
            st = evrbin.stat()
            ino_key = (st.st_dev, st.st_ino, st.st_size)
            if mid in seen_ids or ino_key in seen_inodes:
                continue
            seen_ids.add(mid)
            seen_inodes.add(ino_key)
            found.append({"id": mid, "path": evrbin})
    return found


LIVE_HTTP_ENDPOINTS: List[Tuple[str, str, int, str]] = [
    ("ollama-live", "127.0.0.1", 11434, "/api/tags"),
    ("omlx", "127.0.0.1", 8000, "/v1/models"),
    ("llamacpp-live", "127.0.0.1", 8081, "/v1/models"),
    ("mlx-server", "127.0.0.1", 8082, "/v1/models"),
    ("lmstudio", "127.0.0.1", 1234, "/v1/models"),
    ("lemonade", "127.0.0.1", 8020, "/v1/models"),
]


def collect_live_http_models(timeout: float = 0.25) -> List[Dict[str, Any]]:
    """Probe live local OpenAI/Ollama servers and return provider specs."""
    found: List[Dict[str, Any]] = []
    for prefix, host, port, path in LIVE_HTTP_ENDPOINTS:
        conn = None
        try:
            conn = http.client.HTTPConnection(host, port, timeout=timeout)
            conn.request("GET", path)
            resp = conn.getresponse()
            if resp.status != 200:
                continue
            payload = json.loads(resp.read(1 << 20).decode("utf-8")) or {}
        except Exception:
            continue
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
        if path == "/api/tags":
            items = [str(m.get("name") or "").strip() for m in payload.get("models", []) if isinstance(m, dict)]
        else:
            items = [str(m.get("id") or "").strip() for m in payload.get("data", []) if isinstance(m, dict)]
        for mid in items:
            if not mid:
                continue
            found.append({
                "id": f"{prefix}/{mid}",
                "kind": "openai",
                "base_url": f"http://{host}:{port}",
                "model": mid,
                "timeout_seconds": 300,
            })
    return found


def _residency_mb(path) -> int:
    """Estimate resident memory (MB) from on-disk weights + 10% overhead.

    Never returns 0: a zero charge tells the residency manager the worker is free
    memory, so it stops evicting and the machine swaps instead.
    shortcut: on-disk weight size under-counts a loaded runtime (weights plus
    activation and GPU buffers); replace the factor with a measured RSS number.
    """
    p = Path(path)
    total = 0
    try:
        if p.is_dir():
            total = sum(f.stat().st_size for f in p.rglob("*.safetensors"))
        elif p.is_file():
            total = p.stat().st_size
    except OSError:
        total = 0
    if total <= 0:
        return 256
    return int(total * 1.10 / 1_000_000) + 64


def sync_models(
    models_dir: Path,
    providers_file: Path,
    python_bin: str,
    mode: str = "symlink",
) -> Dict[str, Any]:
    models_dir.mkdir(parents=True, exist_ok=True)
    pruned = prune_broken_links(models_dir)
    evr_models = collect_evr_models(models_dir)
    mlx_models = collect_hf_and_mlx_models(models_dir, mode=mode)
    gguf_models = collect_gguf_models(models_dir, mode=mode)
    ollama_models = collect_ollama_models(models_dir, mode=mode)
    live_http_models = collect_live_http_models()
    gguf_adapter = ADAPTER_DIR / "gguf_provider.py"
    evr_adapter = ADAPTER_DIR / "evr_model_provider.py"

    providers: List[Dict[str, Any]] = []
    seen_ids = set()

    def _add(spec: Dict[str, Any]) -> None:
        if spec["id"] not in seen_ids:
            seen_ids.add(spec["id"])
            providers.append(spec)

    nova_adapter = PROJECTS_ROOT / "Nova-Claw" / "scripts" / "evr_provider.py"
    if nova_adapter.is_file():
        _add({"id": "nova-claw", "kind": "command", "command": python_bin, "args": [str(nova_adapter)], "timeout_seconds": 300})
    engram_adapter = ADAPTER_DIR / "engram_provider.py"
    if engram_adapter.is_file():
        _add({"id": "engram-threadline", "kind": "command", "command": "/opt/homebrew/bin/python3" if Path("/opt/homebrew/bin/python3").is_file() else python_bin, "args": [str(engram_adapter)], "timeout_seconds": 300})

    # evr/auto reaches both models through /chat and /code prefixes, so registering
    # the two single-model providers as well would keep three ~15 GB residents in the
    # budget and reload a 12.7 GB artifact every time the route flips.
    by_id = {item["id"]: item["path"] for item in evr_models}
    chat_bin = by_id.get("evr/evr-model-a-chat")
    code_bin = by_id.get("evr/evr-model-b-code")
    router_candidates = [REPO_ROOT / "evr" / "router.npz", models_dir / "evr-router.npz"]
    router_bin = next((p for p in router_candidates if p.is_file()), None)
    auto_covers = {str(chat_bin), str(code_bin)} if (chat_bin and code_bin and router_bin) else set()

    for item in evr_models:
        if str(item["path"]) in auto_covers:
            continue
        _add({
            "id": item["id"],
            "kind": "command",
            "command": python_bin,
            "args": [str(evr_adapter), "--model", str(item["path"])],
            "timeout_seconds": 300,
            "persistent": True,
            "memory_mb": _residency_mb(item["path"]),
        })

    if chat_bin and code_bin and router_bin:
        _add({
            "id": "evr/auto",
            "kind": "command",
            "command": python_bin,
            "args": [
                str(evr_adapter),
                "--chat-model",
                str(chat_bin),
                "--code-model",
                str(code_bin),
                "--router",
                str(router_bin),
            ],
            "timeout_seconds": 300,
            "persistent": True,
            "memory_mb": max(_residency_mb(chat_bin), _residency_mb(code_bin)),
        })

    for item in mlx_models:
        _add({
            "id": item["id"],
            "kind": "command",
            "command": python_bin,
            "args": [str(MLX_ADAPTER), "--model", str(item["path"])],
            "timeout_seconds": 300,
            "persistent": True,
            "memory_mb": _residency_mb(item["path"]),
        })

    for item in ollama_models + gguf_models:
        _add({
            "id": item["id"],
            "kind": "command",
            "command": python_bin,
            "args": [str(gguf_adapter), "--model", str(item["path"])],
            "timeout_seconds": 300,
            "persistent": True,
            "memory_mb": _residency_mb(item["path"]),
        })

    for item in live_http_models:
        _add(item)

    payload = {"providers": providers}
    providers_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return {
        "models_dir": str(models_dir),
        "providers_file": str(providers_file),
        "mode": mode,
        "pruned_broken_links": pruned,
        "evr_models_registered": [m["id"] for m in evr_models],
        "mlx_models_registered": [m["id"] for m in mlx_models],
        "gguf_models_registered": [m["id"] for m in gguf_models],
        "ollama_gguf_collected": [m["id"] for m in ollama_models],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Consolidate local models into the sibling models directory and register them for evrd")
    parser.add_argument("--models-dir", default=str(DEFAULT_MODELS_DIR))
    parser.add_argument("--providers-file", default=str(DEFAULT_PROVIDERS_FILE))
    parser.add_argument("--python", default=os.environ.get("EVR_PYTHON", sys.executable),
                        help="interpreter used to run provider workers (set EVR_PYTHON for a venv with mlx_lm)")
    parser.add_argument("--mode", choices=("symlink", "move", "copy"), default="symlink")
    args = parser.parse_args()
    py = args.python if Path(args.python).is_file() else sys.executable
    res = sync_models(Path(args.models_dir), Path(args.providers_file), py, mode=args.mode)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
