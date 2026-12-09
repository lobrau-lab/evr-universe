#!/usr/bin/env python3
"""EVR v3 prototype: frozen core + domain LoRA adapters + SQLite vector memory + replay gate."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sqlite3
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from evr.corpus import is_safe_text
from evr.train import MLX_AVAILABLE

if MLX_AVAILABLE:
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten


DEFAULT_STATE_DIR = Path("evr/state")
DEFAULT_DOMAINS: Dict[str, Tuple[str, ...]] = {
    "coding": ("python", "go", "swift", "metal", "bug", "test", "function", "compile", "git"),
    "nova_claw": ("nova", "deepclaw", "claw", "hud", "a2a", "whisper", "tts", "macos"),
    "engram": ("engram", "threadline", "memory", "graph", "recall"),
    "starnet": ("starnet", "cluster", "node", "mesh", "sync"),
}


def text_embedding(text: str, dim: int = 64) -> np.ndarray:
    """Deterministic unit-norm char-trigram projection for memory/routing fallback."""
    vec = np.zeros(dim, dtype=np.float32)
    cleaned = f" {text.lower().strip()} "
    for i in range(max(1, len(cleaned) - 2)):
        gram = cleaned[i : i + 3].encode("utf-8", errors="ignore")
        digest = hashlib.blake2b(gram, digest_size=8).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[idx] += sign
    norm = float(np.linalg.norm(vec))
    return (vec / norm) if norm > 0 else vec


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}-", delete=False) as f:
            tmp = Path(f.name)
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp is not None and tmp.exists():
            tmp.unlink()


def _atomic_save_npz(path: Path, arrays: Dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.stem}-", delete=False) as f:
            tmp = Path(f.name)
            np.savez(f, **{k: np.asarray(v, dtype=np.float32) for k, v in arrays.items()})
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp is not None and tmp.exists():
            tmp.unlink()


class MemoryStore:
    """SQLite-backed episodic/semantic vector memory with privacy filtering."""

    def __init__(self, db_path: Path | str = DEFAULT_STATE_DIR / "memories.sqlite"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_db(self) -> None:
        conn = self._connect()
        try:
            with conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS memories (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        domain TEXT NOT NULL,
                        text TEXT NOT NULL,
                        embedding BLOB NOT NULL,
                        dim INTEGER NOT NULL,
                        verified INTEGER NOT NULL DEFAULT 1,
                        created_at REAL NOT NULL
                    )
                    """
                )
        finally:
            conn.close()

    def add(
        self,
        text: str,
        domain: str = "general",
        embedding: Optional[np.ndarray] = None,
        verified: bool = True,
    ) -> int:
        if not text or not text.strip():
            raise ValueError("memory text must not be empty")
        if not is_safe_text(text):
            raise ValueError("privacy filter rejected memory text")
        vec = np.asarray(text_embedding(text) if embedding is None else embedding, dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec = vec / norm
        conn = self._connect()
        try:
            with conn:
                cur = conn.execute(
                    "INSERT INTO memories (domain, text, embedding, dim, verified, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                    (domain.strip() or "general", text.strip(), vec.tobytes(), int(vec.size), 1 if verified else 0, time.time()),
                )
                return int(cur.lastrowid)
        finally:
            conn.close()

    def search(
        self,
        query: str,
        query_embedding: Optional[np.ndarray] = None,
        top_k: int = 3,
        min_score: float = 0.25,
        verified_only: bool = True,
    ) -> List[Dict[str, Any]]:
        q = np.asarray(text_embedding(query) if query_embedding is None else query_embedding, dtype=np.float32)
        q_norm = float(np.linalg.norm(q))
        if q_norm > 0:
            q = q / q_norm

        sql = "SELECT id, domain, text, embedding, dim, verified, created_at FROM memories"
        if verified_only:
            sql += " WHERE verified = 1"
        hits: List[Dict[str, Any]] = []
        conn = self._connect()
        try:
            for row_id, domain, text, blob, dim, verified, created_at in conn.execute(sql):
                if dim != q.size:
                    continue
                vec = np.frombuffer(blob, dtype=np.float32)
                score = float(np.dot(q, vec))
                if score >= min_score:
                    hits.append({
                        "id": row_id,
                        "domain": domain,
                        "text": text,
                        "score": round(score, 4),
                        "verified": bool(verified),
                        "created_at": created_at,
                    })
        finally:
            conn.close()
        hits.sort(key=lambda item: item["score"], reverse=True)
        return hits[:max(1, top_k)]

    def count(self) -> int:
        conn = self._connect()
        try:
            return int(conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0])
        finally:
            conn.close()


class LoRAAdapter:
    """Low-rank adapter bank over named linear projection matrices: delta = (alpha / r) * (B @ A)."""

    def __init__(
        self,
        domain: str,
        weights: Dict[str, np.ndarray],
        rank: int = 4,
        alpha: float = 8.0,
        version: int = 1,
        replay_loss: Optional[float] = None,
    ):
        self.domain = domain
        self.weights = {k: np.asarray(v, dtype=np.float32) for k, v in weights.items()}
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.version = int(version)
        self.replay_loss = replay_loss

    @classmethod
    def create(
        cls,
        domain: str,
        target_shapes: Dict[str, Tuple[int, int]],
        rank: int = 4,
        alpha: float = 8.0,
        seed: int = 7,
    ) -> "LoRAAdapter":
        rng = np.random.default_rng(seed)
        weights: Dict[str, np.ndarray] = {}
        for name, (out_dim, in_dim) in target_shapes.items():
            weights[f"{name}.A"] = (rng.normal(0.0, 0.02, size=(rank, in_dim))).astype(np.float32)
            weights[f"{name}.B"] = np.zeros((out_dim, rank), dtype=np.float32)
        return cls(domain=domain, weights=weights, rank=rank, alpha=alpha, version=1)

    @property
    def scale(self) -> float:
        return self.alpha / float(max(1, self.rank))

    def parameter_count(self) -> int:
        return sum(int(arr.size) for arr in self.weights.values())

    def target_names(self) -> List[str]:
        return sorted({k[:-2] for k in self.weights if k.endswith(".A")})

    def delta_for(self, target_name: str) -> np.ndarray:
        a = self.weights[f"{target_name}.A"].astype(np.float64)
        b = self.weights[f"{target_name}.B"].astype(np.float64)
        return (self.scale * (b @ a)).astype(np.float32)

    def copy(self) -> "LoRAAdapter":
        return LoRAAdapter(
            domain=self.domain,
            weights={k: v.copy() for k, v in self.weights.items()},
            rank=self.rank,
            alpha=self.alpha,
            version=self.version,
            replay_loss=self.replay_loss,
        )


class AdapterBank:
    """Manages versioned per-domain LoRA adapters and rollback on disk."""

    def __init__(self, state_dir: Path | str = DEFAULT_STATE_DIR):
        self.root = Path(state_dir) / "adapters"
        self.root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _safe_domain(domain: str) -> str:
        cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", domain.strip().lower()).strip("_")
        if not cleaned:
            raise ValueError("domain must not be empty")
        return cleaned

    def _domain_dir(self, domain: str) -> Path:
        return self.root / self._safe_domain(domain)

    def list_domains(self) -> List[str]:
        if not self.root.is_dir():
            return []
        return sorted(p.name for p in self.root.iterdir() if p.is_dir() and (p / "active.npz").is_file())

    def list_versions(self, domain: str) -> List[int]:
        vdir = self._domain_dir(domain) / "versions"
        if not vdir.is_dir():
            return []
        versions = []
        for p in vdir.glob("v*.npz"):
            try:
                versions.append(int(p.stem[1:]))
            except ValueError:
                continue
        return sorted(versions)

    def save(self, adapter: LoRAAdapter) -> int:
        ddir = self._domain_dir(adapter.domain)
        vdir = ddir / "versions"
        vdir.mkdir(parents=True, exist_ok=True)
        existing = self.list_versions(adapter.domain)
        next_version = (existing[-1] + 1) if existing else max(1, adapter.version)
        adapter.version = next_version

        meta = {
            "domain": self._safe_domain(adapter.domain),
            "rank": adapter.rank,
            "alpha": adapter.alpha,
            "version": next_version,
            "parameters": adapter.parameter_count(),
            "replay_loss": adapter.replay_loss,
            "saved_at": time.time(),
        }
        _atomic_save_npz(vdir / f"v{next_version:04d}.npz", adapter.weights)
        _atomic_write_bytes(vdir / f"v{next_version:04d}.json", json.dumps(meta, indent=2).encode("utf-8"))
        _atomic_save_npz(ddir / "active.npz", adapter.weights)
        _atomic_write_bytes(ddir / "active.json", json.dumps(meta, indent=2).encode("utf-8"))
        return next_version

    def load(self, domain: str, version: Optional[int] = None) -> LoRAAdapter:
        ddir = self._domain_dir(domain)
        if version is None:
            npz_path = ddir / "active.npz"
            meta_path = ddir / "active.json"
        else:
            npz_path = ddir / "versions" / f"v{int(version):04d}.npz"
            meta_path = ddir / "versions" / f"v{int(version):04d}.json"
        if not npz_path.is_file() or not meta_path.is_file():
            raise FileNotFoundError(f"adapter not found for domain={domain!r} version={version}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        with np.load(npz_path, allow_pickle=False) as archive:
            weights = {k: np.asarray(archive[k], dtype=np.float32) for k in archive.files}
        return LoRAAdapter(
            domain=meta["domain"],
            weights=weights,
            rank=meta["rank"],
            alpha=meta["alpha"],
            version=meta["version"],
            replay_loss=meta.get("replay_loss"),
        )

    def rollback(self, domain: str, version: Optional[int] = None) -> LoRAAdapter:
        versions = self.list_versions(domain)
        if not versions:
            raise FileNotFoundError(f"no saved adapter versions for domain={domain!r}")
        if version is None:
            active = self.load(domain)
            prior = [v for v in versions if v < active.version]
            if not prior:
                raise ValueError(f"no earlier version to roll back to for domain={domain!r}")
            version = prior[-1]
        restored = self.load(domain, version=version)
        ddir = self._domain_dir(domain)
        meta = json.loads((ddir / "versions" / f"v{version:04d}.json").read_text(encoding="utf-8"))
        _atomic_save_npz(ddir / "active.npz", restored.weights)
        _atomic_write_bytes(ddir / "active.json", json.dumps(meta, indent=2).encode("utf-8"))
        return restored


class NeuroplasticRouter:
    """Routes queries across verified memory, domain adapters, or the frozen EVR core."""

    def __init__(
        self,
        memory: MemoryStore,
        bank: AdapterBank,
        domain_keywords: Optional[Dict[str, Sequence[str]]] = None,
        memory_threshold: float = 0.72,
    ):
        self.memory = memory
        self.bank = bank
        self.domain_keywords = dict(DEFAULT_DOMAINS if domain_keywords is None else domain_keywords)
        self.memory_threshold = float(memory_threshold)

    def route(self, query: str, query_embedding: Optional[np.ndarray] = None) -> Dict[str, Any]:
        hits = self.memory.search(query, query_embedding=query_embedding, top_k=3, min_score=self.memory_threshold)
        if hits:
            return {"target": "memory", "domain": hits[0]["domain"], "memories": hits}

        low = query.lower()
        active_domains = set(self.bank.list_domains())
        best_domain: Optional[str] = None
        best_score = 0
        for domain, keywords in self.domain_keywords.items():
            if domain not in active_domains:
                continue
            score = sum(1 for kw in keywords if kw in low)
            if score > best_score:
                best_score = score
                best_domain = domain
        if best_domain is not None:
            return {"target": "adapter", "domain": best_domain, "keyword_hits": best_score}

        return {"target": "core", "domain": None}


def _linear_lora_loss(
    base_weight: np.ndarray,
    adapter: LoRAAdapter,
    target_name: str,
    x: np.ndarray,
    y: np.ndarray,
    size_penalty: float = 0.0,
) -> float:
    eff = base_weight + adapter.delta_for(target_name)
    pred = x @ eff.T
    mse = float(np.mean((pred - y) ** 2))
    reg = size_penalty * float(sum(np.sum(v ** 2) for v in adapter.weights.values()))
    return mse + reg


def test_time_adapt(
    adapter: LoRAAdapter,
    base_weights: Dict[str, np.ndarray],
    support_batches: Sequence[Tuple[np.ndarray, np.ndarray, str]],
    steps: int = 2,
    lr: float = 1e-2,
    max_grad_norm: float = 1.0,
    size_penalty: float = 1e-4,
) -> Tuple[LoRAAdapter, Dict[str, Any]]:
    """Run bounded 2-step test-time adaptation on a copy of an adapter with frozen core weights."""
    if steps < 1:
        raise ValueError("steps must be >= 1")
    if not support_batches:
        raise ValueError("support_batches must not be empty")

    adapted = adapter.copy()
    initial_losses = [
        _linear_lora_loss(base_weights[t], adapted, t, x, y, size_penalty)
        for x, y, t in support_batches
    ]
    initial_loss = sum(initial_losses) / len(initial_losses)

    for _ in range(steps):
        for x, y, target_name in support_batches:
            w = base_weights[target_name].astype(np.float64)
            a = adapted.weights[f"{target_name}.A"].astype(np.float64)
            b = adapted.weights[f"{target_name}.B"].astype(np.float64)
            x64 = x.astype(np.float64)
            y64 = y.astype(np.float64)
            scale = adapted.scale
            eff = w + scale * (b @ a)
            pred = x64 @ eff.T
            diff = (2.0 / float(y64.size)) * (pred - y64)
            grad_eff = diff.T @ x64
            grad_b = scale * (grad_eff @ a.T) + 2.0 * size_penalty * b
            grad_a = scale * (b.T @ grad_eff) + 2.0 * size_penalty * a

            norm = math.sqrt(float(np.sum(grad_a ** 2) + np.sum(grad_b ** 2)))
            if norm > max_grad_norm:
                clip = max_grad_norm / norm
                grad_a = grad_a * clip
                grad_b = grad_b * clip

            adapted.weights[f"{target_name}.A"] = (a - lr * grad_a).astype(np.float32)
            adapted.weights[f"{target_name}.B"] = (b - lr * grad_b).astype(np.float32)

    final_losses = [
        _linear_lora_loss(base_weights[t], adapted, t, x, y, size_penalty)
        for x, y, t in support_batches
    ]
    final_loss = sum(final_losses) / len(final_losses)
    return adapted, {
        "steps": steps,
        "initial_loss": round(initial_loss, 6),
        "final_loss": round(final_loss, 6),
        "improved": final_loss < initial_loss,
    }


def promote_with_replay_gate(
    bank: AdapterBank,
    candidate: LoRAAdapter,
    eval_fn: Callable[[Optional[LoRAAdapter]], float],
    max_forgetting: float = 0.05,
    size_penalty: float = 0.0,
) -> Dict[str, Any]:
    """Promote candidate adapter only if replay loss does not regress beyond max_forgetting."""
    baseline: Optional[LoRAAdapter] = None
    try:
        baseline = bank.load(candidate.domain)
    except FileNotFoundError:
        baseline = None

    base_loss = float(eval_fn(baseline))
    cand_loss = float(eval_fn(candidate)) + size_penalty * float(candidate.parameter_count())
    if not math.isfinite(cand_loss) or cand_loss > base_loss + max_forgetting:
        return {
            "promoted": False,
            "domain": candidate.domain,
            "base_replay_loss": round(base_loss, 6),
            "candidate_replay_loss": round(cand_loss, 6),
            "reason": "replay regression exceeded max_forgetting",
        }

    candidate.replay_loss = cand_loss
    version = bank.save(candidate)
    return {
        "promoted": True,
        "domain": candidate.domain,
        "version": version,
        "base_replay_loss": round(base_loss, 6),
        "candidate_replay_loss": round(cand_loss, 6),
        "parameters": candidate.parameter_count(),
    }


def load_frozen_core_projections(weights_path: Path | str) -> Dict[str, np.ndarray]:
    """Read frozen core projection matrices from an EVR .npz checkpoint without modifying them."""
    path = Path(weights_path)
    if not path.is_file():
        raise FileNotFoundError(f"core checkpoint not found: {path}")
    with np.load(path, allow_pickle=False) as archive:
        return {
            name: np.asarray(archive[name], dtype=np.float32)
            for name in archive.files
            if name.endswith(".weight") and archive[name].ndim == 2
        }


class LoRALinear(nn.Module if MLX_AVAILABLE else object):
    """Wraps a frozen nn.Linear layer with trainable low-rank A/B matrices."""

    def __init__(self, base: Any, a: np.ndarray, b: np.ndarray, scale: float):
        super().__init__()
        self.base = base
        self.base.freeze()
        self.lora_a = mx.array(a)
        self.lora_b = mx.array(b)
        self.scale = float(scale)

    def __call__(self, x: Any) -> Any:
        delta = (x @ self.lora_a.T) @ self.lora_b.T
        return self.base(x) + self.scale * delta


def _resolve_parent_attr(root: Any, dotted: str) -> Tuple[Any, str]:
    parts = dotted.split(".")
    obj = root
    for part in parts[:-1]:
        obj = obj[int(part)] if part.isdigit() and isinstance(obj, (list, tuple)) else getattr(obj, part)
    return obj, parts[-1]


def attach_mlx_lora(model: Any, adapter: LoRAAdapter) -> Dict[str, Any]:
    """Wrap target EVRModel linear modules with LoRALinear without mutating frozen core weights."""
    if not MLX_AVAILABLE:
        raise RuntimeError("MLX is unavailable")
    model.freeze()
    originals: Dict[str, Any] = {}
    for target in adapter.target_names():
        parent, attr = _resolve_parent_attr(model, target)
        mod = parent[int(attr)] if attr.isdigit() and isinstance(parent, list) else getattr(parent, attr)
        if isinstance(mod, LoRALinear):
            mod = mod.base
        originals[target] = mod
        wrapped = LoRALinear(
            mod,
            adapter.weights[f"{target}.A"],
            adapter.weights[f"{target}.B"],
            adapter.scale,
        )
        if attr.isdigit() and isinstance(parent, list):
            parent[int(attr)] = wrapped
        else:
            setattr(parent, attr, wrapped)
    return originals


def detach_mlx_lora(model: Any, originals: Dict[str, Any]) -> None:
    for target, mod in originals.items():
        parent, attr = _resolve_parent_attr(model, target)
        if attr.isdigit() and isinstance(parent, list):
            parent[int(attr)] = mod
        else:
            setattr(parent, attr, mod)


def extract_mlx_lora(model: Any, template: LoRAAdapter) -> LoRAAdapter:
    updated = template.copy()
    for target in template.target_names():
        parent, attr = _resolve_parent_attr(model, target)
        mod = parent[int(attr)] if attr.isdigit() and isinstance(parent, list) else getattr(parent, attr)
        if isinstance(mod, LoRALinear):
            updated.weights[f"{target}.A"] = np.asarray(mod.lora_a.astype(mx.float32), dtype=np.float32)
            updated.weights[f"{target}.B"] = np.asarray(mod.lora_b.astype(mx.float32), dtype=np.float32)
    return updated


def evaluate_mlx_replay(model: Any, adapter: Optional[LoRAAdapter], eval_batches: Sequence[Tuple[Any, Any]]) -> float:
    """Evaluate real EVRModel cross-entropy loss on replay token batches."""
    if not MLX_AVAILABLE:
        raise RuntimeError("MLX is unavailable")
    if not eval_batches:
        raise ValueError("eval_batches must not be empty")
    originals = attach_mlx_lora(model, adapter) if adapter is not None else {}
    try:
        losses = []
        for inputs, targets in eval_batches:
            loss = nn.losses.cross_entropy(model(inputs).astype(mx.float32), targets, reduction="mean")
            mx.eval(loss)
            losses.append(float(np.asarray(loss)))
        return sum(losses) / len(losses)
    finally:
        if originals:
            detach_mlx_lora(model, originals)


def test_time_adapt_mlx(
    model: Any,
    adapter: LoRAAdapter,
    support_batches: Sequence[Tuple[Any, Any]],
    steps: int = 2,
    lr: float = 1e-2,
    max_grad_norm: float = 1.0,
    size_penalty: float = 1e-4,
) -> Tuple[LoRAAdapter, Dict[str, Any]]:
    """Run 2-step test-time adaptation through the real EVRModel forward pass with frozen core."""
    if not MLX_AVAILABLE:
        raise RuntimeError("MLX is unavailable")
    if steps < 1 or not support_batches:
        raise ValueError("steps >= 1 and non-empty support_batches are required")

    originals = attach_mlx_lora(model, adapter)
    try:
        def _loss_fn(current: Any, x: Any, y: Any) -> Any:
            ce = nn.losses.cross_entropy(current(x).astype(mx.float32), y, reduction="mean")
            if size_penalty <= 0:
                return ce
            reg = sum(mx.sum(p.astype(mx.float32) ** 2) for _, p in tree_flatten(current.trainable_parameters()))
            return ce + size_penalty * reg

        initial_loss = evaluate_mlx_replay(model, None, support_batches)
        optimizer = optim.SGD(learning_rate=lr)
        value_and_grad = nn.value_and_grad(model, _loss_fn)
        for _ in range(steps):
            for x, y in support_batches:
                loss, grads = value_and_grad(model, x, y)
                grads, _ = optim.clip_grad_norm(grads, max_grad_norm)
                optimizer.update(model, grads)
                mx.eval(loss, model.trainable_parameters(), optimizer.state)
        final_loss = evaluate_mlx_replay(model, None, support_batches)
        adapted = extract_mlx_lora(model, adapter)
        return adapted, {
            "steps": steps,
            "initial_loss": round(initial_loss, 6),
            "final_loss": round(final_loss, 6),
            "improved": final_loss < initial_loss,
        }
    finally:
        detach_mlx_lora(model, originals)


def main() -> int:
    parser = argparse.ArgumentParser(description="EVR v3 Neuroplastic Adapter & Memory CLI")
    parser.add_argument("--state-dir", type=Path, default=DEFAULT_STATE_DIR)
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status", help="Show SQLite memories and active domain adapters")

    rem = sub.add_parser("remember", help="Store a verified memory record")
    rem.add_argument("text", type=str)
    rem.add_argument("--domain", type=str, default="general")

    rt = sub.add_parser("route", help="Route a query across memory, adapters, or core")
    rt.add_argument("query", type=str)

    rb = sub.add_parser("rollback", help="Roll back a domain adapter to a previous version")
    rb.add_argument("domain", type=str)
    rb.add_argument("--version", type=int, default=None)

    args = parser.parse_args()
    memory = MemoryStore(args.state_dir / "memories.sqlite")
    bank = AdapterBank(args.state_dir)
    router = NeuroplasticRouter(memory, bank)

    if args.cmd == "status":
        adapters = []
        for d in bank.list_domains():
            ad = bank.load(d)
            adapters.append({
                "domain": d,
                "version": ad.version,
                "rank": ad.rank,
                "parameters": ad.parameter_count(),
                "versions": bank.list_versions(d),
                "replay_loss": ad.replay_loss,
            })
        print(json.dumps({"memories": memory.count(), "adapters": adapters}, indent=2))
        return 0

    if args.cmd == "remember":
        row_id = memory.add(args.text, domain=args.domain)
        print(json.dumps({"id": row_id, "domain": args.domain}))
        return 0

    if args.cmd == "route":
        print(json.dumps(router.route(args.query), indent=2))
        return 0

    if args.cmd == "rollback":
        restored = bank.rollback(args.domain, version=args.version)
        print(json.dumps({"domain": restored.domain, "version": restored.version}))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
