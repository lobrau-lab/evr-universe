#!/usr/bin/env python3
"""Memory + domain-adapter bank used by evrd's route enrichment."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from evr.corpus import is_safe_text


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
