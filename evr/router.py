#!/usr/bin/env python3
"""Tiny teacher-distilled neural decision model for routing prompts between Model A (chat/story/lyrics) and Model B (code/app-dev/macOS system)."""
from __future__ import annotations

import argparse
import atexit
import hashlib
import json
import os
import random
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from evr.corpus import is_english_only_text, is_safe_text, iter_repo_files
from evr.distill import TeacherClient, source_chunks

ROUTES = ("chat", "code")
ROUTE_TO_BLUEPRINT = {"chat": "model-a", "code": "model-b"}
# Below this confidence the router must not silently pick a specialist;
# callers should ask (or accept an explicit /chat or /code override).
# Threshold chosen empirically: 0.60 balances false positives (misrouting)
# against false negatives (unnecessary clarification requests).
CONFIDENCE_THRESHOLD = 0.60

ROUTER_TEACHER_SYSTEM = (
    "You are a routing-dataset labeler for a dual-model local AI system. "
    "Classify or generate English user prompts into one of two routes:\n"
    '- "chat": casual conversation, Q&A, brainstorming, story writing, creative writing, lyric writing.\n'
    '- "code": programming, debugging, scripting, app development, Swift/Metal/Python, macOS system settings, CLI tools, or system changes.\n'
    'Given the source excerpt, return JSON: {"prompt": "<realistic user prompt>", "route": "chat" or "code"}.'
)


def _hash_feature(token: str, num_buckets: int) -> int:
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") % num_buckets


def featurize(text: str, num_buckets: int = 4096) -> np.ndarray:
    """Extract hashed word unigrams/bigrams and char 3-5-grams into bucket indices."""
    norm = " ".join(text.lower().split())
    if not norm:
        return np.array([0], dtype=np.int32)
    feats: List[int] = []
    words = re.findall(r"[a-z0-9_./:-]+|[^\w\s]", norm)
    for w in words:
        feats.append(_hash_feature(f"w:{w}", num_buckets))
    for i in range(len(words) - 1):
        feats.append(_hash_feature(f"b:{words[i]}_{words[i + 1]}", num_buckets))
    padded = f" {norm} "
    for n in (3, 4, 5):
        for i in range(max(0, len(padded) - n + 1)):
            feats.append(_hash_feature(f"c{n}:{padded[i:i + n]}", num_buckets))
    return np.array(feats or [0], dtype=np.int32)


class EVRRouteClassifier:
    """Compact ~530K-parameter neural classifier (hashed embedding + 2-layer MLP) for <1 ms routing."""

    def __init__(self, num_buckets: int = 4096, embed_dim: int = 128, hidden_dim: int = 64, seed: int = 7):
        self.num_buckets = num_buckets
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        rng = np.random.default_rng(seed)
        self.emb = (rng.normal(0.0, 0.05, (num_buckets, embed_dim))).astype(np.float32)
        self.w1 = (rng.normal(0.0, np.sqrt(2.0 / embed_dim), (embed_dim, hidden_dim))).astype(np.float32)
        self.b1 = np.zeros((hidden_dim,), dtype=np.float32)
        self.w2 = (rng.normal(0.0, np.sqrt(2.0 / hidden_dim), (hidden_dim, 2))).astype(np.float32)
        self.b2 = np.zeros((2,), dtype=np.float32)
        self._ane_proc: Optional[subprocess.Popen[str]] = None
        self._ane_eligible: bool = False

    def _ane_predict_probs(self, idx: np.ndarray) -> Optional[np.ndarray]:
        """Use persistent Swift CoreML ANE worker when router.mlmodelc exists; fallback cleanly to NumPy."""
        if not self._ane_eligible or os.environ.get("EVR_ROUTER_DISABLE_ANE", "0") == "1":
            return None
        bin_path = Path(__file__).resolve().parent.parent / "ane" / "evr-ane-router" / "evr-ane-router"
        model_path = Path(os.environ.get("EVR_ANE_ROUTER_MODEL", "/Users/tk/projects/models/ane/router.mlmodelc"))
        if not (bin_path.is_file() and model_path.is_dir()):
            return None
        try:
            if self._ane_proc is None or self._ane_proc.poll() is not None:
                self._ane_proc = subprocess.Popen(
                    [str(bin_path), "--model", str(model_path), "--max-len", "128", "--persistent"],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True,
                    bufsize=1,
                )
                atexit.register(self._close_ane_worker)
                greeting = self._ane_proc.stdout.readline() if self._ane_proc.stdout else ""
                if '"ready"' not in greeting:
                    self._close_ane_worker()
                    return None
            assert self._ane_proc.stdin is not None and self._ane_proc.stdout is not None
            capped = idx[:128].tolist()
            payload = json.dumps({"indices": capped, "length": len(capped)}, separators=(",", ":"))
            self._ane_proc.stdin.write(payload + "\n")
            self._ane_proc.stdin.flush()
            line = self._ane_proc.stdout.readline()
            if not line:
                self._close_ane_worker()
                return None
            resp = json.loads(line)
            probs = resp.get("probs")
            if isinstance(probs, list) and len(probs) == 2:
                return np.array(probs, dtype=np.float32)
        except Exception:
            self._close_ane_worker()
        return None

    def _close_ane_worker(self) -> None:
        if self._ane_proc is not None:
            try:
                self._ane_proc.terminate()
                self._ane_proc.wait(timeout=1.0)
            except Exception:
                try:
                    self._ane_proc.kill()
                except Exception:
                    pass
            self._ane_proc = None

    def _forward(self, idx: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        x = self.emb[idx].mean(axis=0)
        z1 = x @ self.w1 + self.b1
        h1 = np.maximum(0.0, z1)
        logits = h1 @ self.w2 + self.b2
        shifted = logits - np.max(logits)
        exp = np.exp(shifted)
        probs = exp / np.sum(exp)
        return x, z1, h1, probs

    def predict(self, text: str) -> Dict[str, Any]:
        stripped = text.strip()
        low = stripped.lower()
        if low.startswith("/chat "):
            return {"route": "chat", "blueprint": "model-a", "p_chat": 1.0, "p_code": 0.0, "confidence": 1.0, "override": True, "needs_clarification": False}
        if low.startswith("/code "):
            return {"route": "code", "blueprint": "model-b", "p_chat": 0.0, "p_code": 1.0, "confidence": 1.0, "override": True, "needs_clarification": False}
        idx = featurize(stripped, self.num_buckets)
        probs = self._ane_predict_probs(idx)
        if probs is None:
            _, _, _, probs = self._forward(idx)
        p_chat, p_code = float(probs[0]), float(probs[1])
        confidence = max(p_chat, p_code)
        if confidence < CONFIDENCE_THRESHOLD:
            return {
                "route": None,
                "blueprint": None,
                "p_chat": round(p_chat, 6),
                "p_code": round(p_code, 6),
                "confidence": round(confidence, 6),
                "override": False,
                "needs_clarification": True,
            }
        route = "code" if p_code >= p_chat else "chat"
        return {
            "route": route,
            "blueprint": ROUTE_TO_BLUEPRINT[route],
            "p_chat": round(p_chat, 6),
            "p_code": round(p_code, 6),
            "confidence": round(confidence, 6),
            "override": False,
            "needs_clarification": False,
        }

    def fit(self, records: Sequence[Tuple[str, int]], epochs: int = 25, lr: float = 5e-3, l2: float = 1e-4, seed: int = 7) -> Dict[str, float]:
        if not records:
            raise ValueError("routing training records must not be empty")
        rng = random.Random(seed)
        samples = [(featurize(text, self.num_buckets), label) for text, label in records]

        params = [self.emb, self.w1, self.b1, self.w2, self.b2]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        step = 0
        last_loss = 0.0

        for _ in range(epochs):
            rng.shuffle(samples)
            total_loss = 0.0
            for idx, label in samples:
                step += 1
                x, z1, h1, probs = self._forward(idx)
                # Clip log-prob to avoid numerical issues (1e-20 is stable lower bound)
                total_loss += -float(np.log(max(float(probs[label]), 1e-20)))

                dlogits = probs.copy()
                dlogits[label] -= 1.0
                dw2 = np.outer(h1, dlogits) + l2 * self.w2
                db2 = dlogits
                dh1 = dlogits @ self.w2.T
                dz1 = dh1 * (z1 > 0.0)
                dw1 = np.outer(x, dz1) + l2 * self.w1
                db1 = dz1
                dx = dz1 @ self.w1.T
                demb_rows = dx / float(len(idx))

                for p_i, (p, g) in enumerate(zip(params[1:], (dw1, db1, dw2, db2), strict=True), start=1):
                    m[p_i] = beta1 * m[p_i] + (1.0 - beta1) * g
                    v[p_i] = beta2 * v[p_i] + (1.0 - beta2) * (g * g)
                    m_hat = m[p_i] / (1.0 - beta1 ** step)
                    v_hat = v[p_i] / (1.0 - beta2 ** step)
                    p -= lr * m_hat / (np.sqrt(v_hat) + eps)

                uniq, counts = np.unique(idx, return_counts=True)
                g_emb = np.outer(counts.astype(np.float32), demb_rows) + l2 * self.emb[uniq]
                m[0][uniq] = beta1 * m[0][uniq] + (1.0 - beta1) * g_emb
                v[0][uniq] = beta2 * v[0][uniq] + (1.0 - beta2) * (g_emb * g_emb)
                m_hat = m[0][uniq] / (1.0 - beta1 ** step)
                v_hat = v[0][uniq] / (1.0 - beta2 ** step)
                self.emb[uniq] -= lr * m_hat / (np.sqrt(v_hat) + eps)

            last_loss = total_loss / len(samples)

        correct = sum(1 for idx, label in samples if int(np.argmax(self._forward(idx)[3])) == label)
        return {"loss": round(last_loss, 6), "accuracy": round(correct / len(samples), 6), "samples": len(samples)}

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            meta=np.array([self.num_buckets, self.embed_dim, self.hidden_dim], dtype=np.int32),
            emb=self.emb,
            w1=self.w1,
            b1=self.b1,
            w2=self.w2,
            b2=self.b2,
        )
        return path

    @classmethod
    def load(cls, path: Path) -> "EVRRouteClassifier":
        with np.load(Path(path), allow_pickle=False) as archive:
            num_buckets, embed_dim, hidden_dim = [int(v) for v in archive["meta"]]
            obj = cls(num_buckets=num_buckets, embed_dim=embed_dim, hidden_dim=hidden_dim)
            obj.emb = np.asarray(archive["emb"], dtype=np.float32)
            obj.w1 = np.asarray(archive["w1"], dtype=np.float32)
            obj.b1 = np.asarray(archive["b1"], dtype=np.float32)
            obj.w2 = np.asarray(archive["w2"], dtype=np.float32)
            obj.b2 = np.asarray(archive["b2"], dtype=np.float32)
        canonical_npz = (Path(__file__).resolve().parent / "router.npz").resolve()
        if (
            obj.num_buckets == 4096
            and obj.embed_dim == 128
            and obj.hidden_dim == 64
            and (Path(path).resolve() == canonical_npz or bool(os.environ.get("EVR_ANE_ROUTER_MODEL")))
        ):
            obj._ane_eligible = True
        return obj


def _parse_route_json(raw: str) -> Optional[Dict[str, str]]:
    candidate = raw.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", candidate, re.DOTALL | re.IGNORECASE)
    if fenced:
        candidate = fenced.group(1)
    else:
        start, end = candidate.find("{"), candidate.rfind("}")
        if start >= 0 and end > start:
            candidate = candidate[start : end + 1]
    try:
        data = json.loads(candidate)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    prompt = str(data.get("prompt", "")).strip()
    route = str(data.get("route", "")).strip().lower()
    if not prompt or route not in ROUTES:
        return None
    if not is_safe_text(prompt) or not is_english_only_text(prompt):
        return None
    return {"prompt": prompt, "route": route}


def _collect_router_chunks(sources: Sequence[Path], max_chars: int = 1800) -> List[str]:
    chunks: List[str] = []
    non_jsonl: List[Path] = []
    for path in sources:
        if path.suffix.lower() == ".jsonl" and path.is_file():
            for raw in path.read_text(encoding="utf-8").splitlines():
                if not raw.strip():
                    continue
                try:
                    item = json.loads(raw).get("text", "")
                except json.JSONDecodeError:
                    continue
                if isinstance(item, str) and item.strip() and is_safe_text(item) and is_english_only_text(item):
                    chunks.append(item.strip()[:max_chars])
        else:
            non_jsonl.append(path)
    if non_jsonl:
        chunks.extend(source_chunks(non_jsonl, max_chars=max_chars))
    random.Random(7).shuffle(chunks)
    return chunks


def distill_routing_dataset(
    sources: Sequence[Path],
    output: Path,
    base_url: str,
    model: str,
    api_key: str = "",
    max_examples: int = 200,
    max_chars: int = 1800,
) -> int:
    """Use a teacher model to label (prompt, route) training pairs from local English sources."""
    chunks = _collect_router_chunks(sources, max_chars=max_chars)
    if not chunks:
        raise RuntimeError("no safe English source chunks found for routing distillation")
    client = TeacherClient(base_url=base_url, model=model, api_key=api_key)
    written = 0
    seen = set()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("a", encoding="utf-8") as fh:
        for chunk in chunks:
            if written >= max_examples:
                break
            try:
                raw = client.complete(f"SOURCE:\n{chunk}", system=ROUTER_TEACHER_SYSTEM)
            except Exception:
                continue
            parsed = _parse_route_json(raw)
            if parsed is None or parsed["prompt"] in seen:
                continue
            seen.add(parsed["prompt"])
            fh.write(json.dumps({
                **parsed,
                "provenance": "teacher_distillation",
                "teacher_model": model,
                "provenance_hash": hashlib.sha256(f"{chunk}\n{model}\n{parsed['prompt']}".encode("utf-8")).hexdigest(),
            }, ensure_ascii=False) + "\n")
            written += 1
    if written == 0:
        raise RuntimeError(f"teacher {model!r} at {base_url} produced 0 valid routing examples")
    return written


def load_routing_dataset(path: Path) -> List[Tuple[str, int]]:
    records: List[Tuple[str, int]] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        prompt = str(row["prompt"]).strip()
        route = str(row["route"]).strip().lower()
        if route not in ROUTES or not prompt:
            continue
        records.append((prompt, ROUTES.index(route)))
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    dist_p = sub.add_parser("distill", help="Distill routing labels from a teacher endpoint")
    dist_p.add_argument("--source", action="append", type=Path, default=[])
    dist_p.add_argument("--source-dir", action="append", type=Path, default=[])
    dist_p.add_argument("--output", type=Path, default=Path("evr/router.dataset.jsonl"))
    dist_p.add_argument("--base-url", default=os.environ.get("EVR_TEACHER_URL", "http://127.0.0.1:8080/v1"))
    dist_p.add_argument("--model", required=True)
    dist_p.add_argument("--token", default=os.environ.get("EVR_AUTH_TOKEN", ""))
    dist_p.add_argument("--max-examples", type=int, default=200)

    train_p = sub.add_parser("train", help="Train EVRRouteClassifier on a labeled routing JSONL")
    train_p.add_argument("--dataset", type=Path, required=True)
    train_p.add_argument("--output", type=Path, default=Path("evr/router.npz"))
    train_p.add_argument("--epochs", type=int, default=25)
    train_p.add_argument("--lr", type=float, default=5e-3)

    route_p = sub.add_parser("route", help="Classify a prompt into chat (model-a) or code (model-b)")
    route_p.add_argument("--router", type=Path, default=Path("evr/router.npz"))
    route_p.add_argument("--prompt", required=True)

    args = parser.parse_args()
    if args.cmd == "distill":
        sources = list(args.source)
        for d in args.source_dir:
            sources.extend(iter_repo_files(d))
        if not sources:
            parser.error("provide at least one --source or --source-dir")
        token = args.token
        if not token:
            auth_file = Path.home() / ".evr" / "auth_token"
            if auth_file.is_file():
                token = auth_file.read_text(encoding="utf-8").strip()
        n = distill_routing_dataset(sources, args.output, args.base_url, args.model, token, args.max_examples)
        print(json.dumps({"output": str(args.output), "written": n}, indent=2))
        return 0
    if args.cmd == "train":
        records = load_routing_dataset(args.dataset)
        clf = EVRRouteClassifier()
        metrics = clf.fit(records, epochs=args.epochs, lr=args.lr)
        clf.save(args.output)
        print(json.dumps({"router": str(args.output), **metrics}, indent=2))
        return 0
    if args.cmd == "route":
        clf = EVRRouteClassifier.load(args.router)
        print(json.dumps(clf.predict(args.prompt), indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
