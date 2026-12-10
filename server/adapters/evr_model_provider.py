#!/usr/bin/env python3
"""Command-provider adapter for native compiled .evrbin EVR models in evrd."""
from __future__ import annotations

import argparse
import ctypes
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

EVR_ROOT = Path(__file__).resolve().parent.parent.parent
if str(EVR_ROOT) not in sys.path:
    sys.path.insert(0, str(EVR_ROOT))

from evr.chat import clean_generated_text, load_lib, prepare_prompt, sample_next, stop_token_ids
from evr.export_evrbin import load_evrbin
from evr.neuroplastic import AdapterBank, MemoryStore, NeuroplasticRouter
from evr.tokenizer import ByteBPETokenizer


def _extract_user_prompt(messages: List[Dict[str, Any]]) -> str:
    parts: List[str] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role", "user")).strip().lower()
        content = str(msg.get("content") or "").strip()
        if not content:
            continue
        if role == "user":
            parts.append(content)
    return parts[-1] if parts else ""


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Path to .evrbin file")
    parser.add_argument("--lib", default=str(EVR_ROOT / "evr" / "libevr.dylib"))
    parser.add_argument("--state-dir", default=str(EVR_ROOT / "evr" / "state"))
    parser.add_argument("--max-tokens", type=int, default=192)
    args = parser.parse_args()

    try:
        req = json.loads(sys.stdin.read() or "{}")
    except Exception as exc:
        print(f"invalid stdin json: {exc}", file=sys.stderr)
        return 1

    if req.get("operation") != "chat":
        print(f"unsupported operation: {req.get('operation')}", file=sys.stderr)
        return 1

    model_path = Path(args.model)
    lib_path = Path(args.lib)
    if not model_path.is_file() or not lib_path.is_file():
        print(f"missing EVR model ({model_path}) or lib ({lib_path})", file=sys.stderr)
        return 1

    user_text = _extract_user_prompt(req.get("messages") or [])
    if not user_text:
        print(json.dumps({"content": ""}))
        return 0

    max_tokens = int(req.get("max_tokens") or args.max_tokens)
    temperature = float(req["temperature"]) if req.get("temperature") is not None else 0.7

    meta = load_evrbin(model_path)["metadata"]
    tok = ByteBPETokenizer.from_dict(meta["tokenizer"])
    lib = load_lib(lib_path)
    err_buf = ctypes.create_string_buffer(512)
    handle = lib.evr_init(str(model_path).encode("utf-8"), err_buf, len(err_buf))
    if not handle:
        print(err_buf.value.decode("utf-8", errors="replace"), file=sys.stderr)
        return 1

    try:
        state_dir = Path(args.state_dir)
        router = None
        if state_dir.exists():
            mem = MemoryStore(state_dir / "memories.sqlite")
            router = NeuroplasticRouter(mem, AdapterBank(state_dir))
        routed_text, _ = prepare_prompt(user_text, router)

        vocab_size = lib.evr_vocab_size(handle)
        logits = np.zeros((vocab_size,), dtype=np.float32)
        logits_ptr = logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        stops = stop_token_ids(tok)
        rng = np.random.default_rng(7)

        tokens = tok.encode("<|usr|>") + tok.encode_untrusted_text(routed_text) + tok.encode("<|eom|><|evr|>")
        for tid in tokens:
            if lib.evr_step(handle, tid, logits_ptr, vocab_size, None, None) != 0:
                raise RuntimeError("evr_step failed on prompt")

        out_ids: List[int] = []
        seen = set()
        for _ in range(max_tokens):
            nxt = sample_next(logits, seen, temperature, 40, 0.95, 1.1, rng)
            if nxt in stops:
                break
            out_ids.append(nxt)
            seen.add(nxt)
            if lib.evr_step(handle, nxt, logits_ptr, vocab_size, None, None) != 0:
                raise RuntimeError("evr_step failed on generation")

        text = clean_generated_text(tok.decode(out_ids))
        print(json.dumps({"content": text}))
        return 0
    finally:
        lib.evr_free(handle)


if __name__ == "__main__":
    raise SystemExit(main())
