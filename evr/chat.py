#!/usr/bin/env python3
"""Minimal native CLI to chat with and benchmark a compiled .evrbin EVR model."""

import argparse
import ctypes
import re
import time
from pathlib import Path

import numpy as np

from evr.export_evrbin import load_evrbin_metadata
from evr.neuroplastic import AdapterBank, MemoryStore, NeuroplasticRouter
from evr.tokenizer import ByteBPETokenizer


def load_lib(lib_path):
    lib = ctypes.CDLL(str(lib_path))
    lib.evr_init.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
    lib.evr_init.restype = ctypes.c_void_p
    lib.evr_step.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
    ]
    lib.evr_step.restype = ctypes.c_int
    lib.evr_reset.argtypes = [ctypes.c_void_p]
    lib.evr_reset.restype = ctypes.c_int
    lib.evr_vocab_size.argtypes = [ctypes.c_void_p]
    lib.evr_vocab_size.restype = ctypes.c_uint32
    lib.evr_hidden_size.argtypes = [ctypes.c_void_p]
    lib.evr_hidden_size.restype = ctypes.c_uint32
    lib.evr_metal_available.argtypes = [ctypes.c_void_p]
    lib.evr_metal_available.restype = ctypes.c_int
    lib.evr_free.argtypes = [ctypes.c_void_p]
    lib.evr_free.restype = None
    return lib


def sample_next(logits, seen, temperature, top_k, top_p, rep_penalty, rng):
    adjusted = logits.astype(np.float64, copy=True)
    if rep_penalty > 1.0 and seen:
        for idx in seen:
            adjusted[idx] = adjusted[idx] / rep_penalty if adjusted[idx] > 0 else adjusted[idx] * rep_penalty
    if temperature <= 0:
        return int(np.argmax(adjusted))
    adjusted = (adjusted - np.max(adjusted)) / temperature
    probs = np.exp(adjusted)
    probs /= np.sum(probs)
    if 0 < top_k < len(probs):
        keep = np.argpartition(probs, -top_k)[-top_k:]
        mask = np.zeros_like(probs, dtype=bool)
        mask[keep] = True
        probs = np.where(mask, probs, 0.0)
    if 0 < top_p < 1.0:
        order = np.argsort(probs)[::-1]
        cumsum = np.cumsum(probs[order])
        cutoff = int(np.searchsorted(cumsum, top_p, side="right")) + 1
        keep = order[:max(1, cutoff)]
        mask = np.zeros_like(probs, dtype=bool)
        mask[keep] = True
        probs = np.where(mask, probs, 0.0)
    total = np.sum(probs)
    if total <= 0 or not np.isfinite(total):
        return int(np.argmax(logits))
    probs /= total
    return int(rng.choice(len(probs), p=probs))


def prepare_prompt(user_text, router):
    if router is None:
        return user_text, {"target": "core", "domain": None}
    decision = router.route(user_text)
    if decision.get("target") == "memory" and decision.get("memories"):
        lines = "\n".join(f"- {m['text']}" for m in decision["memories"])
        return f"[Memory]\n{lines}\n\n{user_text}", decision
    if decision.get("target") == "adapter" and decision.get("domain"):
        return f"[Domain: {decision['domain']}]\n{user_text}", decision
    return user_text, decision


_CONTROL_TOKEN_RE = re.compile(r"<\|(?:sys|usr|evr|verify|act|eom|endoftext)\|>")


def stop_token_ids(tok):
    ids = set()
    for marker in ("<|eom|>", "<|verify|>", "<|endoftext|>"):
        enc = tok.encode(marker)
        if len(enc) == 1:
            ids.add(enc[0])
    return ids


def clean_generated_text(text: str) -> str:
    if text.startswith("<|evr|>"):
        text = text[len("<|evr|>"):]
    for marker in ("<|eom|>", "<|verify|>", "<|endoftext|>", "<|usr|>", "<|sys|>"):
        if marker in text:
            text = text.split(marker, 1)[0]
    return _CONTROL_TOKEN_RE.sub("", text).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("evr/model.evrbin"))
    parser.add_argument("--lib", type=Path, default=Path("evr/libevr.dylib"))
    parser.add_argument("--state-dir", type=Path, default=Path("evr/state"))
    parser.add_argument("--no-neuroplastic", action="store_true", help="disable SQLite memory and adapter routing")
    parser.add_argument("--prompt", type=str, default=None, help="single prompt; omit for interactive chat")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--repetition-penalty", type=float, default=1.1)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    meta = load_evrbin_metadata(args.model)["metadata"]
    tok = ByteBPETokenizer.from_dict(meta["tokenizer"])
    lib = load_lib(args.lib)
    err_buf = ctypes.create_string_buffer(512)
    handle = lib.evr_init(str(args.model).encode("utf-8"), err_buf, len(err_buf))
    if not handle:
        raise RuntimeError(err_buf.value.decode("utf-8", errors="replace"))

    memory = None if args.no_neuroplastic else MemoryStore(args.state_dir / "memories.sqlite")
    router = None if args.no_neuroplastic else NeuroplasticRouter(memory, AdapterBank(args.state_dir))

    vocab_size = lib.evr_vocab_size(handle)
    logits = np.zeros((vocab_size,), dtype=np.float32)
    logits_ptr = logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    stops = stop_token_ids(tok)
    rng = np.random.default_rng(args.seed)
    arch = meta["architecture"]
    print(
        f"EVR v{arch.get('arch_version', 1)} | hidden={arch['hidden_size']} "
        f"layers={arch['num_layers']} heads={arch.get('num_heads', 1)} "
        f"metal={'yes' if lib.evr_metal_available(handle) else 'no (Accelerate)'}"
    )

    def reply(user_text):
        routed_text, decision = prepare_prompt(user_text, router)
        tokens = tok.encode("<|usr|>") + tok.encode_untrusted_text(routed_text) + tok.encode("<|eom|><|evr|>")
        t0 = time.perf_counter()
        for tid in tokens:
            if lib.evr_step(handle, tid, logits_ptr, vocab_size, None, None) != 0:
                raise RuntimeError("evr_step failed on prompt")
        out_ids = []
        seen = set()
        for _ in range(args.max_tokens):
            nxt = sample_next(logits, seen, args.temperature, args.top_k, args.top_p, args.repetition_penalty, rng)
            if nxt in stops:
                break
            out_ids.append(nxt)
            seen.add(nxt)
            if lib.evr_step(handle, nxt, logits_ptr, vocab_size, None, None) != 0:
                raise RuntimeError("evr_step failed on generation")
        dt = max(time.perf_counter() - t0, 1e-6)
        text = clean_generated_text(tok.decode(out_ids))
        tps = (len(tokens) + len(out_ids)) / dt
        route_tag = decision["target"] + (f":{decision['domain']}" if decision.get("domain") else "")
        print(f"{text}\n[{len(out_ids)} tok, {tps:.1f} tok/s, route={route_tag}]")

    try:
        if args.prompt is not None:
            reply(args.prompt)
        else:
            while True:
                try:
                    line = input("you> ").strip()
                except EOFError:
                    break
                if not line:
                    continue
                if line in {"/quit", "/exit"}:
                    break
                if line == "/reset":
                    lib.evr_reset(handle)
                    print("[state reset]")
                    continue
                if line.startswith("/remember ") and memory is not None:
                    fact = line[len("/remember "):].strip()
                    row_id = memory.add(fact)
                    print(f"[remembered id={row_id}]")
                    continue
                reply(line)
    finally:
        lib.evr_free(handle)


if __name__ == "__main__":
    main()
