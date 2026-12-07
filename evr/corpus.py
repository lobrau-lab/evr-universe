#!/usr/bin/env python3
"""Generate a small synthetic corpus plus explicitly selected local text."""

import argparse
import json
import re
from pathlib import Path

MAX_SOURCE_BYTES = 1 << 20
ALLOWED_SUFFIXES = {".md", ".txt"}
BLOCKED_NAME_PARTS = {"secret", "credential", "token", "password", "private_key", "id_rsa", "id_ed25519"}
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b")
SECRET_RE = re.compile(
    r"(?im)(?:api[_-]?key|access[_-]?token|refresh[_-]?token|client[_-]?secret|"
    r"password|passwd|authorization)\s*[:=]\s*['\"]?[A-Za-z0-9_./+=:-]{8,}"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----"
    r"|\bAKIA[0-9A-Z]{16}\b|\bgh[pousr]_[A-Za-z0-9]{20,}\b"
    r"|\bBearer\s+[A-Za-z0-9._~+/-]{20,}|\bsk-[A-Za-z0-9]{20,}"
    r"|\bxox[baprs]-[A-Za-z0-9-]{20,}"
    r"|\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"
)

SYNTHETIC = (
    "<|sys|>Answer using only the supplied problem statement.<|eom|>",
    "<|usr|>If A implies B and A is true, what follows?<|eom|><|evr|>B follows by modus ponens.<|verify|>PASS<|eom|>",
    "<|usr|>Compute 17 + 25.<|eom|><|evr|>42<|verify|>PASS<|eom|>",
    "<|usr|>A list is empty. What is its length?<|eom|><|evr|>0<|verify|>PASS<|eom|>",
    "<|usr|>Write a function signature for adding two integers.<|eom|><|evr|>func add(a int, b int) int<|verify|>CHECK_TYPES<|eom|>",
    "<|usr|>What is the next state after idle receives start?<|eom|><|evr|>running<|verify|>CHECK_TRANSITION<|eom|>",
    '{"state":"idle","event":"start","next":"running"}',
    '{"action":"move","direction":"north","confirmed":false}',
    "A transition is valid only when its source state and event are defined.",
    "A verifier reports evidence; it does not turn a candidate into trusted code.",
    "<|usr|>Say hello.<|eom|><|evr|>Hello.<|verify|>PASS<|eom|>",
    "When evidence is missing, state the uncertainty instead of inventing facts.",
)


def load_local_text(path):
    path = Path(path)
    if path.is_symlink() or path.suffix.lower() not in ALLOWED_SUFFIXES:
        return None
    try:
        resolved = path.resolve(strict=True)
    except OSError:
        return None
    if any(part.startswith(".") for part in resolved.parts if part not in {"/", "."}):
        return None
    if any(blocked in part.lower() for part in resolved.parts for blocked in BLOCKED_NAME_PARTS):
        return None
    try:
        if not resolved.is_file() or resolved.stat().st_size > MAX_SOURCE_BYTES:
            return None
        text = resolved.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return None
    if not is_safe_text(text):
        return None
    return text.strip() or None


def is_safe_text(text):
    return not SECRET_RE.search(text) and not EMAIL_RE.search(text)


def synthetic_corpus():
    samples = list(SYNTHETIC)
    for index in range(256):
        left = (index * 37) % 997
        right = (index * 73 + 19) % 991
        samples.extend((
            f"<|usr|>Compute {left} + {right}.<|eom|><|evr|>{left + right}<|verify|>PASS<|eom|>",
            f"<|usr|>If state idle_{index} receives event start_{index}, what is next?<|eom|><|evr|>running_{index}<|verify|>PASS<|eom|>",
            f"<|usr|>Write add_{index} for integers.<|eom|><|evr|>func add_{index}(a int, b int) int {{ return a + b }}<|verify|>CHECK_TYPES<|eom|>",
            json.dumps({
                "state": f"idle_{index}", "event": f"start_{index}",
                "next": f"running_{index}", "action": "send_osc",
                "osc_path": f"/avatar/parameters/state_{index}",
            }, separators=(",", ":"), sort_keys=True),
            f"A verifier accepts example {index} only when the exact expected state and result match.",
        ))
    return samples


def generate_corpus(source_paths=()):
    texts = synthetic_corpus()
    for path in source_paths:
        text = load_local_text(path)
        if text:
            texts.append(text)
    return texts


def write_corpus(texts, output):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("".join(json.dumps({"text": text}, ensure_ascii=False) + "\n" for text in texts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", action="append", type=Path, default=[], help="explicit local .md/.txt input (repeatable)")
    parser.add_argument("--output", type=Path, default=Path("evr/corpus.generated.jsonl"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.output.exists() and not args.force:
        parser.error(f"{args.output} exists; pass --force to replace it")
    texts = generate_corpus(args.source)
    write_corpus(texts, args.output)
    print(f"wrote {len(texts)} examples to {args.output}; inspect before training")


if __name__ == "__main__":
    main()
