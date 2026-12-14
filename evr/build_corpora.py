#!/usr/bin/env python3
"""Build the separated EVR training corpora.

Outputs (all under evr/):
  corpus.chat.en.jsonl       English conversation/prose (Model A)
  corpus.code.en.jsonl       English+code, tagged (Model B)
  corpus.router.jsonl        labeled chat/code router prompts
  corpus.validation.jsonl    held-out code tasks (half of verified eval set)
  corpus.test.jsonl          held-out code eval tasks (other half)

Sources are local only: existing generated corpora (classified by content),
the verified salvaged instruction->code curriculum (200 train / 50 eval
examples, executed at build time by the curriculum builder), raw local
code/docs from this repo, Nova-Claw, and the Python standard library, plus
optional teacher-distilled chat records (evr/corpus.teacher.chat.jsonl,
produced through evrd by evr.distill). Records are deduplicated; code
records carry language/task_type/difficulty/executable tags. The script
finishes by probing each tokenizer target (24576 chat / 32768 code) so a
shortfall is visible before any training run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

from evr.coder_prompt import CODER_SYSTEM_PROMPT
from evr.corpus import is_english_only_text, is_safe_text, iter_repo_files, load_local_text
from evr.tokenizer import ByteBPETokenizer

ROOT = Path(__file__).resolve().parent
CODE_HINTS = ("def ", "    return", "import ", "func ", "print(", "```",
              "SELECT ", "class ", "fn ", "let ", "#include", "void ")

LANG_BY_SUFFIX = {
    ".py": "python", ".go": "go", ".swift": "swift", ".m": "objc",
    ".mm": "objc", ".metal": "metal", ".sh": "shell", ".js": "javascript",
    ".ts": "typescript", ".rs": "rust", ".c": "c", ".h": "c", ".cpp": "cpp",
}


def _load_jsonl(path: Path):
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def _chunks(text: str, size: int = 1800):
    for start in range(0, len(text), size):
        piece = text[start:start + size].strip()
        if piece:
            yield piece


def _is_code_text(text: str) -> bool:
    return any(hint in text for hint in CODE_HINTS)


def build(out_dir: Path, salvage_dir: Path, python_lib: Path,
          nova_claw: Path, seed: int = 7,
          telemetry_file: Path | None = None) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    chat_records: dict[str, dict] = {}
    code_records: dict[str, dict] = {}

    def add_chat(text, tags=None):
        text = text.strip()
        if not text or len(text) > 16384 or not is_safe_text(text) or not is_english_only_text(text):
            return
        rec = {"text": text, **(tags or {})}
        chat_records.setdefault(text, rec)

    def add_code(text, tags):
        text = text.strip()
        if not text or len(text) > 16384 or not is_safe_text(text):
            return
        rec = {"text": text, **tags}
        code_records.setdefault(text, rec)

    # 1) Existing generated corpora, classified by content (skipping synthetic noise).
    _synthetic_noise = ("send_osc", "Emit OSC", "A verifier accepts example", "Remember code_", "If state idle_")
    for name in ("corpus.all.en.jsonl", "corpus.generated.jsonl", "corpus.distilled.jsonl"):
        for row in _load_jsonl(ROOT / name):
            text = str(row.get("text", ""))
            if any(tok in text for tok in _synthetic_noise):
                continue
            if _is_code_text(text):
                add_code(text, {"language": "python", "task_type": "legacy_generated",
                                "difficulty": 1, "executable": False})
            else:
                add_chat(text)

    # 2) Verified instruction->code curriculum (salvaged), code-first format.
    curriculum = _load_jsonl(salvage_dir / "curriculum.jsonl")
    for ex in curriculum:
        text = f"<|sys|>{CODER_SYSTEM_PROMPT}<|eom|><|usr|>{ex['instruction']}<|eom|><|evr|>{ex['response']}<|eom|>"
        add_code(text, {"language": ex["language"], "task_type": ex["task_type"],
                        "difficulty": ex["difficulty"], "executable": bool(ex["executable"])})

    # 3) Optional teacher-distilled chat (produced through evrd beforehand).
    for row in _load_jsonl(ROOT / "corpus.teacher.chat.jsonl"):
        if row.get("route") == "chat" and isinstance(row.get("text"), str):
            add_chat(row["text"], {"teacher_model": row.get("teacher_model", ""),
                                   "provenance_hash": row.get("provenance_hash", "")})

    # 3b) Live server telemetry interactions (~/.evr/telemetry/interactions.jsonl).
    t_path = telemetry_file if telemetry_file is not None else (Path.home() / ".evr" / "telemetry" / "interactions.jsonl")
    for row in _load_jsonl(t_path):
        text = row.get("text")
        if not isinstance(text, str) or not text.strip():
            continue
        if any(tok in text for tok in _synthetic_noise):
            continue
        route = str(row.get("route", "")).lower()
        if route == "code" or _is_code_text(text):
            add_code(text, {"language": "unknown", "task_type": "telemetry",
                            "difficulty": 1, "executable": False,
                            "teacher_model": row.get("model", "")})
        else:
            add_chat(text, {"task_type": "telemetry", "teacher_model": row.get("model", "")})

    # 4) Raw local code (repo + Nova-Claw + Python stdlib sample) as
    #    pretrain_code records; raw local prose/docs as chat pretrain records.
    def add_raw_files(paths, kind):
        for path in paths:
            loaded = load_local_text(path)
            items = loaded if isinstance(loaded, list) else ([loaded] if loaded else [])
            for item in items:
                if not isinstance(item, str):
                    continue
                for piece in _chunks(item):
                    if kind == "code":
                        add_code(piece, {"language": LANG_BY_SUFFIX.get(path.suffix.lower(), "text"),
                                         "task_type": "pretrain_code", "difficulty": 1,
                                         "executable": False})
                    else:
                        add_chat(piece, {"task_type": "pretrain_prose"})

    add_raw_files(iter_repo_files(ROOT), "code")
    add_raw_files(iter_repo_files(ROOT.parent / "server"), "code")
    if nova_claw.is_dir():
        add_raw_files(iter_repo_files(nova_claw)[:600], "code")
    if python_lib.is_dir():
        add_raw_files(sorted(python_lib.rglob("*.py"))[:400], "code")
    prose_paths = []
    for base in (ROOT, ROOT.parent / "server", nova_claw):
        if base.is_dir():
            prose_paths.extend(p for p in iter_repo_files(base)
                               if p.suffix.lower() in {".md", ".rst", ".txt"})
    if python_lib.is_dir():
        prose_paths.extend(sorted(python_lib.rglob("*.rst"))[:300])
        prose_paths.extend(sorted(python_lib.rglob("*.md"))[:300])
        prose_paths.extend(sorted(python_lib.rglob("*.txt"))[:300])
    add_raw_files(prose_paths, "chat")

    # English docstrings extracted from the local Python standard library:
    # real prose (explanations, usage notes) for Model A's tokenizer pool.
    if python_lib.is_dir():
        import ast

        for path in sorted(python_lib.rglob("*.py"))[:500]:
            try:
                tree = ast.parse(path.read_text(encoding="utf-8", errors="ignore"))
            except (SyntaxError, ValueError, OSError):
                continue
            for node in ast.walk(tree):
                if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    doc = ast.get_docstring(node)
                    if doc and len(doc) > 40:
                        add_chat(doc, {"task_type": "pretrain_prose"})

    chat = list(chat_records.values())
    code = list(code_records.values())
    rng.shuffle(chat)
    rng.shuffle(code)

    def write(name, records):
        path = out_dir / name
        with path.open("w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        chars = sum(len(r.get("text", "")) for r in records)
        return {"file": name, "records": len(records), "chars": chars}

    stats = [write("corpus.chat.en.jsonl", chat), write("corpus.code.en.jsonl", code)]

    # Router corpus: labeled prompts from the trained router dataset.
    router_rows = _load_jsonl(ROOT / "router.dataset.jsonl")
    router_path = out_dir / "corpus.router.jsonl"
    with router_path.open("w", encoding="utf-8") as fh:
        for row in router_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    stats.append({"file": "corpus.router.jsonl", "records": len(router_rows), "chars": 0})

    # Validation/test split from the verified held-out eval examples.
    eval_examples = _load_jsonl(salvage_dir / "eval.jsonl")
    halves = {"corpus.validation.jsonl": eval_examples[:len(eval_examples) // 2],
              "corpus.test.jsonl": eval_examples[len(eval_examples) // 2:]}
    for name, examples in halves.items():
        records = []
        for ex in examples:
            text = f"<|sys|>{CODER_SYSTEM_PROMPT}<|eom|><|usr|>{ex['instruction']}<|eom|><|evr|>{ex['response']}<|eom|>"
            records.append({"text": text, "instruction": ex["instruction"],
                            "response": ex["response"], "language": ex["language"],
                            "task_type": ex["task_type"], "difficulty": ex["difficulty"],
                            "executable": bool(ex["executable"]), "setup": ex.get("setup", ""),
                            "expected_stdout": ex.get("expected_stdout", ""),
                            "template": ex.get("template", "")})
        stats.append(write(name, records))
    return {"corpora": stats, "chat_records": len(chat), "code_records": len(code)}


def probe_vocab(records, target):
    tok = ByteBPETokenizer().train([r["text"] for r in records], target)
    return tok.vocab_size


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--salvage-dir", type=Path, default=Path("/tmp/evr-audit/salvage"))
    parser.add_argument("--python-lib", type=Path,
                        default=Path("/opt/homebrew/lib/python3.15"))
    parser.add_argument("--nova-claw", type=Path, default=ROOT.parent / "Nova-Claw")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--telemetry-file", type=Path,
                        default=Path.home() / ".evr" / "telemetry" / "interactions.jsonl")
    parser.add_argument("--probe", action="store_true", help="also probe tokenizer targets")
    args = parser.parse_args()
    result = build(ROOT, args.salvage_dir, args.python_lib, args.nova_claw, args.seed,
                   telemetry_file=args.telemetry_file)
    print(json.dumps(result, indent=2))
    if args.probe:
        for name, target, fname in (("chat", 24576, "corpus.chat.en.jsonl"),
                                    ("code", 32768, "corpus.code.en.jsonl")):
            rows = _load_jsonl(ROOT / fname)
            actual = probe_vocab(rows, target)
            print(f"tokenizer probe {name}: target={target} actual={actual} "
                  f"{'OK' if actual == target else 'SHORTFALL'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
