#!/usr/bin/env python3
"""Sovereign EVRv3 4-Specialist Corpus, Teacher Distillation, and Training Pipeline.

Specialists (each ~135 MB int8 .evrbin on Apple Silicon Metal):
  - code-sys       : Python, Go, Zsh/Bash, C, C++, HTML + Nova-Claw JSON tool calls
  - code-apple-vr  : Swift, C#, Udon/UdonSharp (VRChat), Metal shaders, macOS
  - creative-music : Storytelling, creative writing, thesaurus/prose craft, music theory
  - chat-culture   : Everyday conversation, Urban Dictionary/slang, pop culture, politics/conspiracies

Works with any OpenAI-compatible teacher (local evrd models OR OpenCode teacher endpoints).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Optional

from evr.corpus import is_english_only_text, is_safe_text
from evr.export_evrbin import export_model
from evr.train import train as train_evr

DEFAULT_MODELS_DIR = Path("/Users/tk/projects/models")
DEFAULT_CORPORA_DIR = DEFAULT_MODELS_DIR / "corpora"

SPECIALISTS: Dict[str, Dict[str, Any]] = {
    "code-sys": {
        "name": "evr-v3-200m-code-sys",
        "description": "Python, Go, Zsh/Bash, C, C++, HTML, and Nova-Claw JSON tool-calling.",
        "obsidian_categories": ("Coding & Engineering",),
        "default_teacher": "google/gemma-4-26b-a4b-it",
        "system_prompt": (
            "You are a concise expert systems & coding textbook author for an English-only local model. "
            "Write a clean, accurate, idiomatic training example (no fluff, no hidden thoughts). "
            'Return ONLY JSON: {"question": "...", "answer": "..."}. '
            "Cover Python, Go, Zsh/Bash, C, C++, HTML, or Nova-Claw JSON tool calls "
            '({"tool":"<name>","arguments":{...}}).'
        ),
        "seed_topics": [
            "Python: write a safe atomic file writer using tempfile and os.replace",
            "Python: write a minimal sqlite3 FTS5 full-text search wrapper",
            "Go: write a concurrent HTTP middleware with timeout and panic recovery",
            "Go: write a bounded LRU cache with sync.RWMutex",
            "Zsh: write a one-line command to find and remove broken symlinks safely",
            "Bash: write a strict set -euo pipefail script with trap cleanup",
            "C: write a bounds-checked ring buffer struct with push and pop",
            "C++20: write a fast SIMD-friendly dot product function with std::span",
            "HTML/CSS: write a clean semantic dark-mode card component with no external deps",
            "Nova-Claw tool call: user asks to read lines 1-50 of config.py -> emit JSON tool call",
            "Nova-Claw tool call: user asks to grep for def main in the repo -> emit JSON tool call",
            "Nova-Claw tool call: user asks to run pytest in the workspace -> emit JSON tool call",
        ],
    },
    "code-apple-vr": {
        "name": "evr-v3-200m-code-apple-vr",
        "description": "Swift, C#, Udon / UdonSharp (VRChat), Metal shaders, and Apple Silicon.",
        "obsidian_categories": ("Coding & Engineering",),
        "default_teacher": "google/gemma-4-26b-a4b-it",
        "system_prompt": (
            "You are a concise expert Apple Silicon & VRChat/Unity textbook author for an English-only local model. "
            "Write a clean, accurate, idiomatic training example (no fluff). "
            'Return ONLY JSON: {"question": "...", "answer": "..."}. '
            "Focus on Swift/SwiftUI, Metal compute shaders, C#, and VRChat Udon / UdonSharp."
        ),
        "seed_topics": [
            "Swift: write an async/await URLSession JSON fetcher with typed Codable errors",
            "Swift: write a macOS Accessibility (AXUIElement) window focus helper",
            "Metal: write a parallel RMSNorm compute kernel using threadgroup memory",
            "Metal: write an int8 per-row quantized GEMV compute kernel",
            "C#: write a clean event bus with weak references in Unity",
            "UdonSharp: write a synced VRChat toggle button using [UdonSynced] and RequestSerialization",
            "UdonSharp: write a local-player proximity trigger that activates a mirror or audio source",
            "UdonSharp: write an owner-transferable pickup script using Networking.SetOwner",
            "UdonSharp: explain why generic collections like List<T> are avoided and how to use fixed arrays",
            "macOS: explain Apple Silicon Unified Memory Architecture and MTLResourceStorageModeShared",
        ],
    },
    "creative-music": {
        "name": "evr-v3-200m-creative-music",
        "description": "Creative writing, storytelling, thesaurus/dictionary precision, and music theory.",
        "obsidian_categories": ("Creative Writing & Stories", "Music & Audio"),
        "default_teacher": "google/gemma-4-e4b-it",
        "system_prompt": (
            "You are a master creative writer, lexicographer, and music theorist creating clean English training pairs. "
            "Be vivid, precise, and original—never cliché. "
            'Return ONLY JSON: {"question": "...", "answer": "..."}. '
            "Cover storytelling craft, dialogue, lyricism, dictionary/thesaurus nuance, and music theory/production."
        ),
        "seed_topics": [
            "Music theory: explain Dorian vs Aeolian mode with chord progressions and emotional feel",
            "Music theory: explain secondary dominants and tritone substitution with concrete examples in C",
            "Music theory: explain polyeuphoric/polyrhythmic 3-over-4 grooves and syncopation in production",
            "Audio mastering: explain -14 LUFS integrated loudness and -1.0 dBFS true peak ceiling",
            "Storytelling: show vs tell—rewrite a flat emotional paragraph into sharp sensory prose",
            "Storytelling: write a tense 6-line dialogue where two characters hide what they really mean",
            "Storytelling: design a flawed protagonist arc with an internal lie vs external goal",
            "Lexicon & thesaurus: compare the subtle shades of meaning between eerie, uncanny, eldritch, and liminal",
            "Lexicon & thesaurus: compare ephemeral, transient, fleeting, and evanescent in literary usage",
            "Lyric craft: write a 4-line chorus using internal slant rhymes and vivid concrete imagery",
        ],
    },
    "chat-culture": {
        "name": "evr-v3-200m-chat-culture",
        "description": "Everyday conversation, Urban Dictionary/internet slang, pop culture, politics, and conspiracy literacy.",
        "obsidian_categories": ("Culture, Politics & Ideas", "Personal & Reference"),
        "default_teacher": "gpt-oss:20b",
        "system_prompt": (
            "You are a sharp, grounded conversationalist and cultural analyst writing clean English training pairs. "
            "Be direct, nuanced, and culturally fluent across everyday speech, internet slang, pop culture, "
            "civics/politics, history, and conspiracy-theory literacy (distinguishing verified history from speculation). "
            'Return ONLY JSON: {"question": "...", "answer": "..."}.'
        ),
        "seed_topics": [
            "Internet culture & slang: explain what 'cooked', 'glazing', 'ratio', and 'main character energy' mean in context",
            "Internet culture & slang: explain 'dead internet theory' and why people talk about it today",
            "Everyday conversation: give a grounded, natural reply when a friend says they feel burned out on a big project",
            "Politics & government: explain the difference between executive orders, statutes, and agency rulemaking in the US",
            "Politics & government: explain how lobbying, PACs, and regulatory capture work in plain English",
            "History & conspiracies: distinguish verified declassified programs (like MKUltra/COINTELPRO) from unverified internet theories",
            "Pop culture: explain why 90s/2000s analog aesthetics (VHS, CRT, grunge, liminal spaces) keep returning",
            "Media literacy: explain how algorithmic engagement loops amplify outrage and echo chambers",
            "Philosophy & tech: explain digital sovereignty and why local open-weights AI matters for privacy",
            "Everyday idioms: explain the origin and casual usage of 'gaslighting', 'moving the goalposts', and 'steelmanning'",
        ],
    },
}

NOVA_TOOL_CALL_SEEDS: List[Tuple[str, str]] = [
    (
        "Read the first 40 lines of config.py",
        '<|tool_call|>{"name":"read_file","arguments":{"path":"config.py","offset":1,"limit":40}}<|/tool_call|>',
    ),
    (
        "Search the repo for def train",
        '<|tool_call|>{"name":"grep_content","arguments":{"pattern":"def train","path":"."}}<|/tool_call|>',
    ),
    (
        "List all Python files in evr/",
        '<|tool_call|>{"name":"glob_files","arguments":{"pattern":"**/*.py","path":"evr"}}<|/tool_call|>',
    ),
    (
        "Check git status in the current workspace",
        '<|tool_call|>{"name":"git_ops","arguments":{"action":"status","path":"."}}<|/tool_call|>',
    ),
    (
        "Save a note titled Idea Seed to Desktop notes",
        '<|tool_call|>{"name":"save_note","arguments":{"title":"Idea Seed","content":"Initial draft note."}}<|/tool_call|>',
    ),
    (
        "Search my Obsidian vault for chord progressions",
        '<|tool_call|>{"name":"obsidian_search","arguments":{"query":"chord progressions","limit":8}}<|/tool_call|>',
    ),
    (
        "Import my Google Docs folder from Downloads into Obsidian",
        '<|tool_call|>{"name":"obsidian_import_docx","arguments":{"source_path":"~/Downloads","subfolder":"Imported"}}<|/tool_call|>',
    ),
    (
        "Organize my Obsidian vault and find overlooked connections",
        '<|tool_call|>{"name":"obsidian_organize_and_link","arguments":{"write_moc":true,"apply_links":false}}<|/tool_call|>',
    ),
]


def format_evr_record(question: str, answer: str, verify: str = "") -> str:
    q = question.strip()
    a = answer.strip()
    if verify.strip():
        return f"<|usr|>{q}<|eom|><|evr|>{a}<|verify|>{verify.strip()}<|eom|>"
    return f"<|usr|>{q}<|eom|><|evr|>{a}<|eom|>"


def _extract_json_pair(raw: str) -> Optional[Tuple[str, str]]:
    candidate = raw.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", candidate, re.DOTALL | re.IGNORECASE)
    if fenced:
        candidate = fenced.group(1)
    else:
        s, e = candidate.find("{"), candidate.rfind("}")
        if s >= 0 and e > s:
            candidate = candidate[s : e + 1]
    try:
        obj = json.loads(candidate)
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict):
        return None
    q = str(obj.get("question", "")).strip()
    a = str(obj.get("answer", "")).strip()
    if not q or not a:
        return None
    if not is_safe_text(q + "\n" + a) or not is_english_only_text(q + "\n" + a):
        return None
    return q, a


def _query_openai_teacher(
    base_url: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    *,
    api_key: str = "",
    temperature: float = 0.4,
    max_tokens: int = 512,
    timeout: float = 180.0,
) -> str:
    url = base_url.rstrip("/")
    if not url.endswith("/chat/completions"):
        url = f"{url}/chat/completions" if url.endswith("/v1") else f"{url}/v1/chat/completions"
    body = json.dumps({
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read(256 << 10).decode("utf-8"))
        return str(payload["choices"][0]["message"]["content"])
    except (OSError, urllib.error.URLError, KeyError, IndexError, ValueError) as exc:
        raise RuntimeError(f"teacher request failed ({model} @ {url}): {exc}") from exc


def distill_specialist(
    specialist: str,
    *,
    base_url: str = "http://127.0.0.1:8080/v1",
    teacher_model: str = "",
    api_key: str = "",
    out_dir: Path = DEFAULT_CORPORA_DIR,
    max_examples: int = 20,
    extra_topics: Optional[List[str]] = None,
) -> Dict[str, Any]:
    if specialist not in SPECIALISTS:
        raise ValueError(f"unknown specialist {specialist!r}; choose from {sorted(SPECIALISTS)}")
    spec = SPECIALISTS[specialist]
    model = teacher_model or spec["default_teacher"]
    if not api_key:
        tok_file = Path.home() / ".evr" / "auth_token"
        if tok_file.is_file() and "127.0.0.1:8080" in base_url:
            api_key = tok_file.read_text(encoding="utf-8").strip()

    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"corpus.{specialist}.teacher.jsonl"
    seen: set[str] = set()
    if out_file.is_file():
        for line in out_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    seen.add(json.loads(line).get("text", ""))
                except json.JSONDecodeError:
                    continue

    topics = list(extra_topics or []) + list(spec["seed_topics"])
    written = 0
    errors = 0
    with out_file.open("a", encoding="utf-8") as handle:
        for topic in topics[:max_examples]:
            try:
                raw = _query_openai_teacher(
                    base_url,
                    model,
                    spec["system_prompt"],
                    f"Write one high-signal textbook Q&A example about:\n{topic}",
                    api_key=api_key,
                )
                parsed = _extract_json_pair(raw)
                if not parsed:
                    errors += 1
                    continue
                text = format_evr_record(parsed[0], parsed[1])
                if text in seen:
                    continue
                seen.add(text)
                row = {
                    "text": text,
                    "specialist": specialist,
                    "teacher_model": model,
                    "topic": topic,
                    "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()[:16],
                }
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                written += 1
            except Exception:
                errors += 1
                continue

    return {
        "specialist": specialist,
        "teacher_model": model,
        "output_file": str(out_file),
        "written": written,
        "errors": errors,
        "total_unique": len(seen),
    }


def _iter_obsidian_notes_for_categories(vault_path: Optional[Path], categories: Iterable[str]) -> Iterable[str]:
    if not vault_path or not vault_path.is_dir():
        return
    # Import Nova-Claw's obsidian analyzer if available; otherwise read raw .md safely.
    nova_root = Path("/Users/tk/projects/Nova-Claw")
    if nova_root.is_dir() and str(nova_root) not in sys.path:
        sys.path.insert(0, str(nova_root))
    wanted = set(categories)
    try:
        from skills.obsidian_brain import analyze_obsidian_vault, read_obsidian_note

        report = analyze_obsidian_vault(vault_path, min_similarity=0.99)
        for cat in wanted:
            for item in report.get("categories", {}).get(cat, []):
                try:
                    parsed = read_obsidian_note(vault_path, item["rel_path"])
                    body = parsed.get("text", "").strip()
                    title = parsed.get("title", "").strip()
                    if not body or len(body) < 80:
                        continue
                    for start in range(0, min(len(body), 12000), 1400):
                        chunk = body[start : start + 1400].strip()
                        if len(chunk) >= 60 and is_safe_text(chunk) and is_english_only_text(chunk):
                            yield f"<|usr|>Summarize or continue notes on {title}.<|eom|><|evr|>{chunk}<|eom|>"
                except Exception:
                    continue
    except Exception:
        return


def build_specialist_corpora(
    *,
    specialists: Optional[List[str]] = None,
    out_dir: Path = DEFAULT_CORPORA_DIR,
    clean_code_path: Optional[Path] = Path("/tmp/evr-clean-code.jsonl"),
    obsidian_vault: Optional[Path] = None,
    telemetry_file: Optional[Path] = None,
) -> Dict[str, Any]:
    targets = specialists or list(SPECIALISTS.keys())
    out_dir.mkdir(parents=True, exist_ok=True)
    t_path = telemetry_file if telemetry_file is not None else (Path.home() / ".evr" / "telemetry" / "interactions.jsonl")
    summary: Dict[str, Any] = {}

    for sp in targets:
        if sp not in SPECIALISTS:
            raise ValueError(f"unknown specialist {sp!r}")
        spec = SPECIALISTS[sp]
        records: List[str] = []
        seen: set[str] = set()

        def _add(text: str) -> None:
            t = text.strip()
            if not t or len(t) > 16384 or t in seen:
                return
            if not is_safe_text(t):
                return
            seen.add(t)
            records.append(t)

        # 1. Teacher-distilled records for this specialist (highest signal)
        teacher_file = out_dir / f"corpus.{sp}.teacher.jsonl"
        if teacher_file.is_file():
            for line in teacher_file.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    try:
                        _add(str(json.loads(line).get("text", "")))
                    except json.JSONDecodeError:
                        continue

        # 2. Clean code dataset + Nova-Claw tool-calling seeds for code-sys
        if sp == "code-sys":
            for q, a in NOVA_TOOL_CALL_SEEDS:
                _add(format_evr_record(q, a))
            if clean_code_path and clean_code_path.is_file():
                for line in clean_code_path.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        try:
                            _add(str(json.loads(line).get("text", "")))
                        except json.JSONDecodeError:
                            continue

        # 3. Obsidian vault notes matched by category
        for chunk in _iter_obsidian_notes_for_categories(obsidian_vault, spec["obsidian_categories"]):
            _add(chunk)

        # 4. Live telemetry interactions
        if t_path.is_file():
            for line in t_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    try:
                        row = json.loads(line)
                        txt = row.get("text")
                        if isinstance(txt, str):
                            _add(txt)
                    except json.JSONDecodeError:
                        continue

        # 5. Built-in seed fallbacks so every specialist has valid starter records
        if len(records) < 4:
            for topic in spec["seed_topics"]:
                _add(format_evr_record(f"Explain: {topic}", f"Topic focus for {sp}: {topic}."))

        corpus_file = out_dir / f"corpus.{sp}.jsonl"
        with corpus_file.open("w", encoding="utf-8") as handle:
            for txt in records:
                handle.write(json.dumps({"text": txt, "specialist": sp}, ensure_ascii=False) + "\n")
        summary[sp] = {"corpus_file": str(corpus_file), "records": len(records)}

    return summary


def train_specialist(
    specialist: str,
    *,
    corpora_dir: Path = DEFAULT_CORPORA_DIR,
    models_dir: Path = DEFAULT_MODELS_DIR,
    profile: str = "200m",
    max_steps: int = 400,
    batch_size: int = 4,
    block_size: int = 256,
    learning_rate: float = 2e-3,
    base_weights: Optional[Path] = None,
    base_tokenizer: Optional[Path] = None,
    quantize: str = "int8",
) -> Dict[str, Any]:
    if specialist not in SPECIALISTS:
        raise ValueError(f"unknown specialist {specialist!r}")
    spec = SPECIALISTS[specialist]
    corpus_file = corpora_dir / f"corpus.{specialist}.jsonl"
    if not corpus_file.is_file():
        raise FileNotFoundError(f"missing specialist corpus: {corpus_file} (run build-corpora first)")

    stem = spec["name"]
    model_subdir = models_dir / "evr-v3" / stem
    model_subdir.mkdir(parents=True, exist_ok=True)
    weights_path = model_subdir / f"{stem}.npz"
    tok_path = model_subdir / f"{stem}.tokenizer.json"
    evrbin_path = model_subdir / f"{stem}.evrbin"

    resume = False
    if base_weights and base_weights.is_file() and base_tokenizer and base_tokenizer.is_file() and not weights_path.is_file():
        shutil.copy2(base_weights, weights_path)
        shutil.copy2(base_tokenizer, tok_path)
        # Never copy parent best_val_loss or step verbatim into a child specialist run.
        base_meta = base_weights.with_suffix(".meta.json")
        if base_meta.is_file():
            parent = json.loads(base_meta.read_text(encoding="utf-8"))
            child_meta = {
                "step": 0,
                "arch": parent.get("arch", "deltanet"),
                "dtype": parent.get("dtype", "bf16"),
                "vocab_size": parent.get("vocab_size"),
                "hidden_size": parent.get("hidden_size"),
                "n_layers": parent.get("n_layers"),
                "n_heads": parent.get("n_heads"),
                "ffn_hidden_size": parent.get("ffn_hidden_size"),
                "parent_checkpoint": str(base_weights),
            }
            weights_path.with_suffix(".meta.json").write_text(json.dumps(child_meta, indent=2), encoding="utf-8")
        resume = True
    elif weights_path.is_file() and tok_path.is_file():
        resume = True

    args = SimpleNamespace(
        profile=profile,
        arch="deltanet",
        optimizer="muon",
        mtp_weight=0.3,
        distill_alpha=0.0,
        distill_temp=2.0,
        teacher_logits=None,
        dtype="bf16",
        corpus=corpus_file,
        weights=weights_path,
        tokenizer=tok_path,
        metrics_file=None,
        vocab_size=16384,
        hidden_size=768,
        n_layers=12,
        n_heads=12,
        ffn_hidden_size=3072,
        memory_budget_gb=16.0,
        block_size=block_size,
        batch_size=batch_size,
        grad_accum=1,
        epochs=1,
        max_steps=max_steps,
        warmup_steps=20,
        val_split=0.1,
        eval_batches=4,
        save_every=100,
        keep_checkpoints=2,
        learning_rate=learning_rate,
        anchor_strength=0.0,
        max_grad_norm=1.0,
        seed=7,
        resume=resume,
        expand_factor=1.0,
        reset_norm_width=False,
        target_layers=None,
        run_id=f"specialist-{specialist}",
        stage_id=specialist,
        tbptt_chunk=0,
        train_last_layers=0,
        max_loss_increase=10.0,
        strict_vocab=False,
        force=True,
    )
    final_step = train_evr(args)

    meta = json.loads(weights_path.with_suffix(".meta.json").read_text(encoding="utf-8"))
    h = int(meta["hidden_size"])
    nl = int(meta["n_layers"])
    nh = int(meta["n_heads"])
    head_size = h // nh
    state_size = nl * nh * head_size * head_size
    export_model(
        weights_path, tok_path, evrbin_path, h, state_size,
        num_layers=nl, num_heads=nh, force=True, quantize=quantize,
    )
    return {
        "specialist": specialist,
        "step": final_step,
        "evrbin": str(evrbin_path),
        "size_mb": round(evrbin_path.stat().st_size / (1024 * 1024), 1),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("build-corpora", help="Build clean corpora for the 4 EVRv3 specialists")
    p_build.add_argument("--specialist", choices=sorted(SPECIALISTS), action="append", default=None)
    p_build.add_argument("--out-dir", type=Path, default=DEFAULT_CORPORA_DIR)
    p_build.add_argument("--obsidian-vault", type=Path, default=Path("/Users/tk/Documents/Obsidian/mac.vault"))

    p_distill = sub.add_parser("distill", help="Generate specialist training rows from a chosen teacher model")
    p_distill.add_argument("--specialist", choices=sorted(SPECIALISTS), required=True)
    p_distill.add_argument("--base-url", default="http://127.0.0.1:8080/v1", help="OpenAI-compatible teacher URL (evrd or OpenCode)")
    p_distill.add_argument("--teacher-model", default="", help="Exact teacher model ID (defaults to specialist's recommended teacher)")
    p_distill.add_argument("--api-key", default=os.getenv("OPENAI_API_KEY", ""))
    p_distill.add_argument("--out-dir", type=Path, default=DEFAULT_CORPORA_DIR)
    p_distill.add_argument("--max-examples", type=int, default=20)

    p_train = sub.add_parser("train", help="Train and export one or all EVRv3 specialists on M5 Metal GPU")
    p_train.add_argument("--specialist", choices=sorted(SPECIALISTS) + ["all"], default="all")
    p_train.add_argument("--corpora-dir", type=Path, default=DEFAULT_CORPORA_DIR)
    p_train.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    p_train.add_argument("--profile", default="200m")
    p_train.add_argument("--max-steps", type=int, default=400)
    p_train.add_argument("--batch-size", type=int, default=4)
    p_train.add_argument("--block-size", type=int, default=256)
    p_train.add_argument("--learning-rate", type=float, default=2e-3)
    p_train.add_argument("--base-weights", type=Path, default=DEFAULT_MODELS_DIR / "evr-v3" / "evr-v3-200m-code" / "evr-v3-200m-code.npz")
    p_train.add_argument("--base-tokenizer", type=Path, default=DEFAULT_MODELS_DIR / "evr-v3" / "evr-v3-200m-code" / "evr-v3-200m-code.tokenizer.json")
    p_train.add_argument("--quantize", choices=("fp32", "int8"), default="int8")

    args = parser.parse_args()
    if args.cmd == "build-corpora":
        res = build_specialist_corpora(
            specialists=args.specialist,
            out_dir=args.out_dir,
            obsidian_vault=args.obsidian_vault if args.obsidian_vault.is_dir() else None,
        )
        print(json.dumps(res, indent=2))
        return 0
    if args.cmd == "distill":
        res = distill_specialist(
            args.specialist,
            base_url=args.base_url,
            teacher_model=args.teacher_model,
            api_key=args.api_key,
            out_dir=args.out_dir,
            max_examples=args.max_examples,
        )
        print(json.dumps(res, indent=2))
        return 0
    if args.cmd == "train":
        targets = list(SPECIALISTS.keys()) if args.specialist == "all" else [args.specialist]
        results = []
        for sp in targets:
            results.append(train_specialist(
                sp,
                corpora_dir=args.corpora_dir,
                models_dir=args.models_dir,
                profile=args.profile,
                max_steps=args.max_steps,
                batch_size=args.batch_size,
                block_size=args.block_size,
                learning_rate=args.learning_rate,
                base_weights=args.base_weights,
                base_tokenizer=args.base_tokenizer,
                quantize=args.quantize,
            ))
        print(json.dumps(results, indent=2))
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
