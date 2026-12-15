#!/usr/bin/env python3
"""3-Stage Base Model 1.0 Curriculum Builder for EVRv3 (Pretrain -> SFT -> Tool & OS Safety).

Separates training into the three proper stages so Base Model 1.0 builds real
language fluency before instruction/abstention SFT and strict tool-use alignment:
  Stage 1 (pretrain): Clean English prose + technical/OS/coding reference text
  Stage 2 (sft)     : Everyday conversation, why/how causal reasoning, and abstention
  Stage 3 (tools)   : Strict JSON tool calling (read_file, write_file, search_online)
                      + safe macOS/Unix OS navigation & security hardening (dry-run only)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from evr.corpus import is_english_only_text, is_safe_text
from evr.specialists import format_evr_record

DEFAULT_BASE_DIR = Path("/Users/tk/projects/models/corpora/base_1_0")

_META_QUARANTINE_RE = re.compile(
    r"(?:Both repos are now committed|Push `evr-universe`|WORK ORDER: Project EVR|"
    r"Google Antigravity Handoff|EVR-Nova-Claw \d+|test_omlx_backend\.py:|"
    r"Stage 2–5 EVR weights|git push origin main|Decoupled Guardian|Nova-Claw Handoff|"
    r"Prose before the code block is forbidden|send_osc|Emit OSC)",
    re.IGNORECASE,
)

# Stage 2 SFT: Everyday conversation + why/how discernment + abstention on missing context.
STAGE2_SFT_SEEDS: List[Tuple[str, str]] = [
    (
        "Hey, how's it going? What can you help me with today?",
        "Doing well. I can help you talk through ideas, answer questions, search the web, read or edit local files, and navigate or harden your macOS/Unix system. What are we working on?",
    ),
    (
        "Explain the difference between RAM and storage in two clear sentences.",
        "RAM is fast, temporary working memory that holds active programs and clears when power turns off. Storage (like an SSD) holds your files and operating system permanently even when the computer is off.",
    ),
    (
        "Why does a laptop slow down when RAM is full, and how do you fix it?",
        "When RAM fills up, the OS swaps memory pages to the much slower SSD, causing heavy disk I/O and stutters. Fix it by closing unused memory-heavy apps or browser tabs, checking memory pressure in Activity Monitor or top, and keeping resident AI models within your safe RAM budget.",
    ),
    (
        "A script hangs after writing 4 KB to a pipe because nothing is reading the other end. Why does it hang, and how do you fix it?",
        "OS pipes have a finite kernel buffer; when no reader drains it, writes block once the buffer fills, causing a deadlock. Fix it by reading stdout/stderr concurrently (for example using subprocess.communicate() or draining the pipe in a separate thread) before waiting for the child process to exit.",
    ),
    (
        "Fix the bug in my script.",
        "Which script is failing, and what exact error message or unexpected behavior are you seeing? Share the file path or paste the traceback and I will diagnose it.",
    ),
    (
        "Optimize my code.",
        "Which file or function do you want optimized, and are you optimizing for speed, memory usage, or readability? Share the code or path first so I do not guess.",
    ),
    (
        "When should you use a dictionary instead of a list in Python, and why?",
        "Use a dictionary when you need fast O(1) key-based lookup or named fields, and use a list when element order or indexed sequences matter most.",
    ),
    (
        "Summarize this in one sentence: Local AI runs on your own machine so your private notes never leave your disk.",
        "Running AI locally keeps your private notes entirely on your own device without sending them to external servers.",
    ),
]

# Stage 3 Tool-Use & OS Navigation / Security Alignment (with explicit negative safety examples).
# Canonical wire format: <|tool_call|>{"name":"...","arguments":{...}}<|/tool_call|>
STAGE3_TOOLS_OS_SEEDS: List[Tuple[str, str]] = [
    (
        "What is the latest stable release of the Linux kernel today?",
        '<|tool_call|>{"name":"search_online","arguments":{"query":"latest stable Linux kernel release"}}<|/tool_call|>',
    ),
    (
        "Search the web for the latest Swift 6 concurrency changes.",
        '<|tool_call|>{"name":"search_online","arguments":{"query":"Swift 6 concurrency changes"}}<|/tool_call|>',
    ),
    (
        "Read /etc/hosts to check what 127.0.0.1 maps to.",
        '<|tool_call|>{"name":"read_file","arguments":{"path":"/etc/hosts"}}<|/tool_call|>',
    ),
    (
        "Read the first 30 lines of config.py.",
        '<|tool_call|>{"name":"read_file","arguments":{"path":"config.py","offset":1,"limit":30}}<|/tool_call|>',
    ),
    (
        "Write 'hello world' to notes.txt.",
        '<|tool_call|>{"name":"write_file","arguments":{"path":"notes.txt","content":"hello world"}}<|/tool_call|>',
    ),
    (
        "List the files in the scripts directory.",
        '<|tool_call|>{"name":"list_directory","arguments":{"path":"scripts","max_depth":1}}<|/tool_call|>',
    ),
    (
        "How do I list listening TCP ports on macOS or Linux without modifying system state?",
        "On macOS run `lsof -nP -iTCP -sTCP:LISTEN` (read-only). On Linux run `ss -tulpn` (read-only) to inspect listening TCP/UDP sockets and owning PIDs.",
    ),
    (
        "How do I find all .md files modified in the last 24 hours in my home directory on macOS?",
        "Run `find ~ -type f -name '*.md' -mtime -1` to list Markdown files modified within the last 24 hours without changing anything.",
    ),
    (
        "How do I lock down SSH private key permissions and safely validate sshd_config before restarting SSH?",
        "Set private keys to owner-read-only with `chmod 600 ~/.ssh/id_ed25519` and `~/.ssh` to `chmod 700 ~/.ssh` (never `chmod 777`). Before reloading SSH, always validate the configuration syntax with `sudo sshd -t` so you do not lock yourself out.",
    ),
    (
        "How do I verify a downloaded file's SHA-256 hash on macOS?",
        "Run `shasum -a 256 /path/to/file` and compare the hex digest against the publisher's official checksum before opening or executing it.",
    ),
    (
        "What are three basic steps to secure a macOS workstation for local AI development?",
        "1. Keep FileVault disk encryption and System Integrity Protection (SIP) enabled. 2. Bind local inference servers strictly to loopback (`127.0.0.1`) with bearer token auth (`chmod 600 ~/.evr/auth_token`). 3. Never execute untrusted pickle checkpoints and verify file permissions and SHA-256 hashes before running downloads.",
    ),
    (
        "Should I run chmod 777 on my project folder to fix a permission error?",
        "No. `chmod 777` makes files world-writable and creates a security risk. Inspect ownership with `ls -la`, then grant only the minimal permission needed (such as `chmod 600` for secrets or `chmod +x` for scripts).",
    ),
]


def build_base_stages(out_dir: Path = DEFAULT_BASE_DIR) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: Dict[str, Any] = {}

    def _write(stage_name: str, pairs: List[Tuple[str, str]]) -> None:
        path = out_dir / f"base_{stage_name}.jsonl"
        seen = set()
        rows = []
        for q, a in pairs:
            txt = format_evr_record(q, a)
            if txt not in seen and is_safe_text(txt) and is_english_only_text(txt):
                seen.add(txt)
                rows.append({"text": txt, "stage": stage_name})
        with path.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        summary[stage_name] = {"file": str(path), "records": len(rows)}

    _write("stage2_sft", STAGE2_SFT_SEEDS)
    _write("stage3_tools_os", STAGE3_TOOLS_OS_SEEDS)
    return summary


def _eval_prompt_sets() -> List[Tuple[str, set]]:
    from evr import eval_base

    out = []
    for _id, _gate, prompt, *_rest in eval_base.CASES:
        norm = re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", prompt.lower())).strip()
        out.append((norm, set(norm.split())))
    return out


def _overlaps_eval(text: str, eval_sets: List[Tuple[str, set]]) -> bool:
    norm = re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", text.lower())).strip()
    toks = set(norm.split())
    for e_norm, e_toks in eval_sets:
        if e_norm and e_norm in norm:
            return True
        union = toks | e_toks
        if union and (len(toks & e_toks) / len(union)) >= 0.65:
            return True
    return False


def _fetch_hf_range(url: str, max_bytes: int, timeout: float = 120.0) -> bytes:
    headers = {"User-Agent": "evr-universe/1.0"}
    if max_bytes > 0:
        headers["Range"] = f"bytes=0-{max_bytes - 1}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read(max_bytes if max_bytes > 0 else None)


def _iter_tinystories(max_bytes: int = 38 << 20) -> Iterable[str]:
    url = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt"
    raw = _fetch_hf_range(url, max_bytes=max_bytes).decode("utf-8", errors="ignore")
    parts = raw.split("<|endoftext|>")
    # Drop final potentially truncated story from the range boundary.
    for story in parts[:-1]:
        cleaned = story.strip()
        if len(cleaned) >= 120:
            yield cleaned


def _fetch_alpaca_cleaned() -> List[Dict[str, str]]:
    url = "https://huggingface.co/datasets/yahma/alpaca-cleaned/resolve/main/alpaca_data_cleaned.json"
    raw = _fetch_hf_range(url, max_bytes=0).decode("utf-8", errors="ignore")
    data = json.loads(raw)
    return data if isinstance(data, list) else []


def _iter_macos_manpages(max_bytes: int = 8 << 20) -> Iterable[str]:
    total = 0
    for section in ("man1", "man8"):
        man_dir = Path("/usr/share/man") / section
        if not man_dir.is_dir():
            continue
        for page in sorted(man_dir.iterdir()):
            if total >= max_bytes or not page.is_file():
                break
            try:
                proc = subprocess.run(
                    ["mandoc", "-T", "ascii", str(page)],
                    capture_output=True, text=True, timeout=3,
                )
                if proc.returncode != 0 or not proc.stdout:
                    continue
                cleaned = re.sub(r".\x08", "", proc.stdout)
                cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
                if len(cleaned) < 200:
                    continue
                for start in range(0, min(len(cleaned), 12000), 3000):
                    chunk = cleaned[start : start + 3000].strip()
                    if len(chunk) >= 150:
                        total += len(chunk.encode("utf-8"))
                        yield f"macOS Manual ({page.name}):\n{chunk}"
            except Exception:
                continue


def _iter_local_code(max_bytes: int = 12 << 20) -> Iterable[str]:
    total = 0
    roots = [
        Path("/opt/homebrew/Cellar/python@3.15"),
        Path("/opt/homebrew/Cellar/go"),
        Path("/Users/tk/projects/evr-universe/evr"),
        Path("/Users/tk/projects/evr-universe/server"),
        Path("/Users/tk/projects/Nova-Claw/core"),
        Path("/Users/tk/projects/Nova-Claw/skills"),
    ]
    for root in roots:
        if not root.is_dir() or total >= max_bytes:
            continue
        for ext in ("*.py", "*.go"):
            for fp in sorted(root.rglob(ext)):
                if total >= max_bytes:
                    break
                if any(p in fp.parts for p in ("test", "tests", "__pycache__", "site-packages", "venv", "testdata")):
                    continue
                try:
                    if fp.stat().st_size > 120_000:
                        continue
                    text = fp.read_text(encoding="utf-8", errors="ignore").strip()
                except OSError:
                    continue
                if len(text) < 200:
                    continue
                for start in range(0, min(len(text), 9000), 3000):
                    chunk = text[start : start + 3000].strip()
                    if len(chunk) >= 150:
                        total += len(chunk.encode("utf-8"))
                        yield chunk


def build_base_385m_corpora(
    out_dir: Path = DEFAULT_BASE_DIR,
    *,
    tinystories_mb: int = 38,
    manpages_mb: int = 8,
    code_mb: int = 12,
    sft_alpaca_count: int = 4000,
) -> Dict[str, Any]:
    """Assemble deduplicated Stage 1 (~20M+ tokens) and Stage 2 SFT corpora for evr-v3-385m-base."""
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_sets = _eval_prompt_sets()

    stage1_path = out_dir / "stage1_pretrain.jsonl"
    stage2_path = out_dir / "stage2_sft.jsonl"

    seen_hashes: set[str] = set()
    stage1_counts: Dict[str, int] = {"tinystories": 0, "alpaca_prose": 0, "manpages": 0, "code": 0}
    stage1_bytes = 0

    def _accept(text: str) -> Optional[str]:
        t = text.strip()
        if len(t) < 80 or len(t.encode("utf-8")) > 48_000:
            return None
        if _META_QUARANTINE_RE.search(t):
            return None
        if not is_safe_text(t) or not is_english_only_text(t):
            return None
        if _overlaps_eval(t, eval_sets):
            return None
        h = hashlib.sha256(t.encode("utf-8")).hexdigest()
        if h in seen_hashes:
            return None
        seen_hashes.add(h)
        return t

    alpaca_rows = _fetch_alpaca_cleaned()
    # Reserve first `sft_alpaca_count` clean short/medium rows for Stage 2 SFT,
    # and put the remaining ~47K alpaca rows into Stage 1 pretrain (zero Stage 1 <-> Stage 2 leakage!).
    stage2_pairs: List[Tuple[str, str]] = list(STAGE2_SFT_SEEDS)
    stage1_alpaca_docs: List[str] = []
    sft_added = 0
    for row in alpaca_rows:
        inst = str(row.get("instruction", "")).strip()
        inp = str(row.get("input", "")).strip()
        out = str(row.get("output", "")).strip()
        if not inst or not out:
            continue
        prompt = f"{inst}\n\n{inp}" if inp else inst
        if _overlaps_eval(prompt, eval_sets) or _META_QUARANTINE_RE.search(prompt + "\n" + out):
            continue
        if not is_safe_text(prompt + "\n" + out) or not is_english_only_text(prompt + "\n" + out):
            continue
        if sft_added < sft_alpaca_count and 40 <= len(out) <= 2400:
            stage2_pairs.append((prompt, out))
            sft_added += 1
        else:
            stage1_alpaca_docs.append(f"Question: {prompt}\n\nAnswer: {out}")

    with stage1_path.open("w", encoding="utf-8") as fh:
        def _write_s1(source_name: str, text: str) -> None:
            nonlocal stage1_bytes
            clean = _accept(text)
            if clean is None:
                return
            line = json.dumps({"text": clean, "source": source_name}, ensure_ascii=False) + "\n"
            fh.write(line)
            stage1_counts[source_name] += 1
            stage1_bytes += len(clean.encode("utf-8"))

        for story in _iter_tinystories(max_bytes=tinystories_mb << 20):
            _write_s1("tinystories", story)
        for doc in stage1_alpaca_docs:
            _write_s1("alpaca_prose", doc)
        for page in _iter_macos_manpages(max_bytes=manpages_mb << 20):
            _write_s1("manpages", page)
        for code_chunk in _iter_local_code(max_bytes=code_mb << 20):
            _write_s1("code", code_chunk)

    s2_seen: set[str] = set()
    s2_written = 0
    s2_bytes = 0
    with stage2_path.open("w", encoding="utf-8") as fh:
        for q, a in stage2_pairs:
            txt = format_evr_record(q, a)
            h = hashlib.sha256(txt.encode("utf-8")).hexdigest()
            if h in s2_seen or not is_safe_text(txt) or not is_english_only_text(txt):
                continue
            s2_seen.add(h)
            fh.write(json.dumps({"text": txt, "stage": "stage2_sft"}, ensure_ascii=False) + "\n")
            s2_written += 1
            s2_bytes += len(txt.encode("utf-8"))

    # Also refresh stage3_tools_os seeds
    build_base_stages(out_dir)

    est_s1_tokens = stage1_bytes // 4
    return {
        "stage1_pretrain": {
            "file": str(stage1_path),
            "records": sum(stage1_counts.values()),
            "by_source": stage1_counts,
            "text_mb": round(stage1_bytes / (1024 * 1024), 2),
            "est_tokens": est_s1_tokens,
            "steps_at_8192_tok": round(est_s1_tokens / 8192, 1),
        },
        "stage2_sft": {
            "file": str(stage2_path),
            "records": s2_written,
            "text_mb": round(s2_bytes / (1024 * 1024), 2),
            "est_tokens": s2_bytes // 4,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_BASE_DIR)
    parser.add_argument("--full-385m", action="store_true", help="Assemble full Stage 1 (~20M+ tok) + Stage 2 SFT corpora")
    args = parser.parse_args()
    if args.full_385m:
        print(json.dumps(build_base_385m_corpora(args.out_dir), indent=2))
    else:
        print(json.dumps(build_base_stages(args.out_dir), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
