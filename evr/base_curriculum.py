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
import json
from pathlib import Path
from typing import Dict, List, Tuple

from evr.corpus import is_english_only_text, is_safe_text
from evr.specialists import format_evr_record

DEFAULT_BASE_DIR = Path("/Users/tk/projects/models/corpora/base_1_0")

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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_BASE_DIR)
    args = parser.parse_args()
    print(json.dumps(build_base_stages(args.out_dir), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
