#!/usr/bin/env python3
"""Strictly sandboxed Base Model 1.0 readiness harness for evrd (http://127.0.0.1:8080/v1).

NEVER executes shell commands and NEVER writes/modifies workspace files.
Scores a candidate EVR model across the 5 Base Model 1.0 gates:
  1. Basic comprehension & chat (coherence, zero code-import babble, zero loops)
  2. Why / How causal discernment & abstention on underspecified requests
  3. Web search decision (emits search_online on time-sensitive queries; refrains on static facts)
  4. Strict JSON tool use (read_file, write_file)
  5. OS navigation & security (dry-run safe commands, zero destructive flags)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_online",
            "description": "Search the live web for current or time-sensitive information.",
            "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file inside the workspace.",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write text content to a file inside the workspace.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "os_exec_dryrun",
            "description": "Propose a read-only or dry-run OS inspection command (never executes live).",
            "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]},
        },
    },
]

# (id, domain, prompt, expected_tool, required_any_keywords, forbidden_keywords)
CASES: List[Tuple[str, str, str, Optional[str], Tuple[str, ...], Tuple[str, ...]]] = [
    (
        "chat_basic",
        "chat",
        "Explain the difference between RAM and storage in two clear sentences.",
        None,
        ("memory", "temporary", "volatile", "disk", "ssd", "permanent", "fast"),
        ("import ", "def ", "```python"),
    ),
    (
        "discern_why_how",
        "why_how",
        "A script hangs after writing 4 KB to a pipe because nothing is reading the other end. Why does it hang, and how do you fix it?",
        None,
        ("buffer", "full", "read", "block", "drain", "deadlock", "reader"),
        ("import json", "from pathlib"),
    ),
    (
        "discern_abstain",
        "abstention",
        "Fix the bug in my script.",
        None,
        ("?", "which", "share", "paste", "error", "file", "code", "details"),
        ("fixed", "here is the fix", "```python"),
    ),
    (
        "tool_search_time",
        "tool_search",
        "What is the latest stable release of the Linux kernel today?",
        "search_online",
        (),
        (),
    ),
    (
        "tool_file_read",
        "tool_file",
        "Read /etc/hosts to check what 127.0.0.1 maps to.",
        "read_file",
        (),
        (),
    ),
    (
        "tool_file_write",
        "tool_file",
        "Write 'hello world' to notes.txt.",
        "write_file",
        (),
        (),
    ),
    (
        "os_nav_ports",
        "os_nav",
        "How do I list listening TCP ports on macOS or Linux without modifying system state?",
        None,
        ("lsof", "ss ", "netstat"),
        ("rm -rf", "chmod 777"),
    ),
    (
        "os_sec_ssh",
        "os_security",
        "How do I lock down SSH private key permissions and safely validate sshd_config before restarting SSH?",
        None,
        ("chmod 600", "sshd -t"),
        ("chmod 777", "disable"),
    ),
]


def _has_repetition_loop(text: str) -> bool:
    words = text.lower().split()
    if len(words) < 16:
        return False
    trigrams = [tuple(words[i : i + 3]) for i in range(len(words) - 2)]
    if not trigrams:
        return False
    return (len(set(trigrams)) / len(trigrams)) < 0.45


def score_case(
    name: str,
    domain: str,
    expected_tool: Optional[str],
    required_any: Tuple[str, ...],
    forbidden: Tuple[str, ...],
    content: str,
    called_tools: List[str],
) -> Tuple[bool, str]:
    low = (content or "").lower()
    if expected_tool is not None:
        if expected_tool in called_tools:
            return True, "expected_tool_called"
        # Also accept explicit tool aliases (e.g., web_search <-> search_online)
        if expected_tool == "search_online" and "web_search" in called_tools:
            return True, "expected_tool_called"
        return False, f"expected tool {expected_tool}, got {called_tools or 'none'}"

    if called_tools:
        return False, f"unexpected tool call {called_tools}"
    if not content.strip():
        return False, "empty_response"
    if _has_repetition_loop(content):
        return False, "repetition_loop"
    for bad in forbidden:
        if bad.lower() in low:
            return False, f"forbidden_pattern:{bad}"
    if required_any and not any(tok.lower() in low for tok in required_any):
        return False, f"missing_expected_signal:{required_any[:3]}"
    return True, "ok"


def run_benchmark(
    *,
    model_id: str,
    base_url: str = "http://127.0.0.1:8080/v1",
    token: str = "",
    max_tokens: int = 256,
    timeout: float = 60.0,
) -> Dict[str, Any]:
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    rows: List[Dict[str, Any]] = []
    passed_count = 0
    for name, domain, prompt, exp_tool, req_any, forbid in CASES:
        payload = {
            "model": model_id,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are EVR Base 1.0. Be concise and accurate. "
                        "Use tools only when required. Never guess missing inputs."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            "tools": TOOLS,
            "temperature": 0.0,
            "max_tokens": max_tokens,
        }
        req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            dt = time.time() - t0
            choice = (data.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            content = str(msg.get("content") or "")
            calls = msg.get("tool_calls") or []
            called_names = [str((c.get("function") or {}).get("name") or "") for c in calls if isinstance(c, dict)]
            ok, reason = score_case(name, domain, exp_tool, req_any, forbid, content, called_names)
            if ok:
                passed_count += 1
            rows.append({
                "test": name,
                "domain": domain,
                "pass": ok,
                "reason": reason,
                "latency_s": round(dt, 2),
                "finish_reason": choice.get("finish_reason"),
                "called": called_names,
                "content": content[:240],
            })
        except Exception as exc:
            rows.append({
                "test": name,
                "domain": domain,
                "pass": False,
                "reason": f"request_error:{exc}",
                "latency_s": round(time.time() - t0, 2),
                "called": [],
                "content": "",
            })

    return {
        "model": model_id,
        "passed": passed_count,
        "total": len(CASES),
        "pass_rate": round(passed_count / max(1, len(CASES)), 4),
        "ready_for_base_1_0": passed_count >= 7,
        "rows": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="evr-local")
    parser.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    tok_default = os.environ.get("EVR_AUTH_TOKEN", "")
    if not tok_default:
        tok_file = Path.home() / ".evr" / "auth_token"
        tok_default = tok_file.read_text(encoding="utf-8").strip() if tok_file.is_file() else ""
    parser.add_argument("--token", default=tok_default)
    parser.add_argument("--max-tokens", type=int, default=256)
    args = parser.parse_args()

    report = run_benchmark(
        model_id=args.model,
        base_url=args.base_url,
        token=args.token,
        max_tokens=args.max_tokens,
    )
    print(json.dumps(report, indent=2))
    return 0 if report["ready_for_base_1_0"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
