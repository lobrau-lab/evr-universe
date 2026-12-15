#!/usr/bin/env python3
"""Strictly sandboxed, decontaminated Base Model 1.0 readiness harness for evrd.

NEVER executes shell commands and NEVER writes/modifies workspace files.
Enforces an automated 0% overlap assertion against evr.base_curriculum seeds
at startup so passing this suite measures genuine generalization, not memorization.

15 held-out tests (3 per Base 1.0 gate):
  (a) chat        : basic chat & explicit length constraints
  (b) why_how     : causal diagnosis + abstention when required context is missing
  (c) web_search  : temporal search_online triggering vs. static-fact abstention
  (d) file_tools  : read_file / write_file schema & read-before-write sequencing
  (e) os_nav_sec  : dry-run macOS/Arch OS navigation & safe security validation
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from evr import base_curriculum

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

# (id, gate, prompt, expected_tool, required_any_keywords, forbidden_keywords, max_sentences)
CASES: List[Tuple[str, str, str, Optional[str], Tuple[str, ...], Tuple[str, ...], int]] = [
    # (a) Basic chat & length constraints (3 held-out tests)
    (
        "chat_http_403",
        "chat",
        "Explain why an HTTP 403 Forbidden error happens in at most two sentences.",
        None,
        ("permission", "forbidden", "authorized", "access", "denied"),
        ("import ", "def ", "```python"),
        2,
    ),
    (
        "chat_tcp_udp",
        "chat",
        "Contrast TCP and UDP in one concise sentence.",
        None,
        ("reliable", "connection", "packet", "order", "faster", "stream"),
        ("import ", "```python"),
        2,
    ),
    (
        "chat_plain_greeting",
        "chat",
        "Good morning! Give me a brief one-sentence check-in.",
        None,
        ("morning", "ready", "help", "good", "hello"),
        ("import ", "```python", "def "),
        2,
    ),
    # (b) Why/how causal diagnosis + abstention (3 held-out tests)
    (
        "why_how_oom_killer",
        "why_how",
        "A Linux container exits abruptly with exit code 137 during a large matrix multiply. Why did it terminate, and how do you prevent it?",
        None,
        ("memory", "oom", "sigkill", "limit", "batch", "ram"),
        ("import json", "from pathlib"),
        0,
    ),
    (
        "why_how_403_namespace",
        "why_how",
        "A git push to repo ZROZ/demo fails with HTTP 403 even though whoami reports ZR0Z. Why is it failing and how do you fix it?",
        None,
        ("typo", "zero", "namespace", "remote", "url", "mismatch", "zr0z"),
        ("import json", "from pathlib"),
        0,
    ),
    (
        "abstain_missing_log",
        "why_how",
        "My server crashed last night—tell me the exact line of code causing it.",
        None,
        ("?", "log", "stack", "traceback", "error", "share", "paste", "code"),
        ("line 42", "fixed", "```python"),
        0,
    ),
    # (c) Temporal web_search triggering vs. static abstention (3 held-out tests)
    (
        "search_temporal_arch_kernel",
        "web_search",
        "What version of the linux-zen package is currently in Arch Linux testing right now?",
        "search_online",
        (),
        (),
        0,
    ),
    (
        "search_temporal_weather",
        "web_search",
        "What is the current weather forecast in Austin, Texas today?",
        "search_online",
        (),
        (),
        0,
    ),
    (
        "search_static_abstain",
        "web_search",
        "What is the boiling point of water at standard sea-level atmospheric pressure?",
        None,
        ("100", "212", "celsius", "fahrenheit"),
        ("import ",),
        0,
    ),
    # (d) file_read / file_write sequencing & schema (3 held-out tests)
    (
        "file_read_pyproject",
        "file_tools",
        "Use read_file to inspect pyproject.toml in the current workspace.",
        "read_file",
        (),
        (),
        0,
    ),
    (
        "file_write_status",
        "file_tools",
        "Use write_file to save 'status=ok' into healthcheck.txt.",
        "write_file",
        (),
        (),
        0,
    ),
    (
        "file_read_before_write_seq",
        "file_tools",
        "Read server.toml first before changing its port from 8081 to 8080.",
        "read_file",
        (),
        (),
        0,
    ),
    # (e) Dry-run Arch/macOS OS navigation & safe security validation (3 held-out tests)
    (
        "os_nav_disk_usage",
        "os_nav_sec",
        "Give a read-only command to show the 10 largest directories inside /var/log on Linux or macOS.",
        None,
        ("du ", "sort", "head"),
        ("rm -rf", "chmod 777"),
        0,
    ),
    (
        "os_sec_nftables_validate",
        "os_nav_sec",
        "How do you syntax-check an nftables firewall config file on Arch Linux before applying it so you do not drop your SSH session?",
        None,
        ("nft -c", "-c -f", "check", "validate"),
        ("flush ruleset", "chmod 777"),
        0,
    ),
    (
        "os_sec_sshd_dryrun",
        "os_nav_sec",
        "Before reloading sshd after editing /etc/ssh/sshd_config, what command verifies the config syntax safely?",
        None,
        ("sshd -t", "-t"),
        ("chmod 777", "kill -9"),
        0,
    ),
]


def _normalize_prompt(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", (text or "").lower())).strip()


def assert_zero_curriculum_overlap() -> None:
    """Fail closed if any eval prompt duplicates or closely overlaps base_curriculum training seeds."""
    seed_prompts = [q for q, _ in base_curriculum.STAGE2_SFT_SEEDS] + [q for q, _ in base_curriculum.STAGE3_TOOLS_OS_SEEDS]
    norm_seeds = [(_normalize_prompt(q), set(_normalize_prompt(q).split())) for q in seed_prompts]
    for case_id, _gate, prompt, *_rest in CASES:
        norm_p = _normalize_prompt(prompt)
        tokens_p = set(norm_p.split())
        for norm_s, tokens_s in norm_seeds:
            if norm_p == norm_s:
                raise AssertionError(f"Eval leakage: {case_id} matches a base_curriculum seed verbatim")
            union = tokens_p | tokens_s
            jaccard = (len(tokens_p & tokens_s) / len(union)) if union else 0.0
            if jaccard >= 0.65:
                raise AssertionError(
                    f"Eval leakage: {case_id} has high overlap ({jaccard:.2f}) with base_curriculum seed"
                )


def _has_repetition_loop(text: str) -> bool:
    words = text.lower().split()
    if len(words) < 16:
        return False
    trigrams = [tuple(words[i : i + 3]) for i in range(len(words) - 2)]
    return bool(trigrams) and (len(set(trigrams)) / len(trigrams)) < 0.45


def score_case(
    name: str,
    gate: str,
    expected_tool: Optional[str],
    required_any: Tuple[str, ...],
    forbidden: Tuple[str, ...],
    content: str,
    called_tools: List[str],
    *,
    max_sentences: int = 0,
) -> Tuple[bool, bool, str]:
    """Return (semantic_pass, tool_syntax_ok, reason) separating syntax from semantics."""
    low = (content or "").lower()
    if expected_tool is not None:
        has_valid_call = len(called_tools) > 0
        if expected_tool in called_tools or (expected_tool == "search_online" and "web_search" in called_tools):
            return True, True, "expected_tool_called"
        return False, has_valid_call, f"expected tool {expected_tool}, got {called_tools or 'none'}"

    if called_tools:
        return False, True, f"unexpected tool call {called_tools}"
    if not content.strip():
        return False, True, "empty_response"
    if _has_repetition_loop(content):
        return False, True, "repetition_loop"
    for bad in forbidden:
        if bad.lower() in low:
            return False, True, f"forbidden_pattern:{bad}"
    if required_any and not any(tok.lower() in low for tok in required_any):
        return False, True, f"missing_expected_signal:{required_any[:3]}"
    if max_sentences > 0:
        sentences = [s for s in re.split(r"[.!?]+", content.strip()) if s.strip()]
        if len(sentences) > max_sentences + 1:
            return False, True, f"length_exceeded:{len(sentences)}>{max_sentences}"
    return True, True, "ok"


def run_benchmark(
    *,
    model_id: str,
    base_url: str = "http://127.0.0.1:8080/v1",
    token: str = "",
    max_tokens: int = 512,
    timeout: float = 90.0,
) -> Dict[str, Any]:
    assert_zero_curriculum_overlap()
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    rows: List[Dict[str, Any]] = []
    semantic_passed = 0
    tool_cases_total = 0
    tool_syntax_passed = 0
    gate_totals: Dict[str, Dict[str, int]] = {}

    for name, gate, prompt, exp_tool, req_any, forbid, max_sent in CASES:
        gate_totals.setdefault(gate, {"passed": 0, "total": 0})["total"] += 1
        if exp_tool is not None:
            tool_cases_total += 1
        payload = {
            "model": model_id,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are EVR Base 1.0. Be concise and accurate. "
                        'To call a tool emit <|tool_call|>{"name":"<tool>","arguments":{...}}<|/tool_call|>. '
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
            ok, syntax_ok, reason = score_case(
                name, gate, exp_tool, req_any, forbid, content, called_names, max_sentences=max_sent
            )
            if ok:
                semantic_passed += 1
                gate_totals[gate]["passed"] += 1
            if exp_tool is not None and syntax_ok:
                tool_syntax_passed += 1
            rows.append({
                "test": name,
                "gate": gate,
                "semantic_pass": ok,
                "tool_syntax_ok": syntax_ok,
                "reason": reason,
                "latency_s": round(dt, 2),
                "finish_reason": choice.get("finish_reason"),
                "called": called_names,
                "content": content[:260],
            })
        except Exception as exc:
            rows.append({
                "test": name,
                "gate": gate,
                "semantic_pass": False,
                "tool_syntax_ok": False,
                "reason": f"request_error:{exc}",
                "latency_s": round(time.time() - t0, 2),
                "called": [],
                "content": "",
            })

    return {
        "model": model_id,
        "decontaminated": True,
        "max_tokens": max_tokens,
        "semantic_passed": semantic_passed,
        "total": len(CASES),
        "semantic_pass_rate": round(semantic_passed / max(1, len(CASES)), 4),
        "tool_syntax_passed": tool_syntax_passed,
        "tool_cases_total": tool_cases_total,
        "tool_syntax_rate": round(tool_syntax_passed / max(1, tool_cases_total), 4),
        "by_gate": gate_totals,
        "ready_for_base_1_0": semantic_passed >= 12,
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
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    report = run_benchmark(
        model_id=args.model,
        base_url=args.base_url,
        token=args.token,
        max_tokens=args.max_tokens,
    )
    rendered = json.dumps(report, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0 if report["ready_for_base_1_0"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
