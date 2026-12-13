#!/usr/bin/env python3
"""Sandboxed code benchmark for EVR models, through evrd only.

Every model request goes to the sole gateway http://127.0.0.1:8080/v1 with
an exact registered model ID. Responses are scored by extracting the first
code fence and executing it with evr.verifier.run_sandboxed_process: no
network, no writes outside the temp dir, no reads under /Users, scrubbed
environment. If sandbox-exec is unavailable the task is reported as
sandbox_unavailable and never runs unsandboxed (5 s timeout; Rust
compilation allowed 30 s as a build step). Reports per
language x task_type: pass@1 | format_compliance | avg_response_tokens |
latency | peak_memory (evrd process-tree RSS sampled per task).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from evr.coder_prompt import CODER_SYSTEM_PROMPT
from evr.verifier import run_sandboxed_process

RUN_TIMEOUT = 5
RUST_COMPILE_TIMEOUT = 30
_FENCE_RE = re.compile(r"```([A-Za-z0-9_+-]*)\n(.*?)```", re.DOTALL)


def _evrd_pid() -> int:
    out = subprocess.run(["lsof", "-tiTCP:8080", "-sTCP:LISTEN"],
                         capture_output=True, text=True, timeout=10).stdout.split()
    return int(out[0]) if out else 0


def _tree_rss_kb(root_pid: int) -> int:
    if not root_pid:
        return 0
    out = subprocess.run(["ps", "-axo", "pid=,ppid=,rss="],
                         capture_output=True, text=True, timeout=10).stdout
    rows = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) == 3:
            try:
                rows[int(parts[0])] = (int(parts[1]), int(parts[2]))
            except ValueError:
                continue
    total, frontier = 0, [root_pid]
    seen = set()
    while frontier:
        pid = frontier.pop()
        if pid in seen or pid not in rows:
            continue
        seen.add(pid)
        total += rows[pid][1]
        frontier.extend(c for c, (ppid, _rss) in rows.items() if ppid == pid)
    return total


def _extract_code(text: str):
    m = _FENCE_RE.search(text)
    return m.group(2) if m else None


def _sandboxed(command, td, timeout, executables=(), read_roots=()):
    """Run a benchmark command in the sandbox; None means it could not be contained."""
    return run_sandboxed_process(
        command, td, timeout, executables=executables, read_roots=read_roots,
        cpu_seconds=timeout + 5,
    )


def _toolchain_root(command, *arguments):
    """Ask a toolchain where its own files live so the profile can allow exec/read of them."""
    try:
        return subprocess.run([command, *arguments], capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def run_code(language: str, code: str, setup: str = "", task_type: str = ""):
    try:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            if language == "sql":
                runner = root / "runner.py"
                runner.write_text(
                    "import sqlite3, sys\n"
                    "con = sqlite3.connect(':memory:')\n"
                    "con.executescript(open(sys.argv[1]).read())\n"
                    "rows = con.execute(open(sys.argv[2]).read()).fetchall()\n"
                    "print('\\n'.join(':'.join(str(c) for c in r) for r in rows))\n")
                (root / "setup.sql").write_text(setup)
                (root / "query.sql").write_text(code)
                proc = _sandboxed([sys.executable, "-I", "-B", str(runner),
                                   str(root / "setup.sql"), str(root / "query.sql")],
                                  td, RUN_TIMEOUT)
            elif task_type == "test_generation":
                (root / "solution.py").write_text(setup)
                main = root / "test_solution.py"
                main.write_text(code)
                proc = _sandboxed([sys.executable, "-I", "-B", str(main)], td, RUN_TIMEOUT)
            elif language == "python":
                main = root / "main.py"
                main.write_text(code)
                proc = _sandboxed([sys.executable, "-I", "-B", str(main)], td, RUN_TIMEOUT)
            elif language == "javascript":
                main = root / "main.js"
                main.write_text(code)
                node = shutil.which("node")
                if not node:
                    return False, "node_unavailable"
                proc = _sandboxed([node, str(main)], td, RUN_TIMEOUT,
                                  read_roots=[str(Path(node).parent.parent)])
            elif language == "go":
                main = root / "main.go"
                main.write_text(code)
                go = shutil.which("go")
                if not go:
                    return False, "go_unavailable"
                goroot = _toolchain_root(go, "env", "GOROOT")

                proc = _sandboxed([go, "run", str(main)], td, RUN_TIMEOUT,
                                  executables=[goroot] if goroot else (),
                                  read_roots=[goroot] if goroot else ())
            elif language == "rust":
                src = root / "main.rs"
                src.write_text(code)
                exe = root / "main_bin"
                rustc = shutil.which("rustc")
                if not rustc:
                    return False, "rust_unavailable"
                sysroot = _toolchain_root(rustc, "--print", "sysroot")
                build = _sandboxed([rustc, "-O", str(src), "-o", str(exe)], td,
                                   RUST_COMPILE_TIMEOUT,
                                   executables=[sysroot, td] if sysroot else [td],
                                   read_roots=[sysroot] if sysroot else ())
                if build is None:
                    return False, "sandbox_unavailable"
                if build.returncode != 0:
                    return False, build.stderr.strip()
                proc = _sandboxed([str(exe)], td, RUN_TIMEOUT, executables=[td])
            else:
                return False, f"unsupported language {language!r}"
            if proc is None:
                return False, "sandbox_unavailable"
    except (subprocess.TimeoutExpired, OSError) as exc:
        return False, f"{type(exc).__name__}: {exc}"
    return proc.returncode == 0, proc.stdout


def chat(base_url: str, token: str, model: str, instruction: str,
         system: str, max_tokens: int = 512, timeout: int = 300) -> tuple[str, float]:
    body = json.dumps({
        "model": model,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": instruction}],
        "max_tokens": max_tokens, "temperature": 0.0,
    }).encode()
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions", data=body,
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {token}"}, method="POST")
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read())
    except (OSError, urllib.error.URLError) as exc:
        raise RuntimeError(f"evrd request failed for {model}: {exc}") from exc
    return str(payload["choices"][0]["message"]["content"]), time.time() - t0


def evaluate(model: str, tasks: list[dict], base_url: str, token: str,
             system: str = CODER_SYSTEM_PROMPT, max_tasks: int = 0) -> dict:
    root_pid = _evrd_pid()
    rows = []
    for task in (tasks[:max_tasks] if max_tasks else tasks):
        content, latency = chat(base_url, token, model, task["instruction"], system)
        code = _extract_code(content)
        fmt = 1 if content.lstrip().startswith("```") else 0
        passed, reason, stdout = 0, "", ""
        if code is None:
            reason = "no_code_fence"
        elif not task.get("executable", True):
            reason = "dependency_unavailable_offline"
        else:
            ran, stdout = run_code(task["language"], code, task.get("setup", ""),
                                   task.get("task_type", ""))
            if not ran:
                reason = "execution_failed"
            elif stdout.strip() != task.get("expected_stdout", "").strip():
                reason = "output_mismatch"
            else:
                passed = 1
        peak_kb = _tree_rss_kb(root_pid)
        rows.append({
            "template": task.get("template", ""), "language": task["language"],
            "task_type": task["task_type"], "instruction": task["instruction"][:200],
            "format_compliance": fmt, "pass": passed, "reason": reason,
            "latency_s": round(latency, 2), "peak_memory_mb": round(peak_kb / 1024, 1),
            "response_tokens_est": max(1, len(content) // 4),
            "response": content[:2000], "actual_stdout": stdout.strip()[:300],
            "expected_stdout": task.get("expected_stdout", "")[:200],
        })
    return {"model": model, "rows": rows}


def print_table(report: dict) -> None:
    rows = report["rows"]
    groups: dict[tuple, list] = {}
    for r in rows:
        groups.setdefault((r["language"], r["task_type"]), []).append(r)
    print(f"{'language':<12} {'task_type':<18} {'pass@1':<8} {'format':<8} "
          f"{'avg_tok':<9} {'latency_s':<10} {'peak_mb':<9} n")
    for (lang, ttype), grows in sorted(groups.items()):
        scored = [g for g in grows if g["reason"] != "dependency_unavailable_offline"]
        p = (sum(g["pass"] for g in scored) / len(scored)) if scored else 0.0
        f = sum(g["format_compliance"] for g in grows) / len(grows)
        avg_tok = sum(g["response_tokens_est"] for g in grows) / len(grows)
        lat = sum(g["latency_s"] for g in grows) / len(grows)
        peak = max(g["peak_memory_mb"] for g in grows)
        print(f"{lang:<12} {ttype:<18} {p:<8.3f} {f:<8.3f} {avg_tok:<9.0f} "
              f"{lat:<10.2f} {peak:<9.0f} {len(grows)}")
    scored = [r for r in rows if r["reason"] != "dependency_unavailable_offline"]
    total_p = sum(r["pass"] for r in scored) / len(scored) if scored else 0.0
    total_f = sum(r["format_compliance"] for r in rows) / len(rows) if rows else 0.0
    print(f"TOTAL model={report['model']} pass@1={total_p:.4f} "
          f"format_compliance={total_f:.4f} tasks={len(rows)} scored={len(scored)}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True,
                        help="exact model ID registered in evrd (see /v1/models)")
    parser.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    tok_default = os.environ.get("EVR_AUTH_TOKEN", "")
    if not tok_default:
        tok_file = Path.home() / ".evr" / "auth_token"
        tok_default = tok_file.read_text().strip() if tok_file.is_file() else ""
    parser.add_argument("--token", default=tok_default)
    parser.add_argument("--tasks", type=Path, default=Path("evr/corpus.test.jsonl"))
    parser.add_argument("--max-tasks", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("evr/evaluate_code.report.json"))
    args = parser.parse_args()
    if not args.token:
        parser.error("no token: set EVR_AUTH_TOKEN or create ~/.evr/auth_token")
    tasks = [json.loads(ln) for ln in args.tasks.read_text(encoding="utf-8").splitlines() if ln.strip()]
    report = evaluate(args.model, tasks, args.base_url, args.token, max_tasks=args.max_tasks)
    print_table(report)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
