#!/usr/bin/env python3
"""Command-provider adapter for local GGUF models (llama.cpp / Ollama / LM Studio) in evrd."""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

from mlx_provider import _extract_tool_calls, _inject_tools


def _format_chatml(messages: List[Dict[str, Any]]) -> str:
    parts: List[str] = []
    for msg in messages:
        role = str(msg.get("role", "user")).strip().lower()
        content = str(msg.get("content", ""))
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>")
    parts.append("<|im_start|>assistant\n")
    return "\n".join(parts)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Path to local .gguf model file")
    parser.add_argument("--max-tokens", type=int, default=1536)
    args = parser.parse_args()

    try:
        req = json.loads(sys.stdin.read() or "{}")
    except Exception as exc:
        print(f"invalid stdin json: {exc}", file=sys.stderr)
        return 1

    if req.get("operation") != "chat":
        print(f"unsupported operation: {req.get('operation')}", file=sys.stderr)
        return 1

    llama_bin = (
        shutil.which("llama-completion")
        or ("/opt/homebrew/bin/llama-completion" if Path("/opt/homebrew/bin/llama-completion").is_file() else None)
        or shutil.which("llama-cli")
        or "/opt/homebrew/bin/llama-cli"
    )
    if not Path(llama_bin).is_file():
        print("llama.cpp binary (llama-completion / llama-cli) not found", file=sys.stderr)
        return 1

    max_tokens = int(req.get("max_tokens") or args.max_tokens)
    temp = float(req["temperature"]) if req.get("temperature") is not None else 0.2
    messages = _inject_tools(req.get("messages") or [], req.get("tools"))
    prompt = _format_chatml(messages)

    cmd = [
        llama_bin,
        "-m", args.model,
        "-p", prompt,
        "-n", str(max_tokens),
        "--temp", str(temp),
        "-c", "8192",
        "--no-display-prompt",
        "-r", "<|im_end|>",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
    if proc.returncode != 0:
        print(proc.stderr.strip() or f"llama.cpp exited {proc.returncode}", file=sys.stderr)
        return 1

    raw_output = proc.stdout.strip()
    cleaned = re.sub(r"(?:<think>.*?</think>|<\|im_end\|>.*)", "", raw_output, flags=re.DOTALL).strip()
    content = cleaned or raw_output
    tool_calls = _extract_tool_calls(content)
    resp: Dict[str, Any] = {"content": "" if tool_calls else content}
    if tool_calls:
        resp["tool_calls"] = tool_calls
    print(json.dumps(resp))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
