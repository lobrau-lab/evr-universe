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


def _llama_bin() -> str:
    return (
        shutil.which("llama-completion")
        or ("/opt/homebrew/bin/llama-completion" if Path("/opt/homebrew/bin/llama-completion").is_file() else None)
        or shutil.which("llama-cli")
        or "/opt/homebrew/bin/llama-cli"
    )


def _generate(llama_bin: str, model_path: str, req: Dict[str, Any], default_max_tokens: int) -> Dict[str, Any]:
    # NOTE: a llama.cpp *server* subprocess is deliberately not used (evrd is
    # the sole HTTP gateway). The persistent worker stays resident; each
    # request still invokes llama-completion, whose mmap load benefits from
    # OS page-cache residency after the first call.
    if req.get("operation") != "chat":
        return {"error": f"unsupported operation: {req.get('operation')}"}
    max_tokens = int(req.get("max_tokens") or default_max_tokens)
    temp = float(req["temperature"]) if req.get("temperature") is not None else 0.2
    messages = _inject_tools(req.get("messages") or [], req.get("tools"))
    prompt = _format_chatml(messages)
    cmd = [
        llama_bin,
        "-m", model_path,
        "-p", prompt,
        "-n", str(max_tokens),
        "--temp", str(temp),
        "-c", "8192",
        "--no-display-prompt",
        # llama.cpp 1.1+ otherwise enters its interactive prompt after the
        # supplied -p text, leaving a pipe-backed provider waiting forever.
        # simple-io makes one-shot subprocess invocation terminate after the
        # requested prediction count.
        "--simple-io",
        "--no-conversation",
        "--single-turn",
        "-r", "<|im_end|>",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
    if proc.returncode != 0:
        return {"error": proc.stderr.strip() or f"llama.cpp exited {proc.returncode}"}
    raw_output = proc.stdout.strip()
    cleaned = re.sub(r"(?:<think>.*?</think>|<\|im_end\|>.*)", "", raw_output, flags=re.DOTALL).strip()
    content = cleaned or raw_output
    tool_calls = _extract_tool_calls(content)
    resp: Dict[str, Any] = {"content": "" if tool_calls else content}
    if tool_calls:
        resp["tool_calls"] = tool_calls
    return resp


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Path to local .gguf model file")
    parser.add_argument("--max-tokens", type=int, default=1536)
    parser.add_argument("--persistent", action="store_true",
                        help="serve JSON-lines requests until stdin EOF as an evrd-managed worker")
    args = parser.parse_args()

    llama_bin = _llama_bin()
    if not Path(llama_bin).is_file():
        print("llama.cpp binary (llama-completion / llama-cli) not found", file=sys.stderr)
        return 1

    if args.persistent:
        sys.stdout.write(json.dumps({"ready": True}) + "\n")
        sys.stdout.flush()
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
                resp = _generate(llama_bin, args.model, req, args.max_tokens)
            except Exception as exc:
                resp = {"error": f"gguf generation failed: {exc}"}
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
        return 0

    try:
        req = json.loads(sys.stdin.read() or "{}")
    except Exception as exc:
        print(f"invalid stdin json: {exc}", file=sys.stderr)
        return 1

    if req.get("operation") != "chat":
        print(f"unsupported operation: {req.get('operation')}", file=sys.stderr)
        return 1

    resp = _generate(llama_bin, args.model, req, args.max_tokens)
    if resp.get("error"):
        print(resp["error"], file=sys.stderr)
        return 1
    print(json.dumps(resp))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
