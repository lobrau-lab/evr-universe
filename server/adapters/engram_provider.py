#!/usr/bin/env python3
"""Command-provider bridge for Engram/Threadline's local `engram ask` path.

The bridge intentionally does not expose Engram's vault or credentials through
the provider protocol. It forwards only the normalized conversation prompt to
the explicitly configured local Engram binary and returns JSON on stdout.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


def fail(message: str, code: int = 1) -> int:
    print(json.dumps({"error": message}), file=sys.stderr)
    return code


def prompt_from_messages(messages: list[dict[str, object]]) -> str:
    parts: list[str] = []
    for message in messages:
        role = str(message.get("role", "user")).strip() or "user"
        content = str(message.get("content", "")).strip()
        if content:
            parts.append(f"{role}: {content}")
    if not parts:
        raise ValueError("messages must contain text")
    return "\n".join(parts)


def main() -> int:
    try:
        request = json.loads(sys.stdin.read())
    except json.JSONDecodeError as error:
        return fail(f"invalid JSON request: {error}")
    if request.get("operation") != "chat":
        return fail("Engram provider supports only operation=chat")
    messages = request.get("messages")
    if not isinstance(messages, list):
        return fail("chat request requires a messages array")
    try:
        prompt = prompt_from_messages(messages)
    except ValueError as error:
        return fail(str(error))

    binary = Path(os.environ.get("ENGRAM_BIN") or shutil.which("engram") or "")
    vault = os.environ.get("ENGRAM_VAULT", "").strip()
    if not vault:
        return fail("ENGRAM_VAULT must name the Engram vault to use")
    if not binary.is_file():
        return fail("Engram binary not found: set ENGRAM_BIN or put 'engram' on PATH")
    try:
        result = subprocess.run(
            [str(binary), "--vault", vault, "ask", prompt],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=float(os.environ.get("ENGRAM_PROVIDER_TIMEOUT", "300")),
            check=False,
        )
    except subprocess.TimeoutExpired:
        return fail("Engram request timed out")
    except OSError as error:
        return fail(f"could not start Engram: {error}")
    if result.returncode != 0:
        detail = result.stderr.strip()[-1000:]
        return fail(f"Engram exited with status {result.returncode}: {detail}")
    content = result.stdout.strip()
    if not content:
        return fail("Engram returned an empty answer")
    print(json.dumps({"content": content}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
