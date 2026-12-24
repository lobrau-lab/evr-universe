#!/usr/bin/env python3
"""Command-provider adapter for local GGUF models (llama.cpp) in evrd.

In `--persistent` mode, runs a single-resident (`max=1`) `llama-server` on an
ephemeral loopback port with:
  - `/health` readiness polling (handles 503 during Metal weight mapping)
  - `-np 1 -fa on -ctk q8_0 -ctv q8_0 --cache-reuse 256` (full context + KV reuse)
  - automatic idle TTL reaping (`EVR_GGUF_IDLE_TTL`, default 300s) and clean
    SIGTERM/atexit teardown so 32 GB M5 unified memory is never stranded.
Falls back to one-shot `llama-completion` if `EVR_GGUF_MODE=oneshot` or
`llama-server` is unavailable.
"""
from __future__ import annotations

import argparse
import atexit
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from mlx_provider import _extract_tool_calls, _inject_tools


def _format_chatml(messages: List[Dict[str, Any]]) -> str:
    parts: List[str] = []
    for msg in messages:
        role = str(msg.get("role", "user")).strip().lower()
        content = str(msg.get("content", ""))
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>")
    parts.append("<|im_start|>assistant\n")
    return "\n".join(parts)


def _format_gemma(messages: List[Dict[str, Any]]) -> str:
    system_parts: List[str] = []
    turns: List[Tuple[str, str]] = []
    for msg in messages:
        role = str(msg.get("role", "user")).strip().lower()
        content = str(msg.get("content", ""))
        if role == "system":
            if content:
                system_parts.append(content)
        elif role == "assistant":
            turns.append(("model", content))
        else:
            turns.append(("user", content))
    if system_parts:
        prefix = "\n\n".join(system_parts) + "\n\n"
        if turns and turns[0][0] == "user":
            turns[0] = ("user", prefix + turns[0][1])
        else:
            turns.insert(0, ("user", prefix))
    parts = [f"<start_of_turn>{role}\n{content}<end_of_turn>" for role, content in turns]
    parts.append("<start_of_turn>model\n")
    return "\n".join(parts)


def _format_prompt_for_model(model_path: str, messages: List[Dict[str, Any]]) -> Tuple[str, str]:
    if "gemma" in Path(model_path).name.lower():
        return _format_gemma(messages), "<end_of_turn>"
    return _format_chatml(messages), "<|im_end|>"


def _clean_output(raw_output: str) -> str:
    cleaned = re.sub(
        r"(?:<think>.*?</think>|<\|im_end\|>.*|<end_of_turn>.*)",
        "",
        raw_output,
        flags=re.DOTALL,
    )
    cleaned = re.sub(r"\s*\[end of text\]\s*$", "", cleaned)
    cleaned = re.sub(r"<\|[^>]+\|>", "", cleaned).strip()
    # GPT-OSS/Harmony may emit a draft JSON object inside reasoning/preamble
    # before outputting the final Spark decision. Scan all `{"action"` markers
    # and keep the last valid closed-schema decision object.
    last_valid: Optional[str] = None
    search_from = 0
    decoder = json.JSONDecoder()
    while True:
        marker = cleaned.find('{"action"', search_from)
        if marker < 0:
            break
        try:
            parsed, end = decoder.raw_decode(cleaned[marker:])
            if isinstance(parsed, dict) and parsed.get("action") in {
                "call_tool",
                "ask_user",
                "final_answer",
            }:
                last_valid = cleaned[marker:marker + end]
                search_from = marker + end
                continue
        except json.JSONDecodeError:
            pass
        search_from = marker + len('{"action"')
    if last_valid is not None:
        return last_valid
    return cleaned


def _llama_bin() -> str:
    return (
        shutil.which("llama-completion")
        or ("/opt/homebrew/bin/llama-completion" if Path("/opt/homebrew/bin/llama-completion").is_file() else None)
        or shutil.which("llama-cli")
        or "/opt/homebrew/bin/llama-cli"
    )


def _llama_server_bin() -> Optional[str]:
    return (
        shutil.which("llama-server")
        or ("/opt/homebrew/bin/llama-server" if Path("/opt/homebrew/bin/llama-server").is_file() else None)
    )


class ResidentLlamaServerManager:
    """Manages at most ONE resident llama-server process with ephemeral port + idle reaper."""

    def __init__(
        self,
        server_bin: str,
        *,
        ctx_size: int = 16384,
        idle_ttl_seconds: float = 300.0,
        ready_timeout_seconds: float = 120.0,
    ):
        self.server_bin = server_bin
        self.ctx_size = max(2048, min(int(ctx_size), 131072))
        self.idle_ttl_seconds = max(15.0, float(idle_ttl_seconds))
        self.ready_timeout_seconds = max(10.0, float(ready_timeout_seconds))
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None
        self._watcher: Optional[subprocess.Popen] = None
        self._log_file: Optional[Path] = None
        self._log_fh: Optional[Any] = None
        self._model_path: Optional[str] = None
        self._port: Optional[int] = None
        self._last_used: float = 0.0
        self._stop_reaper = threading.Event()
        self._reaper_thread = threading.Thread(target=self._reaper_loop, daemon=True)
        self._reaper_thread.start()

    @staticmethod
    def allocate_loopback_port() -> int:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            return int(s.getsockname()[1])

    def _reaper_loop(self) -> None:
        while not self._stop_reaper.wait(10.0):
            with self._lock:
                if self._proc is not None and (time.monotonic() - self._last_used) >= self.idle_ttl_seconds:
                    self._terminate_locked()

    def _terminate_locked(self) -> None:
        proc = self._proc
        watcher = self._watcher
        log_fh = self._log_fh
        log_file = self._log_file
        self._proc = None
        self._watcher = None
        self._log_fh = None
        self._log_file = None
        self._model_path = None
        self._port = None
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=5.0)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=3.0)
                except Exception:
                    pass
        if watcher is not None and watcher.poll() is None:
            try:
                watcher.terminate()
                watcher.wait(timeout=2.0)
            except Exception:
                try:
                    watcher.kill()
                except Exception:
                    pass
        if log_fh is not None:
            try:
                log_fh.close()
            except Exception:
                pass
        if log_file is not None:
            try:
                log_file.unlink(missing_ok=True)
            except OSError:
                pass

    def close(self) -> None:
        self._stop_reaper.set()
        with self._lock:
            self._terminate_locked()

    def _wait_until_ready(self, port: int, proc: subprocess.Popen, log_path: Optional[Path] = None) -> None:
        deadline = time.monotonic() + self.ready_timeout_seconds
        url = f"http://127.0.0.1:{port}/health"
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                stderr_tail = ""
                if log_path is not None and log_path.is_file():
                    try:
                        stderr_tail = log_path.read_text(encoding="utf-8", errors="replace")[-400:]
                    except Exception:
                        pass
                raise RuntimeError(f"llama-server exited early ({proc.returncode}): {stderr_tail.strip()}")
            try:
                with urllib.request.urlopen(url, timeout=2.0) as resp:
                    if resp.status == 200:
                        return
            except urllib.error.HTTPError:
                # 503 while mapping weights into Metal unified memory
                pass
            except Exception:
                pass
            time.sleep(0.25)
        raise TimeoutError(f"llama-server on 127.0.0.1:{port} did not become healthy within {self.ready_timeout_seconds:.0f}s")

    def ensure_ready(self, model_path: str) -> str:
        resolved = str(Path(model_path).expanduser().resolve())
        with self._lock:
            if self._proc is not None and self._proc.poll() is None and self._model_path == resolved and self._port:
                self._last_used = time.monotonic()
                return f"http://127.0.0.1:{self._port}/v1"

            # Single-resident invariant: always terminate any prior GGUF server first
            self._terminate_locked()

            port = self.allocate_loopback_port()
            cmd = [
                self.server_bin,
                "--host", "127.0.0.1",
                "--port", str(port),
                "-m", resolved,
                "-ngl", "999",
                "-c", str(self.ctx_size),
                "-np", "1",
                "-fa", "on",
                "-ctk", "q8_0",
                "-ctv", "q8_0",
                "--cache-reuse", "256",
            ]
            log_dir = Path.home() / ".evr"
            log_dir.mkdir(parents=True, exist_ok=True)
            log_path = log_dir / f"llama_server_{port}.log"
            log_fh = log_path.open("wb")
            proc = subprocess.Popen(
                cmd,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
            )
            # Parent-PID watchdog: even if gguf_provider.py receives SIGKILL (kill -9),
            # terminates llama-server within <=1s so 15 GB GGUFs never orphan in RAM.
            watcher = subprocess.Popen(
                [
                    "/bin/sh",
                    "-c",
                    'while kill -0 "$1" 2>/dev/null && kill -0 "$2" 2>/dev/null; do sleep 1; done; '
                    'if kill -0 "$2" 2>/dev/null; then kill -TERM "$2" 2>/dev/null; sleep 1; kill -KILL "$2" 2>/dev/null; fi',
                    "_",
                    str(os.getpid()),
                    str(proc.pid),
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            try:
                self._wait_until_ready(port, proc, log_path=log_path)
            except Exception:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=3.0)
                if watcher.poll() is None:
                    watcher.terminate()
                try:
                    log_fh.close()
                except Exception:
                    pass
                log_path.unlink(missing_ok=True)
                raise
            self._proc = proc
            self._watcher = watcher
            self._log_file = log_path
            self._log_fh = log_fh
            self._model_path = resolved
            self._port = port
            self._last_used = time.monotonic()
            return f"http://127.0.0.1:{port}/v1"

    def chat(self, model_path: str, req: Dict[str, Any], default_max_tokens: int) -> Dict[str, Any]:
        if req.get("operation") != "chat":
            return {"error": f"unsupported operation: {req.get('operation')}"}
        base_url = self.ensure_ready(model_path)
        max_tokens = int(req.get("max_tokens") or default_max_tokens)
        temp = float(req["temperature"]) if req.get("temperature") is not None else 0.2
        messages = _inject_tools(req.get("messages") or [], req.get("tools"))
        payload: Dict[str, Any] = {
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temp,
            "cache_prompt": True,
            "stream": False,
        }
        if not req.get("enable_thinking"):
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        http_req = urllib.request.Request(
            f"{base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(http_req, timeout=240) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        with self._lock:
            self._last_used = time.monotonic()

        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        raw_content = str(msg.get("content") or "")
        content = _clean_output(raw_content) or raw_content.strip()
        tool_calls = msg.get("tool_calls") or _extract_tool_calls(content)
        usage = data.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or max(1, (sum(len(str(m.get("content", ""))) for m in messages) + 3) // 4))
        completion_tokens = int(usage.get("completion_tokens") or (max(1, (len(content) + 3) // 4) if content else 0))
        out: Dict[str, Any] = {
            "content": "" if tool_calls else content,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
        }
        if tool_calls:
            out["tool_calls"] = tool_calls
        return out


def _generate(llama_bin: str, model_path: str, req: Dict[str, Any], default_max_tokens: int, default_ctx_size: int = 32768) -> Dict[str, Any]:
    """One-shot llama-completion fallback when llama-server is disabled or unavailable."""
    if req.get("operation") != "chat":
        return {"error": f"unsupported operation: {req.get('operation')}"}
    max_tokens = int(req.get("max_tokens") or default_max_tokens)
    ctx_size = int(req.get("num_ctx") or req.get("max_context_tokens") or default_ctx_size)
    ctx_size = max(2048, min(ctx_size, 131072))
    temp = float(req["temperature"]) if req.get("temperature") is not None else 0.2
    messages = _inject_tools(req.get("messages") or [], req.get("tools"))
    prompt, stop_token = _format_prompt_for_model(model_path, messages)
    cmd = [
        llama_bin,
        "-m", model_path,
        "-p", prompt,
        "-n", str(max_tokens),
        "--temp", str(temp),
        "-c", str(ctx_size),
        "--no-display-prompt",
        "--simple-io",
        "--no-conversation",
        "--single-turn",
        "-r", stop_token,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
    if proc.returncode != 0:
        return {"error": proc.stderr.strip() or f"llama.cpp exited {proc.returncode}"}
    raw_output = proc.stdout.strip()
    content = _clean_output(raw_output) or raw_output
    tool_calls = _extract_tool_calls(content)
    prompt_tokens = max(1, (len(prompt) + 3) // 4)
    completion_tokens = max(1, (len(content) + 3) // 4) if content else 0
    resp: Dict[str, Any] = {
        "content": "" if tool_calls else content,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
    }
    if tool_calls:
        resp["tool_calls"] = tool_calls
    return resp


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Path to local .gguf model file")
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--ctx-size", type=int, default=int(os.getenv("EVR_GGUF_CTX", "16384")))
    parser.add_argument("--idle-ttl", type=float, default=float(os.getenv("EVR_GGUF_IDLE_TTL", "300")))
    parser.add_argument("--persistent", action="store_true",
                        help="serve JSON-lines requests until stdin EOF as an evrd-managed worker")
    args = parser.parse_args()

    use_oneshot = os.getenv("EVR_GGUF_MODE", "server").strip().lower() == "oneshot"
    server_bin = None if use_oneshot else _llama_server_bin()
    llama_bin = _llama_bin()
    if not server_bin and not Path(llama_bin).is_file():
        print("llama.cpp binary (llama-server / llama-completion / llama-cli) not found", file=sys.stderr)
        return 1

    if args.persistent:
        manager: Optional[ResidentLlamaServerManager] = None
        if server_bin:
            manager = ResidentLlamaServerManager(
                server_bin,
                ctx_size=args.ctx_size,
                idle_ttl_seconds=args.idle_ttl,
            )
            atexit.register(manager.close)
            prev_term = signal.getsignal(signal.SIGTERM)
            prev_int = signal.getsignal(signal.SIGINT)

            def _make_chained_handler(prev_handler):
                def _handler(signum, frame):
                    manager.close()
                    if callable(prev_handler):
                        prev_handler(signum, frame)
                    elif prev_handler == signal.SIG_DFL:
                        signal.signal(signum, signal.SIG_DFL)
                        os.kill(os.getpid(), signum)
                    else:
                        sys.exit(0)
                return _handler

            signal.signal(signal.SIGTERM, _make_chained_handler(prev_term))
            signal.signal(signal.SIGINT, _make_chained_handler(prev_int))

        sys.stdout.write(json.dumps({"ready": True}) + "\n")
        sys.stdout.flush()
        try:
            for line in sys.stdin:
                line = line.strip()
                if not line:
                    continue
                try:
                    req = json.loads(line)
                    if manager is not None:
                        resp = manager.chat(args.model, req, args.max_tokens)
                    else:
                        resp = _generate(llama_bin, args.model, req, args.max_tokens, args.ctx_size)
                except Exception as exc:
                    resp = {"error": f"gguf generation failed: {exc}"}
                sys.stdout.write(json.dumps(resp) + "\n")
                sys.stdout.flush()
        finally:
            if manager is not None:
                manager.close()
        return 0

    try:
        req = json.loads(sys.stdin.read() or "{}")
    except Exception as exc:
        print(f"invalid stdin json: {exc}", file=sys.stderr)
        return 1

    if req.get("operation") != "chat":
        print(f"unsupported operation: {req.get('operation')}", file=sys.stderr)
        return 1

    resp = _generate(llama_bin, args.model, req, args.max_tokens, args.ctx_size)
    if resp.get("error"):
        print(resp["error"], file=sys.stderr)
        return 1
    print(json.dumps(resp))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
