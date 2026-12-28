#!/usr/bin/env python3
"""EVR Background Context-Hygiene Worker (Contract v0.1).

Implements async, zero-corruption, fail-closed background semantic helpers
(`extract_memory`, `compress_context`, `rewrite_query`, `classify_intent`)
over evrd's existing `/v1/chat/completions` and `/v1/telemetry/events` routes.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import urllib.error
import urllib.request
import uuid

SCHEMA_VERSION = "1"
AGENT_NAME = "evr-bg-worker"
MAX_TIMEOUT_SEC = 8.0
MAX_TEMPERATURE = 0.1
DEFAULT_BASE_URL = "http://127.0.0.1:8080"

ALLOWED_TASKS: Dict[str, Dict[str, Any]] = {
    "extract_memory": {
        "max_tokens": 384,
        "required_payload_keys": {"facts": list, "open_tasks": list, "entities": list},
        "system_prompt": (
            "You extract durable user facts, open tasks, and named entities from a single chat turn. "
            "Respond with ONLY a valid JSON object matching: "
            '{"facts":["..."],"open_tasks":["..."],"entities":["..."]}. '
            "Never include code, markdown fences, or prose outside JSON."
        ),
    },
    "compress_context": {
        "max_tokens": 512,
        "required_payload_keys": {"summary": str, "preserved_decisions": list},
        "system_prompt": (
            "You compress older non-code prose conversation turns into a concise factual summary. "
            "Respond with ONLY a valid JSON object matching: "
            '{"summary":"...","preserved_decisions":["..."]}. '
            "Never include markdown fences or prose outside JSON."
        ),
    },
    "rewrite_query": {
        "max_tokens": 128,
        "required_payload_keys": {"rewritten_query": str, "keywords": list},
        "system_prompt": (
            "You expand a shorthand user query into a clear retrieval query and keywords. "
            "Respond with ONLY a valid JSON object matching: "
            '{"rewritten_query":"...","keywords":["..."]}. '
            "Never include markdown fences or prose outside JSON."
        ),
    },
    "classify_intent": {
        "max_tokens": 64,
        "required_payload_keys": {"intent": str, "confidence": (int, float)},
        "system_prompt": (
            "You classify an ambiguous user prompt into one short intent label and confidence in [0,1]. "
            "Respond with ONLY a valid JSON object matching: "
            '{"intent":"...","confidence":0.85}. '
            "Never include markdown fences or prose outside JSON."
        ),
    },
}

_TRIVIAL_ACK_WORD = (
    r"(?:ok|okay|k|kk|yes|yep|yeah|no|nope|thanks|thank you|thx|ty|cool|nice|great|got it|sounds good|sure|done|hi|hello|hey)"
)
_TRIVIAL_ACK_RE = re.compile(
    rf"^\s*{_TRIVIAL_ACK_WORD}(?:[\s,]+{_TRIVIAL_ACK_WORD}){{0,2}}[.!?\s]*$",
    re.IGNORECASE,
)
_CODE_OR_DIFF_RE = re.compile(
    r"(?:```|^diff --git |^@@ -\d+,\d+ \+\d+,\d+ @@|Traceback \(most recent call last\):|\bpanic:\s|\bat [^\n]+:\d+:\d+)",
    re.MULTILINE,
)
_TOOL_JSON_RE = re.compile(
    r'(?:<tool_call>|<\|tool_call>|\{"(?:tool|tool_calls|function|action)"\s*:)',
    re.IGNORECASE,
)
_EXACT_PATH_RE = re.compile(
    r"(?:(?:/[A-Za-z0-9._-]+){2,}|\b[A-Za-z0-9_.-]+/[A-Za-z0-9_./-]+\.[A-Za-z0-9]{1,8}\b|file://)"
)
_EXACT_SYMBOL_OR_GREP_RE = re.compile(
    r"(?:`[^`]+`|\b(?:grep|rg|find|git|ls|cat|sed|awk|pytest|cargo|swift|go)\s+|\b[a-z]+_[a-z0-9_]+\b|\b[A-Z][a-z0-9]+[A-Z][A-Za-z0-9]*\b)"
)
_HEX32_RE = re.compile(r"^[0-9a-f]{32}$")


def new_trace_id() -> str:
    return uuid.uuid4().hex


def normalize_trace_id(trace_id: Optional[str]) -> str:
    if trace_id and _HEX32_RE.match(trace_id.strip()):
        return trace_id.strip()
    return new_trace_id()


def should_bypass(
    task_type: str,
    text: str,
    *,
    static_router_matched: bool = False,
) -> Tuple[bool, Optional[str]]:
    """Enforce zero-corruption and deterministic-first bypass rules."""
    if task_type not in ALLOWED_TASKS:
        return True, "unsupported_task_type"
    stripped = (text or "").strip()
    if not stripped:
        return True, "empty_input"
    if stripped.startswith("/"):
        return True, "slash_command"
    if task_type == "classify_intent" and static_router_matched:
        return True, "static_router_matched"
    if task_type in ("extract_memory", "classify_intent") and _TRIVIAL_ACK_RE.match(stripped):
        return True, "trivial_ack"
    if task_type == "compress_context":
        if _CODE_OR_DIFF_RE.search(stripped):
            return True, "contains_code_or_diff_or_trace"
        if _TOOL_JSON_RE.search(stripped):
            return True, "contains_tool_json"
        if _EXACT_PATH_RE.search(stripped):
            return True, "contains_exact_path"
    if task_type == "rewrite_query":
        if _EXACT_PATH_RE.search(stripped) or _EXACT_SYMBOL_OR_GREP_RE.search(stripped):
            return True, "exact_file_symbol_or_grep_query"
    return False, None


def validate_payload(task_type: str, payload: Any) -> bool:
    spec = ALLOWED_TASKS.get(task_type)
    if spec is None or not isinstance(payload, dict):
        return False
    for key, expected_type in spec["required_payload_keys"].items():
        if key not in payload:
            return False
        val = payload[key]
        if expected_type is (int, float):
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                return False
            if not (0.0 <= float(val) <= 1.0):
                return False
        elif not isinstance(val, expected_type):
            return False
    return True


def validate_envelope(envelope: Any) -> bool:
    if not isinstance(envelope, dict):
        return False
    if envelope.get("schema_version") != SCHEMA_VERSION:
        return False
    task_type = envelope.get("task_type")
    if task_type not in ALLOWED_TASKS:
        return False
    trace_id = envelope.get("trace_id")
    if not isinstance(trace_id, str) or not _HEX32_RE.match(trace_id):
        return False
    status = envelope.get("status")
    if status not in ("ok", "skipped", "failed", "preempted"):
        return False
    if status == "ok":
        return validate_payload(task_type, envelope.get("payload"))
    return True


def make_envelope(
    task_type: str,
    trace_id: str,
    status: str,
    *,
    skipped_reason: Optional[str] = None,
    payload: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "task_type": task_type,
        "trace_id": normalize_trace_id(trace_id),
        "status": status,
        "skipped_reason": skipped_reason,
        "payload": payload if status == "ok" else None,
    }


def _load_auth_token(explicit_token: Optional[str] = None) -> str:
    if explicit_token and explicit_token.strip():
        return explicit_token.strip()
    env_tok = os.environ.get("EVR_AUTH_TOKEN", "").strip()
    if env_tok:
        return env_tok
    token_file = Path(os.environ.get("EVR_AUTH_TOKEN_FILE", str(Path.home() / ".evr" / "auth_token")))
    try:
        if token_file.is_file():
            return token_file.read_text(encoding="utf-8").strip()
    except OSError:
        pass
    return ""


def _parse_strict_json_object(raw_text: str) -> Optional[Dict[str, Any]]:
    text = (raw_text or "").strip()
    if not text or not text.startswith("{") or not text.endswith("}"):
        return None
    try:
        obj = json.loads(text)
    except Exception:
        return None
    return obj if isinstance(obj, dict) else None


@dataclass
class BackgroundWorkerConfig:
    model: str = os.environ.get("EVR_BG_MODEL", "evr/evr-v3-200m-code")
    base_url: str = os.environ.get("EVR_BASE_URL", DEFAULT_BASE_URL)
    auth_token: Optional[str] = None
    timeout_sec: float = 8.0
    temperature: float = 0.05
    emit_telemetry: bool = True

    def effective_timeout(self) -> float:
        return max(0.5, min(float(self.timeout_sec), MAX_TIMEOUT_SEC))

    def effective_temperature(self) -> float:
        return max(0.0, min(float(self.temperature), MAX_TEMPERATURE))


class BackgroundHygieneWorker:
    """Synchronous runner for a single bounded background context-hygiene job."""

    def __init__(
        self,
        config: Optional[BackgroundWorkerConfig] = None,
        http_opener: Optional[Callable[[urllib.request.Request, float], Tuple[int, bytes]]] = None,
    ) -> None:
        self.config = config or BackgroundWorkerConfig()
        self._http_opener = http_opener or self._default_http_open

    @staticmethod
    def _default_http_open(req: urllib.request.Request, timeout: float) -> Tuple[int, bytes]:
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return int(getattr(resp, "status", 200)), resp.read()
        except urllib.error.HTTPError as exc:
            body = exc.read() if exc.fp is not None else b""
            return int(exc.code), body

    def _headers(self, *, session_id: str, task_type: str, trace_id: str, task_id: str) -> Dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "X-EVR-Agent": AGENT_NAME,
            "X-EVR-Priority": "background",
            "X-EVR-Session": f"bg-{task_type}-{session_id}",
            "X-EVR-Trace": trace_id,
            "X-EVR-Task": task_id,
            "X-EVR-Cache": "bypass",
        }
        token = _load_auth_token(self.config.auth_token)
        if token:
            headers["Authorization"] = f"Bearer {token}"
        return headers

    def _fetch_residency_used_mb(self) -> Optional[int]:
        url = f"{self.config.base_url.rstrip('/')}/v1/stats"
        headers: Dict[str, str] = {}
        token = _load_auth_token(self.config.auth_token)
        if token:
            headers["Authorization"] = f"Bearer {token}"
        req = urllib.request.Request(url, headers=headers, method="GET")
        try:
            status, raw = self._http_opener(req, 1.5)
            if status != 200:
                return None
            data = json.loads(raw.decode("utf-8", errors="replace"))
            res = data.get("residency") or {}
            used = res.get("used_mb")
            return int(used) if isinstance(used, (int, float)) else None
        except Exception:
            return None

    def _emit_telemetry(
        self,
        *,
        session_id: str,
        task_type: str,
        task_id: str,
        trace_id: str,
        status: str,
        latency_ms: float,
        prompt_tokens: int,
        completion_tokens: int,
        schema_valid: bool,
        preempted: bool,
        dropped_reason: Optional[str],
        residency_used_mb: Optional[int],
    ) -> None:
        if not self.config.emit_telemetry:
            return
        url = f"{self.config.base_url.rstrip('/')}/v1/telemetry/events"
        event = {
            "event_id": f"bg_{uuid.uuid4().hex[:16]}",
            "schema_version": "1",
            "agent": AGENT_NAME,
            "session_id": f"bg-{task_type}-{session_id}",
            "task_id": task_id,
            "trace_id": trace_id,
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "event_type": "bg.hygiene.completed",
            "operation": task_type,
            "status": status,
            "model": self.config.model,
            "input_tokens": prompt_tokens,
            "output_tokens": completion_tokens,
            "latency_ms": round(latency_ms, 2),
            "metadata": {
                "latency_ms": round(latency_ms, 2),
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "schema_valid": schema_valid,
                "preempted": preempted,
                "dropped_reason": dropped_reason,
                "residency_used_mb": residency_used_mb,
            },
        }
        headers = {"Content-Type": "application/json", "X-EVR-Agent": AGENT_NAME}
        token = _load_auth_token(self.config.auth_token)
        if token:
            headers["Authorization"] = f"Bearer {token}"
        req = urllib.request.Request(
            url,
            data=json.dumps(event).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            self._http_opener(req, 1.5)
        except Exception:
            # Fail-open to foreground: telemetry must never disrupt callers.
            pass

    def run_task(
        self,
        task_type: str,
        text: str,
        *,
        session_id: str = "default",
        trace_id: Optional[str] = None,
        static_router_matched: bool = False,
    ) -> Dict[str, Any]:
        norm_trace = normalize_trace_id(trace_id)
        task_id = f"bg-{task_type}-{uuid.uuid4().hex[:8]}"
        started = time.monotonic()

        bypass, reason = should_bypass(
            task_type, text, static_router_matched=static_router_matched
        )
        if bypass:
            env = make_envelope(
                task_type if task_type in ALLOWED_TASKS else "classify_intent",
                norm_trace,
                "skipped",
                skipped_reason=reason,
            )
            self._emit_telemetry(
                session_id=session_id,
                task_type=task_type,
                task_id=task_id,
                trace_id=norm_trace,
                status="skipped",
                latency_ms=(time.monotonic() - started) * 1000.0,
                prompt_tokens=0,
                completion_tokens=0,
                schema_valid=True,
                preempted=False,
                dropped_reason=reason,
                residency_used_mb=None,
            )
            return env

        spec = ALLOWED_TASKS[task_type]
        payload = {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": spec["system_prompt"]},
                {"role": "user", "content": text},
            ],
            "max_tokens": spec["max_tokens"],
            "temperature": self.config.effective_temperature(),
            "stream": False,
        }
        url = f"{self.config.base_url.rstrip('/')}/v1/chat/completions"
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=self._headers(
                session_id=session_id,
                task_type=task_type,
                trace_id=norm_trace,
                task_id=task_id,
            ),
            method="POST",
        )

        prompt_tokens = 0
        completion_tokens = 0
        preempted = False
        dropped_reason: Optional[str] = None
        schema_valid = False
        envelope: Dict[str, Any]

        try:
            http_status, raw = self._http_opener(req, self.config.effective_timeout())
            if http_status == 503:
                dropped_reason = "uma_pressure"
                envelope = make_envelope(
                    task_type, norm_trace, "skipped", skipped_reason=dropped_reason
                )
            elif http_status in (408, 499):
                preempted = True
                dropped_reason = "preempted"
                envelope = make_envelope(
                    task_type, norm_trace, "preempted", skipped_reason=dropped_reason
                )
            elif http_status != 200:
                dropped_reason = f"http_{http_status}"
                envelope = make_envelope(
                    task_type, norm_trace, "failed", skipped_reason=dropped_reason
                )
            else:
                body = json.loads(raw.decode("utf-8", errors="replace"))
                usage = body.get("usage") or {}
                prompt_tokens = int(usage.get("prompt_tokens") or 0)
                completion_tokens = int(usage.get("completion_tokens") or 0)
                content = str(
                    (((body.get("choices") or [{}])[0]).get("message") or {}).get("content")
                    or ""
                )
                parsed_payload = _parse_strict_json_object(content)
                if parsed_payload is not None and validate_payload(task_type, parsed_payload):
                    schema_valid = True
                    envelope = make_envelope(
                        task_type, norm_trace, "ok", payload=parsed_payload
                    )
                else:
                    dropped_reason = "invalid_schema"
                    envelope = make_envelope(
                        task_type, norm_trace, "failed", skipped_reason=dropped_reason
                    )
        except TimeoutError:
            preempted = True
            dropped_reason = "timeout"
            envelope = make_envelope(
                task_type, norm_trace, "preempted", skipped_reason=dropped_reason
            )
        except Exception as exc:
            msg = str(exc).lower()
            if "cancel" in msg or "timed out" in msg or "timeout" in msg:
                preempted = True
                dropped_reason = "preempted"
                envelope = make_envelope(
                    task_type, norm_trace, "preempted", skipped_reason=dropped_reason
                )
            else:
                dropped_reason = "transport_error"
                envelope = make_envelope(
                    task_type, norm_trace, "failed", skipped_reason=dropped_reason
                )

        latency_ms = (time.monotonic() - started) * 1000.0
        residency_mb = self._fetch_residency_used_mb()
        self._emit_telemetry(
            session_id=session_id,
            task_type=task_type,
            task_id=task_id,
            trace_id=norm_trace,
            status=envelope["status"],
            latency_ms=latency_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            schema_valid=schema_valid,
            preempted=preempted,
            dropped_reason=dropped_reason,
            residency_used_mb=residency_mb,
        )
        return envelope


@dataclass
class _QueuedJob:
    task_type: str
    text: str
    session_id: str
    trace_id: str
    static_router_matched: bool
    on_result: Optional[Callable[[Dict[str, Any]], None]]


class BackgroundHygieneScheduler:
    """Async single-flight scheduler: at most one pending job per (session_id, task_type)."""

    def __init__(self, worker: Optional[BackgroundHygieneWorker] = None) -> None:
        self.worker = worker or BackgroundHygieneWorker()
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._pending: "OrderedDict[Tuple[str, str], _QueuedJob]" = OrderedDict()
        self._stopped = False
        self._superseded_count = 0
        self._completed_count = 0
        self._thread = threading.Thread(
            target=self._run_loop, name="evr-bg-hygiene", daemon=True
        )
        self._thread.start()

    @property
    def superseded_count(self) -> int:
        with self._lock:
            return self._superseded_count

    @property
    def completed_count(self) -> int:
        with self._lock:
            return self._completed_count

    def submit(
        self,
        task_type: str,
        text: str,
        *,
        session_id: str = "default",
        trace_id: Optional[str] = None,
        static_router_matched: bool = False,
        on_result: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> str:
        norm_trace = normalize_trace_id(trace_id)
        key = (session_id, task_type)
        job = _QueuedJob(
            task_type=task_type,
            text=text,
            session_id=session_id,
            trace_id=norm_trace,
            static_router_matched=static_router_matched,
            on_result=on_result,
        )
        with self._cond:
            if self._stopped:
                return norm_trace
            if key in self._pending:
                self._superseded_count += 1
                self._pending.move_to_end(key)
            self._pending[key] = job
            self._cond.notify()
        return norm_trace

    def wait_idle(self, timeout: float = 5.0) -> bool:
        deadline = time.monotonic() + timeout
        with self._cond:
            while self._pending and time.monotonic() < deadline:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._cond.wait(timeout=min(0.05, remaining))
            return not self._pending

    def close(self, timeout: float = 2.0) -> None:
        with self._cond:
            self._stopped = True
            self._pending.clear()
            self._cond.notify_all()
        self._thread.join(timeout=timeout)

    def _run_loop(self) -> None:
        while True:
            with self._cond:
                while not self._pending and not self._stopped:
                    self._cond.wait()
                if self._stopped:
                    return
                _, job = self._pending.popitem(last=False)
            result = self.worker.run_task(
                job.task_type,
                job.text,
                session_id=job.session_id,
                trace_id=job.trace_id,
                static_router_matched=job.static_router_matched,
            )
            if job.on_result is not None and result.get("status") == "ok" and validate_envelope(result):
                try:
                    job.on_result(result)
                except Exception:
                    pass
            with self._cond:
                self._completed_count += 1
                self._cond.notify_all()


def main() -> int:
    parser = argparse.ArgumentParser(description="Run one EVR background context-hygiene task.")
    parser.add_argument("--task", required=True, choices=sorted(ALLOWED_TASKS.keys()))
    parser.add_argument("--text", required=True)
    parser.add_argument("--session", default="default")
    parser.add_argument("--model", default=os.environ.get("EVR_BG_MODEL", "evr/evr-v3-200m-code"))
    parser.add_argument("--url", default=os.environ.get("EVR_BASE_URL", DEFAULT_BASE_URL))
    args = parser.parse_args()

    worker = BackgroundHygieneWorker(
        BackgroundWorkerConfig(model=args.model, base_url=args.url)
    )
    out = worker.run_task(args.task, args.text, session_id=args.session)
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0 if out.get("status") in ("ok", "skipped") else 1


if __name__ == "__main__":
    raise SystemExit(main())
