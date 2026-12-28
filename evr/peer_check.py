#!/usr/bin/env python3
"""EVR Peer-Check ("Classmate Proofreader") single-turn cross-model reviewer.

Hands ONLY `{original_ask, draft, mode}` to a different warm co-resident model
in an isolated single-turn call and returns structured margin notes
(`verdict: "pass" | "revise"`, `issues: [...]`). Fails open if unavailable.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import urllib.error
import urllib.request
import uuid

DEFAULT_BASE_URL = "http://127.0.0.1:8080"
EXCLUDED_PEER_IDS = {
    "nova-claw",
    "engram-threadline",
    "evr-auto",
    "evr/evr-v3-200m-code",
}

MODE_PROMPTS: Dict[str, str] = {
    "code": (
        "You are a terse, rigorous peer code reviewer proofing a classmate's draft before submission. "
        "Hunt ONLY for real logic bugs, wrong APIs/types, off-by-one errors, missed edge cases, or security holes. "
        "Ignore formatting/style nitpicks. Respond with ONLY valid JSON:\n"
        '{"verdict":"pass"|"revise","issues":[{"severity":"high"|"med"|"low","location":"...","note":"..."}]}\n'
        "If no real issues exist, return {\"verdict\":\"pass\",\"issues\":[]}."
    ),
    "write": (
        "You are a sharp peer editor proofreading a classmate's creative writing draft before submission. "
        "Check continuity, pacing, awkward phrasing, repetition, and tone drift. "
        "Give short margin notes ONLY — NEVER rewrite the author's voice. Respond with ONLY valid JSON:\n"
        '{"verdict":"pass"|"revise","issues":[{"severity":"high"|"med"|"low","location":"...","note":"..."}]}\n'
        "If the draft reads cleanly, return {\"verdict\":\"pass\",\"issues\":[]}."
    ),
    "check": (
        "You are a careful peer reviewer fact- and logic-checking a classmate's draft before submission. "
        "Flag contradictions, unsupported claims, leaps of logic, or missing caveats. "
        "Respond with ONLY valid JSON:\n"
        '{"verdict":"pass"|"revise","issues":[{"severity":"high"|"med"|"low","location":"...","note":"..."}]}\n'
        "If solid, return {\"verdict\":\"pass\",\"issues\":[]}."
    ),
}


def _model_family(model_id: str) -> str:
    low = (model_id or "").lower()
    if "gpt-oss" in low or "gpt_oss" in low:
        return "gpt-oss"
    if "gemma" in low:
        return "gemma"
    if "qwen" in low or "evr-qwen" in low:
        return "qwen"
    if "luni" in low:
        return "luni"
    return low.split("/")[-1].split(":")[0]


def select_peer_model(
    primary_model: str,
    available_models: List[str],
    resident_models: Optional[List[str]] = None,
) -> Optional[str]:
    """Select a different-family peer model, preferring already-warm resident models."""
    primary_low = (primary_model or "").strip().lower()
    primary_fam = _model_family(primary_model)

    def _eligible(m: str) -> bool:
        m_low = m.strip().lower()
        if not m_low or m_low == primary_low:
            return False
        if m_low in EXCLUDED_PEER_IDS or m in EXCLUDED_PEER_IDS:
            return False
        return True

    warm = [m for m in (resident_models or []) if _eligible(m)]
    for m in warm:
        if _model_family(m) != primary_fam:
            return m
    if warm:
        return warm[0]

    avail = [m for m in available_models if _eligible(m)]
    for m in avail:
        if _model_family(m) != primary_fam:
            return m
    return avail[0] if avail else None


def _load_token(explicit: Optional[str] = None) -> str:
    if explicit and explicit.strip():
        return explicit.strip()
    env_tok = os.environ.get("EVR_AUTH_TOKEN", "").strip()
    if env_tok:
        return env_tok
    p = Path(os.environ.get("EVR_AUTH_TOKEN_FILE", str(Path.home() / ".evr" / "auth_token")))
    try:
        if p.is_file():
            return p.read_text(encoding="utf-8").strip()
    except OSError:
        pass
    return ""


def _default_opener(req: urllib.request.Request, timeout: float) -> Tuple[int, bytes]:
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return int(getattr(resp, "status", 200)), resp.read()
    except urllib.error.HTTPError as exc:
        body = exc.read() if exc.fp is not None else b""
        return int(exc.code), body


def _parse_review_json(raw_text: str) -> Optional[Dict[str, Any]]:
    text = (raw_text or "").strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        text = m.group(1).strip()
    elif "{" in text and "}" in text:
        text = text[text.find("{") : text.rfind("}") + 1]
    try:
        obj = json.loads(text)
    except Exception:
        return None
    if not isinstance(obj, dict):
        return None
    verdict = str(obj.get("verdict") or "").strip().lower()
    if verdict not in ("pass", "revise"):
        return None
    issues = obj.get("issues")
    if not isinstance(issues, list):
        return None
    clean_issues: List[Dict[str, str]] = []
    for item in issues[:8]:
        if not isinstance(item, dict):
            continue
        sev = str(item.get("severity") or "med").strip().lower()
        if sev not in ("high", "med", "low"):
            sev = "med"
        note = str(item.get("note") or "").strip()
        if not note:
            continue
        clean_issues.append({
            "severity": sev,
            "location": str(item.get("location") or "general").strip(),
            "note": note,
        })
    return {"verdict": verdict, "issues": clean_issues}


def discover_models(
    base_url: str,
    token: str,
    opener: Callable[[urllib.request.Request, float], Tuple[int, bytes]] = _default_opener,
) -> Tuple[List[str], List[str]]:
    """Return (available_models, warm_resident_models) from evrd or oMLX."""
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    available: List[str] = []
    resident: List[str] = []
    try:
        req = urllib.request.Request(f"{base_url.rstrip('/')}/v1/models", headers=headers, method="GET")
        status, raw = opener(req, 3.0)
        if status == 200:
            data = json.loads(raw.decode("utf-8", errors="replace"))
            available = [str(m.get("id")) for m in (data.get("data") or []) if m.get("id")]
    except Exception:
        pass
    try:
        req = urllib.request.Request(f"{base_url.rstrip('/')}/v1/stats", headers=headers, method="GET")
        status, raw = opener(req, 2.0)
        if status == 200:
            data = json.loads(raw.decode("utf-8", errors="replace"))
            res = data.get("residency") or {}
            workers = res.get("active_workers") or []
            for w in workers:
                if isinstance(w, dict) and w.get("id"):
                    resident.append(str(w["id"]))
                elif isinstance(w, str):
                    resident.append(w)
    except Exception:
        pass
    return available, resident


def run_peer_check(
    *,
    ask: str,
    draft: str,
    mode: str = "check",
    primary_model: str = "",
    peer_model: Optional[str] = None,
    base_url: str = DEFAULT_BASE_URL,
    auth_token: Optional[str] = None,
    timeout_sec: float = 15.0,
    max_tokens: int = 384,
    temperature: float = 0.15,
    http_opener: Callable[[urllib.request.Request, float], Tuple[int, bytes]] = _default_opener,
) -> Dict[str, Any]:
    started = time.monotonic()
    norm_mode = mode if mode in MODE_PROMPTS else "check"
    token = _load_token(auth_token)
    chosen_peer = (peer_model or "").strip()
    if not chosen_peer:
        avail, warm = discover_models(base_url, token, opener=http_opener)
        chosen_peer = select_peer_model(primary_model, avail, resident_models=warm) or ""
    if not chosen_peer:
        return {
            "status": "skipped",
            "reason": "no_peer_model_available",
            "mode": norm_mode,
            "peer_model": None,
            "verdict": "pass",
            "issues": [],
            "latency_ms": round((time.monotonic() - started) * 1000.0, 2),
        }

    trace_id = uuid.uuid4().hex
    user_blob = (
        f"ORIGINAL ASK:\n{ask.strip()}\n\n"
        f"DRAFT TO PROOFREAD:\n{draft.strip()}\n"
    )
    payload = {
        "model": chosen_peer,
        "messages": [
            {"role": "system", "content": MODE_PROMPTS[norm_mode]},
            {"role": "user", "content": user_blob},
        ],
        "max_tokens": max(64, min(int(max_tokens), 512)),
        "temperature": max(0.0, min(float(temperature), 0.3)),
        "stream": False,
    }
    headers = {
        "Content-Type": "application/json",
        "X-EVR-Agent": "evr-peer-check",
        "X-EVR-Session": f"peer-check-{trace_id[:12]}",
        "X-EVR-Trace": trace_id,
        "X-EVR-Cache": "bypass",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"

    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        status, raw = http_opener(req, timeout_sec)
        if status == 503:
            return {
                "status": "skipped",
                "reason": "uma_pressure",
                "mode": norm_mode,
                "peer_model": chosen_peer,
                "verdict": "pass",
                "issues": [],
                "latency_ms": round((time.monotonic() - started) * 1000.0, 2),
            }
        if status != 200:
            return {
                "status": "failed",
                "reason": f"http_{status}",
                "mode": norm_mode,
                "peer_model": chosen_peer,
                "verdict": "pass",
                "issues": [],
                "latency_ms": round((time.monotonic() - started) * 1000.0, 2),
            }
        body = json.loads(raw.decode("utf-8", errors="replace"))
        content = str((((body.get("choices") or [{}])[0]).get("message") or {}).get("content") or "")
        parsed = _parse_review_json(content)
        if parsed is None:
            return {
                "status": "failed",
                "reason": "invalid_schema",
                "mode": norm_mode,
                "peer_model": chosen_peer,
                "verdict": "pass",
                "issues": [],
                "latency_ms": round((time.monotonic() - started) * 1000.0, 2),
            }
        return {
            "status": "ok",
            "reason": None,
            "mode": norm_mode,
            "peer_model": chosen_peer,
            "verdict": parsed["verdict"],
            "issues": parsed["issues"],
            "latency_ms": round((time.monotonic() - started) * 1000.0, 2),
        }
    except Exception as exc:
        return {
            "status": "failed",
            "reason": f"transport_error: {exc}",
            "mode": norm_mode,
            "peer_model": chosen_peer,
            "verdict": "pass",
            "issues": [],
            "latency_ms": round((time.monotonic() - started) * 1000.0, 2),
        }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a single-turn classmate proofread via a second warm EVR model.")
    parser.add_argument("--mode", choices=("code", "write", "check"), default="check")
    parser.add_argument("--ask", required=True, help="Original user request")
    parser.add_argument("--draft", default=None, help="Draft text to proofread")
    parser.add_argument("--draft-file", default=None, help="Path to a file containing the draft")
    parser.add_argument("--primary", default="", help="Primary model ID (so peer_check picks a different family)")
    parser.add_argument("--peer", default=None, help="Explicit peer model ID override")
    parser.add_argument("--url", default=os.environ.get("EVR_BASE_URL", DEFAULT_BASE_URL))
    parser.add_argument("--timeout", type=float, default=15.0)
    args = parser.parse_args()

    draft_text = args.draft
    if draft_text is None and args.draft_file:
        draft_text = Path(args.draft_file).read_text(encoding="utf-8")
    if not draft_text:
        draft_text = sys.stdin.read()

    result = run_peer_check(
        ask=args.ask,
        draft=draft_text,
        mode=args.mode,
        primary_model=args.primary,
        peer_model=args.peer,
        base_url=args.url,
        timeout_sec=args.timeout,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
