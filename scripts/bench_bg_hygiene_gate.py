#!/usr/bin/env python3
"""Step 2 Go/No-Go Benchmark Gate for EVR Background Context-Hygiene Worker (v0.1).

Compares 20 multi-turn foreground chats with the background worker OFF vs. ON
against a live `evrd` instance and evaluates the three contract gates:
  1. Foreground TTFT & ITL regression < 5%
  2. UMA evictions == 0
  3. Background schema-valid rate >= 95% (among completed non-preempted/non-skipped jobs)
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
import urllib.request
import uuid

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from evr.bg_worker import (  # noqa: E402
    BackgroundHygieneScheduler,
    BackgroundHygieneWorker,
    BackgroundWorkerConfig,
    validate_envelope,
)

PROMPTS_20 = [
    "We are designing a local assistant for macOS Apple Silicon. Summarize the core benefit of unified memory in two short sentences.",
    "Remember that our team prefers Apache 2.0 licensing and zero third-party Go dependencies.",
    "What are two practical risks of running two models simultaneously on a single GPU?",
    "Keep in mind we want background tasks to never block foreground replies.",
    "How should a background memory extractor handle trivial acknowledgements?",
    "We decided to cap background worker timeouts at eight seconds and temperature at zero point one.",
    "Why is a separate session header helpful for isolating background prompt caches?",
    "List two reasons to validate JSON outputs strictly before writing to long-term memory.",
    "Note that our next milestone is measuring latency regression across twenty turns.",
    "What should happen if the memory budget cannot admit a background helper without evicting the main model?",
    "Explain in two sentences why source code and diffs should bypass prose summarization.",
    "Remember our target schema validation rate is at least ninety five percent.",
    "How does single-flight queueing prevent background backlog during rapid typing?",
    "Give two short tips for keeping multi-turn chat prompts concise without losing key decisions.",
    "Note that telemetry events must remain metadata-only with no raw prompt text.",
    "Why is foreground preemption important when unified memory bandwidth is shared?",
    "Suggest one simple way to tell if a background helper is actually helping users.",
    "Remember we want idle helper workers to unload after five minutes of inactivity.",
    "What is the main difference between a co-resident helper model and speculative decoding?",
    "Summarize our main architectural decisions from this conversation in three short bullet points.",
]


def _load_token(explicit: Optional[str]) -> str:
    if explicit:
        return explicit.strip()
    env_tok = os.environ.get("EVR_AUTH_TOKEN", "").strip()
    if env_tok:
        return env_tok
    p = Path.home() / ".evr" / "auth_token"
    return p.read_text(encoding="utf-8").strip() if p.is_file() else ""


def _get_stats(base_url: str, token: str) -> Dict[str, Any]:
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/stats",
        headers={"Authorization": f"Bearer {token}"} if token else {},
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=5.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _stream_foreground_turn(
    base_url: str,
    token: str,
    model: str,
    session_id: str,
    messages: List[Dict[str, str]],
    max_tokens: int = 96,
) -> Dict[str, Any]:
    trace_id = uuid.uuid4().hex
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.2,
        "stream": True,
    }
    headers = {
        "Content-Type": "application/json",
        "X-EVR-Session": session_id,
        "X-EVR-Agent": "bench-fg",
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
    t0 = time.monotonic()
    first_tok_t: Optional[float] = None
    last_tok_t: Optional[float] = None
    chunk_count = 0
    pieces: List[str] = []

    with urllib.request.urlopen(req, timeout=120.0) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                evt = json.loads(data_str)
            except Exception:
                continue
            delta = (((evt.get("choices") or [{}])[0]).get("delta") or {}).get("content") or ""
            if delta:
                now = time.monotonic()
                if first_tok_t is None:
                    first_tok_t = now
                last_tok_t = now
                chunk_count += 1
                pieces.append(delta)

    t_end = time.monotonic()
    ttft_ms = ((first_tok_t or t_end) - t0) * 1000.0
    if first_tok_t is not None and last_tok_t is not None and chunk_count > 1:
        itl_ms = ((last_tok_t - first_tok_t) * 1000.0) / (chunk_count - 1)
    else:
        itl_ms = 0.0
    return {
        "trace_id": trace_id,
        "text": "".join(pieces).strip(),
        "ttft_ms": ttft_ms,
        "itl_ms": itl_ms,
        "total_ms": (t_end - t0) * 1000.0,
        "chunks": chunk_count,
    }


def _run_arm(
    *,
    name: str,
    base_url: str,
    token: str,
    fg_model: str,
    bg_model: Optional[str],
    turns: int,
    pause_sec: float,
    max_tokens: int,
) -> Dict[str, Any]:
    session_id = f"bench-{name}-{uuid.uuid4().hex[:8]}"
    sys_msg = {
        "role": "system",
        "content": "You are a concise technical assistant. Answer clearly in 2-3 short sentences.",
    }
    history: List[Dict[str, str]] = [sys_msg]

    # Warm up foreground model once so cold load doesn't skew turn 1.
    _stream_foreground_turn(
        base_url,
        token,
        fg_model,
        f"warmup-{session_id}",
        [sys_msg, {"role": "user", "content": "Reply with OK."}],
        max_tokens=8,
    )

    bg_results: List[Dict[str, Any]] = []
    bg_lock = threading.Lock()
    sched: Optional[BackgroundHygieneScheduler] = None

    if bg_model:
        worker = BackgroundHygieneWorker(
            BackgroundWorkerConfig(
                model=bg_model,
                base_url=base_url,
                auth_token=token,
                timeout_sec=8.0,
                temperature=0.05,
                emit_telemetry=True,
            )
        )
        # Warm up background model once so both models are co-resident.
        worker.run_task(
            "classify_intent",
            "Can you help me organize my project notes?",
            session_id=f"warmup-{session_id}",
        )
        # Wrap worker.run_task to record every envelope outcome (ok/failed/preempted/skipped).
        orig_run = worker.run_task

        def _tracked_run(*a, **kw):
            env = orig_run(*a, **kw)
            with bg_lock:
                bg_results.append(env)
            return env

        worker.run_task = _tracked_run  # type: ignore[method-assign]
        sched = BackgroundHygieneScheduler(worker)

    stats_before = _get_stats(base_url, token)
    evictions_before = int((stats_before.get("residency") or {}).get("evictions") or 0)

    turn_metrics: List[Dict[str, Any]] = []
    try:
        for i in range(turns):
            prompt = PROMPTS_20[i % len(PROMPTS_20)]
            req_msgs = history[-11:] if len(history) > 11 else list(history)
            if req_msgs[0]["role"] != "system":
                req_msgs = [sys_msg] + req_msgs
            req_msgs.append({"role": "user", "content": prompt})

            res = _stream_foreground_turn(
                base_url, token, fg_model, session_id, req_msgs, max_tokens=max_tokens
            )
            turn_metrics.append({
                "turn": i + 1,
                "ttft_ms": round(res["ttft_ms"], 2),
                "itl_ms": round(res["itl_ms"], 2),
                "total_ms": round(res["total_ms"], 2),
                "chunks": res["chunks"],
            })
            history.append({"role": "user", "content": prompt})
            history.append({"role": "assistant", "content": res["text"] or "Understood."})

            if sched is not None:
                turn_blob = f"User: {prompt}\nAssistant: {res['text'] or 'Understood.'}"
                sched.submit(
                    "extract_memory",
                    turn_blob,
                    session_id=session_id,
                    trace_id=res["trace_id"],
                )
                if len(history) >= 9:
                    older = history[1:-4]
                    prose = "\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in older[-4:])
                    sched.submit(
                        "compress_context",
                        prose,
                        session_id=session_id,
                        trace_id=res["trace_id"],
                    )
            if pause_sec > 0:
                time.sleep(pause_sec)

        if sched is not None:
            sched.wait_idle(timeout=15.0)
            # Wait briefly for any in-flight last job to finish.
            time.sleep(0.5)
    finally:
        if sched is not None:
            sched.close()

    stats_after = _get_stats(base_url, token)
    evictions_after = int((stats_after.get("residency") or {}).get("evictions") or 0)
    used_mb_after = int((stats_after.get("residency") or {}).get("used_mb") or 0)

    ttfts = [m["ttft_ms"] for m in turn_metrics]
    itls = [m["itl_ms"] for m in turn_metrics if m["itl_ms"] > 0]

    with bg_lock:
        bg_snapshot = list(bg_results)
    bg_ok = sum(1 for e in bg_snapshot if e.get("status") == "ok" and validate_envelope(e))
    bg_failed = sum(1 for e in bg_snapshot if e.get("status") == "failed")
    bg_preempted = sum(1 for e in bg_snapshot if e.get("status") == "preempted")
    bg_skipped = sum(1 for e in bg_snapshot if e.get("status") == "skipped")
    bg_evaluated = bg_ok + bg_failed
    schema_valid_rate = (bg_ok / bg_evaluated) if bg_evaluated > 0 else 1.0

    return {
        "arm": name,
        "turns": turns,
        "median_ttft_ms": round(statistics.median(ttfts), 2) if ttfts else 0.0,
        "mean_ttft_ms": round(statistics.mean(ttfts), 2) if ttfts else 0.0,
        "median_itl_ms": round(statistics.median(itls), 2) if itls else 0.0,
        "mean_itl_ms": round(statistics.mean(itls), 2) if itls else 0.0,
        "uma_evictions": max(0, evictions_after - evictions_before),
        "residency_used_mb": used_mb_after,
        "bg_jobs": {
            "total": len(bg_snapshot),
            "ok": bg_ok,
            "failed": bg_failed,
            "preempted": bg_preempted,
            "skipped": bg_skipped,
            "schema_valid_rate": round(schema_valid_rate, 4),
        },
        "per_turn": turn_metrics,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Step 2 20-turn off-vs-on benchmark gate.")
    parser.add_argument("--url", default="http://127.0.0.1:18080")
    parser.add_argument("--fg-model", default="Qwen/Qwen2.5-Coder-7B-Instruct-mlx-4bit")
    parser.add_argument("--bg-model", default="evr-qwen")
    parser.add_argument("--turns", type=int, default=20)
    parser.add_argument("--pause-sec", type=float, default=0.8)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--token", default=None)
    parser.add_argument("--out", default="/tmp/evr_bg_hygiene_gate_report.json")
    args = parser.parse_args()

    token = _load_token(args.token)
    print(f"[bench] Running Arm A (OFF): fg={args.fg_model} turns={args.turns} url={args.url}", flush=True)
    arm_off = _run_arm(
        name="off",
        base_url=args.url,
        token=token,
        fg_model=args.fg_model,
        bg_model=None,
        turns=args.turns,
        pause_sec=args.pause_sec,
        max_tokens=args.max_tokens,
    )
    print(f"[bench] Arm A done: median_ttft={arm_off['median_ttft_ms']}ms median_itl={arm_off['median_itl_ms']}ms evictions={arm_off['uma_evictions']}", flush=True)

    print(f"[bench] Running Arm B (ON):  fg={args.fg_model} bg={args.bg_model} turns={args.turns}", flush=True)
    arm_on = _run_arm(
        name="on",
        base_url=args.url,
        token=token,
        fg_model=args.fg_model,
        bg_model=args.bg_model,
        turns=args.turns,
        pause_sec=args.pause_sec,
        max_tokens=args.max_tokens,
    )
    print(f"[bench] Arm B done: median_ttft={arm_on['median_ttft_ms']}ms median_itl={arm_on['median_itl_ms']}ms evictions={arm_on['uma_evictions']} bg={arm_on['bg_jobs']}", flush=True)

    ttft_reg_pct = (
        ((arm_on["median_ttft_ms"] - arm_off["median_ttft_ms"]) / arm_off["median_ttft_ms"]) * 100.0
        if arm_off["median_ttft_ms"] > 0
        else 0.0
    )
    itl_reg_pct = (
        ((arm_on["median_itl_ms"] - arm_off["median_itl_ms"]) / arm_off["median_itl_ms"]) * 100.0
        if arm_off["median_itl_ms"] > 0
        else 0.0
    )
    evictions = arm_on["uma_evictions"]
    schema_rate = arm_on["bg_jobs"]["schema_valid_rate"]

    gate_ttft = ttft_reg_pct < 5.0
    gate_itl = itl_reg_pct < 5.0
    gate_evictions = evictions == 0
    gate_schema = schema_rate >= 0.95
    verdict = "GO" if (gate_ttft and gate_itl and gate_evictions and gate_schema) else "NO-GO"

    report = {
        "verdict": verdict,
        "fg_model": args.fg_model,
        "bg_model": args.bg_model,
        "turns": args.turns,
        "gates": {
            "ttft_regression_pct": round(ttft_reg_pct, 2),
            "ttft_pass": gate_ttft,
            "itl_regression_pct": round(itl_reg_pct, 2),
            "itl_pass": gate_itl,
            "uma_evictions": evictions,
            "evictions_pass": gate_evictions,
            "schema_valid_rate": schema_rate,
            "schema_pass": gate_schema,
        },
        "arm_off": arm_off,
        "arm_on": arm_on,
    }
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k in ("verdict", "gates")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
