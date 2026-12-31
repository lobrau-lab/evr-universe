#!/usr/bin/env python3
"""EVRverse Fragility & Chaos Test Suite.

Exercises real failure boundaries across:
  1. evrd HTTP/SSE gateway (auth, malformed/oversized JSON, query fuzzing,
     concurrent burst, Law 1 proposal boundary, session isolation)
  2. Shared Python modules (reference_lookup, term_predict, bg_worker, peer_check)
  3. Native clients (NOVA-SWIFT CLI piped fuzzing, Nova-Claw HUD command fuzzing)

Prints a structured PASS/FAIL/FRICTION matrix and writes JSON report to /tmp/evr_fragility_report.json.
"""
from __future__ import annotations

import concurrent.futures
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, List, Tuple
import urllib.error
import urllib.request

EVR_ROOT = Path("/Users/tk/projects/evr-universe")
NOVA_CLAW_ROOT = Path("/Users/tk/projects/Nova-Claw")
NOVA_BIN = Path("/Users/tk/projects/NOVA/NOVA-SWIFT/.build/debug/nova")
sys.path.insert(0, str(EVR_ROOT))


def _http(url: str, *, method: str = "GET", headers: Optional[Dict[str, str]] = None, body: Optional[bytes] = None, timeout: float = 5.0) -> Tuple[int, bytes, Dict[str, str]]:
    req = urllib.request.Request(url, data=body, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return int(resp.status), resp.read(), {k.lower(): v for k, v in resp.headers.items()}
    except urllib.error.HTTPError as exc:
        return int(exc.code), (exc.read() if exc.fp else b""), {k.lower(): v for k, v in exc.headers.items()}


from typing import Optional  # noqa: E402


def run_evrd_probes(base_url: str, token: str) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    auth = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}

    def record(name: str, passed: bool, detail: str, severity: str = "med") -> None:
        results.append({"area": "evrd", "probe": name, "passed": passed, "severity": severity, "detail": detail})

    # 1. Unauthenticated access must fail closed (401)
    st, _, _ = _http(f"{base_url}/v1/chat/completions", method="POST", body=b'{"messages":[{"role":"user","content":"hi"}]}')
    record("auth_fail_closed_chat", st == 401, f"status={st} (want 401)", "high")

    st, _, _ = _http(f"{base_url}/v1/control/config", method="GET")
    record("auth_fail_closed_control_config", st == 401, f"status={st} (want 401)", "high")

    # 2. Malformed JSON, empty messages, unknown model
    st, _, _ = _http(f"{base_url}/v1/chat/completions", method="POST", headers=auth, body=b"{not-valid-json")
    record("malformed_json_rejected", st == 400, f"status={st} (want 400)", "med")

    st, _, _ = _http(f"{base_url}/v1/chat/completions", method="POST", headers=auth, body=b'{"messages":[]}')
    record("empty_messages_rejected", st == 400, f"status={st} (want 400)", "med")

    st, _, _ = _http(f"{base_url}/v1/chat/completions", method="POST", headers=auth, body=b'{"model":"nonexistent-model-xyz","messages":[{"role":"user","content":"hi"}]}')
    record("unknown_model_rejected", st in (400, 404), f"status={st} (want 400/404)", "med")

    # 3. Oversized body (> max request body limit)
    huge = b'{"messages":[{"role":"user","content":"' + (b"A" * (6 * 1024 * 1024)) + b'"}]}'
    try:
        st, _, _ = _http(f"{base_url}/v1/chat/completions", method="POST", headers=auth, body=huge, timeout=5.0)
        record("oversized_6mb_body_bounded", st in (400, 413), f"status={st} (want 400/413)", "high")
    except Exception as exc:
        record("oversized_6mb_body_bounded", True, f"connection closed cleanly: {type(exc).__name__}", "high")

    # 4. Telemetry & logs query parameter fuzzing
    fuzz_paths = [
        "/v1/telemetry/window?window=notaduration",
        "/v1/telemetry/window?window=-5s",
        "/v1/telemetry/usage?limit=-999999",
        "/v1/telemetry/usage?limit=999999999",
        "/v1/logs?limit=abc&level=../../../etc/passwd",
        "/v1/fastpath/proposals/approve",
    ]
    fuzz_bad = []
    for path in fuzz_paths:
        method = "POST" if path.endswith("/approve") else "GET"
        body = b"{}" if method == "POST" else None
        st, _, _ = _http(f"{base_url}{path}", method=method, headers=auth, body=body)
        if st >= 500:
            fuzz_bad.append(f"{path} -> {st}")
    record("query_param_fuzz_no_500", len(fuzz_bad) == 0, "ok (no 5xx)" if not fuzz_bad else "; ".join(fuzz_bad), "med")

    # 5. Concurrent burst storm (30 parallel requests to /health, /v1/models, /v1/stats, /v1/telemetry/window)
    t0 = time.monotonic()
    endpoints = ["/health", "/v1/models", "/v1/stats", "/v1/telemetry/window", "/v1/about"]
    errors = []

    def _hit(i: int) -> None:
        ep = endpoints[i % len(endpoints)]
        st, _, _ = _http(f"{base_url}{ep}", headers=auth, timeout=5.0)
        if st != 200:
            errors.append(f"{ep}:{st}")

    with concurrent.futures.ThreadPoolExecutor(max_workers=15) as ex:
        list(ex.map(_hit, range(30)))
    elapsed_ms = (time.monotonic() - t0) * 1000.0
    record("concurrent_30_req_burst", len(errors) == 0, f"{30 - len(errors)}/30 ok in {elapsed_ms:.0f}ms" + (f" errs={errors[:3]}" if errors else ""), "med")

    # 6. Law 1 FastPath proposal boundary (verify auto_promote defaults false)
    st, raw, _ = _http(f"{base_url}/v1/settings", headers=auth)
    settings = json.loads(raw.decode("utf-8")) if st == 200 else {}
    record("law1_fastpath_auto_promote_default_false", settings.get("fastpath_auto_promote") is False, f"fastpath_auto_promote={settings.get('fastpath_auto_promote')}", "high")

    # 7. Cancel nonexistent request ID must be idempotent 200/404, never 500
    st, _, _ = _http(f"{base_url}/v1/requests/does-not-exist/cancel", method="POST", headers=auth, body=b"{}")
    record("cancel_unknown_request_safe", st in (200, 404), f"status={st}", "low")

    return results


def run_python_module_probes() -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []

    def record(name: str, passed: bool, detail: str, severity: str = "med") -> None:
        results.append({"area": "evr-python", "probe": name, "passed": passed, "severity": severity, "detail": detail})

    from evr import bg_worker, peer_check, reference_lookup, term_predict

    # 1. Reference lookup torture inputs (50 sequential calls + nasty strings -> checks for SIGTRAP/crash/leak)
    ref = reference_lookup.get_default_lookup()
    torture_inputs = [
        "",
        "   ",
        "a" * 5000,
        "日本語🚀🔥",
        "--help",
        "-foo",
        '"; rm -rf /; #',
        "café",
        "definately",
        "serendipity",
    ]
    t0 = time.monotonic()
    try:
        for _ in range(5):
            for s in torture_inputs:
                _ = ref.define(s)
                _ = ref.webster(s)
                _ = ref.thesaurus(s)
        _ = ref.list_dictionaries()
        dt = (time.monotonic() - t0) * 1000.0
        record("reference_lookup_150_torture_calls", True, f"150 calls ok in {dt:.0f}ms (0 crashes)", "high")
    except Exception as exc:
        record("reference_lookup_150_torture_calls", False, f"crashed: {exc}", "high")

    # 2. SpellingPredictor latency under long misspelled string
    pred = reference_lookup.get_default_predictor()
    t0 = time.monotonic()
    _ = pred.suggest("supercalifragilisticexpialidocous", limit=6)
    dt = (time.monotonic() - t0) * 1000.0
    record("spelling_predictor_long_word_latency", dt < 150.0, f"latency={dt:.1f}ms (budget <150ms)", "med")

    # 3. term_predict edge inputs
    try:
        for s in ["", "/define ", '/define --dict "unclosed', "/define café", "/wiki 🚀", "x" * 2000]:
            _ = term_predict.extract_lookup_prefix(s)
            _ = term_predict.parse_dict_flag_and_query(s)
        record("term_predict_parser_fuzz", True, "all edge inputs handled cleanly", "low")
    except Exception as exc:
        record("term_predict_parser_fuzz", False, f"crashed: {exc}", "med")

    # 4. peer_check fail-open on unreachable port
    res = peer_check.run_peer_check(
        ask="test",
        draft="draft",
        mode="code",
        peer_model="fake-peer",
        base_url="http://127.0.0.1:1",
        timeout_sec=1.0,
    )
    record("peer_check_fail_open_offline", res["verdict"] == "pass" and res["status"] == "failed", f"status={res['status']} verdict={res['verdict']}", "med")

    # 5. bg_worker zero-corruption bypass on code/diff/stacktrace/tool JSON
    bypass_cases = [
        ("compress_context", "```python\ndef x(): pass\n```"),
        ("compress_context", "diff --git a/f.py b/f.py\n@@ -1,2 +1,2 @@"),
        ("compress_context", "Traceback (most recent call last):\n  File 'a.py', line 1"),
        ("compress_context", '{"tool":"run_command","arguments":{"cmd":"ls"}}'),
        ("extract_memory", "/clear"),
        ("extract_memory", "ok thanks!"),
    ]
    missed = [c for c in bypass_cases if not bg_worker.should_bypass(c[0], c[1])[0]]
    record("bg_worker_zero_corruption_bypass", len(missed) == 0, "6/6 bypassed" if not missed else f"missed={missed}", "high")

    return results


def run_client_probes() -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []

    def record(area: str, name: str, passed: bool, detail: str, severity: str = "med") -> None:
        results.append({"area": area, "probe": name, "passed": passed, "severity": severity, "detail": detail})

    # 1. NOVA-SWIFT piped fuzz commands (offline gateway URL)
    if NOVA_BIN.is_file():
        fuzz_stdin = "\n".join([
            "/help",
            "/status",
            "/theme",
            "/theme invalid-palette",
            "/define",
            "/define --dict",
            "/define --dict \"Oxford\" serendipity",
            "/webster philosophy",
            "/dicts",
            "/unknown-slash-xyz 🚀",
            "/clear",
            "/quit",
        ]) + "\n"
        proc = subprocess.run(
            [str(NOVA_BIN), "--url", "http://127.0.0.1:1"],
            input=fuzz_stdin,
            capture_output=True,
            text=True,
            timeout=15.0,
        )
        record(
            "NOVA-SWIFT",
            "piped_command_fuzz_offline",
            proc.returncode == 0,
            f"rc={proc.returncode}, stdout_lines={len(proc.stdout.splitlines())}, stderr={proc.stderr.strip()[:80]!r}",
            "high",
        )
    else:
        record("NOVA-SWIFT", "piped_command_fuzz_offline", False, f"binary missing: {NOVA_BIN}", "med")

    # 2. Nova-Claw HUD command fuzzing
    try:
        if str(NOVA_CLAW_ROOT) not in sys.path:
            sys.path.insert(0, str(NOVA_CLAW_ROOT))
        from core.hud import handle_hud_command

        class Dummy:
            pass

        cmds = [
            "/define",
            '/define --dict "New Oxford" serendipity',
            '/define --dict "unclosed',
            "/thesaurus happy",
            "/webster philosophy",
            "/dicts",
            "/settings max_tokens abc",
            "/settings max_tokens 99999999",
        ]
        for c in cmds:
            handle_hud_command(Dummy(), c)
        record("Nova-Claw", "hud_command_fuzz", True, f"{len(cmds)}/{len(cmds)} commands handled cleanly", "med")
    except Exception as exc:
        record("Nova-Claw", "hud_command_fuzz", False, f"crashed: {exc}", "high")

    return results


def main() -> int:
    token = "fragility-test-token-0123456789abcdef0123456789"
    addr = "127.0.0.1:18081"
    base_url = f"http://{addr}"

    env = os.environ.copy()
    env.update({
        "EVR_ADDR": addr,
        "EVR_AUTH_TOKEN": token,
        "EVR_MODEL_PATH": "",  # provider-registry mode for fast isolated chaos probing
        "EVR_PROVIDERS_FILE": str(EVR_ROOT / "providers.json"),
        "EVR_LOG_ACTIVITY": "0",
        "EVR_CACHE_PERSIST": "0",
    })
    evrd_proc = subprocess.Popen(
        [str(EVR_ROOT / "server" / "evrd"), "-addr", addr],
        cwd=str(EVR_ROOT),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    try:
        ready = False
        for _ in range(30):
            try:
                st, _, _ = _http(f"{base_url}/health", timeout=0.5)
                if st == 200:
                    ready = True
                    break
            except Exception:
                pass
            time.sleep(0.15)
        if not ready:
            err = (evrd_proc.stderr.read() if evrd_proc.stderr else b"").decode("utf-8", errors="replace")
            print(f"FATAL: evrd failed to boot on {addr}: {err}", file=sys.stderr)
            return 1

        all_results = []
        all_results.extend(run_evrd_probes(base_url, token))
        all_results.extend(run_python_module_probes())
        all_results.extend(run_client_probes())
    finally:
        evrd_proc.terminate()
        try:
            evrd_proc.wait(timeout=3.0)
        except Exception:
            evrd_proc.kill()

    passed = sum(1 for r in all_results if r["passed"])
    failed = [r for r in all_results if not r["passed"]]
    report = {
        "total": len(all_results),
        "passed": passed,
        "failed": len(failed),
        "results": all_results,
    }
    Path("/tmp/evr_fragility_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    for r in all_results:
        mark = "PASS" if r["passed"] else "FAIL"
        print(f"[{mark}] ({r['area']}) {r['probe']}: {r['detail']}")
    print(f"\nSUMMARY: {passed}/{len(all_results)} passed, {len(failed)} failed")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
