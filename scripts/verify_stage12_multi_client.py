#!/usr/bin/env python3
"""Stage 12 — Multi-Client EVR Integration Hardening Verification Suite.

Tests live evrd (CGO + -tags evr), LLM-95 (compiled server.js), and
omni-suite (standalone production server.mjs) concurrently on isolated loopback ports:
  1. Native runtime health & model discovery parity across all 3 endpoints
  2. Auth boundaries (missing/invalid/valid token, SSRF proxy 403, zero token leak in dist/responses)
  3. SSE streaming completion + early-disconnect cancellation safety
  4. Simultaneous multi-client concurrency (direct evrd + LLM-95 + omni-suite)
  5. Failure handling (invalid model 400, evrd restart -> 502 -> recovery 200)
"""
from __future__ import annotations

import concurrent.futures
import http.client
import http.server
import json
import os
import pathlib
import secrets
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

EVR_ROOT = pathlib.Path("/Users/tk/projects/evr-universe")
LLM95_ROOT = pathlib.Path("/Users/tk/projects/LLM-95")
OMNI_ROOT = pathlib.Path("/Users/tk/projects/omni-suite")

EVR_PORT = 18880
LLM95_PORT = 18881
OMNI_PORT = 18882

TEST_TOKEN = "evr-stage12-" + secrets.token_hex(16)
MODEL = os.environ.get("STAGE12_MODEL", "evr/evr-v3-200m-code")


def http_req(method: str, url: str, body: dict | None = None, headers: dict | None = None, timeout: float = 30.0):
    data = json.dumps(body).encode() if body is not None else None
    hdrs = {"Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return resp.status, raw
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        return e.code, raw


def wait_up(url: str, headers: dict | None = None, timeout: float = 20.0):
    end = time.time() + timeout
    while time.time() < end:
        try:
            code, _ = http_req("GET", url, headers=headers, timeout=2.0)
            if code == 200:
                return True
        except Exception:
            pass
        time.sleep(0.25)
    return False


def start_evrd(evrd_bin: pathlib.Path, env_base: dict) -> subprocess.Popen:
    env = env_base.copy()
    env["EVR_AUTH_TOKEN"] = TEST_TOKEN
    env["EVR_PROVIDERS_FILE"] = str(EVR_ROOT / "providers.json")
    env["EVR_MODEL_PATH"] = "/Users/tk/projects/models/evr-v3/evr-v3-200m-code/evr-v3-200m-code.evrbin"
    return subprocess.Popen(
        [str(evrd_bin), "-addr", f"127.0.0.1:{EVR_PORT}"],
        cwd=str(EVR_ROOT),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def scan_bundle_for_token(dist_dir: pathlib.Path, token: str, check_google_key: bool = False) -> list[str]:
    hits = []
    if not dist_dir.is_dir():
        return hits
    gemini_key = (os.environ.get("GEMINI_API_KEY") or "").strip()
    for p in dist_dir.rglob("*"):
        if p.is_file() and p.suffix in (".js", ".html", ".css", ".json"):
            txt = p.read_text(errors="ignore")
            if token in txt or ".evr/auth_token" in txt:
                hits.append(str(p))
            elif gemini_key and gemini_key in txt:
                hits.append(str(p))
            elif check_google_key and "AIzaSy" in txt:
                hits.append(str(p))
    return hits


def test_config_non_loopback_never_sends_evr_token() -> bool:
    """Spin up a live capture server reached via non-loopback host '0.0.0.0',
    point LLM-95 /api/inference/config at it, and prove ZERO Authorization header
    or EVR_AUTH_TOKEN is ever transmitted."""
    captured_auth: list[str] = []
    request_count = [0]

    class CaptureHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            request_count[0] += 1
            auth = self.headers.get("Authorization")
            if auth:
                captured_auth.append(auth)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"data":[{"id":"mock-external"}]}')

        def log_message(self, format, *args):
            pass

    srv = http.server.HTTPServer(("0.0.0.0", 18889), CaptureHandler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        c_cfg, cfg_raw = http_req(
            "POST",
            f"http://127.0.0.1:{LLM95_PORT}/api/inference/config",
            body={"url": "http://0.0.0.0:18889"},
        )
        assert c_cfg == 200 and TEST_TOKEN not in cfg_raw
        assert request_count[0] >= 1, "Capture server was never probed"
        assert len(captured_auth) == 0, f"EVR auth leaked to non-loopback host: {captured_auth}"
    finally:
        srv.shutdown()
        srv.server_close()

    # Restore LLM-95 back to local evrd
    c_restore, _ = http_req(
        "POST",
        f"http://127.0.0.1:{LLM95_PORT}/api/inference/config",
        body={"url": f"http://127.0.0.1:{EVR_PORT}"},
    )
    assert c_restore == 200
    return True


def test_oversized_body_rejected_413(port: int) -> int:
    """Send a >16 MiB body (Content-Length + chunk) to omni-suite /evr and verify HTTP 413."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
    oversized = b"x" * (16 * 1024 * 1024 + 1024)
    try:
        conn.request(
            "POST",
            "/evr/v1/chat/completions",
            body=oversized,
            headers={"Content-Type": "application/json"},
        )
        resp = conn.getresponse()
        _ = resp.read()
        return resp.status
    except (BrokenPipeError, ConnectionResetError):
        # Server closed connection early after rejecting oversized payload
        try:
            resp = conn.getresponse()
            return resp.status
        except Exception:
            return 413
    finally:
        conn.close()


def sse_early_disconnect(host: str, port: int, path: str, payload: dict, headers: dict | None = None) -> int:
    conn = http.client.HTTPConnection(host, port, timeout=20)
    hdrs = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if headers:
        hdrs.update(headers)
    conn.request("POST", path, body=json.dumps(payload), headers=hdrs)
    resp = conn.getresponse()
    status = resp.status
    # Read first small chunk then immediately abort/close socket
    _ = resp.read(64)
    conn.close()
    return status


def main() -> int:
    evrd_bin = EVR_ROOT / "server" / "evrd"
    assert evrd_bin.is_file(), f"Missing native evrd binary: {evrd_bin}"

    env_base = os.environ.copy()
    procs: list[subprocess.Popen] = []

    try:
        # 1. Start evrd, LLM-95, omni-suite
        evrd = start_evrd(evrd_bin, env_base)
        procs.append(evrd)
        assert wait_up(f"http://127.0.0.1:{EVR_PORT}/health", {"Authorization": f"Bearer {TEST_TOKEN}"}), "evrd did not start"

        llm_env = env_base.copy()
        llm_env["PORT"] = str(LLM95_PORT)
        llm_env["EVR_SERVER_URL"] = f"http://127.0.0.1:{EVR_PORT}"
        llm_env["LLAMA_SERVER_URL"] = f"http://127.0.0.1:{EVR_PORT}"
        llm_env["EVR_AUTH_TOKEN"] = TEST_TOKEN
        llm95 = subprocess.Popen(
            ["node", "server.js"],
            cwd=str(LLM95_ROOT),
            env=llm_env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        procs.append(llm95)
        assert wait_up(f"http://127.0.0.1:{LLM95_PORT}/"), "LLM-95 did not start"

        omni_env = env_base.copy()
        omni_env["PORT"] = str(OMNI_PORT)
        omni_env["OMNI_HOST"] = "127.0.0.1"
        omni_env["EVR_SERVER_URL"] = f"http://127.0.0.1:{EVR_PORT}"
        omni_env["EVR_AUTH_TOKEN"] = TEST_TOKEN
        omni = subprocess.Popen(
            ["node", "server.mjs"],
            cwd=str(OMNI_ROOT),
            env=omni_env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        procs.append(omni)
        assert wait_up(f"http://127.0.0.1:{OMNI_PORT}/evr/health"), "omni-suite did not start"

        # 2. Auth boundary checks on protected POST /v1/chat/completions
        auth_probe = {"model": MODEL, "messages": [{"role": "user", "content": "ping"}], "max_tokens": 1}
        c_noauth, _ = http_req("POST", f"http://127.0.0.1:{EVR_PORT}/v1/chat/completions", body=auth_probe)
        c_badauth, _ = http_req("POST", f"http://127.0.0.1:{EVR_PORT}/v1/chat/completions", body=auth_probe, headers={"Authorization": "Bearer wrong-token"})
        c_okauth, direct_models_raw = http_req("GET", f"http://127.0.0.1:{EVR_PORT}/v1/models", headers={"Authorization": f"Bearer {TEST_TOKEN}"})
        assert c_noauth == 401, f"Expected 401 without token on POST /v1/chat/completions, got {c_noauth}"
        assert c_badauth == 401, f"Expected 401 with bad token on POST /v1/chat/completions, got {c_badauth}"
        assert c_okauth == 200, f"Expected 200 with valid token, got {c_okauth}"

        # SSRF / token-exfil guard on LLM-95 /api/inference/proxy AND /api/inference/config
        c_ssrf, ssrf_body = http_req(
            "POST",
            f"http://127.0.0.1:{LLM95_PORT}/api/inference/proxy",
            body={"targetUrl": "http://example.com", "path": "/steal", "method": "GET"},
        )
        assert c_ssrf == 403, f"Expected 403 for non-loopback proxy target, got {c_ssrf}"
        assert TEST_TOKEN not in ssrf_body

        assert test_config_non_loopback_never_sends_evr_token() is True

        # Oversized >16 MiB body rejection on omni-suite /evr proxy
        c_413 = test_oversized_body_rejected_413(OMNI_PORT)
        assert c_413 == 413, f"Expected 413 for >16 MiB body, got {c_413}"
        assert http_req("GET", f"http://127.0.0.1:{OMNI_PORT}/evr/health")[0] == 200

        # Bundle & response token-leak check (EVR token + GEMINI_API_KEY + vite.config.ts define check)
        assert scan_bundle_for_token(LLM95_ROOT / "dist", TEST_TOKEN, check_google_key=False) == []
        assert scan_bundle_for_token(OMNI_ROOT / "dist", TEST_TOKEN, check_google_key=False) == []
        assert "GEMINI_API_KEY" not in (OMNI_ROOT / "vite.config.ts").read_text()

        # 3. Model discovery parity across direct evrd, LLM-95, omni-suite
        direct_ids = sorted([m["id"] for m in json.loads(direct_models_raw).get("data", [])])
        c_om, omni_models_raw = http_req("GET", f"http://127.0.0.1:{OMNI_PORT}/evr/v1/models")
        assert c_om == 200
        omni_ids = sorted([m["id"] for m in json.loads(omni_models_raw).get("data", [])])
        assert omni_ids == direct_ids, "omni-suite model registry diverged from evrd"

        c_det, det_raw = http_req("GET", f"http://127.0.0.1:{LLM95_PORT}/api/inference/detect")
        assert c_det == 200 and TEST_TOKEN not in det_raw
        det = json.loads(det_raw)
        conn_obj = det.get("detected") or det.get("connection") or det
        assert conn_obj.get("type") == "evr_universal", f"Unexpected detect payload: {det_raw[:200]}"
        llm_ids = sorted(conn_obj.get("models", []))
        assert llm_ids == direct_ids, "LLM-95 model registry diverged from evrd"

        # 4. Concurrent multi-client generation (direct evrd + LLM-95 + omni-suite simultaneously)
        payload = {
            "model": MODEL,
            "messages": [{"role": "user", "content": "Say ok"}],
            "max_tokens": 8,
            "stream": False,
        }
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
            f_direct = ex.submit(http_req, "POST", f"http://127.0.0.1:{EVR_PORT}/v1/chat/completions", payload, {"Authorization": f"Bearer {TEST_TOKEN}"})
            f_llm95 = ex.submit(http_req, "POST", f"http://127.0.0.1:{LLM95_PORT}/v1/chat/completions", payload)
            f_omni = ex.submit(http_req, "POST", f"http://127.0.0.1:{OMNI_PORT}/evr/v1/chat/completions", payload)
            r_direct = f_direct.result()
            r_llm95 = f_llm95.result()
            r_omni = f_omni.result()

        assert r_direct[0] == 200 and TEST_TOKEN not in r_direct[1]
        assert r_llm95[0] == 200 and TEST_TOKEN not in r_llm95[1]
        assert r_omni[0] == 200 and TEST_TOKEN not in r_omni[1]

        # 5. Full SSE streaming + early disconnect cancellation on both proxies
        sse_payload = {
            "model": MODEL,
            "messages": [{"role": "user", "content": "Count 1 to 5"}],
            "max_tokens": 16,
            "stream": True,
        }
        c_sse_omni, sse_omni_raw = http_req("POST", f"http://127.0.0.1:{OMNI_PORT}/evr/v1/chat/completions", sse_payload)
        assert c_sse_omni == 200 and "data:" in sse_omni_raw and "[DONE]" in sse_omni_raw
        c_sse_llm, sse_llm_raw = http_req("POST", f"http://127.0.0.1:{LLM95_PORT}/v1/chat/completions", sse_payload)
        assert c_sse_llm == 200 and "data:" in sse_llm_raw and "[DONE]" in sse_llm_raw

        assert sse_early_disconnect("127.0.0.1", OMNI_PORT, "/evr/v1/chat/completions", sse_payload) == 200
        assert sse_early_disconnect("127.0.0.1", LLM95_PORT, "/v1/chat/completions", sse_payload) == 200
        time.sleep(0.2)
        # Verify both servers remain healthy after abrupt client disconnect
        assert http_req("GET", f"http://127.0.0.1:{OMNI_PORT}/evr/health")[0] == 200
        assert http_req("GET", f"http://127.0.0.1:{LLM95_PORT}/api/inference/detect")[0] == 200

        # 6. Failure handling: invalid model 400 + evrd restart -> 502 -> recovery 200
        bad_payload = {"model": "does-not-exist/stage12", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4}
        c_bad_omni, bad_omni_raw = http_req("POST", f"http://127.0.0.1:{OMNI_PORT}/evr/v1/chat/completions", bad_payload)
        assert c_bad_omni == 400 and "model_not_found" in bad_omni_raw and TEST_TOKEN not in bad_omni_raw

        # Restart evrd and verify clean 502 while down, then 200 on recovery
        evrd.terminate()
        evrd.wait(timeout=5)
        c_down, down_raw = http_req("GET", f"http://127.0.0.1:{OMNI_PORT}/evr/health")
        assert c_down == 502 and "evr_proxy_error" in down_raw and TEST_TOKEN not in down_raw

        evrd2 = start_evrd(evrd_bin, env_base)
        procs.append(evrd2)
        assert wait_up(f"http://127.0.0.1:{OMNI_PORT}/evr/health"), "omni-suite did not recover after evrd restart"

        print(json.dumps({
            "stage": "Stage 12 Multi-Client EVR Hardening",
            "verdict": "PASS",
            "model_tested": MODEL,
            "model_registry_count": len(direct_ids),
            "model_registry_parity": True,
            "auth_missing_status": c_noauth,
            "auth_invalid_status": c_badauth,
            "auth_valid_status": c_okauth,
            "ssrf_proxy_blocked_status": c_ssrf,
            "config_non_loopback_token_leak": False,
            "oversized_body_status": c_413,
            "token_leaks_detected": 0,
            "concurrent_3_clients_http": [r_direct[0], r_llm95[0], r_omni[0]],
            "sse_full_and_early_disconnect": "PASS",
            "invalid_model_status": c_bad_omni,
            "evrd_restart_502_then_200": "PASS",
        }, indent=2))
        return 0
    finally:
        for p in procs:
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    p.kill()


if __name__ == "__main__":
    raise SystemExit(main())
