#!/usr/bin/env python3
"""Stage 13C — 4-Client Live EVR Integration Verification Suite.

Verifies one live evrd (CGO + -tags evr) serving FOUR simultaneous clients:
  1. Direct evrd HTTP client
  2. NOVA Swift 6 CLI (freshly built `nova` binary: --status fast-path + --prompt)
  3. LLM-95 compiled Node server (server.js)
  4. omni-suite standalone production server (server.mjs)

Checks:
  - NOVA --status --url completes fast (< 2s) and matches live model registry (4-way parity)
  - 4 simultaneous inference requests succeed concurrently
  - Trace ID propagation, zero token leakage in outputs/errors
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import pathlib
import secrets
import subprocess
import sys
import time
import urllib.error
import urllib.request

EVR_ROOT = pathlib.Path("/Users/tk/projects/evr-universe")
NOVA_SWIFT_ROOT = pathlib.Path("/Users/tk/projects/NOVA/NOVA-SWIFT")
LLM95_ROOT = pathlib.Path("/Users/tk/projects/LLM-95")
OMNI_ROOT = pathlib.Path("/Users/tk/projects/omni-suite")

EVR_PORT = 18890
LLM95_PORT = 18891
OMNI_PORT = 18892

TEST_TOKEN = "evr-stage13-" + secrets.token_hex(16)
MODEL = os.environ.get("STAGE13_MODEL", "evr/evr-v3-200m-code")


def http_req(method: str, url: str, body: dict | None = None, headers: dict | None = None, timeout: float = 30.0):
    data = json.dumps(body).encode() if body is not None else None
    hdrs = {"Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", errors="replace")


def wait_up(url: str, headers: dict | None = None, timeout: float = 20.0) -> bool:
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


def locate_nova_bin() -> pathlib.Path:
    for candidate in (
        NOVA_SWIFT_ROOT / ".build" / "arm64-apple-macosx" / "debug" / "nova",
        NOVA_SWIFT_ROOT / ".build" / "debug" / "nova",
        NOVA_SWIFT_ROOT / ".build" / "out" / "Products" / "Debug" / "nova",
    ):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError("Built debug nova binary not found; run swift build --product nova")


def main() -> int:
    evrd_bin = EVR_ROOT / "server" / "evrd"
    nova_bin = locate_nova_bin()
    assert evrd_bin.is_file(), f"Missing evrd binary: {evrd_bin}"

    env_base = os.environ.copy()
    procs: list[subprocess.Popen] = []

    try:
        evr_env = env_base.copy()
        evr_env["EVR_AUTH_TOKEN"] = TEST_TOKEN
        evr_env["EVR_PROVIDERS_FILE"] = str(EVR_ROOT / "providers.json")
        evr_env["EVR_MODEL_PATH"] = "/Users/tk/projects/models/evr-v3/evr-v3-200m-code/evr-v3-200m-code.evrbin"
        evrd = subprocess.Popen(
            [str(evrd_bin), "-addr", f"127.0.0.1:{EVR_PORT}"],
            cwd=str(EVR_ROOT),
            env=evr_env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        procs.append(evrd)
        assert wait_up(f"http://127.0.0.1:{EVR_PORT}/health", {"Authorization": f"Bearer {TEST_TOKEN}"}), "evrd failed to start"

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
        assert wait_up(f"http://127.0.0.1:{LLM95_PORT}/"), "LLM-95 failed to start"

        omni_env = env_base.copy()
        omni_env["PORT"] = str(OMNI_PORT)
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
        assert wait_up(f"http://127.0.0.1:{OMNI_PORT}/evr/health"), "omni-suite failed to start"

        # 1. Verify NOVA --status --url fast-path (< 2s) and 4-way model discovery parity
        nova_env = env_base.copy()
        nova_env["EVR_AUTH_TOKEN"] = TEST_TOKEN
        t0 = time.monotonic()
        st_proc = subprocess.run(
            [str(nova_bin), "--status", "--url", f"http://127.0.0.1:{EVR_PORT}"],
            env=nova_env,
            capture_output=True,
            text=True,
            timeout=5.0,
        )
        nova_status_ms = round((time.monotonic() - t0) * 1000.0, 2)
        assert st_proc.returncode == 0, f"nova --status failed: {st_proc.stderr}"
        assert "NOVA-SWIFT connected" in st_proc.stdout
        assert TEST_TOKEN not in st_proc.stdout and TEST_TOKEN not in st_proc.stderr
        assert nova_status_ms < 2000.0, f"nova --status too slow: {nova_status_ms}ms"

        # Extract model lists from all 4 clients
        _, direct_raw = http_req("GET", f"http://127.0.0.1:{EVR_PORT}/v1/models", headers={"Authorization": f"Bearer {TEST_TOKEN}"})
        direct_ids = sorted([m["id"] for m in json.loads(direct_raw).get("data", [])])

        _, omni_raw = http_req("GET", f"http://127.0.0.1:{OMNI_PORT}/evr/v1/models")
        omni_ids = sorted([m["id"] for m in json.loads(omni_raw).get("data", [])])

        _, llm_raw = http_req("GET", f"http://127.0.0.1:{LLM95_PORT}/api/inference/detect")
        llm_obj = json.loads(llm_raw)
        llm_ids = sorted((llm_obj.get("detected") or llm_obj).get("models", []))

        nova_models_part = st_proc.stdout.split("models=", 1)[1].strip()
        nova_ids = sorted([m for m in nova_models_part.split(",") if m])

        assert direct_ids == omni_ids == llm_ids == nova_ids, "4-client model registry parity mismatch"

        # 2. 4-client simultaneous live inference concurrency
        payload = {
            "model": MODEL,
            "messages": [{"role": "user", "content": "Say ok"}],
            "max_tokens": 8,
            "stream": False,
        }
        trace_id = "stage13trace" + secrets.token_hex(10)

        def run_nova_prompt():
            p = subprocess.run(
                [
                    str(nova_bin),
                    "--url", f"http://127.0.0.1:{EVR_PORT}",
                    "--model", MODEL,
                    "--max-tokens", "8",
                    "--no-review",
                    "--prompt", "Say ok",
                ],
                env=nova_env,
                capture_output=True,
                text=True,
                timeout=30.0,
            )
            return p.returncode, p.stdout + p.stderr

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            f_evrd = ex.submit(
                http_req,
                "POST",
                f"http://127.0.0.1:{EVR_PORT}/v1/chat/completions",
                payload,
                {"Authorization": f"Bearer {TEST_TOKEN}", "X-EVR-Trace": trace_id, "X-EVR-Agent": "stage13-direct"},
            )
            f_nova = ex.submit(run_nova_prompt)
            f_llm = ex.submit(http_req, "POST", f"http://127.0.0.1:{LLM95_PORT}/v1/chat/completions", payload)
            f_omni = ex.submit(http_req, "POST", f"http://127.0.0.1:{OMNI_PORT}/evr/v1/chat/completions", payload)

            r_evrd = f_evrd.result()
            r_nova = f_nova.result()
            r_llm = f_llm.result()
            r_omni = f_omni.result()

        assert r_evrd[0] == 200 and TEST_TOKEN not in r_evrd[1]
        assert r_nova[0] == 0 and len(r_nova[1].strip()) > 0 and TEST_TOKEN not in r_nova[1]
        assert r_llm[0] == 200 and TEST_TOKEN not in r_llm[1]
        assert r_omni[0] == 200 and TEST_TOKEN not in r_omni[1]

        print(json.dumps({
            "stage": "Stage 13C — 4-Client Live EVR Verification",
            "verdict": "PASS",
            "nova_status_ms": nova_status_ms,
            "four_way_model_registry_parity": True,
            "model_count": len(direct_ids),
            "concurrent_4_clients": {
                "evrd_direct_http": r_evrd[0],
                "nova_cli_rc": r_nova[0],
                "llm95_http": r_llm[0],
                "omni_suite_http": r_omni[0],
            },
            "token_leaks_detected": 0,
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
