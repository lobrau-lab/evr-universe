#!/usr/bin/env python3
"""Apache-2.0 out-of-process JSON-lines IPC client for the C++20 OpenNN micro-router sidecar."""
from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_SIDECAR_BIN = Path("/Users/tk/projects/opennn/tools/evr_micro_router/evr-opennn-router")


@dataclass(frozen=True)
class MicroRouteDecision:
    oom_risk: float
    escalation_score: float
    route_tier: str
    allow_load: bool
    latency_us: int
    backend: str


def predict_telemetry_route(
    *,
    uma_used_mb: float,
    uma_budget_mb: float = 26752.0,
    swap_mb: float = 0.0,
    prompt_tokens: int = 256,
    recent_ttft_ms: float = 150.0,
    sidecar_bin: Path | str = DEFAULT_SIDECAR_BIN,
) -> MicroRouteDecision:
    bin_path = Path(sidecar_bin)
    payload: dict[str, Any] = {
        "uma_used_mb": uma_used_mb,
        "uma_budget_mb": uma_budget_mb,
        "swap_mb": swap_mb,
        "prompt_tokens": prompt_tokens,
        "recent_ttft_ms": recent_ttft_ms,
    }
    if bin_path.is_file():
        res = subprocess.run(
            [str(bin_path)],
            input=json.dumps(payload) + "\n",
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        data = json.loads(res.stdout.strip())
        return MicroRouteDecision(
            oom_risk=float(data["oom_risk"]),
            escalation_score=float(data["escalation_score"]),
            route_tier=str(data["route_tier"]),
            allow_load=bool(data["allow_load"]),
            latency_us=int(data["latency_us"]),
            backend="opennn_cpp20_sidecar",
        )

    # Graceful deterministic fallback when sidecar binary is not compiled.
    ratio = uma_used_mb / max(1.0, uma_budget_mb)
    allow = ratio < 0.90 and swap_mb < 1945.6
    tier = "P0" if prompt_tokens <= 64 else ("P2" if prompt_tokens >= 8192 else "P1")
    return MicroRouteDecision(
        oom_risk=round(min(1.0, ratio), 4),
        escalation_score=0.5,
        route_tier=tier,
        allow_load=allow,
        latency_us=0,
        backend="python_fallback",
    )
