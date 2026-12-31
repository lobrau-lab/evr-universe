"""Unit tests for Phase 3: C++20 OpenNN micro-router sidecar IPC client."""
from __future__ import annotations

import unittest

from evr.opennn_router_client import predict_telemetry_route


class OpenNNMicroRouterTests(unittest.TestCase):
    def test_cpp20_sidecar_headroom_vs_oom_pressure(self) -> None:
        safe = predict_telemetry_route(
            uma_used_mb=8000.0,
            uma_budget_mb=26752.0,
            swap_mb=0.0,
            prompt_tokens=32,
            recent_ttft_ms=80.0,
        )
        self.assertEqual(safe.backend, "opennn_cpp20_sidecar")
        self.assertTrue(safe.allow_load)
        self.assertLess(safe.oom_risk, 0.5)
        self.assertLess(safe.latency_us, 5000)

        oom = predict_telemetry_route(
            uma_used_mb=26500.0,
            uma_budget_mb=26752.0,
            swap_mb=2400.0,
            prompt_tokens=20000,
            recent_ttft_ms=3500.0,
        )
        self.assertEqual(oom.backend, "opennn_cpp20_sidecar")
        self.assertFalse(oom.allow_load)
        self.assertGreater(oom.oom_risk, 0.7)
        self.assertEqual(oom.route_tier, "P2")


if __name__ == "__main__":
    unittest.main()
