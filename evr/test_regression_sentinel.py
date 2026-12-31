"""Unit tests for Phase 6: Autonomous Self-Redteaming & Regression Sentinel."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from evr.regression_sentinel import (
    TelemetryPoint,
    bayesian_sequential_ab,
    detect_telemetry_regression,
    write_rollback_proposal,
)


class RegressionSentinelTests(unittest.TestCase):
    def test_bayesian_sequential_ab_early_stopping(self) -> None:
        win = bayesian_sequential_ab(
            baseline_successes=12,
            baseline_failures=8,
            candidate_successes=19,
            candidate_failures=1,
        )
        self.assertEqual(win.decision, "promote_candidate_proposal")
        self.assertTrue(win.early_stopped)
        self.assertGreaterEqual(win.prob_candidate_better, 0.95)

        loss = bayesian_sequential_ab(
            baseline_successes=18,
            baseline_failures=2,
            candidate_successes=10,
            candidate_failures=10,
        )
        self.assertEqual(loss.decision, "reject_candidate")
        self.assertTrue(loss.early_stopped)

        inconclusive = bayesian_sequential_ab(
            baseline_successes=5,
            baseline_failures=5,
            candidate_successes=6,
            candidate_failures=4,
        )
        self.assertEqual(inconclusive.decision, "continue_sampling")
        self.assertFalse(inconclusive.early_stopped)

    def test_telemetry_regression_emits_proposal_only_rollback_and_honors_null(self) -> None:
        base = TelemetryPoint(avg_ttft_ms=200.0, avg_tokens_per_sec=45.0, error_rate=0.01, refusal_rate=None)
        regressed = TelemetryPoint(avg_ttft_ms=260.0, avg_tokens_per_sec=35.0, error_rate=0.09, refusal_rate=None)

        rep = detect_telemetry_regression(base, regressed, config_id="evr-qwen-q4")
        self.assertTrue(rep.regression_detected)
        self.assertEqual(len(rep.findings), 3)
        assert rep.proposal_only_rollback is not None
        self.assertEqual(rep.proposal_only_rollback["status"], "proposed")
        self.assertTrue(rep.proposal_only_rollback["requires_owner_approval"])

        with tempfile.TemporaryDirectory() as tmp:
            q = Path(tmp) / "proposals.jsonl"
            self.assertTrue(write_rollback_proposal(rep, q))
            line = json.loads(q.read_text(encoding="utf-8").strip())
            self.assertEqual(line["config_id"], "evr-qwen-q4")


if __name__ == "__main__":
    unittest.main()
