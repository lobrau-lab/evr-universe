"""Unit tests for evr.pyro_bridge (Phase 1: Epistemic Abstention Engine & causal intervention)."""
from __future__ import annotations

import unittest

from evr.pyro_bridge import (
    BayesianAbstentionGate,
    EvidenceSignals,
    inspect_pyro,
    simulate_step_failure,
)


class PyroBridgeTests(unittest.TestCase):
    def test_inspect_local_pyro_checkout(self) -> None:
        st = inspect_pyro()
        self.assertEqual(st.root, "/Users/tk/projects/pyro")
        self.assertEqual(st.license, "Apache-2.0")
        self.assertIn("infer", st.subpackages)
        self.assertIn("distributions", st.subpackages)
        self.assertGreater(len(st.examples), 10)

    def test_epistemic_abstention_gate_proceeds_vs_abstains_vs_escalates(self) -> None:
        gate = BayesianAbstentionGate()

        # Strong retrieval + passing tools + high logprob -> proceed even on high stakes.
        strong = gate.evaluate(
            EvidenceSignals(retrieval_consensus=0.95, tool_successes=5, tool_failures=0, mean_logprob=-0.05),
            high_stakes=True,
        )
        self.assertEqual(strong.decision, "proceed")
        self.assertGreater(strong.posterior_mean, 0.85)

        # Unmeasured / conflicting evidence -> abstain_null (SOUL.md: unknowns stay null).
        weak = gate.evaluate(
            EvidenceSignals(retrieval_consensus=0.30, tool_successes=0, tool_failures=0, mean_logprob=None),
            high_stakes=False,
        )
        self.assertEqual(weak.decision, "abstain_null")

        # High stakes with tool failures -> escalate_owner.
        risky = gate.evaluate(
            EvidenceSignals(retrieval_consensus=0.50, tool_successes=1, tool_failures=2, mean_logprob=-0.4),
            high_stakes=True,
        )
        self.assertEqual(risky.decision, "escalate_owner")

    def test_causal_step_failure_intervention(self) -> None:
        rep = simulate_step_failure([0.95, 0.90, 0.92, 0.95], failed_step_idx=2, fallback_recovery_prob=0.10)
        self.assertGreater(rep.baseline_success_prob, 0.70)
        self.assertLess(rep.intervened_success_prob, 0.15)
        self.assertTrue(rep.recommend_checkpoint)


if __name__ == "__main__":
    unittest.main()
