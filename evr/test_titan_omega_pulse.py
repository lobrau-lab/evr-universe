import csv
import tempfile
import unittest
from pathlib import Path

import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import titan_omega_pulse as top


class TestTitanOmegaPulse(unittest.TestCase):
    def test_init_and_run_pulse_separates_billing_lanes(self):
        with tempfile.TemporaryDirectory() as td:
            sd = Path(td) / "titan_omega"
            top.ensure_state_files(sd)

            # Add a metered API spend and a Channel A pilot payment
            with (sd / "cost_ledger.csv").open("a", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["2026-12-31", "api_metered", "openai", "Pilot run #1", "12.50"])
                w.writerow(["2026-12-31", "pilot_revenue", "client-a", "Channel A pilot", "750.00"])

            rec = top.run_pulse(state_dir=sd, repos=[], check_evrd=False, notify=False)
            self.assertEqual(rec["scoreboard"], "1/8")
            self.assertEqual(rec["costs"]["consumer_subscription_usd"], 410.0)
            self.assertEqual(rec["costs"]["api_metered_usd"], 12.5)
            self.assertEqual(rec["costs"]["pilot_revenue_usd"], 750.0)
            self.assertEqual(rec["costs"]["operating_contribution_api_usd"], 737.5)
            self.assertTrue((sd / "pulse.md").is_file())
            self.assertTrue((sd / "pulse_history.jsonl").is_file())
            self.assertGreaterEqual(rec["open_blockers_count"], 4)


if __name__ == "__main__":
    unittest.main()
