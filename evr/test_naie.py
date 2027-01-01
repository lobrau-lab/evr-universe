import sqlite3
import tempfile
import unittest
from pathlib import Path

from evr.naie import (
    DopamineJAXAdapter,
    EVRBridge,
    ExperienceRecorder,
    ExperienceSignals,
    ExperienceTransition,
    PolicyEvaluator,
    PolicyRegistry,
    RewardEvaluator,
    UCB1BanditLearner,
)


class TestNAIE(unittest.TestCase):
    def test_reward_evaluator_rejects_unverified_and_preserves_nulls(self):
        ev = RewardEvaluator()
        unverified = ev.evaluate(ExperienceSignals(verified=False, accuracy=1.0, honesty=1.0))
        self.assertFalse(unverified.eligible_for_training)
        self.assertIsNone(unverified.reward)

        verified = ev.evaluate(ExperienceSignals(verified=True, accuracy=0.9, honesty=None, cost_norm=0.1))
        self.assertTrue(verified.eligible_for_training)
        self.assertIsNotNone(verified.reward)
        self.assertNotIn("honesty", verified.components_used)

    def test_experience_recorder_bandit_policy_registry_and_dopamine_export(self):
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "naie.db"
            rec = ExperienceRecorder(db_path)
            ev = RewardEvaluator()
            try:
                bandit = UCB1BanditLearner(["evr-qwen", "gpt-4o"])
                for i in range(6):
                    sig = ExperienceSignals(verified=True, accuracy=0.92, honesty=0.95, efficiency=0.9, cost_norm=0.0, latency_norm=0.1)
                    r = ev.evaluate(sig)
                    bandit.update("evr-qwen", r.reward)
                    rec.record(ExperienceTransition(
                        episode_id=f"ep-{i}",
                        domain="model_selection",
                        state={"task": "lint"},
                        action="evr-qwen",
                        observation={"ok": True},
                        signals=sig,
                        reward=r.reward,
                        eligible_for_training=r.eligible_for_training,
                    ))

                # Unverified episode must not enter training replay export
                rec.record(ExperienceTransition(
                    episode_id="ep-unverified",
                    domain="model_selection",
                    state={"task": "lint"},
                    action="gpt-4o",
                    observation={"ok": False},
                    signals=ExperienceSignals(verified=False),
                    reward=None,
                    eligible_for_training=False,
                ))

                export_path = Path(td) / "dopamine_replay.jsonl"
                exported = DopamineJAXAdapter.export_offline_replay_jsonl(rec, "model_selection", export_path)
                self.assertEqual(exported, 6)

                cmp_res = PolicyEvaluator.compare([0.4, 0.45, 0.42, 0.41, 0.43], [0.75, 0.78, 0.76, 0.77, 0.79])
                self.assertTrue(cmp_res["recommend_promote"])

                reg = PolicyRegistry(rec)
                reg.register_candidate("pol-v1", "model_selection", "ucb1_bandit", bandit.export_params(), cmp_res["delta"])
                self.assertIsNone(reg.active_policy("model_selection"))
                self.assertTrue(reg.promote("pol-v1", approved_by="owner:tk"))
                self.assertEqual(reg.active_policy("model_selection")["policy_id"], "pol-v1")
            finally:
                rec.close()

    def test_evr_bridge_ingests_multichat_idempotently_and_ips_evaluates(self):
        with tempfile.TemporaryDirectory() as td:
            mc_db = Path(td) / "collab_hub.db"
            conn = sqlite3.connect(str(mc_db))
            conn.executescript(
                """
                CREATE TABLE inference_metrics (
                    id TEXT PRIMARY KEY,
                    model_id TEXT,
                    model_name TEXT,
                    latency_ms INTEGER,
                    prompt_tokens INTEGER,
                    completion_tokens INTEGER,
                    total_tokens INTEGER,
                    estimated_cost_usd REAL,
                    cache_hit INTEGER,
                    billing_lane TEXT,
                    ok INTEGER,
                    timestamp TEXT
                );
                INSERT INTO inference_metrics VALUES
                    ('m1', 'evrd:evr-qwen', 'evr-qwen', 180, 100, 50, 150, 0.0, 0, 'local', 1, '2026-12-31T23:00:00Z'),
                    ('m2', 'openai:gpt-4o', 'gpt-4o', 900, 200, 100, 300, NULL, 0, 'api_metered', 1, '2026-12-31T23:01:00Z'),
                    ('m3', 'openai:gpt-4o', 'gpt-4o', 0, 0, 0, 0, NULL, 0, 'api_metered', 0, '2026-12-31T23:02:00Z');
                """
            )
            conn.commit()
            conn.close()

            rec = ExperienceRecorder(Path(td) / "naie.db")
            try:
                first = EVRBridge.ingest_multichat_db(mc_db, rec)
                self.assertEqual(first["ingested"], 3)
                self.assertEqual(first["unverified"], 1)

                # Second run must be idempotent
                second = EVRBridge.ingest_multichat_db(mc_db, rec)
                self.assertEqual(second["ingested"], 0)
                self.assertEqual(second["skipped_existing"], 3)

                # Only the 2 verified rows are eligible for training
                trs = rec.fetch_training_transitions("model_selection")
                self.assertEqual(len(trs), 2)

                # IPS off-policy check on observed rewards
                ips = PolicyEvaluator.ips_evaluate(
                    logged_actions=["evr-qwen", "gpt-4o"],
                    logged_rewards=[0.8, 0.6],
                    candidate_actions=["evr-qwen", "evr-qwen"],
                    behavior_probs=[0.5, 0.5],
                )
                self.assertEqual(ips["matched"], 1)
                self.assertEqual(ips["snips_value"], 0.8)
            finally:
                rec.close()


if __name__ == "__main__":
    unittest.main()
