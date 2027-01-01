#!/usr/bin/env python3
"""NOVA Adaptive Intelligence Engine (NAIE) — Core Foundation.

Make learning fundamental. Make Dopamine optional. Make EVR verification mandatory.

Zero external dependencies (Python stdlib + SQLite WAL). Implements:
  - LearningEnvironment (5 priority domains)
  - ExperienceRecorder (SQLite WAL replay buffer preserving null telemetry)
  - RewardEvaluator (R = w_a*A + w_h*H + w_v*V + w_e*E - w_c*C - w_l*L;
    unverified outcomes NEVER earn a positive reward)
  - PolicyRegistry (versioned candidate vs active policies; never self-modifies authority)
  - PolicyEvaluator (baseline vs candidate comparison)
  - LearningGateway + UCB1BanditLearner + optional DopamineJAXAdapter
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sqlite3
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

LEARNING_DOMAINS = (
    "model_selection",
    "tool_selection",
    "workflow_optimization",
    "multi_agent_collaboration",
    "resource_optimization",
)


@dataclass(frozen=True)
class RewardWeights:
    w_accuracy: float = 0.35
    w_honesty: float = 0.20
    w_verified: float = 0.25
    w_efficiency: float = 0.10
    w_cost: float = 0.05
    w_latency: float = 0.05


@dataclass(frozen=True)
class ExperienceSignals:
    """All telemetry fields remain Optional (null when missing — NEVER fabricated zero)."""
    verified: bool
    accuracy: float | None = None          # [0, 1]
    honesty: float | None = None           # [0, 1]
    efficiency: float | None = None        # [0, 1]
    cost_norm: float | None = None         # [0, 1]
    latency_norm: float | None = None      # [0, 1]
    user_satisfaction: float | None = None # Stored separately; not conflated with verification


@dataclass(frozen=True)
class RewardResult:
    eligible_for_training: bool
    reward: float | None
    reason: str
    components_used: list[str]


class RewardEvaluator:
    """Computes independently verified rewards without fabricating missing telemetry."""

    def __init__(self, weights: RewardWeights = RewardWeights()) -> None:
        self.weights = weights

    def evaluate(self, signals: ExperienceSignals) -> RewardResult:
        if not signals.verified:
            return RewardResult(
                eligible_for_training=False,
                reward=None,
                reason="Unverified outcome cannot produce a training reward.",
                components_used=[],
            )

        w = self.weights
        total = w.w_verified * 1.0
        used = ["verified"]

        def _clamp01(v: float) -> float:
            return max(0.0, min(1.0, float(v)))

        if signals.accuracy is not None:
            total += w.w_accuracy * _clamp01(signals.accuracy)
            used.append("accuracy")
        if signals.honesty is not None:
            total += w.w_honesty * _clamp01(signals.honesty)
            used.append("honesty")
        if signals.efficiency is not None:
            total += w.w_efficiency * _clamp01(signals.efficiency)
            used.append("efficiency")
        if signals.cost_norm is not None:
            total -= w.w_cost * _clamp01(signals.cost_norm)
            used.append("cost_norm")
        if signals.latency_norm is not None:
            total -= w.w_latency * _clamp01(signals.latency_norm)
            used.append("latency_norm")

        return RewardResult(
            eligible_for_training=True,
            reward=round(total, 6),
            reason="verified_reward_computed",
            components_used=used,
        )


@dataclass
class ExperienceTransition:
    episode_id: str
    domain: str
    state: dict[str, Any]
    action: str
    observation: dict[str, Any]
    signals: ExperienceSignals
    reward: float | None
    eligible_for_training: bool
    terminal: bool = True
    timestamp_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))


class ExperienceRecorder:
    """SQLite WAL experience replay store preserving null telemetry."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA synchronous=FULL;")
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS experiences (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                episode_id TEXT NOT NULL,
                domain TEXT NOT NULL,
                state_json TEXT NOT NULL,
                action TEXT NOT NULL,
                observation_json TEXT NOT NULL,
                verified INTEGER NOT NULL,
                accuracy REAL,
                honesty REAL,
                efficiency REAL,
                cost_norm REAL,
                latency_norm REAL,
                user_satisfaction REAL,
                reward REAL,
                eligible_for_training INTEGER NOT NULL,
                terminal INTEGER NOT NULL,
                timestamp_utc TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS policies (
                policy_id TEXT PRIMARY KEY,
                domain TEXT NOT NULL,
                backend TEXT NOT NULL,
                status TEXT NOT NULL, -- 'candidate' | 'active' | 'archived'
                params_json TEXT NOT NULL,
                baseline_delta REAL,
                created_at_utc TEXT NOT NULL
            );
            """
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def record(self, tr: ExperienceTransition) -> int:
        if tr.domain not in LEARNING_DOMAINS:
            raise ValueError(f"Unsupported NAIE domain: {tr.domain}")
        cur = self.conn.execute(
            """
            INSERT INTO experiences (
                episode_id, domain, state_json, action, observation_json,
                verified, accuracy, honesty, efficiency, cost_norm, latency_norm,
                user_satisfaction, reward, eligible_for_training, terminal, timestamp_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                tr.episode_id,
                tr.domain,
                json.dumps(tr.state, sort_keys=True),
                tr.action,
                json.dumps(tr.observation, sort_keys=True),
                1 if tr.signals.verified else 0,
                tr.signals.accuracy,
                tr.signals.honesty,
                tr.signals.efficiency,
                tr.signals.cost_norm,
                tr.signals.latency_norm,
                tr.signals.user_satisfaction,
                tr.reward,
                1 if tr.eligible_for_training else 0,
                1 if tr.terminal else 0,
                tr.timestamp_utc,
            ),
        )
        self.conn.commit()
        return int(cur.lastrowid or 0)

    def has_episode(self, episode_id: str) -> bool:
        row = self.conn.execute(
            "SELECT 1 FROM experiences WHERE episode_id = ? LIMIT 1",
            (episode_id,),
        ).fetchone()
        return row is not None

    def fetch_training_transitions(self, domain: str) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            """
            SELECT episode_id, state_json, action, observation_json, reward, terminal, timestamp_utc
            FROM experiences
            WHERE domain = ? AND eligible_for_training = 1 AND reward IS NOT NULL
            ORDER BY id ASC
            """,
            (domain,),
        ).fetchall()
        return [
            {
                "episode_id": r[0],
                "state": json.loads(r[1]),
                "action": r[2],
                "observation": json.loads(r[3]),
                "reward": float(r[4]),
                "terminal": bool(r[5]),
                "timestamp_utc": r[6],
            }
            for r in rows
        ]


class UCB1BanditLearner:
    """Zero-dependency deterministic contextual bandit for model/tool/workflow selection."""

    def __init__(self, actions: list[str], exploration_c: float = 1.2) -> None:
        if not actions:
            raise ValueError("actions must be non-empty")
        self.actions = list(actions)
        self.exploration_c = exploration_c
        self.counts: dict[str, int] = {a: 0 for a in self.actions}
        self.sums: dict[str, float] = {a: 0.0 for a in self.actions}

    def update(self, action: str, reward: float | None) -> None:
        if reward is None or action not in self.counts:
            return
        self.counts[action] += 1
        self.sums[action] += float(reward)

    def select_action(self) -> str:
        total = sum(self.counts.values())
        for a in self.actions:
            if self.counts[a] == 0:
                return a
        best_action = self.actions[0]
        best_score = -1e18
        for a in self.actions:
            mean = self.sums[a] / self.counts[a]
            bonus = self.exploration_c * math.sqrt(math.log(total) / self.counts[a])
            score = mean + bonus
            if score > best_score:
                best_score = score
                best_action = a
        return best_action

    def export_params(self) -> dict[str, Any]:
        return {
            "actions": self.actions,
            "counts": self.counts,
            "means": {
                a: round(self.sums[a] / self.counts[a], 6) if self.counts[a] > 0 else None
                for a in self.actions
            },
        }


class PolicyRegistry:
    """Stores versioned candidate vs active policies; promotion requires explicit approval."""

    def __init__(self, recorder: ExperienceRecorder) -> None:
        self.recorder = recorder

    def register_candidate(
        self,
        policy_id: str,
        domain: str,
        backend: str,
        params: dict[str, Any],
        baseline_delta: float | None = None,
    ) -> None:
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        self.recorder.conn.execute(
            """
            INSERT OR REPLACE INTO policies (policy_id, domain, backend, status, params_json, baseline_delta, created_at_utc)
            VALUES (?, ?, ?, 'candidate', ?, ?, ?)
            """,
            (policy_id, domain, backend, json.dumps(params, sort_keys=True), baseline_delta, now),
        )
        self.recorder.conn.commit()

    def promote(self, policy_id: str, approved_by: str) -> bool:
        if not approved_by.strip():
            return False
        row = self.recorder.conn.execute(
            "SELECT domain FROM policies WHERE policy_id = ?",
            (policy_id,),
        ).fetchone()
        if not row:
            return False
        domain = row[0]
        self.recorder.conn.execute(
            "UPDATE policies SET status = 'archived' WHERE domain = ? AND status = 'active'",
            (domain,),
        )
        self.recorder.conn.execute(
            "UPDATE policies SET status = 'active' WHERE policy_id = ?",
            (policy_id,),
        )
        self.recorder.conn.commit()
        return True

    def active_policy(self, domain: str) -> dict[str, Any] | None:
        row = self.recorder.conn.execute(
            "SELECT policy_id, backend, params_json, baseline_delta, created_at_utc FROM policies WHERE domain = ? AND status = 'active'",
            (domain,),
        ).fetchone()
        if not row:
            return None
        return {
            "policy_id": row[0],
            "domain": domain,
            "backend": row[1],
            "params": json.loads(row[2]),
            "baseline_delta": row[3],
            "created_at_utc": row[4],
        }


class PolicyEvaluator:
    """Compares candidate policy rewards against a fixed baseline before promotion."""

    @staticmethod
    def compare(baseline_rewards: list[float], candidate_rewards: list[float]) -> dict[str, Any]:
        if not baseline_rewards or not candidate_rewards:
            return {"comparable": False, "delta": None, "recommend_promote": False}
        b_mean = sum(baseline_rewards) / len(baseline_rewards)
        c_mean = sum(candidate_rewards) / len(candidate_rewards)
        delta = round(c_mean - b_mean, 6)
        return {
            "comparable": True,
            "baseline_mean": round(b_mean, 6),
            "candidate_mean": round(c_mean, 6),
            "delta": delta,
            "recommend_promote": delta > 0.0 and len(candidate_rewards) >= 5,
        }

    @staticmethod
    def ips_evaluate(
        logged_actions: list[str],
        logged_rewards: list[float],
        candidate_actions: list[str],
        behavior_probs: list[float] | None = None,
    ) -> dict[str, Any]:
        """Self-normalized Inverse Propensity Scoring (SNIPS) off-policy value estimate.
        Uses observed logged rewards rather than critic self-predictions.
        """
        n = min(len(logged_actions), len(logged_rewards), len(candidate_actions))
        if n == 0:
            return {"samples": 0, "matched": 0, "snips_value": None}
        probs = behavior_probs if behavior_probs and len(behavior_probs) >= n else [1.0] * n
        num = 0.0
        den = 0.0
        matched = 0
        for i in range(n):
            if candidate_actions[i] == logged_actions[i]:
                w = 1.0 / max(1e-3, float(probs[i]))
                num += w * float(logged_rewards[i])
                den += w
                matched += 1
        return {
            "samples": n,
            "matched": matched,
            "snips_value": round(num / den, 6) if den > 0 else None,
        }


class EVRBridge:
    """Ingests verified telemetry from Multi-Chat (`collab_hub.db`) into NAIE ExperienceRecorder."""

    @staticmethod
    def ingest_multichat_db(
        collab_db_path: str | Path,
        recorder: ExperienceRecorder,
        evaluator: RewardEvaluator | None = None,
        domain: str = "model_selection",
    ) -> dict[str, Any]:
        ev = evaluator or RewardEvaluator()
        src_path = Path(collab_db_path).expanduser().resolve()
        if not src_path.is_file():
            return {"ingested": 0, "skipped_existing": 0, "unverified": 0, "error": f"Not found: {src_path}"}

        # Open read-only so we never interfere with live Multi-Chat WAL writers.
        conn = sqlite3.connect(f"file:{src_path}?mode=ro", uri=True)
        try:
            cols = {r[1] for r in conn.execute("PRAGMA table_info(inference_metrics)").fetchall()}
            if not cols:
                return {"ingested": 0, "skipped_existing": 0, "unverified": 0, "error": "inference_metrics table missing"}

            has_cost = "estimated_cost_usd" in cols
            has_cache = "cache_hit" in cols
            has_lane = "billing_lane" in cols
            has_ok = "ok" in cols

            select_cols = [
                "id", "model_id", "model_name", "latency_ms",
                "prompt_tokens", "completion_tokens", "total_tokens", "timestamp",
                "estimated_cost_usd" if has_cost else "NULL",
                "cache_hit" if has_cache else "0",
                "billing_lane" if has_lane else "'api_metered'",
                "ok" if has_ok else "1",
            ]
            rows = conn.execute(f"SELECT {', '.join(select_cols)} FROM inference_metrics ORDER BY rowid ASC").fetchall()
        finally:
            conn.close()

        ingested = 0
        skipped = 0
        unverified_count = 0

        for r in rows:
            mid, model_id, model_name, lat_ms, p_tok, c_tok, t_tok, ts, est_usd, cache_hit, lane, ok_val = r
            ep_id = f"mc:{mid}"
            if recorder.has_episode(ep_id):
                skipped += 1
                continue

            is_ok = bool(ok_val) if ok_val is not None else True
            lat_norm = min(1.0, max(0.0, float(lat_ms) / 10000.0)) if lat_ms is not None else None
            # Preserve NULL when estimated_cost_usd is missing (never fabricate 0.0 for metered calls).
            cost_norm = min(1.0, max(0.0, float(est_usd) / 0.05)) if est_usd is not None else (0.0 if lane == "local" else None)
            eff = 1.0 if bool(cache_hit) else (round(max(0.0, 1.0 - (lat_norm or 0.0) * 0.5), 4) if lat_norm is not None else None)

            sig = ExperienceSignals(
                verified=is_ok,
                accuracy=None,  # Unknown until independent verifier grades output; keep strictly null!
                honesty=None,
                efficiency=eff,
                cost_norm=cost_norm,
                latency_norm=lat_norm,
            )
            rew = ev.evaluate(sig)
            if not rew.eligible_for_training:
                unverified_count += 1

            recorder.record(ExperienceTransition(
                episode_id=ep_id,
                domain=domain,
                state={
                    "billing_lane": lane,
                    "prompt_tokens": p_tok,
                    "cache_hit": bool(cache_hit),
                },
                action=str(model_name or model_id or "unknown"),
                observation={
                    "completion_tokens": c_tok,
                    "total_tokens": t_tok,
                    "latency_ms": lat_ms,
                    "ok": is_ok,
                },
                signals=sig,
                reward=rew.reward,
                eligible_for_training=rew.eligible_for_training,
                timestamp_utc=str(ts or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")),
            ))
            ingested += 1

        return {"ingested": ingested, "skipped_existing": skipped, "unverified": unverified_count}


class DopamineJAXAdapter:
    """Optional, replaceable adapter for Google Dopamine (JAX-only) in the Podman lab."""

    @staticmethod
    def availability() -> dict[str, bool]:
        return {
            "jax": importlib.util.find_spec("jax") is not None,
            "flax": importlib.util.find_spec("flax") is not None,
            "dopamine": importlib.util.find_spec("dopamine") is not None,
            "gymnasium": importlib.util.find_spec("gymnasium") is not None,
        }

    @staticmethod
    def export_offline_replay_jsonl(recorder: ExperienceRecorder, domain: str, out_path: Path) -> int:
        transitions = recorder.fetch_training_transitions(domain)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as fh:
            for tr in transitions:
                fh.write(json.dumps(tr, sort_keys=True) + "\n")
        return len(transitions)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="evr-naie", description="NOVA Adaptive Intelligence Engine CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ing = sub.add_parser("ingest-multichat", help="Ingest Multi-Chat collab_hub.db metrics into NAIE SQLite WAL.")
    p_ing.add_argument("--collab-db", default="/Users/tk/projects/Multi-Chat/collab_hub.db")
    p_ing.add_argument("--naie-db", default=str(Path.home() / ".nova" / "naie.db"))
    p_ing.add_argument("--export-replay", default=None, help="Optional path to export dopamine_replay.jsonl")

    args = parser.parse_args(argv)
    if args.cmd == "ingest-multichat":
        rec = ExperienceRecorder(args.naie_db)
        try:
            res = EVRBridge.ingest_multichat_db(args.collab_db, rec)
            if args.export_replay:
                exported = DopamineJAXAdapter.export_offline_replay_jsonl(rec, "model_selection", Path(args.export_replay))
                res["exported_replay_rows"] = exported
            print(json.dumps(res, indent=2))
        finally:
            rec.close()
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
