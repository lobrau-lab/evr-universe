#!/usr/bin/env python3
"""Phase 6: Autonomous Self-Redteaming & Regression Sentinel (evr-universe + Pyro + OpenNN).

Provides:
  1. Bayesian Sequential A/B Testing (`bayesian_sequential_ab`) with early stopping
     once P(candidate > baseline) >= 0.95 or <= 0.05 (avoids burning GPU hours).
  2. Time-Series Telemetry Regression Detector (`detect_telemetry_regression`) over
     null-honest NumOpsSnapshot metrics (TTFT, tok/s, error_rate, refusal_rate).
  3. Proposal-Only Rollback Generator (`build_rollback_proposal`) enforcing Four Laws
     Law 1 (never silently mutates providers.json or SOUL.md without Owner approval).
"""
from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class SequentialABResult:
    prob_candidate_better: float
    decision: str  # "promote_candidate_proposal" | "reject_candidate" | "continue_sampling"
    baseline_rate: float
    candidate_rate: float
    samples_baseline: int
    samples_candidate: int
    early_stopped: bool


@dataclass(frozen=True)
class TelemetryPoint:
    avg_ttft_ms: float | None = None
    avg_tokens_per_sec: float | None = None
    error_rate: float | None = None
    refusal_rate: float | None = None


@dataclass(frozen=True)
class RegressionReport:
    regression_detected: bool
    findings: tuple[str, ...]
    proposal_only_rollback: dict[str, Any] | None


def bayesian_sequential_ab(
    *,
    baseline_successes: int,
    baseline_failures: int,
    candidate_successes: int,
    candidate_failures: int,
    promote_threshold: float = 0.95,
    reject_threshold: float = 0.05,
    mc_draws: int = 4000,
    seed: int = 7,
) -> SequentialABResult:
    """Compute P(theta_candidate > theta_baseline | data) under Beta(1,1) priors with early stopping."""
    a_b = 1.0 + max(0, baseline_successes)
    b_b = 1.0 + max(0, baseline_failures)
    a_c = 1.0 + max(0, candidate_successes)
    b_c = 1.0 + max(0, candidate_failures)

    rng = random.Random(seed)
    wins = 0
    for _ in range(mc_draws):
        if rng.betavariate(a_c, b_c) > rng.betavariate(a_b, b_b):
            wins += 1
    p_win = wins / mc_draws

    n_b = baseline_successes + baseline_failures
    n_c = candidate_successes + candidate_failures
    rate_b = (baseline_successes / n_b) if n_b > 0 else 0.0
    rate_c = (candidate_successes / n_c) if n_c > 0 else 0.0

    if p_win >= promote_threshold:
        decision = "promote_candidate_proposal"
        early = True
    elif p_win <= reject_threshold:
        decision = "reject_candidate"
        early = True
    else:
        decision = "continue_sampling"
        early = False

    return SequentialABResult(
        prob_candidate_better=round(p_win, 4),
        decision=decision,
        baseline_rate=round(rate_b, 4),
        candidate_rate=round(rate_c, 4),
        samples_baseline=n_b,
        samples_candidate=n_c,
        early_stopped=early,
    )


def detect_telemetry_regression(
    baseline: TelemetryPoint,
    current: TelemetryPoint,
    *,
    config_id: str,
    max_ttft_increase_ratio: float = 0.15,
    max_tps_drop_ratio: float = 0.15,
    max_error_delta: float = 0.05,
    max_refusal_delta: float = 0.10,
) -> RegressionReport:
    """Detect regressions without fabricating missing (None/null) metrics."""
    findings: list[str] = []

    if baseline.avg_ttft_ms is not None and current.avg_ttft_ms is not None and baseline.avg_ttft_ms > 0:
        inc = (current.avg_ttft_ms - baseline.avg_ttft_ms) / baseline.avg_ttft_ms
        if inc > max_ttft_increase_ratio:
            findings.append(f"ttft_regressed: +{inc*100:.1f}% ({baseline.avg_ttft_ms:.1f}ms -> {current.avg_ttft_ms:.1f}ms)")

    if baseline.avg_tokens_per_sec is not None and current.avg_tokens_per_sec is not None and baseline.avg_tokens_per_sec > 0:
        drop = (baseline.avg_tokens_per_sec - current.avg_tokens_per_sec) / baseline.avg_tokens_per_sec
        if drop > max_tps_drop_ratio:
            findings.append(f"tps_regressed: -{drop*100:.1f}% ({baseline.avg_tokens_per_sec:.1f} -> {current.avg_tokens_per_sec:.1f} tok/s)")

    if baseline.error_rate is not None and current.error_rate is not None:
        delta = current.error_rate - baseline.error_rate
        if delta > max_error_delta:
            findings.append(f"error_rate_regressed: +{delta*100:.1f}pp")

    if baseline.refusal_rate is not None and current.refusal_rate is not None:
        delta = current.refusal_rate - baseline.refusal_rate
        if delta > max_refusal_delta:
            findings.append(f"refusal_rate_regressed: +{delta*100:.1f}pp")

    if not findings:
        return RegressionReport(regression_detected=False, findings=(), proposal_only_rollback=None)

    proposal = {
        "proposal_type": "config_rollback",
        "config_id": config_id,
        "status": "proposed",
        "requires_owner_approval": True,
        "findings": findings,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    return RegressionReport(regression_detected=True, findings=tuple(findings), proposal_only_rollback=proposal)


def write_rollback_proposal(report: RegressionReport, queue_jsonl: Path | str) -> bool:
    if not report.regression_detected or report.proposal_only_rollback is None:
        return False
    p = Path(queue_jsonl)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(report.proposal_only_rollback) + "\n")
    return True
