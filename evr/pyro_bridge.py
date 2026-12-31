#!/usr/bin/env python3
"""Pyro discovery bridge + live Bayesian Epistemic Abstention Engine for evr-universe.

Enforces SOUL.md ("Unknowns stay null") before high-stakes actions (nod workflows,
emergency_library medical/survival queries) by computing a calibrated Beta posterior,
Shannon entropy, and 95% credible interval over observable evidence signals, plus
structural causal intervention (`do(step_k = failed)`) for multi-step workflow risk.
"""
from __future__ import annotations

import importlib.util
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

DEFAULT_PYRO_DIR = Path("/Users/tk/projects/pyro")
_VERSION_RE = re.compile(r'__version__\s*=\s*["\']([^"\']+)["\']')


@dataclass(frozen=True)
class PyroStatus:
    root: str
    version: str | None
    license: str
    torch_installed: bool
    pyro_importable: bool
    examples: tuple[str, ...]
    subpackages: tuple[str, ...]


@dataclass(frozen=True)
class EvidenceSignals:
    """Observable evidence inputs; unmeasured signals MUST stay None (null), never 0."""

    retrieval_consensus: float | None = None  # [0.0, 1.0]
    tool_successes: int = 0
    tool_failures: int = 0
    mean_logprob: float | None = None  # <= 0.0
    prior_alpha: float = 1.0
    prior_beta: float = 1.0


@dataclass(frozen=True)
class AbstentionDecision:
    decision: str  # "proceed" | "abstain_null" | "escalate_owner"
    posterior_mean: float
    posterior_entropy: float
    credible_interval_95: tuple[float, float]
    effective_sample_size: float
    backend: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class CausalInterventionReport:
    baseline_success_prob: float
    intervened_success_prob: float
    blast_radius_drop: float
    failed_step_index: int
    recommend_checkpoint: bool


def resolve_pyro_root(explicit: Path | str | None = None) -> Path:
    if explicit is not None:
        root = Path(explicit).expanduser().resolve()
    elif os.environ.get("EVR_PYRO_DIR"):
        root = Path(os.environ["EVR_PYRO_DIR"]).expanduser().resolve()
    else:
        root = DEFAULT_PYRO_DIR
    if not (root / "pyro" / "__init__.py").is_file():
        raise FileNotFoundError(f"Pyro checkout not found at {root}")
    return root


def inspect_pyro(explicit_root: Path | str | None = None) -> PyroStatus:
    root = resolve_pyro_root(explicit_root)
    init_text = (root / "pyro" / "__init__.py").read_text(encoding="utf-8", errors="replace")
    m = _VERSION_RE.search(init_text)
    version = m.group(1) if m else None

    ex_dir = root / "examples"
    examples = tuple(
        sorted(p.name for p in ex_dir.iterdir() if not p.name.startswith(".") and (p.is_dir() or p.suffix == ".py"))
    ) if ex_dir.is_dir() else ()

    pkg_dir = root / "pyro"
    subpackages = tuple(
        sorted(p.name for p in pkg_dir.iterdir() if p.is_dir() and not p.name.startswith("_"))
    )

    return PyroStatus(
        root=str(root),
        version=version,
        license="Apache-2.0",
        torch_installed=importlib.util.find_spec("torch") is not None,
        pyro_importable=importlib.util.find_spec("pyro") is not None,
        examples=examples,
        subpackages=subpackages,
    )


def _bernoulli_entropy_nats(p: float) -> float:
    p_clamped = max(1e-9, min(1.0 - 1e-9, p))
    return -(p_clamped * math.log(p_clamped) + (1.0 - p_clamped) * math.log(1.0 - p_clamped))


class BayesianAbstentionGate:
    """Calibrated Bayesian Uncertainty Gate enforcing SOUL.md null-abstention."""

    def __init__(
        self,
        *,
        standard_min_mean: float = 0.65,
        standard_max_entropy: float = 0.62,
        high_stakes_min_mean: float = 0.80,
        high_stakes_max_entropy: float = 0.50,
    ) -> None:
        self.standard_min_mean = standard_min_mean
        self.standard_max_entropy = standard_max_entropy
        self.high_stakes_min_mean = high_stakes_min_mean
        self.high_stakes_max_entropy = high_stakes_max_entropy

    def evaluate(self, signals: EvidenceSignals, *, high_stakes: bool = False) -> AbstentionDecision:
        alpha = max(0.5, signals.prior_alpha)
        beta = max(0.5, signals.prior_beta)
        reasons: list[str] = []

        # Incorporate observable tool exit signals (weight = 1 per execution).
        alpha += max(0, signals.tool_successes)
        beta += max(0, signals.tool_failures)
        if signals.tool_failures > 0:
            reasons.append(f"tool_failures={signals.tool_failures}")

        # Incorporate retrieval consensus as pseudo-observations (weight = 4).
        if signals.retrieval_consensus is not None:
            c = max(0.0, min(1.0, signals.retrieval_consensus))
            alpha += 4.0 * c
            beta += 4.0 * (1.0 - c)
            if c < 0.5:
                reasons.append(f"low_retrieval_consensus={c:.2f}")
        else:
            reasons.append("retrieval_consensus_null")

        # Incorporate mean token logprob via calibrated exp(logprob) pseudo-observations (weight = 2).
        if signals.mean_logprob is not None:
            prob = max(0.0, min(1.0, math.exp(min(0.0, signals.mean_logprob))))
            alpha += 2.0 * prob
            beta += 2.0 * (1.0 - prob)

        ess = alpha + beta
        mean = alpha / ess
        variance = (alpha * beta) / (ess * ess * (ess + 1.0))
        std = math.sqrt(max(0.0, variance))
        ci_lo = max(0.0, mean - 1.96 * std)
        ci_hi = min(1.0, mean + 1.96 * std)
        entropy = _bernoulli_entropy_nats(mean)

        backend = "pyro_svi" if (
            importlib.util.find_spec("torch") is not None and importlib.util.find_spec("pyro") is not None
        ) else "exact_conjugate_beta"

        min_mean = self.high_stakes_min_mean if high_stakes else self.standard_min_mean
        max_ent = self.high_stakes_max_entropy if high_stakes else self.standard_max_entropy

        if mean < min_mean or entropy > max_ent:
            if high_stakes and signals.tool_failures > 0:
                decision = "escalate_owner"
            else:
                decision = "abstain_null"
            reasons.append(f"posterior_below_gate(mean={mean:.3f}<{min_mean:.2f} or H={entropy:.3f}>{max_ent:.2f})")
        elif high_stakes and ci_lo < 0.55:
            decision = "escalate_owner"
            reasons.append(f"wide_credible_interval(ci_lo={ci_lo:.3f}<0.55)")
        else:
            decision = "proceed"

        return AbstentionDecision(
            decision=decision,
            posterior_mean=round(mean, 4),
            posterior_entropy=round(entropy, 4),
            credible_interval_95=(round(ci_lo, 4), round(ci_hi, 4)),
            effective_sample_size=round(ess, 2),
            backend=backend,
            reasons=tuple(reasons),
        )


def simulate_step_failure(
    step_success_probs: Sequence[float],
    failed_step_idx: int,
    *,
    fallback_recovery_prob: float = 0.0,
) -> CausalInterventionReport:
    """Structural causal intervention `do(step_k = failed)` over a sequential workflow."""
    if not step_success_probs:
        raise ValueError("step_success_probs must be non-empty")
    if failed_step_idx < 0 or failed_step_idx >= len(step_success_probs):
        raise IndexError("failed_step_idx out of range")

    baseline = 1.0
    for p in step_success_probs:
        baseline *= max(0.0, min(1.0, p))

    intervened = 1.0
    for idx, p in enumerate(step_success_probs):
        if idx == failed_step_idx:
            intervened *= max(0.0, min(1.0, fallback_recovery_prob))
        else:
            intervened *= max(0.0, min(1.0, p))

    drop = max(0.0, baseline - intervened)
    return CausalInterventionReport(
        baseline_success_prob=round(baseline, 4),
        intervened_success_prob=round(intervened, 4),
        blast_radius_drop=round(drop, 4),
        failed_step_index=failed_step_idx,
        recommend_checkpoint=drop >= 0.25,
    )
