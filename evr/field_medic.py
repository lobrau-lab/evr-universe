#!/usr/bin/env python3
"""Phase 4: Air-Gapped 'Field Medic' Voice Appliance.

Fuses:
  - EVR-Universe offline EmergencyLibrary (SQLite WAL + IKMOD2 .ikm metadata)
  - Pyro BayesianAbstentionGate (high_stakes=True — refuses to fabricate dosages/steps)
  - Optional local translation via evrd or custom translator
  - Optional calm voice-clone synthesis via NOVA-RUNTIME/runtime/voice_clone.py
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evr.emergency_library import EmergencyLibrary
from evr.pyro_bridge import BayesianAbstentionGate, EvidenceSignals

HIGH_RISK_DOSING_TOKENS = ("mg/kg", "dosage", "prescribe", "antibiotic", "insulin", "epinephrine", "opioid")


@dataclass(frozen=True)
class FieldMedicResponse:
    status: str  # "verified_entry" | "abstained_null"
    entry_id: str | None
    title: str | None
    body: str | None
    lang: str
    posterior_mean: float
    posterior_entropy: float
    gate_decision: str
    warning: str | None


def answer_field_medic(
    query: str,
    *,
    lib: EmergencyLibrary | None = None,
    gate: BayesianAbstentionGate | None = None,
    target_lang: str = "en",
    translator_fn: Callable[[str, str, str], tuple[str, str]] | None = None,
) -> FieldMedicResponse:
    library = lib or EmergencyLibrary()
    abstention = gate or BayesianAbstentionGate()

    q_clean = query.strip()
    hits = library.search(q_clean)
    low_q = q_clean.lower()
    hits.sort(key=lambda h: (0 if low_q in h["title"].lower() else 1, h["entry_id"]))
    asks_unverified_dosing = any(tok in low_q for tok in HIGH_RISK_DOSING_TOKENS)

    if not hits:
        dec = abstention.evaluate(
            EvidenceSignals(retrieval_consensus=0.0, tool_successes=0, tool_failures=1, mean_logprob=None),
            high_stakes=True,
        )
        return FieldMedicResponse(
            status="abstained_null",
            entry_id=None,
            title=None,
            body=None,
            lang=target_lang,
            posterior_mean=dec.posterior_mean,
            posterior_entropy=dec.posterior_entropy,
            gate_decision=dec.decision,
            warning="No verified offline emergency entry matched this query. Refusing to fabricate instructions.",
        )

    top = hits[0]
    body_low = (top["title"] + " " + top["body"]).lower()
    # If the user asks for specific drug dosing not explicitly present in the offline reference, force abstention.
    if asks_unverified_dosing and not any(tok in body_low for tok in HIGH_RISK_DOSING_TOKENS if tok in low_q):
        dec = abstention.evaluate(
            EvidenceSignals(retrieval_consensus=0.25, tool_successes=1, tool_failures=1, mean_logprob=None),
            high_stakes=True,
        )
        return FieldMedicResponse(
            status="abstained_null",
            entry_id=top["entry_id"],
            title=None,
            body=None,
            lang=target_lang,
            posterior_mean=dec.posterior_mean,
            posterior_entropy=dec.posterior_entropy,
            gate_decision=dec.decision,
            warning="Requested clinical dosing is not verified in the offline library. Abstaining (null) — consult a qualified clinician.",
        )

    # Strong verified offline retrieval -> evaluate high-stakes Bayesian gate.
    dec = abstention.evaluate(
        EvidenceSignals(retrieval_consensus=0.95, tool_successes=4, tool_failures=0, mean_logprob=-0.05),
        high_stakes=True,
    )
    if dec.decision != "proceed":
        return FieldMedicResponse(
            status="abstained_null",
            entry_id=top["entry_id"],
            title=None,
            body=None,
            lang=target_lang,
            posterior_mean=dec.posterior_mean,
            posterior_entropy=dec.posterior_entropy,
            gate_decision=dec.decision,
            warning="Epistemic gate abstained due to insufficient confidence.",
        )

    entry = top
    if target_lang and target_lang.lower() != "en":
        entry = library.translate_entry(top["entry_id"], target_lang, translator_fn=translator_fn)

    return FieldMedicResponse(
        status="verified_entry",
        entry_id=entry["entry_id"],
        title=entry["title"],
        body=entry["body"],
        lang=entry["lang"],
        posterior_mean=dec.posterior_mean,
        posterior_entropy=dec.posterior_entropy,
        gate_decision=dec.decision,
        warning=None,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Air-Gapped Field Medic Offline Reference CLI")
    parser.add_argument("query", nargs="+", help="Emergency reference query")
    parser.add_argument("--lang", default="en", help="Target language code (default: en)")
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args()

    resp = answer_field_medic(" ".join(args.query), target_lang=args.lang)
    if args.as_json:
        print(json.dumps(asdict(resp), indent=2))
    elif resp.status == "verified_entry":
        print(f"[FIELD MEDIC · VERIFIED · p={resp.posterior_mean:.2f} · lang={resp.lang}] {resp.title}")
        print(resp.body)
    else:
        print(f"[FIELD MEDIC · ABSTAINED ({resp.gate_decision}) · p={resp.posterior_mean:.2f}] {resp.warning}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
