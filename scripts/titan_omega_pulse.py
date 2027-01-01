#!/usr/bin/env python3
"""TITAN OMEGA — Zero-Token 15-Minute Local Pulse & Scoreboard Reporter.

Runs via macOS launchd (`StartInterval = 900`) with zero LLM token burn.
Inspects:
  - evrd health (http://127.0.0.1:8080/v1/models)
  - Git HEAD & working-tree status across TITAN OMEGA active repos
  - 8-Milestone Scoreboard (~/.nova/titan_omega/scoreboard.json)
  - Cost Ledger (~/.nova/titan_omega/cost_ledger.csv) strictly separating
    consumer subscriptions from metered API spend and pilot revenue
  - Open blockers (~/.nova/titan_omega/backlog.md)

Writes live timestamped summary to ~/.nova/titan_omega/pulse.md and appends
an auditable record to ~/.nova/titan_omega/pulse_history.jsonl.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_STATE_DIR = Path.home() / ".nova" / "titan_omega"
EVRD_MODELS_URL = "http://127.0.0.1:8080/v1/models"

ACTIVE_REPOS: list[tuple[str, Path]] = [
    ("evr-universe", Path("/Users/tk/projects/evr-universe")),
    ("Multi-Chat", Path("/Users/tk/projects/Multi-Chat")),
    ("NOVA", Path("/Users/tk/projects/NOVA")),
    ("Nova-Claw", Path("/Users/tk/projects/Nova-Claw")),
    ("nod", Path("/Users/tk/projects/nod")),
]

DEFAULT_SCOREBOARD: dict[str, Any] = {
    "program": "TITAN OMEGA",
    "updated_utc": None,
    "milestones": [
        {"id": "M1", "title": "Day 1 Audit (evr-universe + Multi-Chat) & 15m Pulse Live", "done": True},
        {"id": "M2", "title": "Standardized Metered Cloud Adapters (OpenAI/Claude/Gemini/Grok) in evrd", "done": False},
        {"id": "M3", "title": "Multi-Chat Connected to evrd (Single Thread Multi-Provider Fan-Out)", "done": False},
        {"id": "M4", "title": "Per-Call Cost Telemetry & Billing Lane Separation Live", "done": False},
        {"id": "M5", "title": "Day-5 Sellable Vertical Slice + Client Pilot Artifact Export", "done": False},
        {"id": "M6", "title": "First Channel A Paid Pilot Signed ($500-$1,500)", "done": False},
        {"id": "M7", "title": "Operating Contribution Positive on Metered API Lane", "done": False},
        {"id": "M8", "title": "SaaS Productization & BYOK Tenant Isolation", "done": False},
    ],
}

DEFAULT_BACKLOG = """\
# TITAN OMEGA — Day 1–5 Execution Backlog

## Active Blockers
- [ ] Add metered cloud adapters (OpenAI, Anthropic, Gemini, OpenRouter) to `evr-universe/server/providers.go`
- [ ] Add `evrd` OpenAI-compatible provider route to `Multi-Chat/server.ts`
- [ ] Add `estimated_cost_usd` + `billing_lane` columns to `Multi-Chat` `inference_metrics`
- [ ] Build 1-click Pilot Artifact Pack export (Markdown transcript + cost breakdown + CSV) in `Multi-Chat`

## Rules Locked Day 1
- Consumer subscriptions ($410/mo) stay strictly for interactive building/research; NEVER route automated SaaS/pilot traffic through consumer logins.
- All automated `evr-universe` traffic uses authorized metered API keys or customer BYOK.
- Missing telemetry stays `null`, never fabricated zeroes.
"""

DEFAULT_COST_LEDGER_ROWS = [
    ["date_utc", "lane", "provider", "description", "amount_usd"],
    ["2026-12-31", "consumer_subscription", "multi-provider", "Interactive build/research subscriptions (non-API lane)", "410.00"],
]


def ensure_state_files(state_dir: Path = DEFAULT_STATE_DIR) -> None:
    state_dir.mkdir(parents=True, exist_ok=True)
    sb_path = state_dir / "scoreboard.json"
    if not sb_path.exists():
        data = dict(DEFAULT_SCOREBOARD)
        data["updated_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        sb_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

    bl_path = state_dir / "backlog.md"
    if not bl_path.exists():
        bl_path.write_text(DEFAULT_BACKLOG, encoding="utf-8")

    cl_path = state_dir / "cost_ledger.csv"
    if not cl_path.exists():
        with cl_path.open("w", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerows(DEFAULT_COST_LEDGER_ROWS)


def check_evrd_health(url: str = EVRD_MODELS_URL, timeout: float = 2.0) -> dict[str, Any]:
    try:
        req = urllib.request.Request(url, headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8", errors="replace"))
            models = body.get("data") or []
            return {
                "reachable": True,
                "status_code": getattr(resp, "status", resp.getcode()),
                "model_count": len(models) if isinstance(models, list) else None,
            }
    except Exception as exc:
        return {"reachable": False, "status_code": None, "model_count": None, "error": str(exc)[:140]}


def inspect_repo(name: str, repo_path: Path) -> dict[str, Any]:
    if not (repo_path / ".git").exists():
        return {"name": name, "present": False, "branch": None, "head": None, "dirty_files": None}
    try:
        branch = subprocess.run(
            ["git", "-C", str(repo_path), "rev-parse", "--abbrev-ref", "HEAD"],
            capture_output=True, text=True, timeout=5,
        ).stdout.strip()
        head = subprocess.run(
            ["git", "-C", str(repo_path), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5,
        ).stdout.strip()
        porcelain = subprocess.run(
            ["git", "-C", str(repo_path), "status", "--porcelain"],
            capture_output=True, text=True, timeout=5,
        ).stdout.splitlines()
        return {
            "name": name,
            "present": True,
            "branch": branch or None,
            "head": head or None,
            "dirty_files": len([l for l in porcelain if l.strip()]),
        }
    except Exception:
        return {"name": name, "present": True, "branch": None, "head": None, "dirty_files": None}


def summarize_cost_ledger(csv_path: Path) -> dict[str, float]:
    totals = {"consumer_subscription_usd": 0.0, "api_metered_usd": 0.0, "pilot_revenue_usd": 0.0}
    if not csv_path.exists():
        return totals
    with csv_path.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            lane = (row.get("lane") or "").strip().lower()
            try:
                amt = float(row.get("amount_usd") or 0.0)
            except ValueError:
                continue
            if lane == "consumer_subscription":
                totals["consumer_subscription_usd"] += amt
            elif lane == "api_metered":
                totals["api_metered_usd"] += amt
            elif lane == "pilot_revenue":
                totals["pilot_revenue_usd"] += amt
    totals["operating_contribution_api_usd"] = round(
        totals["pilot_revenue_usd"] - totals["api_metered_usd"], 2
    )
    for k in ("consumer_subscription_usd", "api_metered_usd", "pilot_revenue_usd"):
        totals[k] = round(totals[k], 2)
    return totals


def extract_open_blockers(backlog_path: Path) -> list[str]:
    if not backlog_path.exists():
        return []
    blockers: list[str] = []
    for line in backlog_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s.startswith("- [ ] "):
            blockers.append(s[6:].strip())
    return blockers


def run_pulse(
    state_dir: Path = DEFAULT_STATE_DIR,
    repos: list[tuple[str, Path]] | None = None,
    check_evrd: bool = True,
    notify: bool = False,
) -> dict[str, Any]:
    ensure_state_files(state_dir)
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    sb = json.loads((state_dir / "scoreboard.json").read_text(encoding="utf-8"))
    milestones = sb.get("milestones") or []
    done_count = sum(1 for m in milestones if m.get("done"))
    total_count = len(milestones)

    evrd = check_evrd_health() if check_evrd else {"reachable": None, "status_code": None, "model_count": None}
    repo_states = [inspect_repo(n, p) for n, p in (repos if repos is not None else ACTIVE_REPOS)]
    costs = summarize_cost_ledger(state_dir / "cost_ledger.csv")
    blockers = extract_open_blockers(state_dir / "backlog.md")

    record = {
        "timestamp_utc": now_utc,
        "scoreboard": f"{done_count}/{total_count}",
        "evrd": evrd,
        "repos": repo_states,
        "costs": costs,
        "open_blockers_count": len(blockers),
        "open_blockers": blockers,
    }

    lines = [
        f"# TITAN OMEGA Pulse — `{now_utc}`",
        "",
        f"- **Scoreboard:** `{done_count}/{total_count}` milestones complete",
        f"- **evrd (`127.0.0.1:8080`):** {'UP (' + str(evrd.get('model_count')) + ' models)' if evrd.get('reachable') else 'DOWN / UNREACHABLE'}",
        f"- **Billing Lanes:** Consumer Subs `${costs['consumer_subscription_usd']:.2f}/mo` | Metered API `${costs['api_metered_usd']:.2f}` | Pilot Revenue `${costs['pilot_revenue_usd']:.2f}` | API Operating Contribution `${costs['operating_contribution_api_usd']:.2f}`",
        "",
        "## Active Repositories",
        "| Repo | Branch | HEAD | Dirty Files |",
        "| --- | --- | --- | --- |",
    ]
    for r in repo_states:
        lines.append(f"| {r['name']} | `{r['branch']}` | `{r['head']}` | {r['dirty_files']} |")

    lines.extend(["", "## Milestones"])
    for m in milestones:
        box = "x" if m.get("done") else " "
        lines.append(f"- [{box}] **{m.get('id')}:** {m.get('title')}")

    lines.extend(["", f"## Open Blockers ({len(blockers)})"])
    for b in blockers:
        lines.append(f"- [ ] {b}")

    (state_dir / "pulse.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with (state_dir / "pulse_history.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")

    if notify:
        msg = f"Scoreboard {done_count}/{total_count} | evrd: {'UP' if evrd.get('reachable') else 'DOWN'} | Blockers: {len(blockers)}"
        subprocess.run(
            ["osascript", "-e", f'display notification "{msg}" with title "TITAN OMEGA Pulse"'],
            capture_output=True,
            timeout=5,
        )

    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="TITAN OMEGA 15-minute zero-token pulse reporter.")
    parser.add_argument("--state-dir", default=str(DEFAULT_STATE_DIR))
    parser.add_argument("--skip-evrd", action="store_true")
    parser.add_argument("--notify", action="store_true")
    args = parser.parse_args(argv)

    rec = run_pulse(
        state_dir=Path(args.state_dir).expanduser().resolve(),
        check_evrd=not args.skip_evrd,
        notify=args.notify,
    )
    print(json.dumps(rec, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
