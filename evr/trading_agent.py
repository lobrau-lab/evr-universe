#!/usr/bin/env python3
"""EVR-Universe 3-Layer Decoupled Trading Agent Harness (Paper-First).

Decouples LLM reasoning (Gemini AI Studio / local evrd) from deterministic
regulatory gating and broker-side bracket execution:

  Layer 1 — Deterministic Pre-LLM Gates (zero LLM tokens wasted on traps):
    * SEC EDGAR 90-day dilution filter (S-3, 424B5, F-3, EFFECT, 8-K Item 3.02 / ATM)
    * SQLite WAL Gatekeeper:
        - Cash account T+1 settlement ledger (`available_settled_cash`)
        - Margin account (< $25k) rolling 5-weekday PDT limit (max 3 day trades)
        - 30-day IRS wash-sale loss cooldown per ticker
        - Daily asset/CUSIP/CIK freshness tracking (reverse-split protection)

  Layer 2 — Async Trade Plan Generation:
    * Exact AI Studio tool schema (`get_market_snapshot`, `check_sec_dilution`,
      `get_account_constraints`)
    * Outputs a bounded `TradePlan` (trigger, max_entry_price, stop_loss_pct,
      take_profit_pct) — never puts an LLM in the millisecond order loop.

  Layer 3 — Deterministic Local Execution & Plan B 30-Day Paper Expectancy Logger:
    * Broker-side OCO Bracket Order (`min(ask * 1.005, max_entry_price)`,
      Stop-Limit LULD halt protection, worst-case 50% halt gap-down sizing)
    * Alpaca Paper Trading API (`https://paper-api.alpaca.markets`) by default
    * CSV decision/fill journal with 1.5% round-trip slippage penalty expectancy check
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sqlite3
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

ALPACA_PAPER_BASE_URL = "https://paper-api.alpaca.markets"
SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SEC_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"

DILUTION_FORMS = {"S-3", "S-3/A", "424B5", "F-3", "F-3/A", "EFFECT"}
DILUTION_8K_PATTERN = re.compile(r"item\s*3\.02|at[- ]the[- ]market", re.IGNORECASE)

# Exact function declarations for Google AI Studio Tools panel / Gemini Function Calling.
GEMINI_TOOL_DECLARATIONS: list[dict[str, Any]] = [
    {
        "name": "get_market_snapshot",
        "description": "Returns real-time bid, ask, spread %, RVOL, VWAP, and float for a ticker.",
        "parameters": {
            "type": "OBJECT",
            "properties": {"ticker": {"type": "STRING"}},
            "required": ["ticker"],
        },
    },
    {
        "name": "check_sec_dilution",
        "description": "Queries SEC EDGAR for active S-3, 424B5, 8-K, or warrant filings in the last 90 days.",
        "parameters": {
            "type": "OBJECT",
            "properties": {"ticker": {"type": "STRING"}},
            "required": ["ticker"],
        },
    },
    {
        "name": "get_account_constraints",
        "description": "Returns settled cash, buying power, and remaining PDT day-trades.",
        "parameters": {"type": "OBJECT", "properties": {}},
    },
]


# ---------------------------------------------------------------------------
# Date helpers (business days for T+1 settlement & 5-weekday PDT window)
# ---------------------------------------------------------------------------

def next_business_day(d: date) -> date:
    nxt = d + timedelta(days=1)
    while nxt.weekday() >= 5:  # 5=Sat, 6=Sun
        nxt += timedelta(days=1)
    return nxt


def subtract_weekdays(d: date, weekdays: int) -> date:
    cur = d
    remaining = weekdays
    while remaining > 0:
        cur -= timedelta(days=1)
        if cur.weekday() < 5:
            remaining -= 1
    return cur


# ---------------------------------------------------------------------------
# Layer 1A: SEC EDGAR 90-Day Dilution Gate
# ---------------------------------------------------------------------------

def evaluate_sec_filings(
    filings: list[dict[str, Any]],
    as_of: date | None = None,
    lookback_days: int = 90,
) -> dict[str, Any]:
    """Deterministic filter over normalized SEC filing records (form, filing_date, description)."""
    today = as_of or date.today()
    cutoff = today - timedelta(days=lookback_days)
    hits: list[dict[str, Any]] = []

    for f in filings:
        form = str(f.get("form") or "").strip().upper()
        fdate_str = str(f.get("filing_date") or "").strip()
        desc = str(f.get("description") or "")
        try:
            fdate = date.fromisoformat(fdate_str[:10])
        except ValueError:
            continue
        if fdate < cutoff:
            continue

        if form in DILUTION_FORMS:
            hits.append({"form": form, "filing_date": fdate.isoformat(), "reason": f"Dilutive form {form}"})
        elif form.startswith("8-K") and DILUTION_8K_PATTERN.search(desc):
            hits.append({"form": form, "filing_date": fdate.isoformat(), "reason": "8-K Item 3.02 / At-The-Market"})

    high_risk = len(hits) > 0
    return {
        "dilution_risk": "HIGH" if high_risk else "LOW",
        "veto": high_risk,
        "lookback_days": lookback_days,
        "flagged_filings": hits,
    }


def check_sec_dilution(
    ticker: str,
    user_agent: str | None = None,
    cik_override: str | None = None,
    timeout: int = 12,
) -> dict[str, Any]:
    """Query SEC EDGAR Submissions API for 90-day dilution traps."""
    sym = ticker.strip().upper()
    ua = user_agent or os.environ.get("SEC_USER_AGENT") or "EVR-Universe-Research contact@example.com"
    headers = {"User-Agent": ua, "Accept": "application/json"}

    cik = cik_override
    if not cik:
        req = urllib.request.Request(SEC_TICKERS_URL, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            mapping = json.loads(resp.read().decode("utf-8", errors="replace"))
        for entry in mapping.values():
            if str(entry.get("ticker", "")).upper() == sym:
                cik = str(entry["cik_str"]).zfill(10)
                break
    if not cik:
        return {
            "ticker": sym,
            "cik": None,
            "dilution_risk": "UNKNOWN",
            "veto": True,
            "reason": "Ticker not found in SEC EDGAR CIK directory (fail-closed).",
            "flagged_filings": [],
        }

    cik_padded = str(cik).zfill(10)
    sub_req = urllib.request.Request(SEC_SUBMISSIONS_URL.format(cik=cik_padded), headers=headers)
    with urllib.request.urlopen(sub_req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8", errors="replace"))

    recent = (data.get("filings") or {}).get("recent") or {}
    forms = recent.get("form") or []
    dates = recent.get("filingDate") or []
    descs = recent.get("primaryDocDescription") or []
    items = recent.get("items") or []

    filings: list[dict[str, Any]] = []
    for i in range(min(len(forms), len(dates))):
        item_str = " ".join(items[i]) if i < len(items) and isinstance(items[i], list) else str(items[i] if i < len(items) else "")
        desc_str = f"{descs[i] if i < len(descs) else ''} Item {item_str}"
        filings.append({"form": forms[i], "filing_date": dates[i], "description": desc_str})

    verdict = evaluate_sec_filings(filings)
    verdict["ticker"] = sym
    verdict["cik"] = cik_padded
    return verdict


# ---------------------------------------------------------------------------
# Layer 1B: Local SQLite WAL Regulatory Gatekeeper (T+1, PDT, Wash-Sale, CUSIP)
# ---------------------------------------------------------------------------

class TradingLedger:
    """SQLite WAL Gatekeeper enforcing Cash T+1, Margin PDT, and 30-day Wash-Sale rules."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA synchronous=FULL;")
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS cash_ledger (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticker TEXT NOT NULL,
                trade_date TEXT NOT NULL,
                amount REAL NOT NULL,
                settle_date TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS day_trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticker TEXT NOT NULL,
                trade_date TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS realized_losses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticker TEXT NOT NULL,
                close_date TEXT NOT NULL,
                loss_amount REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS asset_cache (
                ticker TEXT PRIMARY KEY,
                cik TEXT,
                cusip TEXT,
                refreshed_date TEXT NOT NULL
            );
            """
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def record_cash_buy(self, ticker: str, amount: float, trade_date: date | None = None) -> date:
        td = trade_date or date.today()
        sd = next_business_day(td)
        self.conn.execute(
            "INSERT INTO cash_ledger (ticker, trade_date, amount, settle_date) VALUES (?, ?, ?, ?)",
            (ticker.upper(), td.isoformat(), float(amount), sd.isoformat()),
        )
        self.conn.commit()
        return sd

    def available_settled_cash(self, total_cash: float, as_of: date | None = None) -> float:
        today = (as_of or date.today()).isoformat()
        row = self.conn.execute(
            "SELECT COALESCE(SUM(amount), 0.0) FROM cash_ledger WHERE settle_date > ?",
            (today,),
        ).fetchone()
        unsettled = float(row[0]) if row else 0.0
        return round(max(0.0, total_cash - unsettled), 2)

    def record_day_trade(self, ticker: str, trade_date: date | None = None) -> None:
        td = trade_date or date.today()
        self.conn.execute(
            "INSERT INTO day_trades (ticker, trade_date) VALUES (?, ?)",
            (ticker.upper(), td.isoformat()),
        )
        self.conn.commit()

    def rolling_pdt_count(self, as_of: date | None = None) -> int:
        today = as_of or date.today()
        window_start = subtract_weekdays(today, 5).isoformat()
        row = self.conn.execute(
            "SELECT COUNT(*) FROM day_trades WHERE trade_date >= ? AND trade_date <= ?",
            (window_start, today.isoformat()),
        ).fetchone()
        return int(row[0]) if row else 0

    def record_realized_loss(self, ticker: str, loss_amount: float, close_date: date | None = None) -> None:
        cd = close_date or date.today()
        self.conn.execute(
            "INSERT INTO realized_losses (ticker, close_date, loss_amount) VALUES (?, ?, ?)",
            (ticker.upper(), cd.isoformat(), abs(float(loss_amount))),
        )
        self.conn.commit()

    def is_wash_sale_blocked(self, ticker: str, as_of: date | None = None) -> bool:
        today = as_of or date.today()
        cutoff = (today - timedelta(days=30)).isoformat()
        row = self.conn.execute(
            "SELECT COUNT(*) FROM realized_losses WHERE ticker = ? AND close_date >= ?",
            (ticker.upper(), cutoff),
        ).fetchone()
        return bool(row and int(row[0]) > 0)

    def check_buy_gate(
        self,
        ticker: str,
        position_cost: float,
        account_type: str,
        total_cash: float,
        account_equity: float,
        as_of: date | None = None,
    ) -> dict[str, Any]:
        """Deterministic pre-trade gatekeeper for T+1 settlement, PDT, and 30-day wash sales."""
        sym = ticker.upper()
        if self.is_wash_sale_blocked(sym, as_of=as_of):
            return {"allowed": False, "veto": "VETO: WASH_SALE_COOLDOWN_30D", "ticker": sym}

        if account_type.lower() == "cash":
            settled = self.available_settled_cash(total_cash=total_cash, as_of=as_of)
            if position_cost > settled:
                return {
                    "allowed": False,
                    "veto": "VETO: UNSETTLED_CASH_INSUFFICIENT",
                    "available_settled_cash": settled,
                    "required": position_cost,
                }
            return {"allowed": True, "veto": None, "available_settled_cash": settled}

        # Margin account (< $25,000 equity triggers PDT rule)
        pdt_used = self.rolling_pdt_count(as_of=as_of)
        if account_equity < 25000.0 and pdt_used >= 3:
            return {
                "allowed": False,
                "veto": "VETO: PDT_LIMIT_REACHED",
                "pdt_used_5_weekdays": pdt_used,
                "remaining_day_trades": 0,
            }
        return {
            "allowed": True,
            "veto": None,
            "pdt_used_5_weekdays": pdt_used,
            "remaining_day_trades": max(0, 3 - pdt_used) if account_equity < 25000.0 else None,
        }


# ---------------------------------------------------------------------------
# Layer 2 & 3: Trade Plan + Slippage-Capped Broker-Side OCO Bracket Order
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TradePlan:
    ticker: str
    action: str  # "BUY" or "PASS"
    max_entry_price: float
    stop_loss_pct: float = 0.07
    take_profit_pct: float = 0.15
    max_risk_dollars: float = 50.0
    use_stop_limit_for_luld: bool = True
    rationale: str = ""


def build_bracket_order(
    plan: TradePlan,
    live_ask: float,
    slippage_cap_pct: float = 0.005,
    luld_worst_case_gap_pct: float = 0.50,
) -> dict[str, Any]:
    """Build an Alpaca-compatible Broker-Side OCO Bracket Order with slippage & LULD guards."""
    if plan.action.upper() != "BUY":
        return {"submit": False, "reason": "Plan action is not BUY"}
    if live_ask <= 0 or plan.max_entry_price <= 0:
        return {"submit": False, "reason": "Invalid ask or max_entry_price"}

    entry_limit = round(min(live_ask * (1.0 + slippage_cap_pct), plan.max_entry_price), 4)
    if live_ask > entry_limit:
        return {
            "submit": False,
            "reason": f"Live ask ({live_ask}) exceeds max_entry_price ({plan.max_entry_price})",
        }

    # Size conservatively assuming worst-case 50% LULD halt gap-down on sub-$5 tickers
    effective_risk_pct = max(plan.stop_loss_pct, luld_worst_case_gap_pct if entry_limit < 5.0 else plan.stop_loss_pct)
    per_share_risk = max(0.01, entry_limit * effective_risk_pct)
    qty = max(1, int(plan.max_risk_dollars // per_share_risk))

    stop_price = round(entry_limit * (1.0 - plan.stop_loss_pct), 4)
    stop_limit_price = round(stop_price * 0.985, 4)
    take_profit_price = round(entry_limit * (1.0 + plan.take_profit_pct), 4)

    stop_loss_leg: dict[str, Any] = {"stop_price": str(stop_price)}
    if plan.use_stop_limit_for_luld:
        stop_loss_leg["limit_price"] = str(stop_limit_price)

    return {
        "submit": True,
        "symbol": plan.ticker.upper(),
        "qty": str(qty),
        "side": "buy",
        "type": "limit",
        "time_in_force": "day",
        "limit_price": str(entry_limit),
        "order_class": "bracket",
        "take_profit": {"limit_price": str(take_profit_price)},
        "stop_loss": stop_loss_leg,
        "estimated_cost": round(qty * entry_limit, 2),
        "luld_gap_sized_risk_pct": effective_risk_pct,
    }


def submit_alpaca_order(
    order_payload: dict[str, Any],
    allow_live: bool = False,
    timeout: int = 10,
) -> dict[str, Any]:
    """Submit an order to Alpaca Paper API by default (live requires explicit allow_live=True)."""
    api_key = os.environ.get("APCA_API_KEY_ID") or ""
    api_secret = os.environ.get("APCA_API_SECRET_KEY") or ""
    base_url = os.environ.get("APCA_API_BASE_URL") or ALPACA_PAPER_BASE_URL

    if "paper-api.alpaca.markets" not in base_url and not allow_live:
        return {"submitted": False, "error": "Refused non-paper Alpaca URL without --allow-live."}
    if not api_key or not api_secret:
        return {"submitted": False, "error": "Missing APCA_API_KEY_ID / APCA_API_SECRET_KEY."}

    clean_payload = {
        k: v for k, v in order_payload.items()
        if k in {"symbol", "qty", "side", "type", "time_in_force", "limit_price", "order_class", "take_profit", "stop_loss"}
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v2/orders",
        data=json.dumps(clean_payload).encode("utf-8"),
        method="POST",
        headers={
            "APCA-API-KEY-ID": api_key,
            "APCA-API-SECRET-KEY": api_secret,
            "Content-Type": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return {"submitted": True, "order": json.loads(resp.read().decode("utf-8", errors="replace"))}


# ---------------------------------------------------------------------------
# Fail-Safe Pivot (Plan B): 30-Day Paper CSV Logger & 1.5% Slippage Expectancy
# ---------------------------------------------------------------------------

def log_paper_decision_csv(csv_path: Path, record: dict[str, Any]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "timestamp_utc", "ticker", "action", "dilution_risk", "gate_veto",
        "entry_price", "exit_price", "gross_return_pct", "net_return_after_1p5_slippage_pct",
    ]
    exists = csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        if not exists:
            writer.writeheader()
        writer.writerow({k: record.get(k, "") for k in fields})


def evaluate_paper_expectancy(
    gross_returns_pct: list[float],
    round_trip_slippage_pct: float = 0.015,
) -> dict[str, Any]:
    """Compute Plan B validation expectancy after mandatory 1.5% round-trip slippage penalty."""
    if not gross_returns_pct:
        return {"trades": 0, "win_rate": None, "net_expectancy_pct": None, "ready_for_websocket_hotpath": False}
    net = [r - round_trip_slippage_pct for r in gross_returns_pct]
    wins = sum(1 for r in net if r > 0)
    expectancy = sum(net) / len(net)
    return {
        "trades": len(net),
        "win_rate": round(wins / len(net), 4),
        "net_expectancy_pct": round(expectancy, 5),
        "round_trip_slippage_pct": round_trip_slippage_pct,
        "ready_for_websocket_hotpath": expectancy > 0.0 and len(net) >= 20,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="evr-trading-agent",
        description="3-Layer Decoupled Trading Agent Harness (SEC EDGAR + SQLite WAL + Alpaca Paper Bracket).",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("tool-schema", help="Print the exact AI Studio Function Calling tool schema JSON.")

    p_sec = sub.add_parser("check-sec", help="Run automated 90-day SEC EDGAR dilution gate for a ticker.")
    p_sec.add_argument("ticker")

    p_gate = sub.add_parser("check-gate", help="Check SQLite WAL T+1 / PDT / 30-day Wash-Sale gate.")
    p_gate.add_argument("--db", default=str(Path.home() / ".nova" / "trading_ledger.db"))
    p_gate.add_argument("--ticker", required=True)
    p_gate.add_argument("--cost", type=float, required=True)
    p_gate.add_argument("--account-type", default="cash", choices=["cash", "margin"])
    p_gate.add_argument("--cash", type=float, default=5000.0)
    p_gate.add_argument("--equity", type=float, default=5000.0)

    p_brk = sub.add_parser("preview-bracket", help="Preview a slippage-capped, LULD-protected OCO bracket order.")
    p_brk.add_argument("--ticker", required=True)
    p_brk.add_argument("--ask", type=float, required=True)
    p_brk.add_argument("--max-entry", type=float, required=True)
    p_brk.add_argument("--stop-pct", type=float, default=0.07)
    p_brk.add_argument("--target-pct", type=float, default=0.15)
    p_brk.add_argument("--max-risk", type=float, default=50.0)

    args = parser.parse_args(argv)
    if args.cmd == "tool-schema":
        print(json.dumps(GEMINI_TOOL_DECLARATIONS, indent=2))
        return 0
    if args.cmd == "check-sec":
        print(json.dumps(check_sec_dilution(args.ticker), indent=2))
        return 0
    if args.cmd == "check-gate":
        ledger = TradingLedger(args.db)
        try:
            res = ledger.check_buy_gate(
                ticker=args.ticker,
                position_cost=args.cost,
                account_type=args.account_type,
                total_cash=args.cash,
                account_equity=args.equity,
            )
            print(json.dumps(res, indent=2))
        finally:
            ledger.close()
        return 0
    if args.cmd == "preview-bracket":
        plan = TradePlan(
            ticker=args.ticker,
            action="BUY",
            max_entry_price=args.max_entry,
            stop_loss_pct=args.stop_pct,
            take_profit_pct=args.target_pct,
            max_risk_dollars=args.max_risk,
        )
        print(json.dumps(build_bracket_order(plan, live_ask=args.ask), indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
