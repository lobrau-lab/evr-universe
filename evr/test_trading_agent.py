import tempfile
import unittest
from datetime import date
from pathlib import Path

from evr.trading_agent import (
    GEMINI_TOOL_DECLARATIONS,
    TradePlan,
    TradingLedger,
    build_bracket_order,
    evaluate_paper_expectancy,
    evaluate_sec_filings,
    next_business_day,
)


class TestTradingAgent(unittest.TestCase):
    def test_tool_schema_contains_exact_three_functions(self):
        names = [t["name"] for t in GEMINI_TOOL_DECLARATIONS]
        self.assertEqual(names, ["get_market_snapshot", "check_sec_dilution", "get_account_constraints"])

    def test_sec_dilution_gate_flags_s3_424b5_and_8k_item_302(self):
        as_of = date(2026, 12, 31)
        clean = evaluate_sec_filings(
            [{"form": "10-Q", "filing_date": "2026-11-15", "description": "Quarterly report"}],
            as_of=as_of,
        )
        self.assertEqual(clean["dilution_risk"], "LOW")
        self.assertFalse(clean["veto"])

        trap = evaluate_sec_filings(
            [
                {"form": "424B5", "filing_date": "2026-12-01", "description": "Prospectus supplement"},
                {"form": "8-K", "filing_date": "2026-12-10", "description": "Item 3.02 Unregistered Sales of Equity Securities"},
            ],
            as_of=as_of,
        )
        self.assertEqual(trap["dilution_risk"], "HIGH")
        self.assertTrue(trap["veto"])
        self.assertEqual(len(trap["flagged_filings"]), 2)

        # Filing older than 90 days is ignored
        stale = evaluate_sec_filings(
            [{"form": "S-3", "filing_date": "2026-06-01", "description": "Old shelf"}],
            as_of=as_of,
        )
        self.assertFalse(stale["veto"])

    def test_sqlite_wal_t1_settlement_pdt_and_wash_sale_gates(self):
        with tempfile.TemporaryDirectory() as td:
            ledger = TradingLedger(Path(td) / "ledger.db")
            try:
                friday = date(2026, 12, 18)  # Friday -> settles Monday Dec 21
                settle = ledger.record_cash_buy("ABCD", 800.0, trade_date=friday)
                self.assertEqual(settle, next_business_day(friday))
                self.assertEqual(settle.weekday(), 0)  # Monday

                # Cash account T+1 check: $1000 total - $800 unsettled = $200 available
                blocked_cash = ledger.check_buy_gate("WXYZ", 300.0, "cash", 1000.0, 1000.0, as_of=friday)
                self.assertFalse(blocked_cash["allowed"])
                self.assertEqual(blocked_cash["veto"], "VETO: UNSETTLED_CASH_INSUFFICIENT")

                # Margin PDT check (< $25k): 3 day trades within 5 weekdays blocks 4th
                for d in [date(2026, 12, 14), date(2026, 12, 15), date(2026, 12, 16)]:
                    ledger.record_day_trade("TEST", trade_date=d)
                blocked_pdt = ledger.check_buy_gate("WXYZ", 200.0, "margin", 5000.0, 5000.0, as_of=friday)
                self.assertFalse(blocked_pdt["allowed"])
                self.assertEqual(blocked_pdt["veto"], "VETO: PDT_LIMIT_REACHED")

                # 30-day Wash-Sale cooldown check
                ledger.record_realized_loss("WASH", 45.0, close_date=date(2026, 12, 10))
                blocked_wash = ledger.check_buy_gate("WASH", 100.0, "cash", 5000.0, 5000.0, as_of=friday)
                self.assertFalse(blocked_wash["allowed"])
                self.assertEqual(blocked_wash["veto"], "VETO: WASH_SALE_COOLDOWN_30D")
            finally:
                ledger.close()

    def test_bracket_order_caps_slippage_and_uses_stop_limit_luld_sizing(self):
        plan = TradePlan(ticker="XYZ", action="BUY", max_entry_price=1.45, stop_loss_pct=0.07, take_profit_pct=0.15, max_risk_dollars=50.0)
        order = build_bracket_order(plan, live_ask=1.40)
        self.assertTrue(order["submit"])
        self.assertEqual(order["order_class"], "bracket")
        # 1.40 * 1.005 = 1.407 <= 1.45
        self.assertEqual(float(order["limit_price"]), 1.407)
        self.assertIn("limit_price", order["stop_loss"])  # Stop-Limit for LULD protection
        self.assertEqual(order["luld_gap_sized_risk_pct"], 0.50)

    def test_plan_b_paper_expectancy_applies_1p5_slippage_penalty(self):
        # 20 trades averaging +1.0% gross -> -0.5% net after 1.5% slippage -> NOT ready
        fail = evaluate_paper_expectancy([0.01] * 20)
        self.assertFalse(fail["ready_for_websocket_hotpath"])
        self.assertLess(fail["net_expectancy_pct"], 0.0)

        # 25 trades averaging +3.0% gross -> +1.5% net -> ready
        ok = evaluate_paper_expectancy([0.03] * 25)
        self.assertTrue(ok["ready_for_websocket_hotpath"])
        self.assertGreater(ok["net_expectancy_pct"], 0.0)


if __name__ == "__main__":
    unittest.main()
