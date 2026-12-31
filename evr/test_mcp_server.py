"""Unit tests for Phase 2: EVR-Universe local MCP server (JSON-RPC 2.0)."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from evr.emergency_library import EmergencyLibrary
from evr.pyro_bridge import BayesianAbstentionGate
from scripts.evr_mcp_server import handle_request


class EVRMCPServerTests(unittest.TestCase):
    def test_mcp_initialize_list_and_tool_calls(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lib = EmergencyLibrary(db_path=Path(tmp) / "mcp_emg.db")
            gate = BayesianAbstentionGate()

            init = handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize"}, lib, gate)
            self.assertEqual(init["result"]["serverInfo"]["name"], "evr-universe-mcp")

            listed = handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}, lib, gate)
            names = {t["name"] for t in listed["result"]["tools"]}
            self.assertTrue({"emergency_search", "emergency_edit", "epistemic_gate", "causal_step_sim"}.issubset(names))

            search = handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {"name": "emergency_search", "arguments": {"query": "water"}},
                },
                lib,
                gate,
            )
            hits = json.loads(search["result"]["content"][0]["text"])
            self.assertTrue(any(h["entry_id"] == "prep-water-purification" for h in hits))

            gated = handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {
                        "name": "epistemic_gate",
                        "arguments": {"retrieval_consensus": 0.25, "high_stakes": True},
                    },
                },
                lib,
                gate,
            )
            decision = json.loads(gated["result"]["content"][0]["text"])
            self.assertEqual(decision["decision"], "abstain_null")


if __name__ == "__main__":
    unittest.main()
