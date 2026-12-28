#!/usr/bin/env python3
"""Unit tests for evr/peer_check.py ("Classmate Proofreader")."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from evr import peer_check  # noqa: E402


class PeerCheckTests(unittest.TestCase):
    def test_select_peer_prefers_warm_different_family(self):
        avail = ["mlx-community/gpt-oss-20b-MXFP4-Q8", "evr-qwen", "EVR-LUNI", "nova-claw"]
        warm = ["mlx-community/gpt-oss-20b-MXFP4-Q8", "EVR-LUNI"]
        self.assertEqual(
            peer_check.select_peer_model("mlx-community/gpt-oss-20b-MXFP4-Q8", avail, resident_models=warm),
            "EVR-LUNI",
        )
        self.assertEqual(
            peer_check.select_peer_model("EVR-LUNI", avail, resident_models=warm),
            "mlx-community/gpt-oss-20b-MXFP4-Q8",
        )

    def test_run_peer_check_valid_revise_and_isolated_session_header(self):
        seen_headers = {}

        def fake_opener(req, timeout):
            if req.full_url.endswith("/v1/models"):
                return 200, json.dumps({
                    "data": [{"id": "gpt-oss:20b"}, {"id": "gemma-4"}]
                }).encode("utf-8")
            if req.full_url.endswith("/v1/stats"):
                return 200, json.dumps({
                    "residency": {"active_workers": [{"id": "gpt-oss:20b"}, {"id": "gemma-4"}]}
                }).encode("utf-8")
            seen_headers.update({k.lower(): v for k, v in req.header_items()})
            return 200, json.dumps({
                "choices": [{
                    "message": {
                        "content": json.dumps({
                            "verdict": "revise",
                            "issues": [{"severity": "high", "location": "line 12", "note": "Off-by-one loop bound"}],
                        })
                    }
                }]
            }).encode("utf-8")

        res = peer_check.run_peer_check(
            ask="Write a binary search function",
            draft="def bs(a, x): ...",
            mode="code",
            primary_model="gpt-oss:20b",
            http_opener=fake_opener,
        )
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["peer_model"], "gemma-4")
        self.assertEqual(res["verdict"], "revise")
        self.assertEqual(len(res["issues"]), 1)
        self.assertTrue(seen_headers["x-evr-session"].startswith("peer-check-"))
        self.assertEqual(seen_headers["x-evr-agent"], "evr-peer-check")

    def test_fail_open_on_uma_503_and_invalid_json(self):
        def opener_503(req, timeout):
            return 503, b'{"error":"uma pressure"}'

        res = peer_check.run_peer_check(
            ask="Write a scene",
            draft="Rain fell on the neon street.",
            mode="write",
            peer_model="gemma-4",
            http_opener=opener_503,
        )
        self.assertEqual(res["status"], "skipped")
        self.assertEqual(res["reason"], "uma_pressure")
        self.assertEqual(res["verdict"], "pass")

        def opener_bad(req, timeout):
            return 200, json.dumps({"choices": [{"message": {"content": "not json"}}]}).encode("utf-8")

        res2 = peer_check.run_peer_check(
            ask="Check logic",
            draft="A implies B.",
            mode="check",
            peer_model="gemma-4",
            http_opener=opener_bad,
        )
        self.assertEqual(res2["status"], "failed")
        self.assertEqual(res2["verdict"], "pass")


if __name__ == "__main__":
    unittest.main()
