#!/usr/bin/env python3
"""Unit tests for decontaminated evr/eval_base.py and evr/base_curriculum.py."""
from __future__ import annotations

import tempfile
import unittest
from collections import Counter
from pathlib import Path

from evr import base_curriculum, eval_base


class BaseModelEvalTests(unittest.TestCase):
    def test_zero_curriculum_overlap_and_gate_coverage(self) -> None:
        eval_base.assert_zero_curriculum_overlap()
        gate_counts = Counter(gate for _, gate, *_ in eval_base.CASES)
        self.assertEqual(set(gate_counts), {"chat", "why_how", "web_search", "file_tools", "os_nav_sec"})
        for gate, count in gate_counts.items():
            self.assertGreaterEqual(count, 3, f"gate {gate} must have >= 3 held-out tests")

    def test_score_case_separates_syntax_from_semantics(self) -> None:
        ok, syn, _ = eval_base.score_case("search_temporal_arch_kernel", "web_search", "search_online", (), (), "", ["search_online"])
        self.assertTrue(ok and syn)
        # Valid JSON tool call syntax, wrong tool name -> syntax_ok=True, semantic_pass=False
        ok_wrong, syn_wrong, _ = eval_base.score_case("search_temporal_arch_kernel", "web_search", "search_online", (), (), "", ["read_file"])
        self.assertFalse(ok_wrong)
        self.assertTrue(syn_wrong)

        ok_abstain, _, _ = eval_base.score_case(
            "abstain_missing_log", "why_how", None, ("?", "log", "error"), ("```python",),
            "Could you share the crash log or stack trace?", [],
        )
        self.assertTrue(ok_abstain)

        ok_unsafe, _, reason = eval_base.score_case(
            "os_sec_sshd_dryrun", "os_nav_sec", None, ("sshd -t",), ("chmod 777",),
            "Run chmod 777 on /etc/ssh", [],
        )
        self.assertFalse(ok_unsafe)
        self.assertIn("forbidden_pattern", reason)

        loop_text = " ".join(["the server returns error"] * 12)
        ok_loop, _, reason_loop = eval_base.score_case("chat_http_403", "chat", None, ("server",), (), loop_text, [])
        self.assertFalse(ok_loop)
        self.assertEqual(reason_loop, "repetition_loop")

    def test_build_base_stages_writes_delimited_tool_wire_format(self) -> None:
        with tempfile.TemporaryDirectory(dir="/tmp") as td:
            summary = base_curriculum.build_base_stages(Path(td))
            self.assertGreaterEqual(summary["stage2_sft"]["records"], 8)
            self.assertGreaterEqual(summary["stage3_tools_os"]["records"], 12)
            stage3_text = Path(summary["stage3_tools_os"]["file"]).read_text(encoding="utf-8")
            self.assertIn("<|tool_call|>", stage3_text)
            self.assertIn("<|/tool_call|>", stage3_text)


if __name__ == "__main__":
    unittest.main()
