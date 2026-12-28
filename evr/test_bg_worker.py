#!/usr/bin/env python3
"""Unit tests for the EVR Background Context-Hygiene Worker (Contract v0.1)."""
from __future__ import annotations

import json
import sys
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from evr import bg_worker  # noqa: E402


class BackgroundHygieneWorkerTests(unittest.TestCase):
    def test_zero_corruption_bypass_rules(self):
        self.assertEqual(bg_worker.should_bypass("extract_memory", "/clear"), (True, "slash_command"))
        self.assertEqual(bg_worker.should_bypass("extract_memory", "ok thanks!"), (True, "trivial_ack"))
        self.assertEqual(
            bg_worker.should_bypass("classify_intent", "something", static_router_matched=True),
            (True, "static_router_matched"),
        )
        self.assertEqual(
            bg_worker.should_bypass("compress_context", "Here is code:\n```python\nprint(1)\n```"),
            (True, "contains_code_or_diff_or_trace"),
        )
        self.assertEqual(
            bg_worker.should_bypass("compress_context", "diff --git a/x.go b/x.go\n@@ -1,2 +1,2 @@"),
            (True, "contains_code_or_diff_or_trace"),
        )
        self.assertEqual(
            bg_worker.should_bypass("compress_context", '{"tool":"read_file","arguments":{}}'),
            (True, "contains_tool_json"),
        )
        self.assertEqual(
            bg_worker.should_bypass("compress_context", "Edit /Users/tk/projects/evr-universe/server/main.go"),
            (True, "contains_exact_path"),
        )
        self.assertEqual(
            bg_worker.should_bypass("rewrite_query", "grep requestSessionScope server/providers.go"),
            (True, "exact_file_symbol_or_grep_query"),
        )
        self.assertEqual(
            bg_worker.should_bypass("compress_context", "We decided to keep foreground chat responsive and concise."),
            (False, None),
        )

    def test_valid_envelopes_headers_and_metadata_only_telemetry(self):
        seen_requests = []
        telemetry_events = []

        def fake_opener(req, timeout):
            url = req.full_url
            headers = {k.lower(): v for k, v in req.header_items()}
            body = json.loads(req.data.decode("utf-8")) if req.data else None
            seen_requests.append((url, headers, body, timeout))
            if url.endswith("/v1/chat/completions"):
                return 200, json.dumps({
                    "choices": [{
                        "message": {
                            "content": json.dumps({
                                "facts": ["User prefers Apache 2.0"],
                                "open_tasks": ["Benchmark co-residency"],
                                "entities": ["evrd"],
                            })
                        }
                    }],
                    "usage": {"prompt_tokens": 42, "completion_tokens": 18},
                }).encode("utf-8")
            if url.endswith("/v1/stats"):
                return 200, json.dumps({"residency": {"used_mb": 14500}}).encode("utf-8")
            if url.endswith("/v1/telemetry/events"):
                telemetry_events.append(body)
                return 202, b'{"accepted":true}'
            raise AssertionError(f"unexpected url: {url}")

        worker = bg_worker.BackgroundHygieneWorker(
            bg_worker.BackgroundWorkerConfig(
                model="evr/evr-v3-200m-code",
                auth_token="tok-test",
                timeout_sec=20.0,  # must clamp to <= 8.0s
                temperature=0.7,   # must clamp to <= 0.1
            ),
            http_opener=fake_opener,
        )
        trace_id = "0123456789abcdef0123456789abcdef"
        env = worker.run_task(
            "extract_memory",
            "User: Remember we switched to Apache 2.0.\nAssistant: Noted.",
            session_id="sess42",
            trace_id=trace_id,
        )
        self.assertTrue(bg_worker.validate_envelope(env))
        self.assertEqual(env["status"], "ok")
        self.assertEqual(env["trace_id"], trace_id)
        self.assertEqual(env["payload"]["facts"], ["User prefers Apache 2.0"])

        chat_url, chat_hdrs, chat_body, chat_timeout = seen_requests[0]
        self.assertTrue(chat_url.endswith("/v1/chat/completions"))
        self.assertEqual(chat_hdrs["x-evr-session"], "bg-extract_memory-sess42")
        self.assertEqual(chat_hdrs["x-evr-agent"], "evr-bg-worker")
        self.assertEqual(chat_hdrs["x-evr-priority"], "background")
        self.assertEqual(chat_hdrs["x-evr-trace"], trace_id)
        self.assertLessEqual(chat_timeout, 8.0)
        self.assertLessEqual(chat_body["temperature"], 0.1)
        self.assertEqual(chat_body["max_tokens"], 384)

        self.assertEqual(len(telemetry_events), 1)
        meta = telemetry_events[0]["metadata"]
        self.assertTrue(meta["schema_valid"])
        self.assertFalse(meta["preempted"])
        self.assertIsNone(meta["dropped_reason"])
        self.assertEqual(meta["residency_used_mb"], 14500)
        self.assertNotIn("content", meta)
        self.assertNotIn("prompt_content", meta)

    def test_fail_closed_on_invalid_schema_with_zero_retries(self):
        calls = {"chat": 0}

        def fake_opener(req, timeout):
            if req.full_url.endswith("/v1/chat/completions"):
                calls["chat"] += 1
                return 200, json.dumps({
                    "choices": [{"message": {"content": "Not JSON at all"}}]
                }).encode("utf-8")
            return 200, b"{}"

        worker = bg_worker.BackgroundHygieneWorker(
            bg_worker.BackgroundWorkerConfig(emit_telemetry=False),
            http_opener=fake_opener,
        )
        env = worker.run_task("classify_intent", "Can you help me organize my project notes?")
        self.assertEqual(calls["chat"], 1)  # zero retries
        self.assertEqual(env["status"], "failed")
        self.assertEqual(env["skipped_reason"], "invalid_schema")
        self.assertIsNone(env["payload"])

    def test_uma_pressure_503_and_preemption(self):
        def opener_503(req, timeout):
            if req.full_url.endswith("/v1/chat/completions"):
                return 503, b'{"error":{"message":"UMA admission denied"}}'
            return 200, b"{}"

        w503 = bg_worker.BackgroundHygieneWorker(
            bg_worker.BackgroundWorkerConfig(emit_telemetry=False),
            http_opener=opener_503,
        )
        env = w503.run_task("rewrite_query", "where is the cache logic")
        self.assertEqual(env["status"], "skipped")
        self.assertEqual(env["skipped_reason"], "uma_pressure")

        def opener_timeout(req, timeout):
            if req.full_url.endswith("/v1/chat/completions"):
                raise TimeoutError("preempted by foreground")
            return 200, b"{}"

        w_pre = bg_worker.BackgroundHygieneWorker(
            bg_worker.BackgroundWorkerConfig(emit_telemetry=False),
            http_opener=opener_timeout,
        )
        env2 = w_pre.run_task("rewrite_query", "where is the cache logic")
        self.assertEqual(env2["status"], "preempted")
        self.assertIsNone(env2["payload"])

    def test_single_flight_scheduler_supersedes_pending_jobs(self):
        gate = threading.Event()
        first_started = threading.Event()
        executed_texts = []
        delivered = []

        def fake_opener(req, timeout):
            body = json.loads(req.data.decode("utf-8"))
            user_text = body["messages"][-1]["content"]
            executed_texts.append(user_text)
            if len(executed_texts) == 1:
                first_started.set()
                gate.wait(timeout=2.0)
            return 200, json.dumps({
                "choices": [{
                    "message": {
                        "content": json.dumps({"intent": "organize", "confidence": 0.9})
                    }
                }]
            }).encode("utf-8")

        worker = bg_worker.BackgroundHygieneWorker(
            bg_worker.BackgroundWorkerConfig(emit_telemetry=False),
            http_opener=fake_opener,
        )
        sched = bg_worker.BackgroundHygieneScheduler(worker)
        try:
            sched.submit("classify_intent", "turn one", session_id="s1", on_result=delivered.append)
            self.assertTrue(first_started.wait(timeout=2.0))
            # Submit 3 newer turns while turn one is running; only the latest should execute.
            sched.submit("classify_intent", "turn two", session_id="s1", on_result=delivered.append)
            sched.submit("classify_intent", "turn three", session_id="s1", on_result=delivered.append)
            sched.submit("classify_intent", "turn four", session_id="s1", on_result=delivered.append)
            gate.set()
            self.assertTrue(sched.wait_idle(timeout=3.0))
            # Wait briefly for completion count to reach 2.
            for _ in range(40):
                if sched.completed_count >= 2:
                    break
                threading.Event().wait(0.02)
            self.assertEqual(executed_texts, ["turn one", "turn four"])
            self.assertEqual(sched.superseded_count, 2)
            self.assertEqual(len(delivered), 2)
        finally:
            gate.set()
            sched.close()


if __name__ == "__main__":
    unittest.main()
