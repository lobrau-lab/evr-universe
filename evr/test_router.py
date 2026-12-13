#!/usr/bin/env python3
"""Tests for evr/router.py, evr_model_provider.py routing, and discover_providers evr/auto registration."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from evr.router import EVRRouteClassifier, distill_routing_dataset, load_routing_dataset


class EVRRouterTests(unittest.TestCase):
    def test_classifier_learns_chat_vs_code_and_roundtrips(self):
        train_samples = [
            ("Write a short story about a lighthouse keeper.", 0),
            ("Write song lyrics about driving through rain at midnight.", 0),
            ("Let's just chat about what makes a great sci-fi novel.", 0),
            ("Help me brainstorm a chorus and verse for an acoustic ballad.", 0),
            ("Write a Python script to parse JSONL files and compute averages.", 1),
            ("Build a SwiftUI macOS Tahoe app with Metal compute shaders.", 1),
            ("How do I change macOS DNS settings using networksetup in Terminal?", 1),
            ("Fix this TypeScript async bug and update the launchctl plist.", 1),
        ]
        clf = EVRRouteClassifier(num_buckets=1024, embed_dim=64, hidden_dim=32)
        metrics = clf.fit(train_samples, epochs=35, lr=1e-2)
        self.assertGreaterEqual(metrics["accuracy"], 0.99)

        with tempfile.TemporaryDirectory() as tmp:
            r_path = Path(tmp) / "router.npz"
            clf.save(r_path)
            loaded = EVRRouteClassifier.load(r_path)

        chat_pred = loaded.predict("Write lyrics for a nostalgic road trip story")
        code_pred = loaded.predict("Debug my Swift Metal app and check macOS networksetup")
        self.assertEqual(chat_pred["route"], "chat")
        self.assertEqual(chat_pred["blueprint"], "model-a")
        self.assertEqual(code_pred["route"], "code")
        self.assertEqual(code_pred["blueprint"], "model-b")

        forced_code = loaded.predict("/code hello there")
        self.assertEqual(forced_code["route"], "code")
        self.assertTrue(forced_code["override"])

    def test_low_confidence_requests_clarification(self):
        from server.adapters.evr_model_provider import select_model_path

        clf = EVRRouteClassifier(num_buckets=512, embed_dim=32, hidden_dim=16)
        clf.emb[:] = 0
        clf.w1[:] = 0
        clf.b1[:] = 0
        clf.w2[:] = 0
        clf.b2[:] = 0
        pred = clf.predict("some ambiguous words here")
        self.assertIsNone(pred["route"])
        self.assertTrue(pred["needs_clarification"])
        self.assertLess(pred["confidence"], 0.6)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            router_bin = tmp_path / "router.npz"
            clf.save(router_bin)
            with self.assertRaisesRegex(ValueError, "confidence"):
                select_model_path(
                    "some ambiguous words here",
                    chat_model=str(tmp_path / "a.evrbin"),
                    code_model=str(tmp_path / "b.evrbin"),
                    router_path=str(router_bin),
                )

    def test_distill_routing_dataset_and_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src = tmp_path / "notes.txt"
            src.write_text("Swift 6 concurrency and Metal shaders on macOS Tahoe.", encoding="utf-8")
            out = tmp_path / "router.jsonl"
            canned = json.dumps({"prompt": "How do I write a Metal compute shader in Swift?", "route": "code"})
            with mock.patch("evr.router.TeacherClient.complete", return_value=canned):
                wrote = distill_routing_dataset([src], out, "http://127.0.0.1:11434/v1", "mock-teacher")
            self.assertEqual(wrote, 1)
            records = load_routing_dataset(out)
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0][1], 1)
            raw = json.loads(out.read_text(encoding="utf-8").strip())
            self.assertEqual(raw["teacher_model"], "mock-teacher")
            self.assertTrue(raw["provenance_hash"])

    def test_evr_model_provider_select_model_path_and_discover_auto(self):
        from server.adapters.discover_providers import sync_models
        from server.adapters.evr_model_provider import select_model_path

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            chat_bin = tmp_path / "evr-model-a-chat.evrbin"
            code_bin = tmp_path / "evr-model-b-code.evrbin"
            chat_bin.write_bytes(b"EVR\x01")
            code_bin.write_bytes(b"EVR\x01")
            router_bin = tmp_path / "evr-router.npz"

            clf = EVRRouteClassifier(num_buckets=512, embed_dim=32, hidden_dim=16)
            clf.fit([("Write a story and song lyrics", 0), ("Write Python code and macOS defaults", 1)], epochs=30, lr=1e-2)
            clf.save(router_bin)

            p_chat, cleaned_chat, _ = select_model_path(
                "Write a story and song lyrics",
                chat_model=str(chat_bin),
                code_model=str(code_bin),
                router_path=str(router_bin),
            )
            self.assertEqual(p_chat, chat_bin)
            self.assertEqual(cleaned_chat, "Write a story and song lyrics")

            p_code, cleaned_code, _ = select_model_path(
                "/code tell me a joke",
                chat_model=str(chat_bin),
                code_model=str(code_bin),
                router_path=str(router_bin),
            )
            self.assertEqual(p_code, code_bin)
            self.assertEqual(cleaned_code, "tell me a joke")

            out_providers = tmp_path / "providers.json"
            with mock.patch("server.adapters.discover_providers.collect_hf_and_mlx_models", return_value=[]), \
                 mock.patch("server.adapters.discover_providers.collect_gguf_models", return_value=[]), \
                 mock.patch("server.adapters.discover_providers.collect_ollama_models", return_value=[]), \
                 mock.patch("server.adapters.discover_providers.collect_live_http_models", return_value=[]):
                sync_models(tmp_path, out_providers, python_bin="python3")
            providers = json.loads(out_providers.read_text(encoding="utf-8"))["providers"]
            auto = [p for p in providers if p["id"] == "evr/auto"]
            self.assertEqual(len(auto), 1)
            self.assertIn("--chat-model", auto[0]["args"])
            self.assertIn("--code-model", auto[0]["args"])
            self.assertIn("--router", auto[0]["args"])

    def test_output_quality_gate_detects_degraded_checkpoint_signatures(self):
        from server.adapters.evr_model_provider import assess_generated_text

        self.assertEqual(assess_generated_text(""), "empty_output")
        self.assertEqual(assess_generated_text("[]"), "placeholder_output")
        self.assertEqual(assess_generated_text("on on on on"), "repeated_token_loop")
        self.assertEqual(assess_generated_text('{"action":"send_osc'), "malformed_tool_fragment")
        self.assertEqual(assess_generated_text('{"'), "malformed_tool_fragment")
        self.assertIsNone(assess_generated_text("A concise, useful answer."))


if __name__ == "__main__":
    unittest.main()
