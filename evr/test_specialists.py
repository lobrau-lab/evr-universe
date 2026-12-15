#!/usr/bin/env python3
"""Unit tests for evr/specialists.py."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from evr import specialists


class SpecialistsPipelineTests(unittest.TestCase):
    def test_extract_json_pair_handles_fenced_and_rejects_non_english(self) -> None:
        raw = '```json\n{"question": "What is Dorian mode?", "answer": "A minor scale with a raised sixth."}\n```'
        pair = specialists._extract_json_pair(raw)
        self.assertEqual(pair, ("What is Dorian mode?", "A minor scale with a raised sixth."))
        self.assertIsNone(specialists._extract_json_pair("not json at all"))

    def test_distill_and_build_corpora_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory(dir="/tmp") as td:
            root = Path(td)
            corpora_dir = root / "corpora"
            clean_code = root / "clean.jsonl"
            clean_code.write_text(
                json.dumps({"text": "<|usr|>Write hi<|eom|><|evr|>print('hi')<|eom|>"}) + "\n",
                encoding="utf-8",
            )
            fake_reply = json.dumps({
                "question": "How do you sync a bool in UdonSharp?",
                "answer": "Mark the field [UdonSynced] and call RequestSerialization() on the owner.",
            })
            with mock.patch.object(specialists, "_query_openai_teacher", return_value=fake_reply):
                dist = specialists.distill_specialist(
                    "code-apple-vr",
                    base_url="http://127.0.0.1:8080/v1",
                    teacher_model="mock-teacher",
                    out_dir=corpora_dir,
                    max_examples=2,
                )
            self.assertEqual(dist["written"], 1)  # deduplicated identical reply
            self.assertEqual(dist["errors"], 0)

            built = specialists.build_specialist_corpora(
                out_dir=corpora_dir,
                clean_code_path=clean_code,
                obsidian_vault=None,
                telemetry_file=root / "missing.jsonl",
            )
            self.assertEqual(set(built.keys()), {"code-sys", "code-apple-vr", "creative-music", "chat-culture"})
            self.assertGreaterEqual(built["code-sys"]["records"], len(specialists.NOVA_TOOL_CALL_SEEDS) + 1)
            self.assertGreaterEqual(built["code-apple-vr"]["records"], 1)
            for info in built.values():
                self.assertTrue(Path(info["corpus_file"]).is_file())


if __name__ == "__main__":
    unittest.main()
