#!/usr/bin/env python3
"""Unit tests for evr/reference_lookup.py (SpellingPredictor + ReferenceLookup)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from evr import reference_lookup  # noqa: E402


class ReferenceLookupTests(unittest.TestCase):
    def test_spelling_predictor_handles_prefixes_and_misspellings(self):
        words = [
            "accommodate", "definitely", "definite", "definition",
            "pharaoh", "receive", "separate", "weird", "algorithm",
        ]
        pred = reference_lookup.SpellingPredictor(
            words_path=Path("/nonexistent"),
            personal_path=Path("/nonexistent"),
            extra_words=words,
        )
        # Prefix completion
        pref = pred.suggest("definit", limit=5)
        self.assertIn("definite", pref)
        self.assertIn("definitely", pref)
        self.assertIn("definition", pref)

        # Classic misspellings ("how do I spell this to look it up?")
        self.assertIn("definitely", pred.suggest("definately", limit=5))
        self.assertIn("accommodate", pred.suggest("accomodate", limit=5))
        self.assertIn("receive", pred.suggest("recieve", limit=5))
        self.assertIn("pharaoh", pred.suggest("faroah", limit=5))

    def test_webster_offline_json_lookup_and_suggestions_on_miss(self):
        with tempfile.TemporaryDirectory() as td:
            wpath = Path(td) / "webster_1913.json"
            wpath.write_text(
                json.dumps({
                    "serendipity": "The gift of finding valuable or agreeable things not sought for.",
                }),
                encoding="utf-8",
            )
            pred = reference_lookup.SpellingPredictor(
                words_path=Path("/nonexistent"),
                personal_path=Path("/nonexistent"),
                extra_words=["serendipity", "serenity"],
            )
            ref = reference_lookup.ReferenceLookup(webster_path=wpath, predictor=pred)
            hit = ref.webster("serendipity")
            self.assertTrue(hit["found"])
            self.assertIn("Webster's 1913", hit["source"])
            self.assertIn("valuable or agreeable", hit["text"])

            miss = ref.webster("serendiptiy")
            self.assertFalse(miss["found"])
            self.assertIn("serendipity", miss["suggestions"])
            formatted = reference_lookup.format_result(miss)
            self.assertIn("Did you mean:", formatted)
            self.assertIn("serendipity", formatted)

    def test_term_predict_quoted_dict_flag_and_hover_box(self):
        from evr import term_predict

        self.assertEqual(
            term_predict.extract_lookup_prefix('/define --dict "New Oxford" definat'),
            ('/define --dict "New Oxford" ', "definat"),
        )
        self.assertEqual(
            term_predict.parse_dict_flag_and_query('--dict "New Oxford" serendipity'),
            ("New Oxford", "serendipity"),
        )
        self.assertEqual(
            term_predict.parse_dict_flag_and_query("--dict Oxford serendipity"),
            ("Oxford", "serendipity"),
        )


if __name__ == "__main__":
    unittest.main()
