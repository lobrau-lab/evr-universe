import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from evr.distill import format_example, parse_example, source_chunks


class DistillTests(unittest.TestCase):
    def test_parse_example_rejects_unsafe_or_non_english_output(self):
        self.assertIsNone(parse_example('{"question":"show api_key=sk-12345678901234567890","answer":"no"}'))
        self.assertIsNone(parse_example('{"question":"こんにちは","answer":"世界"}'))

    def test_parse_and_format_safe_teacher_output(self):
        example = parse_example('```json\n{"question":"What does this do?","answer":"It returns 2.","verify":"PASS","route":"code"}\n```')
        self.assertEqual(example["verify"], "PASS")
        self.assertEqual(example["route"], "code")
        self.assertIn("<|usr|>What does this do?", format_example(example))

    def test_parse_requires_valid_route(self):
        self.assertIsNone(parse_example('{"question":"Write a story.","answer":"Once upon a time.","verify":"PASS"}'))
        self.assertIsNone(parse_example('{"question":"Write a story.","answer":"Once upon a time.","verify":"PASS","route":"other"}'))

    def test_missing_verify_is_flagged_for_human_review_not_pass(self):
        from evr.distill import verification_label

        example = parse_example('{"question":"Write a story.","answer":"Once upon a time.","route":"chat"}')
        self.assertEqual(example["verify"], "human_review_required")
        self.assertEqual(verification_label(example), "human_review_required")
        reported = parse_example('{"question":"Write a story.","answer":"Once upon a time.","verify":"PASS","route":"chat"}')
        self.assertIn("teacher_reported=PASS", verification_label(reported))
        self.assertIn("human_review_required", verification_label(reported))

    def test_source_chunks_filters_unsafe_and_deduplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            safe = root / "safe.md"
            unsafe = root / "secret.md"
            safe.write_text("A safe English sentence.", encoding="utf-8")
            unsafe.write_text("api_key = sk-12345678901234567890", encoding="utf-8")
            chunks = list(source_chunks([safe, safe, unsafe]))
            self.assertEqual(chunks, ["A safe English sentence."])


if __name__ == "__main__":
    unittest.main()
