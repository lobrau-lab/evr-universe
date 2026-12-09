import tempfile
import unittest
from pathlib import Path

from evr.corpus import load_local_text, synthetic_corpus, write_corpus
from evr.train import load_corpus
from evr.tokenizer import ByteBPETokenizer


class CorpusTests(unittest.TestCase):
    def test_secret_marked_source_is_excluded(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "notes.md"
            path.write_text("api_key = 'this-is-a-test-secret-value'\n")
            self.assertIsNone(load_local_text(path))

    def test_clean_markdown_source_is_included(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ideas.md"
            path.write_text("A local state machine has three states.\n")
            self.assertIn("state machine", load_local_text(path))

    def test_synthetic_corpus_is_reproducible_and_has_structure_tokens(self):
        self.assertEqual(synthetic_corpus(), synthetic_corpus())
        self.assertTrue(any("<|verify|>" in sample for sample in synthetic_corpus()))

    def test_training_refuses_a_privacy_flagged_corpus_record(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corpus.jsonl"
            write_corpus(["access_token='this-is-a-test-secret-value'"], path)
            with self.assertRaisesRegex(ValueError, "privacy filter"):
                load_corpus(path)

    def test_synthetic_corpus_can_build_the_requested_vocabulary(self):
        tokenizer = ByteBPETokenizer().train(synthetic_corpus(), vocab_size=4096)
        self.assertEqual(tokenizer.vocab_size, 4096)

    def test_english_only_filter_and_nova_curriculum(self):
        from evr.corpus import english_nova_curriculum, generate_corpus, is_english_only_text

        self.assertTrue(is_english_only_text("def hello(): return 'world' — 100%"))
        self.assertFalse(is_english_only_text("こんにちは世界こんにちは世界"))

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "guide.md").write_text("Use claw hud for Mission Control.", encoding="utf-8")
            (root / "jp.txt").write_text("日本語のテストテキストです。", encoding="utf-8")
            texts = generate_corpus(source_dirs=[root], english_only=True)
            joined = "\n".join(texts)
            self.assertIn("claw hud", joined)
            self.assertNotIn("日本語", joined)
            self.assertGreater(len(english_nova_curriculum()), 5)


if __name__ == "__main__":
    unittest.main()
