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


if __name__ == "__main__":
    unittest.main()
