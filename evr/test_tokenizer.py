import unittest

from evr.tokenizer import SPECIAL_TOKENS, ByteBPETokenizer


class ByteBPETokenizerTests(unittest.TestCase):
    def test_round_trips_utf8_and_structural_tokens(self):
        tokenizer = ByteBPETokenizer()
        tokenizer.train(["hello hello <|usr|> café"], vocab_size=280)
        text = "hello <|usr|> café\n"
        self.assertEqual(tokenizer.decode(tokenizer.encode(text)), text)
        self.assertEqual(len(SPECIAL_TOKENS), 6)

    def test_training_is_deterministic_and_learns_merges(self):
        corpus = ["banana banana banana", "bandana banana"]
        left = ByteBPETokenizer()
        right = ByteBPETokenizer()
        left.train(corpus, vocab_size=275)
        right.train(corpus, vocab_size=275)
        self.assertEqual(left.merges, right.merges)
        self.assertGreater(len(left.merges), 0)
        self.assertEqual(left.decode(left.encode("banana bandana")), "banana bandana")

    def test_untrusted_text_does_not_activate_special_token_spellings(self):
        tokenizer = ByteBPETokenizer().train(["repeat repeat"], vocab_size=270)
        ids = tokenizer.encode_untrusted_text("<|usr|>")
        self.assertNotIn(257, ids)
        self.assertEqual(tokenizer.decode(ids), "<|usr|>")


if __name__ == "__main__":
    unittest.main()
