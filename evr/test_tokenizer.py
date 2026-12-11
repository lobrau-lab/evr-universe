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

    def test_training_is_deterministic_at_larger_vocab(self):
        corpus = [
            "the quick brown fox jumps over the lazy dog " * 8,
            "pack my box with five dozen liquor jugs " * 6,
            "def compute(values): return sum(values) / len(values)",
            "import json\nprint(json.dumps({'ok': True}))",
        ]
        left = ByteBPETokenizer().train(corpus, vocab_size=400)
        right = ByteBPETokenizer().train(corpus, vocab_size=400)
        self.assertEqual(left.merges, right.merges)
        self.assertEqual(left.tokens, right.tokens)
        for text in corpus:
            self.assertEqual(left.decode(left.encode(text)), text)

    def test_fast_encode_matches_sequential_merge_application(self):
        corpus = [
            "the quick brown fox jumps over the lazy dog " * 8,
            "pack my box with five dozen liquor jugs " * 6,
            "def compute(values):\n    return sum(values) / len(values)",
            "hello <|usr|> world hello <|evr|> world",
        ]
        tok = ByteBPETokenizer().train(corpus, vocab_size=400)
        # Force the rank cache to build, then perturb a cached lookup by
        # encoding repeatedly; compare against naive sequential application.
        for text in corpus + ["the dog jumps over the quick fox", "compute sum values"]:
            fast = tok.encode(text)
            seq = tok._initial_sequence(text)
            for left, right, merged_id in tok.merges:
                seq = tok._merge_pair(seq, (left, right), merged_id)
            self.assertEqual(fast, seq)
            self.assertEqual(tok.decode(fast), text)

    def test_merges_never_cross_whitespace(self):
        corpus = [
            "alpha beta gamma alpha beta delta gamma alpha",
            "one two three four five six seven eight nine ten",
            "def f(x):\n    return x + 1\n\ndef g(y):\n    return y * 2",
        ] * 4
        tok = ByteBPETokenizer().train(corpus, vocab_size=340)
        for token_id, data in tok.tokens.items():
            if token_id >= 262 and b" " in data:
                self.assertTrue(all(b in b" \t\n\r" for b in data),
                                f"token {token_id} crosses whitespace: {data!r}")

    def test_untrusted_text_does_not_activate_special_token_spellings(self):
        tokenizer = ByteBPETokenizer().train(["repeat repeat"], vocab_size=270)
        ids = tokenizer.encode_untrusted_text("<|usr|>")
        self.assertNotIn(257, ids)
        self.assertEqual(tokenizer.decode(ids), "<|usr|>")


if __name__ == "__main__":
    unittest.main()
