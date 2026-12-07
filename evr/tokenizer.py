#!/usr/bin/env python3
"""Small deterministic byte-level BPE tokenizer; no pretrained vocabulary."""

import argparse
import json
import re
from pathlib import Path

SPECIAL_TOKENS = ("<|sys|>", "<|usr|>", "<|evr|>", "<|verify|>", "<|act|>", "<|eom|>")
SPECIAL_TO_ID = {token: 256 + i for i, token in enumerate(SPECIAL_TOKENS)}
ID_TO_SPECIAL = {value: key for key, value in SPECIAL_TO_ID.items()}
SPECIAL_PATTERN = re.compile("(" + "|".join(map(re.escape, SPECIAL_TOKENS)) + ")")
FIRST_MERGE_ID = 256 + len(SPECIAL_TOKENS)


class ByteBPETokenizer:
    def __init__(self):
        self.merges = []
        self.tokens = {i: bytes((i,)) for i in range(256)}
        self.next_id = FIRST_MERGE_ID

    @property
    def vocab_size(self):
        return self.next_id

    def _segments(self, text):
        for segment in SPECIAL_PATTERN.split(text):
            if segment:
                yield segment

    def _initial_sequence(self, text):
        sequence = []
        for segment in self._segments(text):
            if segment in SPECIAL_TO_ID:
                sequence.append(SPECIAL_TO_ID[segment])
            else:
                sequence.extend(segment.encode("utf-8"))
        return sequence

    @staticmethod
    def _merge_pair(sequence, pair, merged_id):
        result = []
        i = 0
        while i < len(sequence):
            if i + 1 < len(sequence) and (sequence[i], sequence[i + 1]) == pair:
                result.append(merged_id)
                i += 2
            else:
                result.append(sequence[i])
                i += 1
        return result

    def train(self, texts, vocab_size=1024):
        sequences = [self._initial_sequence(text) for text in texts]
        target_size = max(FIRST_MERGE_ID, int(vocab_size))
        while self.next_id < target_size:
            counts = {}
            for sequence in sequences:
                for left, right in zip(sequence, sequence[1:]):
                    if left not in ID_TO_SPECIAL and right not in ID_TO_SPECIAL:
                        counts[(left, right)] = counts.get((left, right), 0) + 1
            if not counts:
                break
            highest = max(counts.values())
            if highest < 2:
                break
            pair = min(pair for pair, count in counts.items() if count == highest)
            merged_id = self.next_id
            self.merges.append((pair[0], pair[1], merged_id))
            self.tokens[merged_id] = self.tokens[pair[0]] + self.tokens[pair[1]]
            sequences = [self._merge_pair(sequence, pair, merged_id) for sequence in sequences]
            self.next_id += 1
        return self

    def encode(self, text):
        sequence = self._initial_sequence(text)
        return self._apply_merges(sequence)

    def encode_untrusted_text(self, text):
        return self._apply_merges(list(text.encode("utf-8")))

    def _apply_merges(self, sequence):
        for left, right, merged_id in self.merges:
            sequence = self._merge_pair(sequence, (left, right), merged_id)
        return sequence

    def decode(self, ids):
        pieces = []
        byte_buffer = bytearray()

        def flush():
            if byte_buffer:
                pieces.append(byte_buffer.decode("utf-8", errors="replace"))
                byte_buffer.clear()

        for token_id in ids:
            if token_id in ID_TO_SPECIAL:
                flush()
                pieces.append(ID_TO_SPECIAL[token_id])
            elif token_id in self.tokens:
                byte_buffer.extend(self.tokens[token_id])
            else:
                raise ValueError(f"unknown token id: {token_id}")
        flush()
        return "".join(pieces)

    def to_dict(self):
        vocabulary = []
        for token_id in range(self.next_id):
            if token_id < 256:
                value = {"id": token_id, "bytes": self.tokens[token_id].hex()}
            elif token_id in ID_TO_SPECIAL:
                value = {"id": token_id, "special": ID_TO_SPECIAL[token_id]}
            else:
                value = {"id": token_id, "bytes": self.tokens[token_id].hex()}
            vocabulary.append(value)
        return {
            "format": "evr-byte-bpe-v1",
            "special_tokens": list(SPECIAL_TOKENS),
            "vocabulary": vocabulary,
            "merges": [list(merge) for merge in self.merges],
        }

    @classmethod
    def from_dict(cls, data):
        if data.get("format") != "evr-byte-bpe-v1" or tuple(data.get("special_tokens", ())) != SPECIAL_TOKENS:
            raise ValueError("unsupported tokenizer format")
        tokenizer = cls()
        tokenizer.merges = []
        tokenizer.tokens = {i: bytes((i,)) for i in range(256)}
        for item in data["vocabulary"]:
            token_id = item["id"]
            if "bytes" in item and token_id >= FIRST_MERGE_ID:
                tokenizer.tokens[token_id] = bytes.fromhex(item["bytes"])
        tokenizer.merges = [tuple(map(int, merge)) for merge in data["merges"]]
        tokenizer.next_id = max([FIRST_MERGE_ID - 1, *(item["id"] for item in data["vocabulary"])]) + 1
        if any(merged not in tokenizer.tokens for _, _, merged in tokenizer.merges):
            raise ValueError("tokenizer merge references a missing token")
        return tokenizer

    def save(self, path):
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False, separators=(",", ":")) + "\n")

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--vocab-size", type=int, default=1024)
    parser.add_argument("--output", type=Path, default=Path("evr/tokenizer.json"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.output.exists() and not args.force:
        parser.error(f"{args.output} exists; pass --force to replace it")
    texts = [line.rstrip("\n") for line in args.corpus.read_text().splitlines() if line.strip()]
    tokenizer = ByteBPETokenizer().train(texts, args.vocab_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(args.output)
    print(f"wrote {tokenizer.vocab_size} vocabulary entries to {args.output}")


if __name__ == "__main__":
    main()
