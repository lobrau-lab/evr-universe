#!/usr/bin/env python3
"""Small deterministic byte-level BPE tokenizer; no pretrained vocabulary."""

import argparse
import json
import os
import re
import tempfile
from pathlib import Path

SPECIAL_TOKENS = ("<|sys|>", "<|usr|>", "<|evr|>", "<|verify|>", "<|act|>", "<|eom|>")
SPECIAL_TO_ID = {token: 256 + i for i, token in enumerate(SPECIAL_TOKENS)}
ID_TO_SPECIAL = {value: key for key, value in SPECIAL_TO_ID.items()}
SPECIAL_PATTERN = re.compile("(" + "|".join(map(re.escape, SPECIAL_TOKENS)) + ")")
FIRST_MERGE_ID = 256 + len(SPECIAL_TOKENS)


def atomic_write_text(path, text):
    """Write text via temp file + fsync + rename, so a kill cannot leave a half-written artifact."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}-", delete=False,
                                         mode="w", encoding="utf-8") as file:
            temporary = Path(file.name)
            file.write(text)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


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
        # Weighted word-chunk BPE training. Texts are split into
        # whitespace-delimited chunks (special tokens stay atomic); merges
        # are learned within chunks only, never across whitespace. This is
        # the standard pre-tokenization used by production BPE trainers and
        # keeps the evr-byte-bpe-v1 format unchanged (old tokenizers still
        # load and encode identically; only *newly trained* merges differ
        # from the previous whole-sequence recount, which was
        # O(vocab_size * corpus_tokens) and infeasible at 24576/32768).
        # Merge choice remains deterministic: highest weighted pair count,
        # then lexicographically smallest pair.
        import heapq
        from collections import Counter, defaultdict

        target_size = max(FIRST_MERGE_ID, int(vocab_size))

        def units_for_text(text):
            for segment in self._segments(text):
                if segment in SPECIAL_TO_ID:
                    yield (SPECIAL_TO_ID[segment],)
                else:
                    for chunk in re.findall(r"\S+|\s+", segment):
                        yield tuple(chunk.encode("utf-8"))

        unit_weights: Counter = Counter()
        for text in texts:
            for unit in units_for_text(text):
                if len(unit) > 1:
                    unit_weights[unit] += 1
        units = [[list(unit), weight] for unit, weight in unit_weights.items()]

        def unit_pairs(seq):
            counts = Counter()
            for left, right in zip(seq, seq[1:]):
                if left not in ID_TO_SPECIAL and right not in ID_TO_SPECIAL:
                    counts[(left, right)] += 1
            return counts

        pair_counts = Counter()
        pair_units = defaultdict(set)
        unit_pair_counts = []
        for idx, (seq, weight) in enumerate(units):
            counts = unit_pairs(seq)
            unit_pair_counts.append(counts)
            for pair, n in counts.items():
                pair_counts[pair] += n * weight
                pair_units[pair].add(idx)
        heap = [(-n, pair) for pair, n in pair_counts.items()]
        heapq.heapify(heap)

        while self.next_id < target_size:
            # Lazy heap: pair counts for pre-existing pairs never increase
            # during merges (only new pairs involving the merged token are
            # created), so stale entries overestimate and are corrected on
            # pop by re-pushing the current count.
            pair = None
            while heap:
                neg_count, candidate = heapq.heappop(heap)
                current = pair_counts.get(candidate, 0)
                if current == 0:
                    continue
                if current != -neg_count:
                    heapq.heappush(heap, (-current, candidate))
                    continue
                pair = candidate
                break
            if pair is None:
                break
            merged_id = self.next_id
            self.merges.append((pair[0], pair[1], merged_id))
            self.tokens[merged_id] = self.tokens[pair[0]] + self.tokens[pair[1]]
            self.next_id += 1
            affected = list(pair_units.get(pair, ()))
            for idx in affected:
                seq, weight = units[idx]
                for old_pair, n in unit_pair_counts[idx].items():
                    pair_counts[old_pair] -= n * weight
                    if pair_counts[old_pair] <= 0:
                        del pair_counts[old_pair]
                    bucket = pair_units.get(old_pair)
                    if bucket is not None:
                        bucket.discard(idx)
                        if not bucket:
                            del pair_units[old_pair]
                units[idx][0] = self._merge_pair(seq, pair, merged_id)
                new_counts = unit_pairs(units[idx][0])
                unit_pair_counts[idx] = new_counts
                for new_pair, n in new_counts.items():
                    created = new_pair not in pair_counts
                    pair_counts[new_pair] += n * weight
                    pair_units[new_pair].add(idx)
                    if created:
                        heapq.heappush(heap, (-pair_counts[new_pair], new_pair))
        return self

    def encode(self, text):
        sequence = self._initial_sequence(text)
        return self._apply_merges(sequence)

    def encode_untrusted_text(self, text):
        return self._apply_merges(list(text.encode("utf-8")))

    def _apply_merges(self, sequence):
        # Apply merges in rank order by repeatedly merging the
        # lowest-rank pair present. Equivalent to scanning the full merge
        # list once per sequence, but only touches ranks that occur, which
        # keeps encoding feasible at 24576/32768 vocabularies.
        if not self.merges or len(sequence) < 2:
            return sequence
        if getattr(self, "_rank_cache_len", -1) != len(self.merges):
            self._merge_rank = {(left, right): rank
                                  for rank, (left, right, _m) in enumerate(self.merges)}
            self._rank_cache_len = len(self.merges)
        rank_of = self._merge_rank
        seq = list(sequence)
        while len(seq) >= 2:
            best_rank = None
            best_pair = None
            for i in range(len(seq) - 1):
                r = rank_of.get((seq[i], seq[i + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank, best_pair = r, (seq[i], seq[i + 1])
                    if r == 0:
                        break
            if best_pair is None:
                break
            seq = self._merge_pair(seq, best_pair, self.merges[best_rank][2])
        return seq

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
        atomic_write_text(path, json.dumps(self.to_dict(), ensure_ascii=False, separators=(",", ":")) + "\n")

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
