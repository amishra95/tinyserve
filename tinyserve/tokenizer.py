"""Tokenization: byte-level BPE, trained from scratch.

Text is split into word-like pieces, each piece becomes UTF-8 bytes, and the most
frequent adjacent pair is merged repeatedly. Starting from bytes means any string can
be encoded and decoded without an "unknown" token.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

# A leading space stays attached to its word, so " the" can be one token.
SPLIT = re.compile(r" ?[^\W\d_]+| ?\d+| ?[^\s\w]+| ?_+|\s+")


def _merge(ids: tuple[int, ...], pair: tuple[int, int], new_id: int) -> tuple[int, ...]:
    out, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return tuple(out)


class BPETokenizer:
    def __init__(self, merges: list[tuple[int, int]] | None = None):
        self.merges = [tuple(m) for m in merges or []]
        self.ranks = {pair: 256 + i for i, pair in enumerate(self.merges)}
        self.vocab = {i: bytes([i]) for i in range(256)}
        for pair, idx in self.ranks.items():
            self.vocab[idx] = self.vocab[pair[0]] + self.vocab[pair[1]]
        self._cache: dict[str, tuple[int, ...]] = {}

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    @classmethod
    def train(cls, text: str, vocab_size: int) -> BPETokenizer:
        if vocab_size < 256:
            raise ValueError("vocab_size must be at least 256 (one id per byte)")
        words = [(tuple(w.encode()), n) for w, n in Counter(SPLIT.findall(text)).items()]
        counts: Counter = Counter()
        where: dict = defaultdict(set)  # pair -> indices of the words containing it
        for i, (ids, n) in enumerate(words):
            for pair in zip(ids, ids[1:]):
                counts[pair] += n
                where[pair].add(i)

        merges = []
        while 256 + len(merges) < vocab_size and counts:
            best = max(counts, key=lambda p: (counts[p], p))
            if counts[best] < 2:
                break
            new_id = 256 + len(merges)
            merges.append(best)
            # Only words containing the merged pair change, so update just those.
            for i in where.pop(best):
                ids, n = words[i]
                for pair in zip(ids, ids[1:]):
                    counts[pair] -= n
                    if counts[pair] <= 0:
                        del counts[pair]
                ids = _merge(ids, best, new_id)
                for pair in zip(ids, ids[1:]):
                    counts[pair] += n
                    where[pair].add(i)
                words[i] = (ids, n)
        return cls(merges)

    def _encode_piece(self, piece: str) -> tuple[int, ...]:
        if piece not in self._cache:
            ids = tuple(piece.encode())
            while len(ids) > 1:
                # Apply merges in the order they were learned.
                pair = min(zip(ids, ids[1:]), key=lambda p: self.ranks.get(p, float("inf")))
                if pair not in self.ranks:
                    break
                ids = _merge(ids, pair, self.ranks[pair])
            if len(self._cache) > 50_000:
                self._cache.clear()
            self._cache[piece] = ids
        return self._cache[piece]

    def encode(self, text: str) -> list[int]:
        return [t for piece in SPLIT.findall(text) for t in self._encode_piece(piece)]

    def decode(self, ids: list[int]) -> str:
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"merges": self.merges}))

    @classmethod
    def load(cls, path: str | Path) -> BPETokenizer:
        return cls(json.loads(Path(path).read_text())["merges"])
