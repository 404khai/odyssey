"""Parity and scaling checks for the BPE merge loop."""

import random

from odyssey_tokenizer.encoder import _apply_merges
from odyssey_tokenizer.merges import MergeTable


def _reference(
    symbols: list[bytes], merges: MergeTable, forbidden: set[bytes]
) -> list[bytes]:
    symbols = symbols.copy()
    while True:
        candidates = [
            (rank, i)
            for i in range(len(symbols) - 1)
            if symbols[i] + symbols[i + 1] not in forbidden
            if (rank := merges.rank_of(symbols[i], symbols[i + 1])) is not None
        ]
        if not candidates:
            return symbols
        _, i = min(candidates)
        symbols[i : i + 2] = [symbols[i] + symbols[i + 1]]


def test_random_merge_parity() -> None:
    rng = random.Random(827)
    for _ in range(500):
        table = MergeTable()
        alphabet = [bytes([i]) for i in range(4)]
        choices = alphabet.copy()
        for _ in range(30):
            left, right = rng.choice(choices), rng.choice(choices)
            choices.append(left + right)
            table.add(left, right)
        symbols = [rng.choice(alphabet) for _ in range(rng.randrange(100))]
        forbidden = set(rng.sample(choices, 4))
        assert _apply_merges(symbols, table, forbidden) == _reference(
            symbols, table, forbidden
        )


def test_long_repeated_input_matches_reference() -> None:
    table = MergeTable()
    table.add(b"a", b"a")
    table.add(b"aa", b"aa")
    table.add(b"aaaa", b"aaaa")
    symbols = [b"a"] * 4096
    assert _apply_merges(symbols, table) == _reference(symbols, table, set())
