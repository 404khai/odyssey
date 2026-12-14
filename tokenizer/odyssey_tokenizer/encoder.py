"""BPE encoder: text → token IDs."""

from __future__ import annotations

import re

from odyssey_tokenizer.merges import MergeTable
from odyssey_tokenizer.normalizer import TextNormalizer
from odyssey_tokenizer.vocabulary import Vocabulary


def _apply_merges(
    symbols: list[bytes], merges: MergeTable, forbidden: set[bytes] | None = None
) -> list[bytes]:
    """Greedily apply lowest-rank merges until no mergeable pair remains."""
    if len(symbols) < 2 or not merges.merges:
        return symbols

    while True:
        # Find the adjacent pair with the best (lowest) merge rank.
        best_rank: int | None = None
        best_index: int | None = None
        for index in range(len(symbols) - 1):
            if forbidden and symbols[index] + symbols[index + 1] in forbidden:
                continue
            rank = merges.rank_of(symbols[index], symbols[index + 1])
            if rank is None:
                continue
            if best_rank is None or rank < best_rank:
                best_rank = rank
                best_index = index
        if best_index is None or best_rank is None:
            break
        left = symbols[best_index]
        right = symbols[best_index + 1]
        symbols = [
            *symbols[:best_index],
            left + right,
            *symbols[best_index + 2 :],
        ]
    return symbols


class BPEEncoder:
    """Encode normalized UTF-8 text with a trained merge table."""

    def __init__(
        self,
        vocabulary: Vocabulary,
        merges: MergeTable,
        normalizer: TextNormalizer,
        *,
        unk_id: int,
        bos_id: int,
        eos_id: int,
        special_tokens: list[str],
    ) -> None:
        self.vocabulary = vocabulary
        self.merges = merges
        self.normalizer = normalizer
        self.unk_id = unk_id
        self.bos_id = bos_id
        self.eos_id = eos_id
        surfaces = sorted((s for s in special_tokens if s), key=lambda s: (-len(s), s))
        self._special_pattern = (
            re.compile("(" + "|".join(map(re.escape, surfaces)) + ")")
            if surfaces
            else None
        )
        self._specials = set(surfaces)
        self._special_bytes = {s.encode("utf-8") for s in surfaces}
        if any(len(s) == 1 for s in self._special_bytes):
            raise ValueError("Special tokens must not collide with byte tokens")

    def encode(
        self,
        text: str,
        *,
        add_bos: bool = False,
        add_eos: bool = False,
        normalize: bool = True,
        allow_special_tokens: bool = True,
    ) -> list[int]:
        tokens = self.encode_as_tokens(
            text, normalize=normalize, allow_special_tokens=allow_special_tokens
        )
        ids = [self.vocabulary.get_id(symbol, default=self.unk_id) for symbol in tokens]
        if add_bos:
            ids = [self.bos_id, *ids]
        if add_eos:
            ids = [*ids, self.eos_id]
        return ids

    def encode_as_tokens(
        self, text: str, *, normalize: bool = True, allow_special_tokens: bool = True
    ) -> list[bytes]:
        payload = self.normalizer.normalize(text) if normalize else text
        parts = (
            self._special_pattern.split(payload)
            if allow_special_tokens and self._special_pattern
            else [payload]
        )
        tokens: list[bytes] = []
        for part in parts:
            if allow_special_tokens and part in self._specials:
                tokens.append(part.encode("utf-8"))
            else:
                symbols = [bytes([value]) for value in part.encode("utf-8")]
                tokens.extend(_apply_merges(symbols, self.merges, self._special_bytes))
        return tokens
