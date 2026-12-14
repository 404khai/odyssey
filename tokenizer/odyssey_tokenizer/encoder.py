"""BPE encoder: text → token IDs."""

from __future__ import annotations

import heapq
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

    values = symbols.copy()
    size = len(values)
    previous = [index - 1 for index in range(size)]
    following = [index + 1 for index in range(size)]
    following[-1] = -1
    versions = [0] * size
    queue: list[tuple[int, int, int, int, int]] = []

    def enqueue(left: int) -> None:
        if left < 0:
            return
        right = following[left]
        if right < 0:
            return
        if forbidden and values[left] + values[right] in forbidden:
            return
        rank = merges.rank_of(values[left], values[right])
        if rank is not None:
            heapq.heappush(queue, (rank, left, right, versions[left], versions[right]))

    for index in range(size - 1):
        enqueue(index)

    while queue:
        _, left, right, left_version, right_version = heapq.heappop(queue)
        if (
            following[left] != right
            or versions[left] != left_version
            or versions[right] != right_version
        ):
            continue
        values[left] += values[right]
        versions[left] += 1
        versions[right] += 1
        following[left] = following[right]
        if following[left] >= 0:
            previous[following[left]] = left
        enqueue(previous[left])
        enqueue(left)

    result = []
    index = 0
    while index >= 0:
        result.append(values[index])
        index = following[index]
    return result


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
