"""BPE decoder: token IDs → text."""

from __future__ import annotations

from odyssey_tokenizer.vocabulary import Vocabulary


class BPEDecoder:
    """Decode token IDs back into UTF-8 text."""

    def __init__(
        self,
        vocabulary: Vocabulary,
        *,
        special_token_bytes: set[bytes],
        pad_id: int,
        bos_id: int,
        eos_id: int,
    ) -> None:
        self.vocabulary = vocabulary
        self.special_token_bytes = special_token_bytes
        self.pad_id = pad_id
        self.bos_id = bos_id
        self.eos_id = eos_id

    def decode(
        self,
        ids: list[int],
        *,
        skip_special_ids: bool = False,
        strict_utf8: bool = False,
    ) -> str:
        pieces: list[bytes] = []
        for token_id in ids:
            try:
                token = self.vocabulary.get_token(token_id)
            except KeyError as exc:
                raise ValueError(f"Unknown token ID: {token_id}") from exc
            if token in self.special_token_bytes:
                # Control tokens are not part of the UTF-8 byte stream.
                if not skip_special_ids:
                    pieces.append(token)
                continue
            pieces.append(token)
        raw = b"".join(pieces)
        return raw.decode("utf-8", errors="strict" if strict_utf8 else "replace")
