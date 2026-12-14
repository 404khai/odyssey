from __future__ import annotations

from pathlib import Path

import pytest

from odyssey_tokenizer import BPEConfig, OdysseyTokenizer
from odyssey_tokenizer.merges import MergeTable
from odyssey_tokenizer.vocabulary import Vocabulary


def make_tokenizer(*extras: str) -> OdysseyTokenizer:
    config = BPEConfig()
    config.special_tokens.extend(extras)
    vocab = Vocabulary.from_specials_and_bytes(config.special_tokens)
    return OdysseyTokenizer(vocab, MergeTable(), config)


def test_inline_specials_and_roundtrip() -> None:
    tokenizer = make_tokenizer()
    text = "<system>Hi<think>plan</think><eos>"
    ids = tokenizer.encode(text)
    assert ids[0] == 5 and 9 in ids and ids[-1] == 2
    assert tokenizer.decode(ids, strict_utf8=True) == text
    assert tokenizer.decode(ids, skip_special_ids=True) == "Hiplan</think>"
    assert tokenizer.encode_as_tokens(text)[0] == "<system>"


def test_longest_special_and_adjacent_with_bos_eos() -> None:
    tokenizer = make_tokenizer("<x>", "<x>more")
    ids = tokenizer.encode("<x>more<x>", add_bos=True, add_eos=True)
    assert ids == [1, 11, 10, 2]
    assert tokenizer.decode(ids) == "<bos><x>more<x><eos>"


def test_opt_out_blocks_merge_into_special() -> None:
    tokenizer = make_tokenizer("xy")
    tokenizer.merges.add(b"x", b"y")
    ids = tokenizer.encode("xy", allow_special_tokens=False)
    assert ids == [tokenizer.vocabulary.get_id(b"x"), tokenizer.vocabulary.get_id(b"y")]
    assert tokenizer.encode("xy") == [10]
    assert tokenizer.decode(ids, skip_special_ids=True) == "xy"


def test_normalization_and_literal_mode() -> None:
    tokenizer = make_tokenizer()
    assert tokenizer.decode(tokenizer.encode("  <user> café\t x  ")) == "<user> café x"
    assert (
        tokenizer.decode(tokenizer.encode("  <user>  ", normalize=False))
        == "  <user>  "
    )
    assert tokenizer.encode("<user>", allow_special_tokens=False) != [6]


def test_invalid_ids_and_utf8() -> None:
    tokenizer = make_tokenizer()
    bad = tokenizer.vocabulary.get_id(b"\xff")
    assert tokenizer.decode([bad]) == "\ufffd"
    with pytest.raises(UnicodeDecodeError):
        tokenizer.decode([bad], strict_utf8=True)
    for token_id in (-1, 999999):
        with pytest.raises(ValueError, match="Unknown token ID"):
            tokenizer.decode([token_id], skip_special_ids=True)
    unicode_ids = tokenizer.encode("é", normalize=False)
    assert tokenizer.decode(unicode_ids, strict_utf8=True) == "é"


def test_byte_sized_special_rejected() -> None:
    with pytest.raises(ValueError, match="collide"):
        make_tokenizer("x")


def test_save_load_preserves_special_matching(tmp_path: Path) -> None:
    tokenizer = make_tokenizer("<extra>")
    tokenizer.save(tmp_path)
    loaded = OdysseyTokenizer.load(tmp_path)
    assert loaded.encode("<extra><eos>") == [10, 2]
