"""Tokenizer package — Odyssey BPE library + SentencePiece reference."""

import importlib
import sys

from odyssey_tokenizer import (
    BPEConfig,
    OdysseyTokenizer,
    load_bpe_config,
)
from tokenizer.sentencepiece_reference import (
    OdysseySentencePieceTokenizer,
    SentencePieceTokenizer,
    SentencePieceTrainer,
    TokenizerConfig,
    load_tokenizer_config,
)

_reference_package = importlib.import_module("tokenizer.sentencepiece_reference")
sys.modules[f"{__name__}.sentencepiece"] = _reference_package
sentencepiece = _reference_package
for _module in (
    "config",
    "decoder",
    "encoder",
    "normalizer",
    "special_tokens",
    "tokenizer",
    "trainer",
    "utils",
):
    sys.modules[f"{__name__}.sentencepiece.{_module}"] = importlib.import_module(
        f"{__name__}.sentencepiece_reference.{_module}"
    )

__all__ = [
    "BPEConfig",
    "OdysseyTokenizer",
    "OdysseySentencePieceTokenizer",
    "SentencePieceTokenizer",
    "SentencePieceTrainer",
    "TokenizerConfig",
    "load_bpe_config",
    "load_tokenizer_config",
]
