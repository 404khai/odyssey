"""Export Spec v1 logical state dictionaries as unquantized GGUF v3 files."""

from __future__ import annotations

import math
import os
import struct
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any, BinaryIO, cast

import numpy as np
import torch

from model.config import ModelConfig
from odyssey_tokenizer import OdysseyTokenizer
from odyssey_tokenizer.config import DEFAULT_SPECIAL_TOKENS

_U32, _I32, _F32, _BOOL, _STRING, _ARRAY = 4, 5, 6, 7, 8, 9
_ALIGNMENT = 32


def _byte_alphabet() -> list[str]:
    visible = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    values = visible + [b for b in range(256) if b not in visible]
    chars = visible + list(range(256, 256 + 256 - len(visible)))
    result = [""] * 256
    for value, char in zip(values, chars, strict=True):
        result[value] = chr(char)
    return result


_BYTE_ALPHABET = _byte_alphabet()


def _piece(piece: bytes) -> str:
    return "".join(_BYTE_ALPHABET[b] for b in piece)


def _tokenizer_metadata(
    tokenizer: OdysseyTokenizer, vocab_size: int
) -> dict[str, tuple[int, Any]]:
    vocab = tokenizer.vocabulary
    cfg = tokenizer.config
    if cfg.algorithm != "bpe" or not cfg.byte_level:
        raise ValueError("only byte-level BPE tokenizers are supported")
    if len(vocab) != vocab_size or set(vocab.id_to_token) != set(range(vocab_size)):
        raise ValueError(
            "tokenizer vocabulary must match vocab_size with contiguous IDs"
        )
    if len(vocab.token_to_id) != vocab_size or any(
        vocab.token_to_id.get(token) != i for i, token in vocab.id_to_token.items()
    ):
        raise ValueError("tokenizer vocabulary is not bijective")
    if cfg.special_tokens[: len(DEFAULT_SPECIAL_TOKENS)] != DEFAULT_SPECIAL_TOKENS:
        raise ValueError("tokenizer must have the ten Spec v1 core specials in order")
    if len(set(cfg.special_tokens)) != len(cfg.special_tokens):
        raise ValueError("duplicate special tokens")
    if (tokenizer.pad_id, tokenizer.bos_id, tokenizer.eos_id, tokenizer.unk_id) != (
        0,
        1,
        2,
        3,
    ):
        raise ValueError("tokenizer core special IDs must match Spec v1")
    for i, token in enumerate(cfg.special_tokens):
        if vocab.id_to_token.get(i) != token.encode("utf-8"):
            raise ValueError(f"special token {token!r} must have ID {i}")
    for b in range(256):
        if bytes([b]) not in vocab.token_to_id:
            raise ValueError(f"tokenizer is missing byte {b}")
    special_count = len(cfg.special_tokens)
    tokens = [
        (
            vocab.id_to_token[i].decode("utf-8")
            if i < special_count
            else _piece(vocab.id_to_token[i])
        )
        for i in range(vocab_size)
    ]
    if len(set(tokens)) != len(tokens):
        raise ValueError("encoded vocabulary collides with special token surfaces")
    available = {bytes([b]) for b in range(256)}
    pairs: set[tuple[bytes, bytes]] = set()
    merges = []
    for rank, merge in enumerate(tokenizer.merges.merges):
        pair = (merge.left, merge.right)
        if (
            merge.rank != rank
            or not merge.left
            or not merge.right
            or pair in pairs
            or merge.left not in available
            or merge.right not in available
            or merge.merged != merge.left + merge.right
            or merge.merged not in vocab.token_to_id
            or vocab.token_to_id[merge.merged] < special_count
            or tokenizer.merges.ranks.get(pair) != rank
        ):
            raise ValueError(f"invalid tokenizer merge at rank {rank}")
        pairs.add(pair)
        available.add(merge.merged)
        merges.append(f"{_piece(merge.left)} {_piece(merge.right)}")
    if len(pairs) != len(tokenizer.merges.ranks):
        raise ValueError("merge rank lookup disagrees with merge list")
    if any(
        vocab.id_to_token[i] not in available for i in range(special_count, vocab_size)
    ):
        raise ValueError("vocabulary contains unreachable byte pieces")
    norm = cfg.normalization
    result = {
        "tokenizer.ggml.model": (_STRING, "gpt2"),
        "tokenizer.ggml.tokens": (_ARRAY, (_STRING, tokens)),
        "tokenizer.ggml.merges": (_ARRAY, (_STRING, merges)),
        "tokenizer.ggml.token_type": (
            _ARRAY,
            (
                _I32,
                [2 if i == tokenizer.unk_id else 3 for i in range(special_count)]
                + [1] * (vocab_size - special_count),
            ),
        ),
        "tokenizer.ggml.padding_token_id": (_U32, tokenizer.pad_id),
        "tokenizer.ggml.bos_token_id": (_U32, tokenizer.bos_id),
        "tokenizer.ggml.eos_token_id": (_U32, tokenizer.eos_id),
        "tokenizer.ggml.unknown_token_id": (_U32, tokenizer.unk_id),
        "odyssey.tokenizer.byte_encoding": (_STRING, "gpt2"),
        "odyssey.tokenizer.normalization.form": (_STRING, norm.form),
        "odyssey.tokenizer.normalization.lowercase": (_BOOL, cfg.lowercase),
        "odyssey.tokenizer.normalization.strip": (_BOOL, norm.strip),
        "odyssey.tokenizer.normalization.collapse_whitespace": (
            _BOOL,
            norm.collapse_whitespace,
        ),
        "odyssey.tokenizer.normalization.preserve_newlines": (
            _BOOL,
            norm.preserve_newlines,
        ),
    }
    return result


def _tensor_layout(
    config: ModelConfig, tying: bool
) -> dict[str, tuple[str, tuple[int, ...]]]:
    d, v, inner = config.hidden_size, config.vocab_size, config.intermediate_size
    kv = config.num_kv_heads * config.head_dim
    layout = {
        "tok_embeddings.weight": ("token_embd.weight", (v, d)),
        "norm.weight": ("output_norm.weight", (d,)),
    }
    if not tying:
        layout["output.weight"] = ("output.weight", (v, d))
    for i in range(config.num_layers):
        for source, dest, shape in (
            ("attention_norm", "attn_norm", (d,)),
            ("attention.wq", "attn_q", (d, d)),
            ("attention.wk", "attn_k", (kv, d)),
            ("attention.wv", "attn_v", (kv, d)),
            ("attention.wo", "attn_output", (d, d)),
            ("ffn_norm", "ffn_norm", (d,)),
            ("feed_forward.w1", "ffn_gate", (inner, d)),
            ("feed_forward.w3", "ffn_up", (inner, d)),
            ("feed_forward.w2", "ffn_down", (d, inner)),
        ):
            layout[f"layers.{i}.{source}.weight"] = (f"blk.{i}.{dest}.weight", shape)
    return layout


def _write_string(out: BinaryIO, value: str) -> None:
    data = value.encode("utf-8")
    out.write(struct.pack("<Q", len(data)))
    out.write(data)


def _write_value(out: BinaryIO, kind: int, value: object) -> None:
    if kind == _STRING:
        assert isinstance(value, str)
        _write_string(out, value)
    elif kind == _ARRAY:
        element_type, values = cast(tuple[int, list[Any]], value)
        out.write(struct.pack("<IQ", element_type, len(values)))
        for item in values:
            _write_value(out, element_type, item)
    else:
        out.write(
            struct.pack({_U32: "<I", _I32: "<i", _F32: "<f", _BOOL: "<?"}[kind], value)
        )


def _pad(out: BinaryIO) -> None:
    out.write(b"\0" * (-out.tell() % _ALIGNMENT))


def export_gguf(
    path: str | Path,
    state_dict: Mapping[str, torch.Tensor],
    config: ModelConfig,
    tokenizer: OdysseyTokenizer,
    *,
    weight_tying: bool = False,
) -> Path:
    """Write F32/F16 logical weights and lossless Odyssey BPE metadata.

    The state dictionary uses the frozen names in spec/weight_layout.md.
    Phalanx's current tokenizer does not implement the exported byte encoding
    or normalization; see docs/gguf-export.md before serving.
    """
    dims = (
        config.vocab_size,
        config.hidden_size,
        config.intermediate_size,
        config.num_layers,
        config.num_heads,
        config.num_kv_heads,
        config.context_length,
    )
    if any(
        not isinstance(n, int) or isinstance(n, bool) or not 0 < n < 2**32 for n in dims
    ):
        raise ValueError("model dimensions must be positive uint32 values")
    if config.hidden_size % config.num_heads or config.num_heads % config.num_kv_heads:
        raise ValueError("invalid head layout")
    rope = config.rope
    if (
        rope.head_dim != config.head_dim
        or rope.rotary_dim < 2
        or rope.rotary_dim % 2
        or rope.rotary_dim > config.head_dim
        or rope.scaling not in ("none", "linear")
        or any(
            not math.isfinite(x) or x <= 0
            for x in (rope.theta, rope.scaling_factor, config.norm.epsilon)
        )
        or config.attention.bias
        or not config.attention.causal
        or config.norm.type != "rmsnorm"
        or config.norm.hidden_size != config.hidden_size
        or config.attention.hidden_size != config.hidden_size
        or config.attention.num_heads != config.num_heads
        or config.attention.num_kv_heads != config.num_kv_heads
        or config.attention.head_dim != config.head_dim
        or config.feed_forward.type != "swiglu"
        or config.feed_forward.activation not in ("silu", "swish", "swiglu")
        or config.feed_forward.hidden_size != config.hidden_size
        or config.feed_forward.intermediate_size != config.intermediate_size
    ):
        raise ValueError("unsupported or invalid model configuration")
    if not isinstance(weight_tying, bool):
        raise ValueError("weight_tying must be bool")
    layout = _tensor_layout(config, weight_tying)
    required = set(layout)
    extra = set(state_dict) - required
    if weight_tying and "output.weight" in extra:
        if "tok_embeddings.weight" not in state_dict or not torch.equal(
            state_dict["output.weight"], state_dict["tok_embeddings.weight"]
        ):
            raise ValueError("tied output.weight differs from embeddings")
        extra.remove("output.weight")
    missing = required - set(state_dict)
    if missing or extra:
        raise ValueError(
            f"state_dict keys mismatch: missing={sorted(missing)}, unexpected={sorted(extra)}"
        )
    tensor_info = []
    offset = 0
    for source, (dest, shape) in layout.items():
        tensor = state_dict[source]
        if not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != shape:
            raise ValueError(f"{source}: expected shape {shape}")
        if (
            tensor.dtype not in (torch.float32, torch.float16)
            or tensor.layout != torch.strided
        ):
            raise ValueError(f"{source}: only dense float32 and float16 are supported")
        offset = (offset + _ALIGNMENT - 1) // _ALIGNMENT * _ALIGNMENT
        tensor_info.append(
            (source, dest, shape, 0 if tensor.dtype == torch.float32 else 1, offset)
        )
        offset += tensor.numel() * tensor.element_size()
    metadata = {
        "general.architecture": (_STRING, "llama"),
        "general.name": (_STRING, config.name),
        "general.alignment": (_U32, _ALIGNMENT),
        "llama.block_count": (_U32, config.num_layers),
        "llama.context_length": (_U32, config.context_length),
        "llama.embedding_length": (_U32, config.hidden_size),
        "llama.feed_forward_length": (_U32, config.intermediate_size),
        "llama.vocab_size": (_U32, config.vocab_size),
        "llama.attention.head_count": (_U32, config.num_heads),
        "llama.attention.head_count_kv": (_U32, config.num_kv_heads),
        "llama.attention.key_length": (_U32, config.head_dim),
        "llama.attention.value_length": (_U32, config.head_dim),
        "llama.attention.layer_norm_rms_epsilon": (_F32, config.norm.epsilon),
        "llama.rope.dimension_count": (_U32, rope.rotary_dim),
        "llama.rope.freq_base": (_F32, rope.theta),
        "odyssey.spec.version": (_STRING, "1.0.0"),
        "odyssey.weight_tying": (_BOOL, weight_tying),
        "odyssey.activation": (_STRING, "swiglu"),
        "odyssey.tokenizer_format": (_STRING, "odyssey-bpe"),
        "odyssey.tokenizer_version": (_U32, 1),
    }
    if rope.scaling == "linear":
        metadata["llama.rope.scaling.type"] = (_STRING, rope.scaling)
        metadata["llama.rope.scaling.factor"] = (_F32, rope.scaling_factor)
    metadata.update(_tokenizer_metadata(tokenizer, config.vocab_size))
    destination = Path(path)
    temp_path = None
    try:
        fd, name = tempfile.mkstemp(dir=destination.parent)
        temp_path = Path(name)
        with os.fdopen(fd, "wb") as out:
            out.write(
                struct.pack("<4sIQQ", b"GGUF", 3, len(tensor_info), len(metadata))
            )
            for key, (kind, value) in metadata.items():
                _write_string(out, key)
                out.write(struct.pack("<I", kind))
                _write_value(out, kind, value)
            for _, name, shape, dtype, pos in tensor_info:
                _write_string(out, name)
                out.write(struct.pack("<I", len(shape)))
                out.write(struct.pack(f"<{len(shape)}Q", *reversed(shape)))
                out.write(struct.pack("<IQ", dtype, pos))
            _pad(out)
            for source, _, _, dtype, _ in tensor_info:
                _pad(out)
                data = state_dict[source].detach().cpu().contiguous().numpy()
                out.write(
                    data.astype(
                        np.dtype("<f4" if dtype == 0 else "<f2"), copy=False
                    ).tobytes()
                )
        os.replace(temp_path, destination)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
    return destination
