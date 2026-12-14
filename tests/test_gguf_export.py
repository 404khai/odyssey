"""Independent GGUF decoding and exporter contract tests."""

from __future__ import annotations

import io
import os
import shutil
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from model.config import ModelConfig, RopeConfig
from model.decoder_block import OdysseyDecoderBlock
from odyssey.gguf import export_gguf
from odyssey_tokenizer import BPEConfig, OdysseyTokenizer
from odyssey_tokenizer.merges import MergeTable
from odyssey_tokenizer.vocabulary import Vocabulary


def read_gguf(path: Path) -> tuple[dict, dict, bytes, int]:
    data = path.read_bytes()
    stream = io.BytesIO(data)

    def number(fmt: str) -> tuple:
        return struct.unpack("<" + fmt, stream.read(struct.calcsize("<" + fmt)))

    def string() -> str:
        return stream.read(number("Q")[0]).decode("utf-8")

    def value(kind: int) -> object:
        if kind == 8:
            return string()
        if kind == 9:
            inner, count = number("IQ")
            return (inner, [value(inner) for _ in range(count)])
        return number({4: "I", 5: "i", 6: "f", 7: "?"}[kind])[0]

    magic, version, count, nmeta = number("4sIQQ")
    assert (magic, version) == (b"GGUF", 3)
    metadata = {}
    for _ in range(nmeta):
        key = string()
        kind = number("I")[0]
        assert key not in metadata
        metadata[key] = (kind, value(kind))
    tensors = {}
    for _ in range(count):
        name = string()
        ndims = number("I")[0]
        dims = number(f"{ndims}Q")
        kind, offset = number("IQ")
        assert name not in tensors
        tensors[name] = (dims, kind, offset)
    data_start = (stream.tell() + 31) // 32 * 32
    return metadata, tensors, data, data_start


@pytest.fixture
def sample() -> tuple[ModelConfig, OdysseyTokenizer, dict[str, torch.Tensor]]:
    cfg = BPEConfig()
    vocab = Vocabulary.from_specials_and_bytes(cfg.special_tokens)
    merges = MergeTable()
    for left, right in ((b" ", b"a"), (b"\xc3", b"\xa9"), (b"a", b"b")):
        merge = merges.add(left, right)
        vocab.add(merge.merged)
    tokenizer = OdysseyTokenizer(vocab, merges, cfg)
    config = ModelConfig.from_dict(
        {
            "name": "test",
            "vocab_size": len(vocab),
            "hidden_size": 8,
            "intermediate_size": 12,
            "num_layers": 2,
            "num_heads": 2,
            "num_kv_heads": 1,
            "context_length": 64,
            "rope": {"scaling": "linear", "scaling_factor": 2.0},
        }
    )
    shapes = {
        "tok_embeddings.weight": (len(vocab), 8),
        "norm.weight": (8,),
        "output.weight": (len(vocab), 8),
    }
    for layer in range(2):
        prefix = f"layers.{layer}."
        shapes.update(
            {
                prefix + "attention_norm.weight": (8,),
                prefix + "attention.wq.weight": (8, 8),
                prefix + "attention.wk.weight": (4, 8),
                prefix + "attention.wv.weight": (4, 8),
                prefix + "attention.wo.weight": (8, 8),
                prefix + "ffn_norm.weight": (8,),
                prefix + "feed_forward.w1.weight": (12, 8),
                prefix + "feed_forward.w3.weight": (12, 8),
                prefix + "feed_forward.w2.weight": (8, 12),
            }
        )
    state = {
        name: (torch.arange(np.prod(shape)).reshape(shape) + i).to(
            torch.float16 if i % 2 else torch.float32
        )
        for i, (name, shape) in enumerate(shapes.items())
    }
    return config, tokenizer, state


def test_header_metadata_offsets_and_tensor_roundtrip(
    tmp_path: Path, sample: tuple
) -> None:
    config, tokenizer, state = sample
    path = export_gguf(tmp_path / "model.gguf", state, config, tokenizer)
    metadata, tensors, data, start = read_gguf(path)
    assert start % 32 == 0
    assert metadata["general.architecture"] == (8, "llama")
    assert metadata["llama.attention.head_count_kv"] == (4, 1)
    assert metadata["llama.rope.scaling.type"] == (8, "linear")
    assert metadata["llama.rope.scaling.factor"] == (6, 2.0)
    assert metadata["odyssey.weight_tying"] == (7, False)
    assert metadata["odyssey.spec.version"] == (8, "1.0.0")
    assert metadata["tokenizer.ggml.token_type"][0:1] == (9,)
    assert metadata["tokenizer.ggml.token_type"][1][0] == 5
    names = {
        "tok_embeddings.weight": "token_embd.weight",
        "norm.weight": "output_norm.weight",
        "output.weight": "output.weight",
    }
    suffixes = {
        "attention_norm": "attn_norm",
        "attention.wq": "attn_q",
        "attention.wk": "attn_k",
        "attention.wv": "attn_v",
        "attention.wo": "attn_output",
        "ffn_norm": "ffn_norm",
        "feed_forward.w1": "ffn_gate",
        "feed_forward.w3": "ffn_up",
        "feed_forward.w2": "ffn_down",
    }
    for layer in range(2):
        for src, dest in suffixes.items():
            names[f"layers.{layer}.{src}.weight"] = f"blk.{layer}.{dest}.weight"
    assert set(tensors) == set(names.values())
    end = start
    for source, dest in names.items():
        dims, kind, offset = tensors[dest]
        expected = state[source].numpy()
        assert dims == expected.shape[::-1]
        assert offset % 32 == 0
        assert start + offset >= end
        nbytes = expected.size * (4 if kind == 0 else 2)
        actual = np.frombuffer(
            data,
            dtype="<f4" if kind == 0 else "<f2",
            count=expected.size,
            offset=start + offset,
        ).reshape(expected.shape)
        np.testing.assert_array_equal(actual, expected)
        end = start + offset + nbytes
    assert end == len(data)


def test_tokenizer_lossless_reconstruction(tmp_path: Path, sample: tuple) -> None:
    config, tokenizer, state = sample
    metadata, _, _, _ = read_gguf(
        export_gguf(tmp_path / "v.gguf", state, config, tokenizer)
    )
    tokens = metadata["tokenizer.ggml.tokens"][1][1]
    rules = metadata["tokenizer.ggml.merges"][1][1]
    assert rules[0] == "Ġ a"
    visible = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    missing = [b for b in range(256) if b not in visible]
    reverse = {chr(b): b for b in visible}
    reverse.update({chr(256 + i): b for i, b in enumerate(missing)})

    def unmap(s: str) -> bytes:
        return bytes(reverse[ch] for ch in s)

    vocab = Vocabulary()
    for i, token in enumerate(tokens):
        vocab.add(token.encode() if i < 10 else unmap(token), token_id=i)
    merges = MergeTable()
    for rule in rules:
        left, right = rule.split(" ")
        merges.add(unmap(left), unmap(right))
    reconstructed = OdysseyTokenizer(vocab, merges, tokenizer.config)
    for text in (" a café", "\0\t\n💡", "abab", " Ａ  a\n café "):
        for normalize in (True, False):
            ids = tokenizer.encode(
                text, normalize=normalize, add_bos=True, add_eos=True
            )
            assert (
                reconstructed.encode(
                    text, normalize=normalize, add_bos=True, add_eos=True
                )
                == ids
            )
            assert reconstructed.decode(ids) == tokenizer.decode(ids)
    assert metadata["odyssey.tokenizer.normalization.form"] == (8, "NFKC")


def test_tied_and_invalid_inputs(tmp_path: Path, sample: tuple) -> None:
    config, tokenizer, state = sample
    tied = dict(state)
    tied["output.weight"] = tied["tok_embeddings.weight"]
    path = tmp_path / "tied.gguf"
    export_gguf(path, tied, config, tokenizer, weight_tying=True)
    metadata, tensors, _, _ = read_gguf(path)
    assert "output.weight" not in tensors
    assert metadata["odyssey.weight_tying"] == (7, True)
    original = path.read_bytes()
    tied["output.weight"] = state["output.weight"]
    with pytest.raises(ValueError, match="differs"):
        export_gguf(path, tied, config, tokenizer, weight_tying=True)
    assert path.read_bytes() == original
    bad = dict(state)
    bad["layers.0.attention.wk.weight"] = torch.zeros(8, 8)
    with pytest.raises(ValueError, match="expected shape"):
        export_gguf(path, bad, config, tokenizer)
    bad = dict(state)
    del bad["norm.weight"]
    with pytest.raises(ValueError, match="missing"):
        export_gguf(path, bad, config, tokenizer)
    bad = dict(state)
    bad["extra"] = torch.zeros(1)
    with pytest.raises(ValueError, match="unexpected"):
        export_gguf(path, bad, config, tokenizer)
    bad = dict(state)
    bad["norm.weight"] = torch.zeros(8, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="float32 and float16"):
        export_gguf(path, bad, config, tokenizer)
    assert path.read_bytes() == original


def test_invalid_tokenizer_and_config(tmp_path: Path, sample: tuple) -> None:
    config, tokenizer, state = sample
    tokenizer.merges.ranks[(b" ", b"a")] = 99
    with pytest.raises(ValueError, match="invalid tokenizer merge"):
        export_gguf(tmp_path / "bad", state, config, tokenizer)
    tokenizer.merges.ranks[(b" ", b"a")] = 0
    config.rope = RopeConfig(head_dim=4, rotary_dim=4)
    config.attention.bias = True
    with pytest.raises(ValueError, match="model configuration"):
        export_gguf(tmp_path / "bad", state, config, tokenizer)
    config.attention.bias = False
    config.vocab_size += 1
    with pytest.raises(ValueError, match="expected shape"):
        export_gguf(tmp_path / "bad", state, config, tokenizer)


def test_empty_merges_tying_and_noncontiguous_tensor(
    tmp_path: Path, sample: tuple
) -> None:
    config, _, state = sample
    cfg = BPEConfig()
    tokenizer = OdysseyTokenizer(
        Vocabulary.from_specials_and_bytes(cfg.special_tokens), MergeTable(), cfg
    )
    config.vocab_size = tokenizer.vocab_size
    state["tok_embeddings.weight"] = (
        torch.arange(config.vocab_size * 8).reshape(8, config.vocab_size).t().float()
    )
    assert not state["tok_embeddings.weight"].is_contiguous()
    del state["output.weight"]
    metadata, tensors, data, start = read_gguf(
        export_gguf(
            tmp_path / "empty.gguf", state, config, tokenizer, weight_tying=True
        )
    )
    assert metadata["tokenizer.ggml.merges"] == (9, (8, []))
    dims, kind, offset = tensors["token_embd.weight"]
    assert dims == (8, config.vocab_size) and kind == 0
    result = np.frombuffer(
        data, dtype="<f4", count=config.vocab_size * 8, offset=start + offset
    )
    np.testing.assert_array_equal(
        result.reshape(-1, 8), state["tok_embeddings.weight"].numpy()
    )


def test_unscaled_rope_omits_optional_scaling_metadata(
    tmp_path: Path, sample: tuple
) -> None:
    config, tokenizer, state = sample
    config.rope = RopeConfig(head_dim=4, rotary_dim=4)
    metadata, _, _, _ = read_gguf(
        export_gguf(tmp_path / "unscaled.gguf", state, config, tokenizer)
    )
    assert "llama.rope.scaling.type" not in metadata
    assert "llama.rope.scaling.factor" not in metadata


def test_actual_decoder_block_spec_names(tmp_path: Path, sample: tuple) -> None:
    config, tokenizer, state = sample
    for layer in range(config.num_layers):
        state.update(OdysseyDecoderBlock(config, layer_idx=layer).spec_state_dict())
    _, tensors, _, _ = read_gguf(
        export_gguf(tmp_path / "actual.gguf", state, config, tokenizer)
    )
    assert "blk.1.attn_k.weight" in tensors


def test_bundled_tokenizer_bytes_and_merges(tmp_path: Path, sample: tuple) -> None:
    config, _, state = sample
    tokenizer = OdysseyTokenizer.load(
        Path(__file__).resolve().parents[1] / "assets/tokenizer/bpe/odyssey.model"
    )
    config.vocab_size = tokenizer.vocab_size
    state["tok_embeddings.weight"] = torch.zeros(config.vocab_size, config.hidden_size)
    state["output.weight"] = torch.zeros(config.vocab_size, config.hidden_size)
    metadata, _, _, _ = read_gguf(
        export_gguf(tmp_path / "bundled.gguf", state, config, tokenizer)
    )
    tokens = metadata["tokenizer.ggml.tokens"][1][1]
    rules = metadata["tokenizer.ggml.merges"][1][1]
    visible = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    missing = [b for b in range(256) if b not in visible]
    reverse = {chr(b): b for b in visible}
    reverse.update({chr(256 + i): b for i, b in enumerate(missing)})

    def unmap(s: str) -> bytes:
        return bytes(reverse[ch] for ch in s)

    n = len(tokenizer.config.special_tokens)
    assert [unmap(token) for token in tokens[n:]] == [
        tokenizer.vocabulary.id_to_token[i] for i in range(n, tokenizer.vocab_size)
    ]
    assert [tuple(map(unmap, rule.split(" "))) for rule in rules] == [
        (merge.left, merge.right) for merge in tokenizer.merges.merges
    ]


def test_phalanx_reader_smoke(tmp_path: Path, sample: tuple) -> None:
    repo = os.environ.get("PHALANX_REPO")
    if not repo or not shutil.which("cargo"):
        pytest.skip("set PHALANX_REPO to a Phalanx checkout with cargo installed")
    config, tokenizer, state = sample
    model_path = export_gguf(tmp_path / "model.gguf", state, config, tokenizer)
    project = tmp_path / "smoke"
    (project / "src").mkdir(parents=True)
    (project / "Cargo.toml").write_text(
        '[package]\nname = "odyssey-gguf-smoke"\nversion = "0.1.0"\nedition = "2024"\n'
        f'[dependencies]\nphalanx = {{ path = "{Path(repo).resolve()}" }}\n',
        encoding="utf-8",
    )
    (project / "src" / "main.rs").write_text(
        """
use phalanx::{EncodeOptions, ModelConfig, Tokenizer, WeightSet};
fn main() {
    let path = std::env::args().nth(1).unwrap();
    let weights = WeightSet::open_mmap(path).unwrap();
    let file = weights.gguf();
    assert_eq!(file.header.version, 3);
    assert_eq!(file.header.tensor_count, 21);
    assert_eq!(ModelConfig::from_gguf(file).unwrap().attention.head_count_kv, 1);
    assert_eq!(weights.tensors().unwrap().len(), 21);
    assert_eq!(weights.tensor("token_embd.weight").unwrap().data.len(), 269 * 8 * 4);
    let tok = Tokenizer::from_gguf(file).unwrap();
    assert_eq!(tok.merges().len(), 3);
    assert_eq!(tok.merges()[0].left, "Ġ");
    assert!(tok.encode(" a", EncodeOptions::default()).is_err());
    let options = EncodeOptions { add_bos: false, add_eos: false };
    assert_eq!(tok.encode("é", options).unwrap(), vec![243]);
    assert_ne!(tok.encode("é", options).unwrap(), vec![267]);
    assert_ne!(tok.decode(&[267]).unwrap(), "é");
    println!("reader/config/weights load; tokenizer whitespace and Unicode mismatch confirmed");
}
""",
        encoding="utf-8",
    )
    run = subprocess.run(
        [
            "cargo",
            "run",
            "--quiet",
            "--manifest-path",
            str(project / "Cargo.toml"),
            "--",
            str(model_path),
        ],
        check=True,
        text=True,
        capture_output=True,
    )
    assert "mismatch confirmed" in run.stdout
