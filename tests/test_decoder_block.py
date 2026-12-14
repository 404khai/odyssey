"""Unit tests for the pre-norm Transformer decoder block (Phase 8)."""

from __future__ import annotations

import pytest
import torch

from model import (
    SPEC_PARAMETER_NAMES,
    ModelConfig,
    OdysseyDecoderBlock,
    OdysseyRoPE,
    load_model_config,
)


def small_config(
    *, hidden: int = 32, heads: int = 4, kv_heads: int = 2, inter: int = 64
) -> ModelConfig:
    return ModelConfig.from_dict(
        {
            "name": "odyssey-test",
            "vocab_size": 64,
            "hidden_size": hidden,
            "intermediate_size": inter,
            "num_layers": 2,
            "num_heads": heads,
            "num_kv_heads": kv_heads,
            "context_length": 64,
        }
    )


def randomize_norms(block: OdysseyDecoderBlock) -> None:
    with torch.no_grad():
        block.attention_norm.weight.uniform_(0.5, 1.5)
        block.ffn_norm.weight.uniform_(0.5, 1.5)


@pytest.fixture(autouse=True)
def _seed() -> None:
    torch.manual_seed(0)


def test_shape_preserved() -> None:
    block = OdysseyDecoderBlock(small_config())
    x = torch.randn(2, 5, 32)
    y = block(x)
    assert y.shape == x.shape
    assert y.dtype == x.dtype


def test_matches_manual_pre_norm_composition() -> None:
    block = OdysseyDecoderBlock(small_config())
    randomize_norms(block)
    x = torch.randn(2, 6, 32)
    h = x + block.attention(block.attention_norm(x))
    expected = h + block.feed_forward(block.ffn_norm(h))
    assert torch.allclose(block(x), expected, atol=1e-6)


def test_zero_sublayers_are_identity() -> None:
    block = OdysseyDecoderBlock(small_config())
    with torch.no_grad():
        block.attention.projections.o_proj.weight.zero_()
        block.feed_forward.down_proj.weight.zero_()
    x = torch.randn(1, 4, 32)
    # Pre-norm keeps the raw residual stream; post-norm would rescale it.
    assert torch.equal(block(x), x)


def test_trace_is_consistent() -> None:
    block = OdysseyDecoderBlock(small_config())
    x = torch.randn(1, 4, 32)
    trace = block.trace(x)
    assert torch.allclose(trace.hidden, x + trace.attention_output)
    assert torch.allclose(trace.output, trace.hidden + trace.feed_forward_output)
    assert torch.equal(trace.output, block(x))


def test_causal_future_tokens_do_not_leak() -> None:
    block = OdysseyDecoderBlock(small_config())
    x = torch.randn(1, 6, 32)
    x_mod = x.clone()
    x_mod[:, -1] = torch.randn(32) * 10
    y = block(x)
    y_mod = block(x_mod)
    assert torch.allclose(y[:, :-1], y_mod[:, :-1], atol=1e-6)
    assert not torch.allclose(y[:, -1], y_mod[:, -1])


def test_rope_relative_shift_invariance() -> None:
    # Full-sequence attention with RoPE depends only on relative positions.
    block = OdysseyDecoderBlock(small_config())
    x = torch.randn(1, 5, 32)
    y0 = block(x, position_offset=0)
    y7 = block(x, position_offset=7)
    assert torch.allclose(y0, y7, atol=1e-4)


def test_rope_changes_output_vs_no_rope() -> None:
    cfg = small_config()
    with_rope = OdysseyDecoderBlock(cfg)
    without = OdysseyDecoderBlock(cfg, use_rope=False)
    without.load_state_dict(with_rope.state_dict())
    x = torch.randn(1, 5, 32)
    assert with_rope.rope is not None
    assert without.rope is None
    assert not torch.allclose(with_rope(x), without(x))


def test_shared_rope_module() -> None:
    cfg = small_config()
    rope = OdysseyRoPE(cfg.rope)
    a = OdysseyDecoderBlock(cfg, layer_idx=0, rope=rope)
    b = OdysseyDecoderBlock(cfg, layer_idx=1, rope=rope)
    assert a.rope is b.rope is rope


@pytest.mark.parametrize("kv_heads", [4, 2, 1])
def test_head_layouts(kv_heads: int) -> None:
    block = OdysseyDecoderBlock(small_config(kv_heads=kv_heads))
    x = torch.randn(2, 3, 32)
    assert block(x).shape == x.shape
    expected = {4: "mha", 2: "gqa", 1: "mqa"}[kv_heads]
    assert block.inspect()["attention_type"] == expected


def test_gradients_reach_every_parameter() -> None:
    block = OdysseyDecoderBlock(small_config())
    x = torch.randn(2, 4, 32, requires_grad=True)
    block(x).pow(2).mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    for name, param in block.named_parameters():
        assert param.grad is not None, name
        assert torch.isfinite(param.grad).all(), name
        assert param.grad.abs().sum() > 0, name


def test_rejects_bad_input() -> None:
    block = OdysseyDecoderBlock(small_config())
    with pytest.raises(ValueError, match="expected"):
        block(torch.randn(4, 32))
    with pytest.raises(ValueError, match="hidden_size"):
        block(torch.randn(1, 4, 16))


def test_rejects_negative_layer_idx() -> None:
    with pytest.raises(ValueError, match="layer_idx"):
        OdysseyDecoderBlock(small_config(), layer_idx=-1)


def test_spec_names_cover_all_parameters() -> None:
    block = OdysseyDecoderBlock(small_config(), layer_idx=3)
    names = {name for name, _ in block.named_parameters()}
    assert names == set(SPEC_PARAMETER_NAMES)
    shapes = {k: tuple(v.shape) for k, v in block.spec_state_dict().items()}
    assert shapes == {
        "layers.3.attention_norm.weight": (32,),
        "layers.3.attention.wq.weight": (32, 32),
        "layers.3.attention.wk.weight": (16, 32),
        "layers.3.attention.wv.weight": (16, 32),
        "layers.3.attention.wo.weight": (32, 32),
        "layers.3.ffn_norm.weight": (32,),
        "layers.3.feed_forward.w1.weight": (64, 32),
        "layers.3.feed_forward.w3.weight": (64, 32),
        "layers.3.feed_forward.w2.weight": (32, 64),
    }


def test_spec_state_dict_roundtrip() -> None:
    cfg = small_config()
    src = OdysseyDecoderBlock(cfg, layer_idx=1)
    randomize_norms(src)
    dst = OdysseyDecoderBlock(cfg, layer_idx=1)
    dst.load_spec_state_dict(src.spec_state_dict())
    x = torch.randn(1, 4, 32)
    assert torch.equal(src(x), dst(x))


def test_load_spec_state_dict_is_strict() -> None:
    block = OdysseyDecoderBlock(small_config(), layer_idx=0)
    tensors = block.spec_state_dict()
    with pytest.raises(KeyError, match="missing"):
        block.load_spec_state_dict({k: v for k, v in tensors.items() if "wq" not in k})
    bad = dict(tensors)
    bad["layers.0.ffn_norm.weight"] = torch.ones(7)
    with pytest.raises(ValueError, match="shape"):
        block.load_spec_state_dict(bad)
    with pytest.raises(KeyError, match="unexpected"):
        OdysseyDecoderBlock(small_config(), layer_idx=1).load_spec_state_dict(tensors)


def test_tiny_parameter_count() -> None:
    cfg = load_model_config()
    block = OdysseyDecoderBlock(cfg)
    d, i, d_kv = cfg.hidden_size, cfg.intermediate_size, 4 * 64
    attention = 2 * d * d + 2 * d_kv * d
    ffn = 3 * d * i
    norms = 2 * d
    assert block.parameter_count() == attention + ffn + norms == 6_292_992
    info = block.inspect()
    assert info["parameters"] == {
        "attention": attention,
        "feed_forward": ffn,
        "norms": norms,
    }
    assert info["ordering"] == "pre-norm"
    assert "OdysseyDecoderBlock(layer=0" in block.format_inspect()


def test_model_config_aligns_rope_head_dim() -> None:
    cfg = ModelConfig(hidden_size=32, num_heads=4, num_kv_heads=2)
    assert cfg.rope.head_dim == 8
    assert cfg.rope.rotary_dim == 8
    assert OdysseyDecoderBlock(cfg).rope is not None


def test_load_spec_state_dict_rejects_without_partial_copy() -> None:
    block = OdysseyDecoderBlock(small_config(), layer_idx=0)
    before = {k: v.clone() for k, v in block.spec_state_dict().items()}
    other = OdysseyDecoderBlock(small_config(inter=48), layer_idx=0)
    with pytest.raises(ValueError, match="shape"):
        block.load_spec_state_dict(other.spec_state_dict())
    for k, v in block.spec_state_dict().items():
        assert torch.equal(v, before[k]), k


def test_model_config_wide_heads_get_full_rope() -> None:
    direct = ModelConfig(hidden_size=1024, num_heads=8, num_kv_heads=2)
    loaded = ModelConfig.from_dict(
        {"hidden_size": 1024, "num_heads": 8, "num_kv_heads": 2}
    )
    assert direct.rope.head_dim == direct.rope.rotary_dim == 128
    assert loaded.rope.rotary_dim == direct.rope.rotary_dim
