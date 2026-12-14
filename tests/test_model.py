"""Full decoder, cache, and sampling contract tests."""

from __future__ import annotations

import pytest
import torch

from model import ModelConfig, OdysseyModel, sample


def make_model(*, tying: bool = False, kv_heads: int = 2) -> OdysseyModel:
    torch.manual_seed(9)
    config = ModelConfig.from_dict(
        {
            "vocab_size": 17,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_layers": 2,
            "num_heads": 4,
            "num_kv_heads": kv_heads,
            "context_length": 8,
        }
    )
    return OdysseyModel(config, weight_tying=tying).eval()


@pytest.mark.parametrize("kv_heads", [1, 2, 4])
@pytest.mark.parametrize("tying", [False, True])
def test_cached_chunks_match_full(kv_heads: int, tying: bool) -> None:
    model = make_model(tying=tying, kv_heads=kv_heads)
    tokens = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8], [8, 7, 6, 5, 4, 3, 2, 1]])
    with torch.no_grad():
        full = model(tokens)
        assert isinstance(full, torch.Tensor)
        result = model(tokens[:, :3], use_cache=True)
        assert isinstance(result, tuple)
        first, cache = result
        assert len(cache) == 2
        assert cache[0][0].shape == (2, kv_heads, 3, 4)
        original = cache[0][0].clone()
        middle, cache2 = model(tokens[:, 3:6], past_key_values=cache, use_cache=True)
        last, cache3 = model(tokens[:, 6:], past_key_values=cache2, use_cache=True)
    assert torch.equal(cache[0][0], original)
    assert cache3[0][0].shape == (2, kv_heads, 8, 4)
    torch.testing.assert_close(
        torch.cat([first, middle, last], dim=1), full, atol=1e-5, rtol=1e-5
    )
    with pytest.raises(ValueError, match="context length"):
        model(tokens[:, :1], past_key_values=cache3, use_cache=True)
    with pytest.raises(ValueError, match="context length"):
        model(torch.ones((2, 9), dtype=torch.long))


def test_model_causality_training_and_weight_tying() -> None:
    model = make_model(tying=True)
    assert model.output.weight is model.tok_embeddings.weight
    assert "output.weight" not in model.spec_state_dict()
    first = model(torch.tensor([[1, 2, 3, 4]]))
    second = model(torch.tensor([[1, 2, 7, 8]]))
    assert isinstance(first, torch.Tensor) and isinstance(second, torch.Tensor)
    torch.testing.assert_close(first[:, :2], second[:, :2])
    first.sum().backward()
    assert model.output.weight.grad is not None
    assert "output.weight" in make_model().spec_state_dict()


def test_single_token_decode_matches_full() -> None:
    model = make_model()
    tokens = torch.tensor([[1, 2, 3, 4, 5]])
    with torch.no_grad():
        full = model(tokens)
        _, cache = model(tokens[:, :2], use_cache=True)
        chunks = []
        for i in range(2, tokens.shape[1]):
            logits, cache = model(
                tokens[:, i : i + 1], past_key_values=cache, use_cache=True
            )
            chunks.append(logits)
    assert isinstance(full, torch.Tensor)
    torch.testing.assert_close(
        torch.cat(chunks, dim=1), full[:, 2:], atol=1e-5, rtol=1e-5
    )


def test_float16_model_cache_uses_projection_dtype() -> None:
    model = make_model().half()
    tokens = torch.tensor([[1, 2]])
    with torch.no_grad():
        full = model(tokens)
        _, cache = model(tokens[:, :1], use_cache=True)
        assert cache[0][0].dtype == torch.float32
        logits, _ = model(tokens[:, 1:], past_key_values=cache, use_cache=True)
    assert isinstance(full, torch.Tensor)
    torch.testing.assert_close(logits, full[:, 1:], atol=1e-3, rtol=1e-3)


def test_cache_rejects_invalid_shapes_and_usage() -> None:
    model = make_model()
    tokens = torch.ones((2, 2), dtype=torch.long)
    _, cache = model(tokens, use_cache=True)
    with pytest.raises(ValueError, match="requires"):
        model(tokens, past_key_values=cache)
    with pytest.raises(ValueError, match="one key/value"):
        model(tokens, past_key_values=cache[:1], use_cache=True)
    with pytest.raises(ValueError, match="batch"):
        model(tokens[:1], past_key_values=cache, use_cache=True)
    bad = ((cache[0][0], cache[0][1][:, :, :-1]), cache[1])
    with pytest.raises(ValueError, match="matching"):
        model(tokens, past_key_values=bad, use_cache=True)
    bad = (cache[0], (cache[1][0][:, :, :-1], cache[1][1][:, :, :-1]))
    with pytest.raises(ValueError, match="same sequence"):
        model(tokens, past_key_values=bad, use_cache=True)
    with pytest.raises(ValueError, match="dtype"):
        model(
            tokens,
            past_key_values=tuple((k.double(), v.double()) for k, v in cache),
            use_cache=True,
        )


def test_sampling_pad_greedy_and_seed() -> None:
    logits = torch.tensor([[100.0, 2.0, 1.0], [100.0, 1.0, 2.0]])
    assert sample(logits, temperature=0).tolist() == [1, 2]
    assert sample(logits, temperature=0, allow_pad=True).tolist() == [0, 0]
    assert torch.equal(sample(logits, seed=42), sample(logits, seed=42))
    assert sample(logits[0], temperature=0).ndim == 0
    with pytest.raises(ValueError, match="eligible"):
        sample(torch.tensor([0.0, -torch.inf]))


def test_sampling_filters_and_penalty() -> None:
    logits = torch.tensor([0.0, 4.0, 3.0, 2.0, 1.0])
    for seed in range(20):
        assert sample(logits, top_k=1, seed=seed).item() == 1
        assert sample(logits, top_p=0.5, seed=seed).item() == 1
        assert sample(logits, min_p=0.5, seed=seed).item() == 1
    assert (
        sample(
            logits,
            temperature=0,
            repetition_penalty=2,
            token_history=torch.tensor([1, 1]),
        ).item()
        == 2
    )
    extreme = torch.tensor([0.0, 1e30, -1e30])
    for seed in range(3):
        assert sample(extreme, temperature=1e-300, seed=seed).item() == 1
    negatives = torch.tensor([-10.0, -1.0, -1.5])
    assert (
        sample(
            negatives,
            temperature=0,
            repetition_penalty=2,
            token_history=torch.tensor([1]),
        ).item()
        == 2
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"temperature": -1},
        {"temperature": float("nan")},
        {"top_k": -1},
        {"top_p": 0},
        {"min_p": 1.1},
        {"repetition_penalty": 0},
        {"pad_id": 4},
        {"seed": 1, "generator": torch.Generator()},
    ],
)
def test_sampling_rejects_invalid_options(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        sample(torch.tensor([1.0, 2.0, 3.0]), **kwargs)
