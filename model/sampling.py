"""Reference next-token sampling for Odyssey Spec v1."""

from __future__ import annotations

import math

import torch


def sample(
    logits: torch.Tensor,
    *,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
    min_p: float = 0.0,
    pad_id: int | None = 0,
    allow_pad: bool = False,
    generator: torch.Generator | None = None,
    seed: int | None = None,
    repetition_penalty: float = 1.0,
    token_history: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sample per row; top-k, then nucleus, then relative-probability min-p.

    A generator seeded by the caller provides reproducible stochastic samples.
    ``min_p`` retains probabilities >= ``min_p * max_probability``.
    """
    if logits.ndim not in (1, 2) or logits.shape[-1] == 0 or logits.numel() == 0:
        raise ValueError("logits must have shape (V,) or (B, V), with V > 0")
    if not logits.is_floating_point():
        raise TypeError("logits must be floating point")
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature must be finite and >= 0")
    if not isinstance(top_k, int) or top_k < 0:
        raise ValueError("top_k must be a nonnegative integer")
    if not math.isfinite(top_p) or not 0 < top_p <= 1:
        raise ValueError("top_p must be in (0, 1]")
    if not math.isfinite(min_p) or not 0 <= min_p <= 1:
        raise ValueError("min_p must be in [0, 1]")
    if not math.isfinite(repetition_penalty) or repetition_penalty <= 0:
        raise ValueError("repetition_penalty must be finite and positive")
    if seed is not None and generator is not None:
        raise ValueError("pass either seed or generator, not both")
    if seed is not None:
        generator = torch.Generator(device=logits.device).manual_seed(seed)
    if pad_id is not None and not 0 <= pad_id < logits.shape[-1]:
        raise ValueError("pad_id out of range")
    scores = logits.double().clone()
    if token_history is not None:
        expected_rank = logits.ndim
        if token_history.ndim != expected_rank or (
            logits.ndim == 2 and token_history.shape[0] != logits.shape[0]
        ):
            raise ValueError("token_history must match the logits batch dimensions")
        if token_history.dtype not in (torch.int32, torch.int64):
            raise TypeError("token_history must contain integer token IDs")
        if token_history.device != logits.device:
            raise ValueError("token_history device must match logits")
        if token_history.numel() and (
            token_history.min() < 0 or token_history.max() >= logits.shape[-1]
        ):
            raise ValueError("token_history contains an out-of-range ID")
        mask = torch.zeros_like(scores, dtype=torch.bool)
        mask.scatter_(-1, token_history.long(), True)
        penalized = torch.where(
            scores < 0, scores * repetition_penalty, scores / repetition_penalty
        )
        scores = torch.where(mask, penalized, scores)
    if not allow_pad and pad_id is not None:
        scores[..., pad_id] = -torch.inf
    if torch.isnan(scores).any() or torch.isposinf(scores).any():
        raise ValueError("logits must not contain NaN or positive infinity")
    if not torch.isfinite(scores).any(dim=-1).all():
        raise ValueError("each row needs at least one eligible token")
    if temperature == 0:
        return scores.argmax(dim=-1)
    scores = (scores - scores.amax(dim=-1, keepdim=True)) / temperature
    sorted_scores, indices = torch.sort(scores, dim=-1, descending=True, stable=True)
    if top_k:
        ranks = torch.arange(scores.shape[-1], device=scores.device)
        sorted_scores = sorted_scores.masked_fill(ranks >= top_k, -torch.inf)
    probs = torch.softmax(sorted_scores, dim=-1)
    if top_p < 1:
        remove = probs.cumsum(dim=-1) - probs >= top_p
        probs = probs.masked_fill(remove, 0)
    if min_p > 0:
        probs = probs.masked_fill(probs < min_p * probs[..., :1], 0)
    probs = probs / probs.sum(dim=-1, keepdim=True)
    chosen = torch.multinomial(
        probs.reshape(-1, probs.shape[-1]), 1, generator=generator
    )
    result = indices.reshape(-1, indices.shape[-1]).gather(1, chosen).squeeze(1)
    return result.reshape(logits.shape[:-1])
