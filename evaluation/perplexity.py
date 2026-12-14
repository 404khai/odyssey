"""Token-weighted next-token perplexity."""

from __future__ import annotations

import math
from collections.abc import Iterable

import torch

from model import OdysseyModel
from training.trainer import next_token_loss


def perplexity(model: OdysseyModel, batches: Iterable[torch.Tensor]) -> float:
    """Evaluate unpadded token batches, restoring the model's previous mode."""
    was_training = model.training
    total_loss = 0.0
    total_tokens = 0
    try:
        model.eval()
        with torch.no_grad():
            for tokens in batches:
                loss = next_token_loss(model, tokens)
                count = tokens.shape[0] * (tokens.shape[1] - 1)
                total_loss += loss.item() * count
                total_tokens += count
    finally:
        model.train(was_training)
    if total_tokens == 0:
        raise ValueError("at least one batch is required")
    return math.exp(total_loss / total_tokens)
