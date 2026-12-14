"""A small next-token trainer for OdysseyModel."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from model import OdysseyModel


@dataclass(frozen=True)
class TrainingConfig:
    """Optimizer and schedule parameters, measured in optimizer steps."""

    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    total_steps: int = 1000
    min_learning_rate: float = 0.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight_decay must be finite and nonnegative")
        if not math.isfinite(self.max_grad_norm) or self.max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be finite and positive")
        if not isinstance(self.total_steps, int) or self.total_steps < 1:
            raise ValueError("total_steps must be a positive integer")
        if not math.isfinite(self.min_learning_rate) or not (
            0 <= self.min_learning_rate <= self.learning_rate
        ):
            raise ValueError("min_learning_rate must be between 0 and learning_rate")


def next_token_loss(model: OdysseyModel, tokens: torch.Tensor) -> torch.Tensor:
    """Mean next-token cross entropy; every supplied token is considered valid."""
    if tokens.ndim != 2 or tokens.shape[0] == 0 or tokens.shape[1] < 2:
        raise ValueError("tokens must have shape (nonempty batch, sequence >= 2)")
    logits = model(tokens[:, :-1])
    assert isinstance(logits, torch.Tensor)
    return F.cross_entropy(
        logits.float().reshape(-1, logits.shape[-1]), tokens[:, 1:].reshape(-1)
    )


class Trainer:
    """One optimizer update per batch of unpadded token sequences."""

    def __init__(self, model: OdysseyModel, config: TrainingConfig) -> None:
        self.model = model
        self.config = config
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=config.total_steps, eta_min=config.min_learning_rate
        )
        self.step = 0

    def train_step(self, tokens: torch.Tensor) -> float:
        """Train on one batch; the final token is the last prediction target."""
        if self.step >= self.config.total_steps:
            raise ValueError("training schedule is exhausted")
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        loss = next_token_loss(self.model, tokens)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), self.config.max_grad_norm, error_if_nonfinite=True
        )
        self.optimizer.step()
        self.scheduler.step()
        self.step += 1
        return float(loss.detach().item())

    def save_checkpoint(self, path: str | Path) -> None:
        """Save model, optimizer, schedule and random state for resuming."""
        torch.save(
            {
                "version": 1,
                "config": asdict(self.config),
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict(),
                "step": self.step,
                "rng_state": torch.get_rng_state(),
                "cuda_rng_states": (
                    torch.cuda.get_rng_state_all()
                    if torch.cuda.is_initialized()
                    else []
                ),
            },
            path,
        )

    def load_checkpoint(self, path: str | Path) -> None:
        """Restore a checkpoint into a trainer with matching configuration."""
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint["version"] != 1:
            raise ValueError("unsupported checkpoint version")
        if checkpoint["config"] != asdict(self.config):
            raise ValueError("checkpoint training configuration does not match")
        self.model.load_state_dict(checkpoint["model"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.scheduler.load_state_dict(checkpoint["scheduler"])
        self.step = checkpoint["step"]
        torch.set_rng_state(checkpoint["rng_state"])
        if checkpoint["cuda_rng_states"]:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng_states"])
