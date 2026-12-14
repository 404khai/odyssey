"""Training, resumption, and perplexity contracts."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from evaluation import perplexity
from model import ModelConfig, OdysseyModel
from training import Trainer, TrainingConfig


@pytest.fixture(autouse=True)
def single_thread() -> object:
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def make_model() -> OdysseyModel:
    torch.manual_seed(12)
    return OdysseyModel(
        ModelConfig.from_dict(
            {
                "vocab_size": 13,
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_layers": 1,
                "num_heads": 4,
                "num_kv_heads": 2,
                "context_length": 8,
            }
        )
    )


def test_loss_decreases_and_schedule_and_clipping() -> None:
    model = make_model()
    config = TrainingConfig(
        learning_rate=0.02, weight_decay=0, max_grad_norm=0.1, total_steps=30
    )
    trainer = Trainer(model, config)
    tokens = torch.tensor([[1, 2, 3, 4, 5], [1, 2, 3, 4, 5]])
    losses = [trainer.train_step(tokens) for _ in range(config.total_steps)]
    assert losses[-1] < losses[0] * 0.4
    norm = torch.linalg.vector_norm(
        torch.stack([p.grad.norm() for p in model.parameters() if p.grad is not None])
    )
    assert norm <= config.max_grad_norm + 1e-5
    assert trainer.optimizer.param_groups[0]["lr"] == pytest.approx(0.0, abs=1e-12)
    with pytest.raises(ValueError, match="exhausted"):
        trainer.train_step(tokens)


def test_checkpoint_round_trip_and_resume(tmp_path: Path) -> None:
    config = TrainingConfig(learning_rate=0.01, total_steps=8)
    tokens = torch.tensor([[1, 2, 3, 4, 5]])
    trainer = Trainer(make_model(), config)
    for _ in range(3):
        trainer.train_step(tokens)
    path = tmp_path / "checkpoint.pt"
    trainer.save_checkpoint(path)
    expected_random = torch.rand(4)
    expected_loss = trainer.train_step(tokens)

    resumed = Trainer(make_model(), config)
    resumed.load_checkpoint(path)
    assert resumed.step == 3
    assert torch.equal(torch.rand(4), expected_random)
    assert resumed.train_step(tokens) == pytest.approx(expected_loss, abs=1e-7)
    assert resumed.scheduler.state_dict() == trainer.scheduler.state_dict()
    assert (
        resumed.optimizer.param_groups[0]["lr"]
        == trainer.optimizer.param_groups[0]["lr"]
    )
    for expected, actual in zip(
        trainer.model.parameters(), resumed.model.parameters(), strict=True
    ):
        torch.testing.assert_close(expected, actual, rtol=0, atol=0)
    with pytest.raises(ValueError, match="configuration"):
        Trainer(make_model(), TrainingConfig(total_steps=9)).load_checkpoint(path)


def test_perplexity_weights_tokens_and_restores_mode() -> None:
    model = make_model()
    model.train()
    batches = [torch.tensor([[1, 2, 3]]), torch.tensor([[1, 4, 5, 6, 7]])]
    with torch.no_grad():
        losses = []
        for batch in batches:
            logits = model(batch[:, :-1])
            assert isinstance(logits, torch.Tensor)
            losses.append(
                F.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]),
                    batch[:, 1:].reshape(-1),
                    reduction="sum",
                ).item()
            )
    result = perplexity(model, iter(batches))
    assert math.isfinite(result)
    assert result == pytest.approx(math.exp(sum(losses) / 6))
    assert model.training
    model.eval()
    with pytest.raises(ValueError, match="at least one"):
        perplexity(model, [])
    assert not model.training
    model.train()
    with pytest.raises(ValueError, match="sequence"):
        perplexity(model, [torch.tensor([[1]])])
    assert model.training


@pytest.mark.parametrize(
    "kwargs",
    [
        {"learning_rate": 0},
        {"learning_rate": float("nan")},
        {"weight_decay": -1},
        {"max_grad_norm": 0},
        {"total_steps": 0},
        {"min_learning_rate": 1},
    ],
)
def test_invalid_config(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        TrainingConfig(**kwargs)
