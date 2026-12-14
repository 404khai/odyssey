"""Pre-norm Transformer decoder block for Odyssey.

Frozen Spec v1.0.0 layer (``spec/architecture.md``, ``spec/forward_pass.md``)::

    h = x + Attn(RMSNorm(x; γ_attn))      # RoPE applied to Q/K inside Attn
    y = h + FFN(RMSNorm(h; γ_ffn))

Submodule names mirror the Spec logical tensor names (``attention_norm``,
``attention``, ``ffn_norm``, ``feed_forward``) so export to
``layers.{i}.*`` is a fixed rename (see :meth:`OdysseyDecoderBlock.spec_state_dict`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from model.attention import OdysseyAttention
from model.config import ModelConfig
from model.feedforward import build_feed_forward
from model.parameter_counter import count_parameters, memory_bytes
from model.residual import residual_add
from model.rmsnorm import OdysseyRMSNorm
from model.rope import OdysseyRoPE

# Module parameter name → Spec logical suffix (after ``layers.{i}.``).
SPEC_PARAMETER_NAMES: dict[str, str] = {
    "attention_norm.weight": "attention_norm.weight",
    "attention.projections.q_proj.weight": "attention.wq.weight",
    "attention.projections.k_proj.weight": "attention.wk.weight",
    "attention.projections.v_proj.weight": "attention.wv.weight",
    "attention.projections.o_proj.weight": "attention.wo.weight",
    "ffn_norm.weight": "ffn_norm.weight",
    "feed_forward.gate_proj.weight": "feed_forward.w1.weight",
    "feed_forward.up_proj.weight": "feed_forward.w3.weight",
    "feed_forward.down_proj.weight": "feed_forward.w2.weight",
}


@dataclass(frozen=True, slots=True)
class DecoderBlockTrace:
    """Intermediate residual-stream tensors from one block forward pass."""

    attention_output: torch.Tensor
    hidden: torch.Tensor
    feed_forward_output: torch.Tensor
    output: torch.Tensor


class OdysseyDecoderBlock(nn.Module):
    """One Odyssey decoder layer: pre-norm GQA attention + pre-norm SwiGLU.

    Parameters
    ----------
    config:
        Full model config; the block reads ``norm``, ``attention``,
        ``feed_forward`` and ``rope``.
    layer_idx:
        Position in the decoder stack; used only for Spec tensor names.
    rope:
        Shared rotary module. When omitted, one is built from ``config.rope``
        unless ``use_rope=False`` (isolated tests only — Spec requires RoPE).
    """

    def __init__(
        self,
        config: ModelConfig,
        *,
        layer_idx: int = 0,
        rope: OdysseyRoPE | None = None,
        use_rope: bool = True,
    ) -> None:
        super().__init__()
        if layer_idx < 0:
            raise ValueError(f"layer_idx must be >= 0, got {layer_idx}")
        self.config = config
        self.layer_idx = layer_idx
        if rope is None and use_rope:
            if config.rope.head_dim != config.attention.head_dim:
                raise ValueError(
                    f"rope.head_dim ({config.rope.head_dim}) != attention.head_dim "
                    f"({config.attention.head_dim})"
                )
            rope = OdysseyRoPE(config.rope)
        self.attention_norm = OdysseyRMSNorm(config.norm)
        self.attention = OdysseyAttention(config.attention, rope=rope)
        self.ffn_norm = OdysseyRMSNorm(config.norm)
        self.feed_forward = build_feed_forward(config.feed_forward)

    @classmethod
    def from_config(
        cls,
        config: ModelConfig,
        *,
        layer_idx: int = 0,
        rope: OdysseyRoPE | None = None,
        use_rope: bool = True,
    ) -> OdysseyDecoderBlock:
        return cls(config, layer_idx=layer_idx, rope=rope, use_rope=use_rope)

    @property
    def hidden_size(self) -> int:
        return self.config.hidden_size

    @property
    def rope(self) -> OdysseyRoPE | None:
        return self.attention.rope

    def parameter_count(self) -> int:
        return count_parameters(self)

    def memory_bytes(self) -> int:
        return memory_bytes(self)

    def forward(
        self,
        x: torch.Tensor,
        *,
        position_offset: int = 0,
        past_key_value: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """``(B, S, D)`` → ``(B, S, D)`` following the frozen pre-norm order."""
        if use_cache:
            result = self.attention(
                self.attention_norm(x),
                position_offset=position_offset,
                past_key_value=past_key_value,
                use_cache=True,
            )
            assert isinstance(result, tuple)
            attn_out, present = result
            assert isinstance(present, tuple)
            hidden = residual_add(x, attn_out)
            output = residual_add(hidden, self.feed_forward(self.ffn_norm(hidden)))
            return output, present
        if past_key_value is not None:
            raise ValueError("past_key_value requires use_cache=True")
        return self.trace(x, position_offset=position_offset).output

    def trace(
        self,
        x: torch.Tensor,
        *,
        position_offset: int = 0,
    ) -> DecoderBlockTrace:
        """Forward pass that also returns every residual-stream intermediate."""
        self.validate_input(x)
        attn_out = self.attention(
            self.attention_norm(x), position_offset=position_offset
        )
        assert isinstance(attn_out, torch.Tensor)
        hidden = residual_add(x, attn_out)
        ffn_out = self.feed_forward(self.ffn_norm(hidden))
        output = residual_add(hidden, ffn_out)
        return DecoderBlockTrace(
            attention_output=attn_out,
            hidden=hidden,
            feed_forward_output=ffn_out,
            output=output,
        )

    def validate_input(self, x: torch.Tensor) -> None:
        if x.ndim != 3:
            raise ValueError(f"expected (B, S, D), got shape {tuple(x.shape)}")
        if x.shape[-1] != self.config.hidden_size:
            raise ValueError(
                f"last dim {x.shape[-1]} != hidden_size {self.config.hidden_size}"
            )

    def spec_name(self, parameter_name: str) -> str:
        """Map a module parameter name to its Spec ``layers.{i}.*`` name."""
        try:
            suffix = SPEC_PARAMETER_NAMES[parameter_name]
        except KeyError as err:
            raise KeyError(f"no Spec name for parameter {parameter_name!r}") from err
        return f"layers.{self.layer_idx}.{suffix}"

    def spec_state_dict(self) -> dict[str, torch.Tensor]:
        """Parameters keyed by Spec logical names (``spec/tensor_shapes.md``)."""
        return {
            self.spec_name(name): param.detach()
            for name, param in self.named_parameters()
        }

    def load_spec_state_dict(self, tensors: dict[str, torch.Tensor]) -> None:
        """Copy weights keyed by Spec names into the block (strict, shape-checked)."""
        params = dict(self.named_parameters())
        expected = {self.spec_name(name): name for name in params}
        missing = sorted(set(expected) - set(tensors))
        unexpected = sorted(set(tensors) - set(expected))
        if missing or unexpected:
            raise KeyError(
                f"spec state dict mismatch: missing={missing}, unexpected={unexpected}"
            )
        for spec, name in expected.items():
            src_shape, dst_shape = tuple(tensors[spec].shape), tuple(params[name].shape)
            if src_shape != dst_shape:
                raise ValueError(f"{spec}: shape {src_shape} != {dst_shape}")
        with torch.no_grad():
            for spec, name in expected.items():
                params[name].copy_(tensors[spec])

    def inspect(self) -> dict[str, Any]:
        cfg = self.config
        attn_params = self.attention.parameter_count()
        ffn_params = self.feed_forward.parameter_count()
        norm_params = (
            self.attention_norm.parameter_count() + self.ffn_norm.parameter_count()
        )
        return {
            "layer_idx": self.layer_idx,
            "ordering": "pre-norm",
            "hidden_size": cfg.hidden_size,
            "intermediate_size": cfg.intermediate_size,
            "num_heads": cfg.attention.num_heads,
            "num_kv_heads": cfg.attention.num_kv_heads,
            "head_dim": cfg.attention.head_dim,
            "attention_type": cfg.attention.attention_type,
            "rms_norm_eps": cfg.norm.epsilon,
            "rope": self.rope is not None,
            "parameter_count": self.parameter_count(),
            "memory_bytes": self.memory_bytes(),
            "parameters": {
                "attention": attn_params,
                "feed_forward": ffn_params,
                "norms": norm_params,
            },
            "spec_tensors": {
                self.spec_name(name): list(param.shape)
                for name, param in self.named_parameters()
            },
        }

    def format_inspect(self) -> str:
        info = self.inspect()
        return (
            f"OdysseyDecoderBlock(layer={info['layer_idx']}, "
            f"D={info['hidden_size']}, I={info['intermediate_size']}, "
            f"H={info['num_heads']}, H_kv={info['num_kv_heads']}, "
            f"params={info['parameter_count']:,})"
        )
