"""Complete decoder-only language model and functional KV cache."""

from __future__ import annotations

from dataclasses import replace

import torch
from torch import nn

from model.config import ModelConfig
from model.decoder_block import OdysseyDecoderBlock
from model.embeddings import OdysseyEmbedding
from model.rmsnorm import OdysseyRMSNorm
from model.rope import OdysseyRoPE

KVPair = tuple[torch.Tensor, torch.Tensor]
KVCache = tuple[KVPair, ...]


class OdysseyModel(nn.Module):
    """Decoder language model; caches use (batch, KV heads, sequence, head dim).

    Pass ``use_cache=True`` to return ``(logits, cache)``. Feed that cache back
    as ``past_key_values`` for chunked prefill or decode. Cache tensors retain
    the projections' float32 compute dtype, device and autograd graph; callers own
    their lifetime.
    """

    def __init__(self, config: ModelConfig, *, weight_tying: bool = False) -> None:
        super().__init__()
        if config.num_layers < 1 or config.context_length < 1:
            raise ValueError("num_layers and context_length must be positive")
        self.config = config
        self.weight_tying = weight_tying
        embedding_config = replace(
            config.embedding,
            vocab_size=config.vocab_size,
            hidden_size=config.hidden_size,
        )
        self.tok_embeddings = OdysseyEmbedding(embedding_config)
        rope = OdysseyRoPE(config.rope)
        self.layers = nn.ModuleList(
            OdysseyDecoderBlock(config, layer_idx=i, rope=rope)
            for i in range(config.num_layers)
        )
        self.norm = OdysseyRMSNorm(config.norm)
        self.output = nn.Linear(
            config.hidden_size,
            config.vocab_size,
            bias=False,
            device=embedding_config.torch_device,
            dtype=embedding_config.torch_dtype,
        )
        if weight_tying:
            self.output.weight = self.tok_embeddings.embedding.weight

    def _cache_length(self, cache: KVCache | None, batch: int) -> int:
        if cache is None:
            return 0
        if len(cache) != len(self.layers):
            raise ValueError("cache must contain one key/value pair per layer")
        length: int | None = None
        for pair in cache:
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise ValueError("cache entries must be key/value pairs")
            k, v = pair
            if not isinstance(k, torch.Tensor) or not isinstance(v, torch.Tensor):
                raise ValueError("cache entries must contain tensors")
            if k.ndim != 4 or k.shape != v.shape:
                raise ValueError(
                    "cache keys and values must have matching rank-4 shapes"
                )
            if (k.shape[0], k.shape[1], k.shape[3]) != (
                batch,
                self.config.num_kv_heads,
                self.config.head_dim,
            ):
                raise ValueError("cache shape does not match model or batch")
            if k.device != self.output.weight.device or v.device != k.device:
                raise ValueError("cache device does not match model")
            if k.dtype != torch.float32 or v.dtype != k.dtype:
                raise ValueError("cache dtype must match float32 projection output")
            if length is not None and length != k.shape[2]:
                raise ValueError("cache layers must have the same sequence length")
            length = k.shape[2]
        return length or 0

    def forward(
        self,
        token_ids: torch.Tensor,
        *,
        past_key_values: KVCache | None = None,
        use_cache: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, KVCache]:
        self.tok_embeddings.validate_input(token_ids)
        if token_ids.shape[0] == 0 or token_ids.shape[1] == 0:
            raise ValueError("batch and sequence must be nonempty")
        if past_key_values is not None and not use_cache:
            raise ValueError("past_key_values requires use_cache=True")
        offset = self._cache_length(past_key_values, token_ids.shape[0])
        if offset + token_ids.shape[1] > self.config.context_length:
            raise ValueError("context length exceeded")
        hidden = self.tok_embeddings(token_ids)
        presents: list[KVPair] = []
        for i, layer in enumerate(self.layers):
            result = layer(
                hidden,
                position_offset=offset,
                past_key_value=None if past_key_values is None else past_key_values[i],
                use_cache=use_cache,
            )
            if use_cache:
                assert isinstance(result, tuple)
                hidden, present = result
                presents.append(present)
            else:
                assert isinstance(result, torch.Tensor)
                hidden = result
        logits = self.output(self.norm(hidden))
        return (logits, tuple(presents)) if use_cache else logits

    def spec_state_dict(self) -> dict[str, torch.Tensor]:
        tensors = {
            "tok_embeddings.weight": self.tok_embeddings.weight.detach(),
            "norm.weight": self.norm.weight.detach(),
        }
        if not self.weight_tying:
            tensors["output.weight"] = self.output.weight.detach()
        for layer in self.layers:
            assert isinstance(layer, OdysseyDecoderBlock)
            tensors.update(layer.spec_state_dict())
        return tensors
