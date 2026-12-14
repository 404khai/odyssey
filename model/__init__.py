"""Model package — decoder-only transformer components.

Phase 3–6: embeddings, RoPE, RMSNorm, SwiGLU. Phase 7: GQA attention.
Phase 8: pre-norm decoder block.
"""

from model.attention import OdysseyAttention, OdysseyMultiHeadAttention
from model.config import (
    AttentionConfig,
    EmbeddingConfig,
    FeedForwardConfig,
    ModelConfig,
    NormConfig,
    RopeConfig,
    load_attention_config,
    load_embedding_config,
    load_feed_forward_config,
    load_model_config,
    load_norm_config,
    load_rope_config,
)
from model.decoder_block import (
    SPEC_PARAMETER_NAMES,
    DecoderBlockTrace,
    OdysseyDecoderBlock,
)
from model.embeddings import EmbeddingInspection, OdysseyEmbedding
from model.feedforward import OdysseyFeedForward, build_feed_forward
from model.gqa import OdysseyGQA
from model.initialization import describe_strategy, initialize_embedding
from model.model import KVCache, OdysseyModel
from model.residual import describe_residual_flow, pre_norm_residual, residual_add
from model.rmsnorm import OdysseyRMSNorm
from model.rope import OdysseyRoPE
from model.sampling import sample
from model.swiglu import OdysseySwiGLU

__all__ = [
    "AttentionConfig",
    "DecoderBlockTrace",
    "EmbeddingConfig",
    "EmbeddingInspection",
    "FeedForwardConfig",
    "KVCache",
    "ModelConfig",
    "NormConfig",
    "OdysseyAttention",
    "OdysseyDecoderBlock",
    "OdysseyEmbedding",
    "OdysseyFeedForward",
    "OdysseyGQA",
    "OdysseyMultiHeadAttention",
    "OdysseyModel",
    "OdysseyRMSNorm",
    "OdysseyRoPE",
    "OdysseySwiGLU",
    "RopeConfig",
    "SPEC_PARAMETER_NAMES",
    "build_feed_forward",
    "describe_residual_flow",
    "describe_strategy",
    "initialize_embedding",
    "load_attention_config",
    "load_embedding_config",
    "load_feed_forward_config",
    "load_model_config",
    "load_norm_config",
    "load_rope_config",
    "pre_norm_residual",
    "residual_add",
    "sample",
]
