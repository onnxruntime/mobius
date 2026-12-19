# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""NandiBERT bidirectional GQA encoder and pretrained masked-language-model head.

Replicates FrontiersMind's NandiForMaskedLM: token IDs and a padding mask
produce per-token vocabulary logits, without a causal mask or KV cache.
"""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import onnx_ir as ir
from onnxscript import OpBuilder, nn

from mobius._configs import ArchitectureConfig
from mobius.components import (
    MLP,
    Embedding,
    Linear,
    RMSNorm,
    apply_rotary_pos_emb,
    create_padding_mask,
    get_activation,
    initialize_rope,
)


@dataclasses.dataclass
class NandiConfig(ArchitectureConfig):
    """Nandi encoder configuration, independent of checkpoint storage dtype."""

    factorized_embedding: bool = True
    embedding_rank: int = 192
    layer_sharing: bool = False
    layer_sharing_repeats: int = 1
    qk_norm: bool = True
    mlm_head: str = "dense"
    mlm_head_act: str = "silu"
    mlm_head_decoder_bias: bool = False

    @classmethod
    def from_transformers(cls, config, parent_config=None) -> NandiConfig:
        if isinstance(config, dict):
            config = SimpleNamespace(**config)
        base = ArchitectureConfig.from_transformers(config, parent_config)
        fields = {field.name: getattr(base, field.name) for field in dataclasses.fields(base)}
        for field in dataclasses.fields(cls):
            if field.name not in fields:
                fields[field.name] = getattr(config, field.name, field.default)
        bias = bool(getattr(config, "attention_bias", False))
        fields.update(attn_qkv_bias=bias, attn_o_bias=bias)
        return cls(**fields)


class _NandiRMSNorm(RMSNorm):
    """Training-compatible normalization: FP32 reduction AND scale multiplication."""

    def forward(self, op: OpBuilder, hidden_states: ir.Value):
        x = op.Cast(hidden_states, to=ir.DataType.FLOAT)
        weight = op.Cast(self.weight, to=ir.DataType.FLOAT)
        normalized = op.RMSNormalization(x, weight, axis=-1, epsilon=self.variance_epsilon)
        return op.CastLike(normalized, hidden_states)


def _scale_bf16_scores(op, scores, scale: float):
    # PyTorch's Python scalar uses FP32 opmath, not a rounded BF16 scalar tensor.
    scaled = op.Mul(op.Cast(scores, to=ir.DataType.FLOAT), scale)
    return op.CastLike(scaled, scores)


class _NandiAttention(nn.Module):
    def __init__(self, config: NandiConfig):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.dtype = config.dtype
        self.q_proj = Linear(
            config.hidden_size, self.num_heads * self.head_dim, bias=config.attn_qkv_bias
        )
        self.k_proj = Linear(
            config.hidden_size, self.num_kv_heads * self.head_dim, bias=config.attn_qkv_bias
        )
        self.v_proj = Linear(
            config.hidden_size, self.num_kv_heads * self.head_dim, bias=config.attn_qkv_bias
        )
        self.o_proj = Linear(
            self.num_heads * self.head_dim, config.hidden_size, bias=config.attn_o_bias
        )
        self.q_norm = (
            _NandiRMSNorm(self.head_dim, config.rms_norm_eps) if config.qk_norm else None
        )
        self.k_norm = (
            _NandiRMSNorm(self.head_dim, config.rms_norm_eps) if config.qk_norm else None
        )

    def forward(self, op, hidden_states, attention_mask, position_embeddings):
        q = self.q_proj(op, hidden_states)
        k = self.k_proj(op, hidden_states)
        v = self.v_proj(op, hidden_states)
        if self.q_norm is not None:
            # Normalize each head before RoPE, not across the projected hidden width.
            q_shape, k_shape = op.Shape(q), op.Shape(k)
            q = self.q_norm(op, op.Reshape(q, [0, 0, self.num_heads, self.head_dim]))
            k = self.k_norm(op, op.Reshape(k, [0, 0, self.num_kv_heads, self.head_dim]))
            q, k = op.Reshape(q, q_shape), op.Reshape(k, k_shape)
        if self.dtype == ir.DataType.BFLOAT16:
            return self.o_proj(
                op, self._bf16_attention(op, q, k, v, attention_mask, position_embeddings)
            )
        q = apply_rotary_pos_emb(op, q, position_embeddings, self.num_heads)
        k = apply_rotary_pos_emb(op, k, position_embeddings, self.num_kv_heads)
        output = op.Attention(
            q,
            k,
            v,
            attention_mask,
            q_num_heads=self.num_heads,
            kv_num_heads=self.num_kv_heads,
            is_causal=0,
            softmax_precision=ir.DataType.FLOAT,
            scale=float(self.head_dim**-0.5),
        )
        return self.o_proj(op, output)  # (B, S, hidden_size)

    def _bf16_attention(self, op, q, k, v, mask, position_embeddings):
        # Preserve eager BF16 rounding at both rotary multiplies and the add.
        cos, sin = (op.Unsqueeze(value, [2]) for value in position_embeddings[:2])
        cos = op.Concat(cos, cos, axis=-1)
        sin = op.Concat(sin, sin, axis=-1)

        def rotate(x, heads):
            x = op.Reshape(x, [0, 0, heads, self.head_dim])  # (B, S, H, D)
            first = op.Slice(x, [0], [self.head_dim // 2], [-1])
            second = op.Slice(x, [self.head_dim // 2], [self.head_dim], [-1])
            rotated = op.Concat(op.Neg(second), first, axis=-1)
            return op.Transpose(
                op.Add(op.Mul(x, cos), op.Mul(rotated, sin)), perm=[0, 2, 1, 3]
            )

        q, k = rotate(q, self.num_heads), rotate(k, self.num_kv_heads)
        v = op.Transpose(
            op.Reshape(v, [0, 0, self.num_kv_heads, self.head_dim]), perm=[0, 2, 1, 3]
        )
        # Repeat consecutive KV heads, matching upstream repeat_kv rather than Tile's order.
        groups = self.num_heads // self.num_kv_heads
        indices = [head for head in range(self.num_kv_heads) for _ in range(groups)]
        k, v = op.Gather(k, indices, axis=1), op.Gather(v, indices, axis=1)
        scores = op.MatMul(q, op.Transpose(k, perm=[0, 1, 3, 2]))
        # Upstream scales the BF16 QK result, not Q and K before their matmul.
        scores = _scale_bf16_scores(op, scores, float(self.head_dim**-0.5))
        bias = op.Where(mask, 0.0, -3.3895313892515355e38)
        scores = op.Add(scores, op.CastLike(bias, scores))
        probabilities = op.CastLike(
            op.Softmax(op.Cast(scores, to=ir.DataType.FLOAT), axis=-1), scores
        )
        output = op.Transpose(op.MatMul(probabilities, v), perm=[0, 2, 1, 3])
        return op.Reshape(output, [0, 0, self.num_heads * self.head_dim])


class _NandiLayer(nn.Module):
    def __init__(self, config: NandiConfig):
        super().__init__()
        self.self_attn = _NandiAttention(config)
        self.mlp = MLP(config)
        self.input_layernorm = _NandiRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = _NandiRMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(self, op, hidden_states, attention_mask, position_embeddings):
        hidden_states = op.Add(
            hidden_states,
            self.self_attn(
                op,
                self.input_layernorm(op, hidden_states),
                attention_mask,
                position_embeddings,
            ),
        )
        return op.Add(
            hidden_states, self.mlp(op, self.post_attention_layernorm(op, hidden_states))
        )


class _NandiEncoder(nn.Module):
    def __init__(self, config: NandiConfig):
        super().__init__()
        self.config = config
        rank = config.embedding_rank if config.factorized_embedding else config.hidden_size
        self.embed_tokens = Embedding(config.vocab_size, rank)
        self.embedding_proj = (
            Linear(rank, config.hidden_size, bias=False)
            if config.factorized_embedding
            else None
        )
        self.layers = nn.ModuleList(
            [_NandiLayer(config) for _ in range(config.num_hidden_layers)]
        )
        self.norm = _NandiRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = initialize_rope(config)

    def forward(self, op, input_ids, attention_mask):
        hidden_states = self.embed_tokens(op, input_ids)
        if self.embedding_proj is not None:
            hidden_states = self.embedding_proj(op, hidden_states)
        seq_len = op.Squeeze(op.Shape(input_ids, start=1, end=2), [0])
        position_ids = op.Unsqueeze(op.Range(0, seq_len, 1), [0])
        # ONNX RoPE requires a cache row for each batch item; HF broadcasts one row.
        position_ids = op.Expand(position_ids, op.Shape(input_ids))
        position_embeddings = self.rotary_emb(op, position_ids)
        mask = create_padding_mask(op, input_ids, attention_mask)
        repeats = self.config.layer_sharing_repeats if self.config.layer_sharing else 1
        for layer in self.layers:
            for _ in range(repeats):
                hidden_states = layer(op, hidden_states, mask, position_embeddings)
        return self.norm(op, hidden_states)


class _NandiPredictionHead(nn.Module):
    def __init__(self, config: NandiConfig):
        super().__init__()
        self.dense = Linear(config.hidden_size, config.hidden_size, bias=False)
        self.act = get_activation(config.mlm_head_act)
        self.norm = _NandiRMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(self, op, hidden_states):
        return self.norm(op, self.act(op, self.dense(op, hidden_states)))


class NandiForMaskedLM(nn.Module):
    """NandiBERT multilingual masked LM with factorized embeddings and bidirectional GQA.

    Mirrors the pinned HuggingFace NandiForMaskedLM, including per-head QK RMSNorm,
    RoPE, consecutive shared-layer repeats, and dense or tied-factorized MLM heads.
    """

    default_task = "fill-mask"
    category = "encoder"
    config_class = NandiConfig

    def __init__(self, config: NandiConfig):
        super().__init__()
        if config.mlm_head not in {"dense", "tied_factorized"}:
            raise ValueError(
                f"Nandi mlm_head={config.mlm_head!r} is unsupported; "
                "use 'dense' or 'tied_factorized'."
            )
        if config.layer_sharing_repeats < 1:
            raise ValueError("Nandi layer_sharing_repeats must be at least 1.")
        if config.factorized_embedding and config.embedding_rank < 1:
            raise ValueError("Nandi factorized embeddings require embedding_rank >= 1.")
        if config.rope_type != "default":
            raise ValueError("Nandi export currently requires rope_type='default'.")
        self.config = config
        self.model = _NandiEncoder(config)
        self.head = _NandiPredictionHead(config) if config.mlm_head == "dense" else None
        factorized_head = config.mlm_head == "tied_factorized" and config.factorized_embedding
        self.lm_head_proj = (
            Linear(config.hidden_size, config.embedding_rank, bias=False)
            if factorized_head
            else None
        )
        width = config.embedding_rank if factorized_head else config.hidden_size
        self.lm_head = Linear(
            width,
            config.vocab_size,
            bias=config.mlm_head == "dense" and config.mlm_head_decoder_bias,
        )

    def forward(self, op, input_ids, attention_mask, token_type_ids=None):
        hidden_states = self.model(op, input_ids, attention_mask)
        if self.head is not None:
            hidden_states = self.head(op, hidden_states)
        if self.lm_head_proj is not None:
            hidden_states = self.lm_head_proj(op, hidden_states)
        return self.lm_head(op, hidden_states)  # (B, S, vocab_size)

    def preprocess_weights(self, state_dict):
        weights = dict(state_dict)
        if self.config.tie_word_embeddings and "lm_head.weight" not in weights:
            weights["lm_head.weight"] = weights["model.embed_tokens.weight"]
        return weights
