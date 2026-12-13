# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Released Inferact K3.1 DSpark: causal windowed Qwen3 draft plus Markov heads.

Target context is injected into every layer; proposed slots never become
committed context. Target verification must replay accepted tokens from the
pre-verification heterogeneous target state, not slice its recurrent state.
"""

from __future__ import annotations

import dataclasses
import types

import onnx_ir as ir
from onnxscript import nn

from mobius._configs import ArchitectureConfig, DFlashConfig
from mobius._configs._base import _shallow_fields
from mobius.components import Embedding, Linear, RMSNorm, initialize_rope
from mobius.components._attention import _apply_attention
from mobius.components._dflash import DFlashAttention, DFlashDecoderLayer
from mobius.components._rotary_embedding import apply_rotary_pos_emb


@dataclasses.dataclass
class KimiK31DSparkConfig(DFlashConfig):
    dtype: ir.DataType = ir.DataType.BFLOAT16
    markov_rank: int = 512

    @classmethod
    def from_transformers(cls, config, parent_config=None):
        del parent_config
        from mobius.integrations.compressed_tensors._loader import _normalize_config_value

        raw_layer = _normalize_config_value(config.transformer_layer_config)
        if not isinstance(raw_layer, dict):
            raise TypeError("DSpark transformer_layer_config must be an object")
        layer = types.SimpleNamespace(**raw_layer)
        if (
            config.markov_head_type != "vanilla"
            or not config.confidence_head_with_markov
            or not config.enable_confidence_head
            or not config.sample_from_anchor
            or config.sliding_window_non_causal
            or not config.full_attention_causal
            or layer.model_type != "qwen3"
            or set(layer.layer_types) != {"sliding_attention"}
            or layer.hidden_act != "silu"
            or layer.attention_bias
        ):
            raise ValueError(
                "Expected the released Kimi K3.1 causal/windowed vanilla DSpark contract"
            )
        base = ArchitectureConfig.from_transformers(layer)
        fields = _shallow_fields(base)
        fields.update(
            model_type="DSparkDraftModel",
            dtype=ir.DataType.BFLOAT16,
            target_layer_ids=list(config.aux_hidden_state_layer_ids),
            block_size=int(config.block_size),
            mask_token_id=int(config.mask_token_id),
            markov_rank=int(config.markov_rank),
            draft_vocab_size=int(config.draft_vocab_size),
        )
        return cls(**fields)


class _Attention(DFlashAttention):
    def forward(
        self,
        op,
        hidden_states,
        target_hidden,
        q_position_embeddings,
        k_position_embeddings,
        past_key_value=None,
        *,
        attention_bias=None,
    ):
        if past_key_value is None or attention_bias is None:
            raise ValueError(
                "DSpark requires explicit committed-context state and window mask"
            )
        q = op.Reshape(self.q_proj(op, hidden_states), [0, 0, -1, self.head_dim])
        q = op.Reshape(self.q_norm(op, q), [0, 0, -1])
        q = apply_rotary_pos_emb(
            op,
            q,
            q_position_embeddings,
            num_heads=self.num_attention_heads,
            rotary_embedding_dim=self.rotary_embedding_dim,
            interleaved=self._rope_interleave,
        )
        k = op.Concat(self.k_proj(op, target_hidden), self.k_proj(op, hidden_states), axis=1)
        v = op.Concat(self.v_proj(op, target_hidden), self.v_proj(op, hidden_states), axis=1)
        k = op.Reshape(self.k_norm(op, op.Reshape(k, [0, 0, -1, self.head_dim])), [0, 0, -1])
        k = apply_rotary_pos_emb(
            op,
            k,
            k_position_embeddings,
            num_heads=self.num_key_value_heads,
            rotary_embedding_dim=self.rotary_embedding_dim,
            interleaved=self._rope_interleave,
        )
        output, key, value = _apply_attention(
            op,
            q,
            k,
            v,
            attn_mask=attention_bias,
            past_key=past_key_value[0],
            past_value=past_key_value[1],
            num_attention_heads=self.num_attention_heads,
            num_key_value_heads=self.num_key_value_heads,
            scale=self.scaling,
            is_causal=0,
        )
        length = op.Add(
            op.Shape(past_key_value[0], start=2, end=3),
            op.Shape(target_hidden, start=1, end=2),
        )
        # Noise writes are scratch, not reusable context for the next proposal.
        return self.o_proj(op, output), (
            op.Slice(key, [0], length, [2]),
            op.Slice(value, [0], length, [2]),
        )


class _Layer(DFlashDecoderLayer):
    def __init__(self, config):
        super().__init__(config)
        self.self_attn = _Attention(config)

    def forward(
        self,
        op,
        hidden_states,
        target_hidden,
        q_position_embeddings,
        k_position_embeddings,
        past_key_value=None,
        *,
        attention_bias=None,
    ):
        hidden, context = hidden_states, target_hidden
        value, state = self.self_attn(
            op,
            self.input_layernorm(op, hidden),
            context,
            q_position_embeddings,
            k_position_embeddings,
            past_key_value,
            attention_bias=attention_bias,
        )
        hidden = op.Add(hidden, value)
        return op.Add(hidden, self.mlp(op, self.post_attention_layernorm(op, hidden))), state


class _Markov(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.markov_w1 = Embedding(config.vocab_size, config.markov_rank)
        self.markov_w2 = Linear(config.markov_rank, config.vocab_size, bias=False)

    def forward(self, op, previous):
        latent = self.markov_w1(op, previous)
        return self.markov_w2(op, latent), latent


class _Confidence(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.proj = Linear(config.hidden_size + config.markov_rank, 1, bias=True)
        self.proj.weight._keep_float32 = True  # type: ignore[attr-defined]
        assert self.proj.bias is not None
        self.proj.bias._keep_float32 = True  # type: ignore[attr-defined]

    def forward(self, op, hidden, latent):
        features = op.Cast(
            op.Concat(hidden, op.CastLike(latent, hidden), axis=-1), to=ir.DataType.FLOAT
        )
        return op.Squeeze(op.Sigmoid(self.proj(op, features)), [-1])


class KimiK31DSparkModel(nn.Module):
    config_class = KimiK31DSparkConfig
    default_task = "kimi-k31-dspark"
    category = "Text Generation"

    def __init__(self, config):
        super().__init__()
        self.config = config
        if config.dtype not in {ir.DataType.FLOAT, ir.DataType.BFLOAT16}:
            raise ValueError("Kimi K3.1 DSpark supports only float32 and bfloat16")
        if (
            not config.target_layer_ids
            or config.block_size <= 0
            or config.markov_rank <= 0
            or not config.sliding_window
            or config.draft_vocab_size != config.vocab_size
        ):
            raise ValueError(
                "DSpark requires target captures, positive window/block/rank and shared vocabulary"
            )
        self.fc = Linear(
            len(config.target_layer_ids) * config.hidden_size, config.hidden_size, bias=False
        )
        self.hidden_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = initialize_rope(config)
        self.layers = nn.ModuleList([_Layer(config) for _ in range(config.num_hidden_layers)])
        self.markov_head = _Markov(config)
        self.confidence_head = _Confidence(config)

    def forward(
        self,
        op,
        noise,
        context,
        context_positions,
        query_positions,
        past_positions,
        context_mask,
        states,
    ):
        context = self.hidden_norm(op, self.fc(op, context))
        new_positions = op.Concat(context_positions, query_positions, axis=1)
        committed_positions = op.Concat(past_positions, context_positions, axis=1)
        keys = op.Concat(committed_positions, query_positions, axis=1)
        distance = op.Sub(op.Unsqueeze(query_positions, [-1]), op.Unsqueeze(keys, [1]))
        allowed = op.And(
            op.GreaterOrEqual(distance, 0), op.Less(distance, self.config.sliding_window)
        )
        valid = op.Concat(
            op.Cast(context_mask, to=ir.DataType.BOOL),
            op.CastLike(op.Expand(True, op.Shape(query_positions)), allowed),
            axis=1,
        )
        allowed = op.And(allowed, op.Unsqueeze(valid, [1]))
        bias = op.Unsqueeze(op.Cast(allowed, to=ir.DataType.BOOL), [1])
        rotary = self.rotary_emb
        if rotary is None:
            raise ValueError("Released DSpark requires Qwen3 rotary embeddings")
        q_rope, k_rope = rotary(op, query_positions), rotary(op, new_positions)
        hidden, present = noise, []
        for layer, past in zip(self.layers, states, strict=True):
            hidden, state = layer(
                op, hidden, context, q_rope, k_rope, past, attention_bias=bias
            )
            present.append(state)
        return self.norm(op, hidden), committed_positions, present
