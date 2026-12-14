# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Olmicro hybrid decoder: token IDs and hybrid states to logits and updated states."""

from __future__ import annotations

import onnx_ir as ir
import torch
from onnxscript import OpBuilder, nn

from mobius._configs._olmicro import OlmicroConfig
from mobius.components import (
    MLP,
    Attention,
    GatedDeltaNet,
    Linear,
    RMSNorm,
    create_attention_bias,
)
from mobius.models.base import CausalLMModel, embedding_for_config


class _OlmicroRMSNorm(RMSNorm):
    """Apply the learned scale before rounding the normalized activation."""

    def forward(self, op: OpBuilder, hidden_states: ir.Value):
        normalized = op.RMSNormalization(
            op.Cast(hidden_states, to=ir.DataType.FLOAT),
            op.Cast(self.weight, to=ir.DataType.FLOAT),
            epsilon=self.variance_epsilon,
            axis=-1,
        )
        return op.CastLike(normalized, hidden_states)


class _OlmicroGatedNorm(RMSNorm):
    def forward(self, op: OpBuilder, hidden_states: ir.Value, gate: ir.Value):
        # Upstream rounds the unscaled normalized activation before gamma.
        x = op.Cast(hidden_states, to=ir.DataType.FLOAT)
        variance = op.ReduceMean(op.Mul(x, x), [-1], keepdims=1)
        normalized = op.Mul(x, op.Reciprocal(op.Sqrt(op.Add(variance, self.variance_epsilon))))
        normalized = op.CastLike(normalized, hidden_states)
        normalized = op.Mul(self.weight, normalized)
        gated = op.Mul(
            op.Cast(normalized, to=ir.DataType.FLOAT),
            op.Swish(op.Cast(gate, to=ir.DataType.FLOAT)),
        )
        return op.CastLike(gated, hidden_states)


class _OlmicroDeltaNet(GatedDeltaNet):
    def __init__(self, config: OlmicroConfig):
        super().__init__(config)
        self._qk_l2norm_eps = 1e-6
        self._allow_negative = config.linear_allow_neg_eigval
        self.norm = _OlmicroGatedNorm(self.head_v_dim, eps=1e-5)

    def _update_strength(self, op: OpBuilder, projected: ir.Value) -> ir.Value:
        beta = super()._update_strength(op, projected)
        return op.Mul(beta, op.CastLike(2.0, beta)) if self._allow_negative else beta


class _OlmicroAttention(Attention):
    def __init__(self, config: OlmicroConfig):
        super().__init__(config, rms_norm_class=_OlmicroRMSNorm)
        self._gated = config.use_attention_gate
        if self._gated:
            self.attn_gate = Linear(
                config.hidden_size, config.num_attention_heads * config.head_dim, bias=False
            )

    def forward(
        self,
        op: OpBuilder,
        hidden_states: ir.Value,
        attention_bias: ir.Value,
        past_key_value: tuple | None,
    ):
        gate = None
        if self._gated:
            projected = self.attn_gate(op, hidden_states)
            gate = op.CastLike(op.Sigmoid(op.Cast(projected, to=ir.DataType.FLOAT)), projected)
        return super().forward(
            op, hidden_states, attention_bias, past_key_value=past_key_value, output_gate=gate
        )


class _OlmicroLayer(nn.Module):
    def __init__(self, config: OlmicroConfig, index: int):
        super().__init__()
        self.layer_type = config.layer_types[index]
        if self.layer_type == "linear_attention":
            self.linear_attn = _OlmicroDeltaNet(config)
        else:
            self.self_attn = _OlmicroAttention(config)
        self.mlp = MLP(config)
        self.input_layernorm = _OlmicroRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = _OlmicroRMSNorm(
            config.hidden_size, config.rms_norm_eps
        )
        self.ffn_layernorm = _OlmicroRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_feedforward_layernorm = _OlmicroRMSNorm(
            config.hidden_size, config.rms_norm_eps
        )

    def forward(self, op, hidden_states, attention_bias, token_mask, past_key_value):
        residual = hidden_states
        hidden_states = self.input_layernorm(op, hidden_states)
        if self.layer_type == "linear_attention":
            # Mask only current tokens; the attention mask also includes cached history.
            hidden_states = op.Mul(hidden_states, op.CastLike(token_mask, hidden_states))
            conv_state, recurrent_state = past_key_value or (None, None)
            hidden_states, conv_state, recurrent_state = self.linear_attn(
                op, hidden_states, conv_state, recurrent_state
            )
            present = (conv_state, recurrent_state)
        else:
            hidden_states, present = self.self_attn(
                op, hidden_states, attention_bias, past_key_value
            )
        hidden_states = op.Add(residual, self.post_attention_layernorm(op, hidden_states))
        residual = hidden_states
        hidden_states = self.mlp(op, self.ffn_layernorm(op, hidden_states))
        return op.Add(residual, self.post_feedforward_layernorm(op, hidden_states)), present


class _OlmicroTextModel(nn.Module):
    def __init__(self, config: OlmicroConfig):
        super().__init__()
        self.config = config
        self.embed_tokens = embedding_for_config(config)
        self.embed_norm = _OlmicroRMSNorm(config.hidden_size, config.embedding_norm_eps)
        self.layers = nn.ModuleList(
            [_OlmicroLayer(config, i) for i in range(config.num_hidden_layers)]
        )
        self.norm = _OlmicroRMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(
        self,
        op,
        input_ids,
        attention_mask,
        position_ids,
        past_key_values=None,
        inputs_embeds=None,
    ):
        hidden_states = (
            self.embed_tokens(op, input_ids) if inputs_embeds is None else inputs_embeds
        )
        hidden_states = self.embed_norm(
            op, op.Mul(hidden_states, op.CastLike(self.config.embed_scale, hidden_states))
        )
        attention_bias = create_attention_bias(
            op, input_ids=hidden_states, attention_mask=attention_mask, dtype=self.config.dtype
        )
        sequence_length = op.Shape(hidden_states, start=1, end=2)
        token_mask = op.Unsqueeze(
            op.Slice(attention_mask, op.Neg(sequence_length), [9223372036854775807], [1]),
            [2],
        )  # (B, current_sequence, 1)
        # Upstream masks linear inputs only in multi-row, multi-token prefill.
        # Cached chunks and singleton batches deliberately bypass this masking.
        mask_length = op.Shape(attention_mask, start=1, end=2)
        mask_prefill = op.And(
            op.Greater(op.Shape(hidden_states, start=0, end=1), [1]),
            op.And(
                op.Greater(mask_length, [1]),
                op.Equal(mask_length, sequence_length),
            ),
        )
        token_mask = op.Where(mask_prefill, token_mask, op.CastLike(1, token_mask))
        presents = []
        for layer, past in zip(self.layers, past_key_values or [None] * len(self.layers)):
            hidden_states, present = layer(op, hidden_states, attention_bias, token_mask, past)
            presents.append(present)
        return self.norm(op, hidden_states), presents


class OlmicroCausalLMModel(CausalLMModel):
    """AllenAI Olmicro causal LM matching HuggingFace OlmicroForCausalLM.

    Combines peri-norm Gated DeltaNet layers with gated NoPE full attention.
    Recurrent accumulators stay in FP32 while BF16 projections remain BF16.
    """

    default_task = "hybrid-text-generation"
    config_class = OlmicroConfig

    def __init__(self, config: OlmicroConfig):
        super().__init__(config)
        self._replace_text_model(_OlmicroTextModel(config))

    def preprocess_weights(self, state_dict: dict[str, torch.Tensor]):
        # Independent depthwise convolutions are exactly a grouped concatenation.
        # The 275M checkpoint is ~551 MB; this bounded eager transform adds <100 MB.
        weights = dict(state_dict)
        for i, kind in enumerate(self.config.layer_types):
            if kind != "linear_attention":
                continue
            prefix = f"model.layers.{i}.linear_attn."
            for target, sources in (
                ("in_proj_qkv.weight", ("q_proj.weight", "k_proj.weight", "v_proj.weight")),
                ("conv1d.weight", ("q_conv1d.weight", "k_conv1d.weight", "v_conv1d.weight")),
            ):
                names = [prefix + source for source in sources]
                if all(name in weights for name in names):
                    weights[prefix + target] = torch.cat([weights.pop(n) for n in names])
            for source, target in (
                ("a_proj.weight", "in_proj_a.weight"),
                ("b_proj.weight", "in_proj_b.weight"),
                ("g_proj.weight", "in_proj_z.weight"),
                ("o_proj.weight", "out_proj.weight"),
                ("o_norm.weight", "norm.weight"),
            ):
                name = prefix + source
                if name in weights:
                    weights[prefix + target] = weights.pop(name)
        return super().preprocess_weights(weights)
