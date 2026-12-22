# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

from __future__ import annotations

import copy

import numpy as np
import onnx_ir as ir
from onnxscript import OpBuilder, nn

from mobius._configs import ArchitectureConfig
from mobius.components import (
    MLP,
    Attention,
    RMSNorm,
    create_attention_bias,
    create_decoder_layer,
    initialize_rope,
)
from mobius.models.base import (
    CausalLMModel,
    embedding_for_config,
    linear_class_for_config,
)


class _WeightFreeLayerNorm(nn.Module):
    """LayerNorm without learnable parameters (OLMo-style).

    Uses constant scale=1 and bias=0, matching HF OlmoLayerNorm which
    applies F.layer_norm with no weight/bias and eps=1e-5.
    """

    def __init__(self, hidden_size: int, eps: float = 1e-5):
        super().__init__()
        self.scale = nn.Parameter(
            [hidden_size], data=ir.tensor(np.ones(hidden_size, dtype=np.float32))
        )
        self.bias = nn.Parameter(
            [hidden_size], data=ir.tensor(np.zeros(hidden_size, dtype=np.float32))
        )
        self.eps = eps

    def forward(self, op: OpBuilder, hidden_states: ir.Value):
        return op.LayerNormalization(
            hidden_states, self.scale, self.bias, epsilon=self.eps, axis=-1
        )


class _OlmoDecoderLayer(nn.Module):
    """OLMo decoder layer with weight-free LayerNorm."""

    def __init__(self, config: ArchitectureConfig, linear_class=None):
        super().__init__()
        self.self_attn = Attention(config, linear_class=linear_class)
        self.mlp = MLP(config, linear_class=linear_class)
        self.input_layernorm = _WeightFreeLayerNorm(config.hidden_size)
        self.post_attention_layernorm = _WeightFreeLayerNorm(config.hidden_size)

    def forward(
        self,
        op: OpBuilder,
        hidden_states: ir.Value,
        attention_bias: ir.Value,
        position_embeddings: tuple,
        past_key_value: tuple | None,
    ):
        residual = hidden_states
        hidden_states = self.input_layernorm(op, hidden_states)

        attn_output, present_key_value = self.self_attn(
            op,
            hidden_states=hidden_states,
            attention_bias=attention_bias,
            position_embeddings=position_embeddings,
            past_key_value=past_key_value,
        )
        hidden_states = op.Add(residual, attn_output)

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(op, hidden_states)
        hidden_states = self.mlp(op, hidden_states)
        hidden_states = op.Add(residual, hidden_states)

        return hidden_states, present_key_value


class _OlmoTextModel(nn.Module):
    """OLMo text model with weight-free LayerNorm."""

    def __init__(self, config: ArchitectureConfig):
        super().__init__()
        self._dtype = config.dtype
        linear_class = linear_class_for_config(config)
        self.embed_tokens = embedding_for_config(config)
        self.layers = nn.ModuleList(
            [
                _OlmoDecoderLayer(config, linear_class=linear_class)
                for _ in range(config.num_hidden_layers)
            ]
        )
        self.norm = _WeightFreeLayerNorm(config.hidden_size)
        self.rotary_emb = initialize_rope(config)

    def forward(
        self,
        op: OpBuilder,
        input_ids: ir.Value,
        attention_mask: ir.Value,
        position_ids: ir.Value,
        past_key_values: list | None = None,
        inputs_embeds: ir.Value | None = None,
    ):
        if inputs_embeds is not None:
            hidden_states = inputs_embeds
        else:
            hidden_states = self.embed_tokens(op, input_ids)
        position_embeddings = self.rotary_emb(op, position_ids)

        attention_bias = create_attention_bias(
            op,
            input_ids=input_ids,
            attention_mask=attention_mask,
            dtype=self._dtype,
        )

        present_key_values = []
        past_kvs = past_key_values or [None] * len(self.layers)
        for layer, past_kv in zip(self.layers, past_kvs):
            hidden_states, present_kv = layer(
                op,
                hidden_states=hidden_states,
                attention_bias=attention_bias,
                position_embeddings=position_embeddings,
                past_key_value=past_kv,
            )
            present_key_values.append(present_kv)

        hidden_states = self.norm(op, hidden_states)
        return hidden_states, present_key_values


class OLMoCausalLMModel(CausalLMModel):
    """OLMo model with weight-free LayerNorm (not RMSNorm).

    OLMo-1B uses LayerNorm without learnable weight/bias and eps=1e-5,
    unlike Llama which uses RMSNorm with learnable weight.
    """

    def __init__(self, config: ArchitectureConfig):
        super().__init__(config)
        self._replace_text_model(_OlmoTextModel(config))


class _PostNormTextModel(nn.Module):
    """Text model with post-norm decoder layers (OLMo-2/OLMo-3 style).

    OLMo-3 interleaves sliding-window and full-attention layers
    (``config.layer_types``). As in HF ``Olmo3Model``, sliding-window layers
    use a sliding-window causal mask and plain (``"default"``) RoPE; only the
    full-attention layers use the configured RoPE scaling (YaRN for the
    long-context OLMo-3 checkpoints).
    """

    def __init__(self, config: ArchitectureConfig):
        super().__init__()
        self._dtype = config.dtype
        linear_class = linear_class_for_config(config)
        self.embed_tokens = embedding_for_config(config)
        self.layers = nn.ModuleList(
            [
                create_decoder_layer(config, post_norm=True, linear_class=linear_class)
                for _ in range(config.num_hidden_layers)
            ]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = initialize_rope(config)

        layer_types = config.layer_types or ["full_attention"] * config.num_hidden_layers
        self.layer_types = list(layer_types)
        self.sliding_window = config.sliding_window
        self.rotary_emb_local = None
        if "sliding_attention" in self.layer_types:
            local_config = copy.deepcopy(config)
            local_config.rope_theta = config.rope_local_base_freq or config.rope_theta
            local_config.rope_type = "default"
            local_config.rope_scaling = None
            self.rotary_emb_local = initialize_rope(local_config)

    def forward(
        self,
        op: OpBuilder,
        input_ids: ir.Value,
        attention_mask: ir.Value,
        position_ids: ir.Value,
        past_key_values: list | None = None,
        inputs_embeds: ir.Value | None = None,
    ):
        if inputs_embeds is not None:
            hidden_states = inputs_embeds
        else:
            hidden_states = self.embed_tokens(op, input_ids)
        position_embeddings = {"full_attention": self.rotary_emb(op, position_ids)}
        attention_bias = {
            "full_attention": create_attention_bias(
                op,
                input_ids=input_ids,
                attention_mask=attention_mask,
                dtype=self._dtype,
            )
        }
        if self.rotary_emb_local is not None:
            position_embeddings["sliding_attention"] = self.rotary_emb_local(op, position_ids)
            attention_bias["sliding_attention"] = create_attention_bias(
                op,
                input_ids=input_ids,
                attention_mask=attention_mask,
                sliding_window=self.sliding_window,
                dtype=self._dtype,
            )

        present_key_values = []
        past_kvs = past_key_values or [None] * len(self.layers)
        for layer, layer_type, past_kv in zip(self.layers, self.layer_types, past_kvs):
            hidden_states, present_kv = layer(
                op,
                hidden_states=hidden_states,
                attention_bias=attention_bias[layer_type],
                position_embeddings=position_embeddings[layer_type],
                past_key_value=past_kv,
            )
            present_key_values.append(present_kv)

        hidden_states = self.norm(op, hidden_states)
        return hidden_states, present_key_values


class OLMo2CausalLMModel(CausalLMModel):
    """OLMo-2/OLMo-3 model with post-norm decoder layers and QK normalization."""

    def __init__(self, config: ArchitectureConfig):
        super().__init__(config)
        self._replace_text_model(_PostNormTextModel(config))
