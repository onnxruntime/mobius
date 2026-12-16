# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""JetMoE causal language model with Mixture-of-Attention (MoA).

JetMoE uses expert-routed Q and O projections with shared KV, called
Mixture-of-Attention (MoA). Each of the top_k expert slots produces a
separate Q using the selected expert's projection,
then runs standard GQA attention, and applies the O projection from the same
selected expert scaled by the routing gate.

The MLP block is a standard MoE FFN (TopKGate + per-expert SiLU MLPs)
with an additive output bias.

HuggingFace reference: ``JetMoeForCausalLM``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from onnxscript import OpBuilder, nn

from mobius._configs import ArchitectureConfig
from mobius._moe_policy import require_grouped_moe
from mobius.components import (
    Embedding,
    Linear,
    MoELayer,
    RMSNorm,
    apply_rotary_pos_emb,
    create_attention_bias,
    grouped_linear,
    initialize_rope,
    mix_expert_slots,
)
from mobius.components._attention import _apply_attention
from mobius.models.base import CausalLMModel

if TYPE_CHECKING:
    import onnx_ir as ir


class _JetMoARouter(nn.Module):
    """Top-k routing gate for Mixture-of-Attention.

    Computes routing logits via a weight matrix, selects top-k experts,
    and normalizes weights with softmax.

    Attribute ``weight`` maps to HF ``self_attention.experts.router.layer.weight``
    after preprocess_weights renames it to ``self_attn.router.weight``.
    """

    def __init__(self, hidden_size: int, num_experts: int, top_k: int):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.weight = nn.Parameter([num_experts, hidden_size])

    def forward(self, op: OpBuilder, hidden_states: ir.Value):
        # routing logits: [bsz, seq, n_experts]
        weight_t = op.Transpose(self.weight, perm=[1, 0])
        logits = op.MatMul(hidden_states, weight_t)
        k = op.Constant(value_ints=[self.top_k])
        top_k_logits, selected_experts = op.TopK(logits, k, axis=-1, _outputs=2)
        # routing_weights [bsz, seq, top_k], selected_experts [bsz, seq, top_k] (int64)
        routing_weights = op.Softmax(top_k_logits, axis=-1)
        return routing_weights, selected_experts


class _JetMoeAttention(nn.Module):
    """Mixture-of-Attention (MoA) module for JetMoE.

    Selects top_k experts for Q and O projections; K and V are shared
    (no routing). Each expert slot produces a separate Q using its
    selected expert's input_linear weight, runs GQA attention, then
    accumulates the O projection of the selected expert weighted by
    the routing gate.

    Args:
        config: Architecture configuration. ``num_attention_heads`` must
            equal ``num_experts_per_tok * num_key_value_heads``.
    """

    def __init__(self, config: ArchitectureConfig):
        super().__init__()
        assert config.num_local_experts is not None
        assert config.num_experts_per_tok is not None

        self.hidden_size = config.hidden_size
        self.head_dim = config.head_dim
        self.num_kv_heads = config.num_key_value_heads
        self.top_k = config.num_experts_per_tok
        self.num_experts = config.num_local_experts
        # num_q_heads = top_k * num_kv_heads (all Q heads across all slots)
        self.num_q_heads = config.num_attention_heads
        # q_size is the Q/K/V projection size per-expert = num_kv_heads * head_dim
        self.q_size = self.num_kv_heads * self.head_dim
        self.scale = self.head_dim**-0.5

        # Per-expert Q projections: weight [q_size, hidden]
        # Named q_proj_experts.{i} to match preprocess_weights output keys.
        self.q_proj_experts = nn.ModuleList(
            [
                Linear(self.hidden_size, self.q_size, bias=False)
                for _ in range(self.num_experts)
            ]
        )

        # Per-expert O projections: weight [hidden, q_size]
        # Named o_proj_experts.{i} to match preprocess_weights output keys.
        self.o_proj_experts = nn.ModuleList(
            [
                Linear(self.q_size, self.hidden_size, bias=False)
                for _ in range(self.num_experts)
            ]
        )

        # Expert router: weight [n_experts, hidden]
        self.router = _JetMoARouter(self.hidden_size, self.num_experts, self.top_k)

        # Shared KV projection: weight [2*q_size, hidden]
        self.kv_proj = Linear(self.hidden_size, 2 * self.q_size, bias=False)

        # Additive output bias: shape [hidden]
        self.bias = nn.Parameter([self.hidden_size])

    def forward(
        self,
        op: OpBuilder,
        hidden_states: ir.Value,
        attention_bias: ir.Value | None,
        position_embeddings: tuple,
        past_key_value: tuple | None = None,
    ):
        """MoA forward pass.

        Returns:
            tuple[ir.Value, tuple]: (output [bsz, seq, hidden], (present_key, present_value))
        """
        require_grouped_moe()
        weights, selected = self.router(op, hidden_states)
        ids = op.Reshape(selected, [-1, self.top_k])
        batch_seq = op.Shape(hidden_states, end=2)
        query = grouped_linear(
            op, self.q_proj_experts, op.Reshape(hidden_states, [-1, self.hidden_size]), ids
        )
        # GQA expects the slots for each shared KV head to be contiguous.
        query = op.Reshape(
            query, op.Concat(batch_seq, [self.top_k, self.num_kv_heads, self.head_dim], axis=0)
        )
        query = op.Reshape(op.Transpose(query, perm=[0, 1, 3, 2, 4]), [0, 0, -1])
        key, value = op.Split(
            self.kv_proj(op, hidden_states), num_outputs=2, axis=-1, _outputs=2
        )
        query = apply_rotary_pos_emb(
            op,
            query,
            position_embeddings,
            num_heads=self.num_q_heads,
            rotary_embedding_dim=self.head_dim,
        )
        key = apply_rotary_pos_emb(
            op,
            key,
            position_embeddings,
            num_heads=self.num_kv_heads,
            rotary_embedding_dim=self.head_dim,
        )
        attended, present_key, present_value = _apply_attention(
            op,
            query,
            key,
            value,
            attention_bias,
            past_key_value[0] if past_key_value is not None else None,
            past_key_value[1] if past_key_value is not None else None,
            num_attention_heads=self.num_q_heads,
            num_key_value_heads=self.num_kv_heads,
            scale=self.scale,
        )
        attended = op.Reshape(attended, [0, 0, self.num_kv_heads, self.top_k, self.head_dim])
        rows = op.Reshape(op.Transpose(attended, perm=[0, 1, 3, 2, 4]), [-1, self.q_size])
        slots = grouped_linear(op, self.o_proj_experts, rows, op.Reshape(ids, [-1, 1]))
        slots = op.Reshape(slots, [-1, self.top_k, self.hidden_size])
        output = mix_expert_slots(op, slots, weights, hidden_states, self.top_k)
        return op.Add(output, self.bias), (present_key, present_value)


class _JetMoeMLP(nn.Module):
    """JetMoE MoE FFN with additive bias.

    Wraps a standard ``MoELayer`` (TopKGate + per-expert SiLU MLPs)
    and adds a learnable bias to the output.

    Attribute ``moe`` maps to ``mlp.moe.gate.weight`` / ``mlp.moe.experts.*``
    and ``bias`` maps to ``mlp.bias`` after preprocess_weights.
    """

    def __init__(self, config: ArchitectureConfig):
        super().__init__()
        self.moe = MoELayer(config)
        # Additive output bias: [hidden]
        self.bias = nn.Parameter([config.hidden_size])

    def forward(self, op: OpBuilder, hidden_states: ir.Value):
        return op.Add(self.moe(op, hidden_states), self.bias)


class JetMoeDecoderLayer(nn.Module):
    """JetMoE decoder layer: pre-norm with MoA attention and MoE FFN.

    Structure (pre-norm):
        residual = x
        x = input_layernorm(x)
        x, kv = self_attn(x, ...)  # MoA attention
        x = residual + x
        residual = x
        x = post_attention_layernorm(x)
        x = mlp(x)                 # MoE FFN
        x = residual + x

    Args:
        config: Architecture configuration.
    """

    def __init__(self, config: ArchitectureConfig):
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = _JetMoeAttention(config)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = _JetMoeMLP(config)

    def forward(
        self,
        op: OpBuilder,
        hidden_states: ir.Value,
        attention_bias: ir.Value | None,
        position_embeddings: tuple,
        past_key_value: tuple | None,
    ):
        """Forward pass.

        Args:
            hidden_states: [bsz, seq, hidden]
            attention_bias: Optional padding attention bias.
            position_embeddings: (cos, sin) tuple from RoPE.
            past_key_value: Optional (past_key, past_value) KV cache.

        Returns:
            tuple: (hidden_states [bsz, seq, hidden], (present_key, present_value))
        """
        residual = hidden_states
        hidden_states = self.input_layernorm(op, hidden_states)
        attn_output, present_kv = self.self_attn(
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

        return hidden_states, present_kv


class _JetMoeTextModel(nn.Module):
    """JetMoE text model: embedding + JetMoE decoder layers + final RMSNorm."""

    def __init__(self, config: ArchitectureConfig):
        super().__init__()
        self._dtype = config.dtype
        self.embed_tokens = Embedding(
            config.vocab_size, config.hidden_size, config.pad_token_id
        )
        self.layers = nn.ModuleList(
            [JetMoeDecoderLayer(config) for _ in range(config.num_hidden_layers)]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = initialize_rope(config)

    def forward(
        self,
        op: OpBuilder,
        input_ids: ir.Value,
        attention_mask: ir.Value | None,
        position_ids: ir.Value,
        past_key_values: list | None = None,
    ):
        hidden_states = self.embed_tokens(op, input_ids)
        position_embeddings = self.rotary_emb(op, position_ids)

        if attention_mask is not None:
            attention_bias = create_attention_bias(
                op,
                input_ids=input_ids,
                attention_mask=attention_mask,
                dtype=self._dtype,
            )
        else:
            attention_bias = None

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


class JetMoeCausalLMModel(CausalLMModel):
    """JetMoE causal language model with Mixture-of-Attention.

    Differs from generic MoE models by routing Q and O projections
    through experts (MoA), while K and V projections are shared.

    HuggingFace reference: ``JetMoeForCausalLM``.
    """

    category: str = "Mixture of Experts"

    def __init__(self, config: ArchitectureConfig):
        nn.Module.__init__(self)
        self.config = config
        self.model = _JetMoeTextModel(config)
        self.lm_head = Linear(config.hidden_size, config.vocab_size, bias=False)

    def preprocess_weights(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """Map HF JetMoE weight names to ONNX module attribute names.

        Key transforms:
        - ``self_attention.*`` → ``self_attn.*``
        - ``self_attn.experts.input_linear.weight`` [n, q, h] → per-expert q_proj
        - ``self_attn.experts.output_linear.weight`` [n, h, q] → per-expert o_proj
        - ``self_attn.experts.router.layer.weight`` → ``self_attn.router.weight``
        - ``self_attn.experts.bias`` → ``self_attn.bias``
        - ``mlp.input_linear.weight`` [n, 2*inter, h] → per-expert gate+up proj
        - ``mlp.output_linear.weight`` [n, h, inter] → per-expert down proj
        - ``mlp.router.layer.weight`` → ``mlp.moe.gate.weight``
        """
        assert self.config.num_local_experts is not None
        assert self.config.num_experts_per_tok is not None
        n_experts = self.config.num_local_experts

        renamed: dict[str, torch.Tensor] = {}
        for key, value in state_dict.items():
            # Rename self_attention → self_attn
            key = key.replace("self_attention.", "self_attn.")

            # Split fused Q input_linear [n_experts, q_size, hidden] → per-expert q_proj
            if key.endswith("self_attn.experts.input_linear.weight"):
                prefix = key[: -len("self_attn.experts.input_linear.weight")]
                for i in range(n_experts):
                    renamed[f"{prefix}self_attn.q_proj_experts.{i}.weight"] = value[i]
                continue

            # Split fused O output_linear [n_experts, hidden, q_size] → per-expert o_proj
            if key.endswith("self_attn.experts.output_linear.weight"):
                prefix = key[: -len("self_attn.experts.output_linear.weight")]
                for i in range(n_experts):
                    renamed[f"{prefix}self_attn.o_proj_experts.{i}.weight"] = value[i]
                continue

            # router.layer.weight → router.weight
            key = key.replace("self_attn.experts.router.layer.", "self_attn.router.")

            # experts.bias → bias (attention output bias)
            key = key.replace("self_attn.experts.bias", "self_attn.bias")

            # Split FFN input_linear [n_experts, 2*intermediate, hidden]
            # → per-expert gate_proj [intermediate, hidden] and up_proj [intermediate, hidden]
            if key.endswith("mlp.input_linear.weight"):
                prefix = key[: -len("mlp.input_linear.weight")]
                mid = value.shape[1] // 2
                for i in range(n_experts):
                    renamed[f"{prefix}mlp.moe.experts.{i}.gate_proj.weight"] = value[i, :mid]
                    renamed[f"{prefix}mlp.moe.experts.{i}.up_proj.weight"] = value[i, mid:]
                continue

            # Split FFN output_linear [n_experts, hidden, intermediate] → per-expert down_proj
            if key.endswith("mlp.output_linear.weight"):
                prefix = key[: -len("mlp.output_linear.weight")]
                for i in range(n_experts):
                    renamed[f"{prefix}mlp.moe.experts.{i}.down_proj.weight"] = value[i]
                continue

            # mlp.router.layer.weight → mlp.moe.gate.weight
            key = key.replace("mlp.router.layer.", "mlp.moe.gate.")

            renamed[key] = value

        if self.config.tie_word_embeddings:
            renamed.pop("lm_head.weight", None)
        return renamed
