# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""GLM-5.3 NextN head: normalized embedding/seed conditioning and dense MLA.

The pinned llama.cpp ``glm-dsa.cpp::graph_mtp`` executes dense MLA, despite
the checkpoint also carrying unused indexer tensors for the appended block.
The output is the post-head-norm hidden state, consumed by the shared LM head
and reused as the next prediction's seed. Its KV cache is independent.
"""

from __future__ import annotations

import dataclasses

import onnx_ir as ir
from onnxscript import OpBuilder, nn

from mobius._configs import ArchitectureConfig
from mobius.components import DeepSeekMLA, Linear, RMSNorm, create_attention_bias
from mobius.components._rotary_embedding import initialize_rope
from mobius.models.deepseek import DeepSeekMLADecoderLayer
from mobius.models.glm_moe_dsa import GlmMoeDsaGate, GlmMoELayer


class GlmDsaMtpAttention(DeepSeekMLA):
    """Dense MLA with explicit FP32 softmax and native cache/output precision."""

    def _attention(
        self,
        op: OpBuilder,
        query_states: ir.Value,
        key_states: ir.Value,
        value_states: ir.Value,
        attention_bias: ir.Value,
        past_key_value: tuple[ir.Value, ir.Value] | None,
    ) -> tuple[ir.Value, ir.Value, ir.Value]:
        return op.Attention(
            query_states,
            key_states,
            value_states,
            attention_bias,
            past_key_value[0] if past_key_value is not None else None,
            past_key_value[1] if past_key_value is not None else None,
            kv_num_heads=self.num_heads,
            q_num_heads=self.num_heads,
            scale=self.scaling,
            softmax_precision=int(ir.DataType.FLOAT),
            _outputs=3,
        )


class GlmDsaMtpModel(nn.Module):
    """One routed NextN block; embedding and output table are shared with the target."""

    def __init__(self, config: ArchitectureConfig):
        super().__init__()
        self.config = config
        self.pre_fc_norm_embedding = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.pre_fc_norm_hidden = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.fc = Linear(2 * config.hidden_size, config.hidden_size, bias=False)
        layer = DeepSeekMLADecoderLayer(config, is_moe=True)
        layer.mlp.moe = GlmMoELayer(config, gate=GlmMoeDsaGate(config))
        # Keep the source's split K/V-B layout; no absorbed/repacked replacement weights.
        layer.self_attn = GlmDsaMtpAttention(config, split_kv_b=True)
        self.layers = nn.ModuleList([layer])
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        rope_dim = config.qk_rope_head_dim
        if rope_dim is None or rope_dim <= 0:
            raise ValueError("GLM-DSA NextN requires a positive MLA RoPE dimension")
        rotary_emb = initialize_rope(dataclasses.replace(config, head_dim=rope_dim))
        if rotary_emb is None:
            raise ValueError("GLM-DSA NextN requires RoPE")
        self.rotary_emb = rotary_emb

    def forward(
        self,
        op: OpBuilder,
        inputs_embeds: ir.Value,
        hidden_states: ir.Value,
        attention_mask: ir.Value,
        position_ids: ir.Value,
        past_key_values: list[tuple[ir.Value, ir.Value]],
    ) -> tuple[ir.Value, list[tuple[ir.Value, ir.Value]]]:
        embedding = self.pre_fc_norm_embedding(op, inputs_embeds)
        seed = self.pre_fc_norm_hidden(op, hidden_states)
        hidden = self.fc(op, op.Concat(embedding, seed, axis=-1))  # (B,S,H)
        bias = create_attention_bias(
            op, input_ids=inputs_embeds, attention_mask=attention_mask, dtype=self.config.dtype
        )
        positions = self.rotary_emb(op, position_ids)
        hidden, present = self.layers[0](op, hidden, bias, positions, past_key_values[0])
        return self.norm(op, hidden), [present]
