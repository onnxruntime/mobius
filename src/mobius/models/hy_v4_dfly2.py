# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Final Hy4 DFly2 backbone, confidence and deferred token-correction heads.

Replicates AngelSpec's DFly2/DSpark target-latent path. Target caches and
last-accepted-token DSA selections are read-only inputs, not drafter state.
"""

from __future__ import annotations

import dataclasses

import onnx_ir as ir
from onnxscript import nn

from mobius.components import Linear, RMSNorm, apply_rotary_pos_emb, initialize_rope
from mobius.models.hy_v4 import Hy4Config


@dataclasses.dataclass
class Hy4DFly2Config(Hy4Config):
    """Target dimensions plus the drafter's independently configured layer map."""

    target_kv_layers: list[int] = dataclasses.field(default_factory=list)
    draft_block_size: int = 7
    mask_token_id: int = 120009


class _MLP(nn.Module):
    def __init__(self, hidden, width):
        super().__init__()
        self.gate_proj = Linear(hidden, width, bias=False)
        self.up_proj = Linear(hidden, width, bias=False)
        self.down_proj = Linear(width, hidden, bias=False)

    def forward(self, op, x):
        return self.down_proj(op, op.Mul(op.Swish(self.gate_proj(op, x)), self.up_proj(op, x)))


class _Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.config = c
        h, qr, kr, heads = (
            c.hidden_size,
            c.q_lora_rank,
            c.kv_lora_rank,
            c.num_attention_heads,
        )
        self.q_a_proj = Linear(h, qr, bias=False)
        self.q_a_layernorm = RMSNorm(qr, c.rms_norm_eps)
        self.q_b_proj = Linear(
            qr, heads * (c.qk_nope_head_dim + c.qk_rope_head_dim), bias=False
        )
        self.kv_a_proj_with_mqa = Linear(h, kr + c.qk_rope_head_dim, bias=False)
        self.kv_a_layernorm = RMSNorm(kr, c.rms_norm_eps)
        self.kv_b_proj = Linear(kr, heads * (c.qk_nope_head_dim + c.v_head_dim), bias=False)
        self.linear_gate = Linear(h, heads * c.v_head_dim, bias=False)
        self.o_proj = Linear(heads * c.v_head_dim, h, bias=False)
        self.learnable_sink_param = nn.Parameter([heads])

    def _rope(self, op, x, embeddings, heads):
        rope = self.config.qk_rope_head_dim
        # Safetensors projection rows are interleaved; the target cache is split-half.
        x = op.Reshape(x, [0, 0, heads, rope // 2, 2])
        x = op.Reshape(op.Transpose(x, perm=[0, 1, 2, 4, 3]), [0, 0, heads * rope])
        return op.Reshape(
            apply_rotary_pos_emb(op, x, embeddings, num_heads=heads, interleaved=False),
            [0, 0, heads, rope],
        )

    def forward(self, op, hidden, embeddings, context, selected):
        c = self.config
        heads, kr, rope, nope, vd = (
            c.num_attention_heads,
            c.kv_lora_rank,
            c.qk_rope_head_dim,
            c.qk_nope_head_dim,
            c.v_head_dim,
        )
        query = self.q_b_proj(op, self.q_a_layernorm(op, self.q_a_proj(op, hidden)))
        query = op.Reshape(query, [0, 0, heads, nope + rope])
        q_nope, q_rot = op.Split(query, [nope, rope], axis=-1, _outputs=2)
        query = op.Transpose(
            op.Concat(q_nope, self._rope(op, q_rot, embeddings, heads), axis=-1),
            perm=[0, 2, 1, 3],
        )
        latent, k_rot = op.Split(
            self.kv_a_proj_with_mqa(op, hidden), [kr, rope], axis=-1, _outputs=2
        )
        latent = self.kv_a_layernorm(op, latent)
        k_rot = op.Squeeze(self._rope(op, k_rot, embeddings, 1), [2])
        # Only the native target latent is read; indexer-key cache tails are not MLA keys.
        context_latent = op.Slice(op.Squeeze(context[0], [1]), [0], [kr], [2])
        latent = op.Concat(context_latent, latent, axis=1)
        k_rot = op.Concat(op.Squeeze(context[1], [1]), k_rot, axis=1)
        expanded = op.Reshape(self.kv_b_proj(op, latent), [0, 0, heads, nope + vd])
        key, value = op.Split(expanded, [nope, vd], axis=-1, _outputs=2)
        key = op.Concat(
            key,
            op.Expand(
                op.Unsqueeze(k_rot, [2]),
                op.Concat(op.Shape(key, start=0, end=3), [rope], axis=0),
            ),
            axis=-1,
        )
        key = op.Transpose(key, perm=[0, 2, 1, 3])
        value = op.Transpose(value, perm=[0, 2, 1, 3])
        raw = op.MatMul(query, op.Transpose(key, perm=[0, 1, 3, 2]))
        scores = op.CastLike(
            op.Mul(op.Cast(raw, to=ir.DataType.FLOAT), (nope + rope) ** -0.5), raw
        )
        length = op.Squeeze(op.Shape(hidden, start=1, end=2), [0])
        slots = op.Range(0, length, 1)
        causal = op.GreaterOrEqual(op.Unsqueeze(slots, [1]), op.Unsqueeze(slots, [0]))
        causal = op.Expand(
            op.Unsqueeze(causal, [0]),
            op.Concat(op.Shape(hidden, start=0, end=2), op.Unsqueeze(length, [0]), axis=0),
        )
        context_keep = op.Expand(
            op.Unsqueeze(selected, [1]),
            op.Concat(op.Shape(hidden, start=0, end=2), op.Shape(selected, start=1), axis=0),
        )
        keep = op.Unsqueeze(op.Concat(context_keep, causal, axis=-1), [1])
        scores = op.Where(keep, op.Cast(scores, to=ir.DataType.FLOAT), float("-inf"))
        sinks = op.Expand(
            op.Reshape(
                op.Cast(self.learnable_sink_param, to=ir.DataType.FLOAT), [1, heads, 1, 1]
            ),
            op.Concat(op.Shape(scores, start=0, end=3), [1], axis=0),
        )
        probabilities = op.Softmax(op.Concat(scores, sinks, axis=-1), axis=-1)
        probabilities = op.Slice(probabilities, [0], op.Shape(scores, start=3), [3])
        out = op.MatMul(op.CastLike(probabilities, value), value)
        out = op.Reshape(op.Transpose(out, perm=[0, 2, 1, 3]), [0, 0, heads * vd])
        return self.o_proj(op, op.Mul(out, op.Sigmoid(self.linear_gate(op, hidden))))


class _Layer(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.input_layernorm = RMSNorm(c.hidden_size, c.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(c.hidden_size, c.rms_norm_eps)
        self.self_attn = _Attention(c)
        self.mlp = _MLP(c.hidden_size, c.intermediate_size)

    def forward(self, op, hidden, embeddings, context, selection):
        hidden = op.Add(
            hidden,
            self.self_attn(
                op, self.input_layernorm(op, hidden), embeddings, context, selection
            ),
        )
        return op.Add(hidden, self.mlp(op, self.post_attention_layernorm(op, hidden)))


class _Fusion(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.enorm = RMSNorm(c.hidden_size, c.rms_norm_eps)
        self.hnorm = RMSNorm(c.hidden_size, c.rms_norm_eps)
        self.eh_proj = Linear(2 * c.hidden_size, c.hidden_size, bias=False)
        self.gate = nn.Parameter([c.hidden_size])

    def forward(self, op, hidden, previous):
        anchor = op.Gather(hidden, 0, axis=1)
        fused = self.eh_proj(
            op, op.Concat(self.enorm(op, anchor), self.hnorm(op, previous), axis=-1)
        )
        slots = op.Range(0, op.Squeeze(op.Shape(hidden, start=1, end=2), [0]), 1)
        gates = op.Where(
            op.Unsqueeze(op.Equal(slots, 0), [-1]), self.gate, op.CastLike(0.0, self.gate)
        )
        return op.Add(hidden, op.Mul(gates, op.Unsqueeze(fused, [1])))


class _Correction(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.hidden_norm = RMSNorm(c.hidden_size, c.rms_norm_eps)
        self.embed_norm = RMSNorm(c.hidden_size, c.rms_norm_eps)
        self.gate_proj = Linear(2 * c.hidden_size, c.hidden_size, bias=False)
        self.up_proj = Linear(2 * c.hidden_size, c.hidden_size, bias=False)
        self.down_proj = Linear(c.hidden_size, c.hidden_size, bias=False)

    def forward(self, op, hidden, previous):
        x = op.Concat(self.hidden_norm(op, hidden), self.embed_norm(op, previous), axis=-1)
        return op.Add(
            hidden,
            self.down_proj(op, op.Mul(op.Swish(self.gate_proj(op, x)), self.up_proj(op, x))),
        )


class _Confidence(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.proj = Linear(hidden, 1, bias=True)

    def forward(self, op, hidden):
        return op.Squeeze(self.proj(op, hidden), [-1])


class Hy4DFly2Model(nn.Module):
    """Original-layout five-layer DFly2 with shared target embedding/FP32 head."""

    category = "Text Generation"
    default_task = "hy4-dfly2"

    def __init__(self, config: Hy4DFly2Config):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Parameter([config.vocab_size, config.hidden_size])
        self.lm_head = nn.Parameter([config.vocab_size, config.hidden_size])
        self.lm_head._keep_float32 = True  # type: ignore[attr-defined]
        self.layers = nn.ModuleList([_Layer(config) for _ in config.target_kv_layers])
        self.final_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mtp_fusion = _Fusion(config)
        self.hidden_correction = _Correction(config)
        self.confidence_head = _Confidence(config.hidden_size)
        self.rotary_emb = initialize_rope(
            dataclasses.replace(config, head_dim=config.qk_rope_head_dim)
        )

    def logits(self, op, hidden):
        return op.MatMul(
            op.Cast(hidden, to=ir.DataType.FLOAT), op.Transpose(self.lm_head, perm=[1, 0])
        )

    def forward(
        self,
        op,
        input_ids,
        positions,
        previous=None,
        context=None,
        selections=None,
        *,
        correction=False,
    ):
        if correction:
            return self.correct(op, input_ids, positions)
        if self.rotary_emb is None:
            raise ValueError("Hy4 DFly2 requires rotary embeddings")
        hidden = self.mtp_fusion(op, op.Gather(self.embed_tokens, input_ids), previous)
        embeddings = self.rotary_emb(op, positions)
        for layer, cache, selected in zip(self.layers, context, selections, strict=True):
            hidden = layer(op, hidden, embeddings, cache, selected)
        hidden = self.final_norm(op, hidden)
        return hidden, self.logits(op, hidden), self.confidence_head(op, hidden)

    def correct(self, op, hidden, previous_ids):
        corrected = self.hidden_correction(
            op, hidden, op.Gather(self.embed_tokens, previous_ids)
        )
        return self.logits(op, corrected)
