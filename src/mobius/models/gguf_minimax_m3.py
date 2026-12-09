# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""MiniMax-M3 GGUF text decoder with explicit main and index-key caches.

Replicates MiniMaxM3VLAttention/Indexer at transformers
0f53828e83f2212060233d2ea552cc76617b8712. GGUF norms already include +1.
Inputs are token IDs, a full-history padding mask, position IDs, and append-only
K/V/index-key state. The decoder returns logits and all three state families.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import onnx_ir as ir
from onnxscript import nn

from mobius._configs import ArchitectureConfig
from mobius.components import Embedding, Linear


@dataclasses.dataclass
class MiniMaxM3GGUFConfig(ArchitectureConfig):
    dtype: ir.DataType = ir.DataType.BFLOAT16
    partial_rotary_factor: float = 0.5
    rope_theta: float = 10000000.0
    msa_heads: int = 4
    msa_head_dim: int = 128
    msa_block_size: int = 128
    msa_topk: int = 16
    msa_local_blocks: int = 1
    msa_layers: tuple[bool, ...] = ()
    dense_layers: int = 3
    expert_scale_names: tuple[str, ...] = ()


class _Norm(nn.Module):
    def __init__(self, width: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter([width], dtype=ir.DataType.FLOAT)
        self.weight._keep_float32 = True  # type: ignore[attr-defined]
        self.eps = eps

    def forward(self, op, x):
        return op.CastLike(
            op.RMSNormalization(
                op.Cast(x, to=ir.DataType.FLOAT),
                op.Cast(self.weight, to=ir.DataType.FLOAT),
                epsilon=self.eps,
            ),
            x,
        )


def _swiglu(op, gate, up):
    gate = op.Min(gate, op.CastLike(7.0, gate))
    up = op.Clip(up, op.CastLike(-7.0, up), op.CastLike(7.0, up))
    scaled = op.CastLike(op.Mul(op.Cast(gate, to=ir.DataType.FLOAT), 1.702), gate)
    sigmoid = op.CastLike(op.Sigmoid(op.Cast(scaled, to=ir.DataType.FLOAT)), gate)
    return op.Mul(
        op.Mul(gate, sigmoid),
        op.Add(up, op.CastLike(1.0, up)),
    )


def _main_scores(op, query, transposed_key, head_dim: int):
    scores = op.MatMul(query, transposed_key)
    # Match the upstream weak FP32 scalar multiply, then round before softmax.
    return op.CastLike(
        op.Mul(op.Cast(scores, to=ir.DataType.FLOAT), float(head_dim**-0.5)), query
    )


class _Dense(nn.Module):
    def __init__(self, hidden: int, width: int):
        super().__init__()
        self.gate_proj = Linear(hidden, width, bias=False)
        self.up_proj = Linear(hidden, width, bias=False)
        self.down_proj = Linear(width, hidden, bias=False)

    def forward(self, op, x):
        return self.down_proj(op, _swiglu(op, self.gate_proj(op, x), self.up_proj(op, x)))


class _Bank(nn.Module):
    def __init__(self, experts: int, out_width: int, in_width: int, scaled: bool):
        super().__init__()
        self.weight = nn.Parameter([experts, out_width, in_width])
        self.scale = nn.Parameter([experts], dtype=ir.DataType.FLOAT) if scaled else None
        if self.scale is not None:
            self.scale._keep_float32 = True  # type: ignore[attr-defined]

    def forward(self, op, x, ids):
        y = op.GroupedMatMul(x, self.weight, ids, transB=1)
        if self.scale is not None:
            y = op.CastLike(
                op.Mul(
                    op.Cast(y, to=ir.DataType.FLOAT),
                    op.Unsqueeze(op.Gather(self.scale, ids), [-1]),
                ),
                y,
            )
        return y


class _MoE(nn.Module):
    def __init__(self, config: MiniMaxM3GGUFConfig, layer: int):
        super().__init__()
        experts = config.num_local_experts
        width = config.moe_intermediate_size
        assert experts is not None and width is not None
        self.gate = Linear(config.hidden_size, experts, bias=False)
        self.correction_bias = nn.Parameter([experts], dtype=ir.DataType.FLOAT)
        self.correction_bias._keep_float32 = True  # type: ignore[attr-defined]

        def scaled(projection):
            return f"blk.{layer}.ffn_{projection}_exps.scale" in config.expert_scale_names

        self.gate_exps = _Bank(experts, width, config.hidden_size, scaled("gate"))
        self.up_exps = _Bank(experts, width, config.hidden_size, scaled("up"))
        self.down_exps = _Bank(experts, config.hidden_size, width, scaled("down"))
        self.shared_expert = _Dense(
            config.hidden_size, width * int(config.n_shared_experts or 0)
        )
        self.config = config

    def forward(self, op, x):
        c = self.config
        assert c.num_experts_per_tok is not None
        flat = op.Reshape(x, [-1, c.hidden_size])
        probabilities = op.Sigmoid(op.Cast(self.gate(op, flat), to=ir.DataType.FLOAT))
        _, ids = op.TopK(
            op.Add(probabilities, self.correction_bias),
            [c.num_experts_per_tok],
            sorted=0,
            _outputs=2,
        )
        # Upstream visits experts in index order; preserve BF16 index_add_ rounding.
        ids, _ = op.TopK(ids, [c.num_experts_per_tok], largest=0, sorted=1, _outputs=2)
        weights = op.GatherElements(probabilities, ids, axis=-1)
        weights = op.Div(weights, op.ReduceSum(weights, [-1], keepdims=1))
        hidden = _swiglu(op, self.gate_exps(op, flat, ids), self.up_exps(op, flat, ids))
        projected = self.down_exps(
            op,
            op.Reshape(hidden, [-1, c.moe_intermediate_size]),
            op.Reshape(ids, [-1, 1]),
        )
        projected = op.Reshape(projected, [-1, c.num_experts_per_tok, c.hidden_size])
        # Upstream multiplies FP32 routing weights before rounding each expert
        # contribution to the activation dtype for its index_add_ accumulation.
        contributions = op.CastLike(
            op.Mul(op.Cast(projected, to=ir.DataType.FLOAT), op.Unsqueeze(weights, [-1])),
            projected,
        )
        routed = op.Gather(contributions, 0, axis=1)
        for index in range(1, c.num_experts_per_tok):
            routed = op.Add(routed, op.Gather(contributions, index, axis=1))
        routed = op.Mul(routed, op.CastLike(c.routed_scaling_factor, routed))
        return op.Reshape(op.Add(routed, self.shared_expert(op, flat)), op.Shape(x))


class _Indexer(nn.Module):
    def __init__(self, c: MiniMaxM3GGUFConfig):
        super().__init__()
        self.q_proj = Linear(c.hidden_size, c.msa_heads * c.msa_head_dim, bias=False)
        self.k_proj = Linear(c.hidden_size, c.msa_head_dim, bias=False)
        self.q_norm = _Norm(c.msa_head_dim, c.rms_norm_eps)
        self.k_norm = _Norm(c.msa_head_dim, c.rms_norm_eps)
        self.config = c

    def forward(self, op, x, positions):
        c = self.config

        def branch(projection, norm, count):
            projected = op.Reshape(
                projection(op, x),
                op.Concat(op.Shape(x, start=0, end=2), [count, c.msa_head_dim], axis=0),
            )
            normalized = norm(op, projected)
            return _rotary(
                op,
                op.Transpose(normalized, perm=[0, 2, 1, 3]),
                positions,
                int(c.head_dim * c.partial_rotary_factor),
                c.rope_theta,
            )

        return branch(self.q_proj, self.q_norm, c.msa_heads), branch(
            self.k_proj, self.k_norm, 1
        )


def _rotary(op, x, positions, dim: int, theta: float):
    frequencies = np.power(
        np.float32(theta), -np.arange(0, dim, 2, dtype=np.float32) / np.float32(dim)
    )
    phases = op.Mul(
        op.Unsqueeze(op.Cast(positions, to=ir.DataType.FLOAT), [-1]),
        op.Constant(value=ir.tensor(frequencies)),
    )
    phases = op.Concat(phases, phases, axis=-1)
    cosine = op.Unsqueeze(op.CastLike(op.Cos(phases), x), [1])
    sine = op.Unsqueeze(op.CastLike(op.Sin(phases), x), [1])
    first = op.Slice(x, [0], [dim // 2], [-1])
    second = op.Slice(x, [dim // 2], [dim], [-1])
    rotated = op.Concat(op.Neg(second), first, axis=-1)
    prefix = op.Add(op.Mul(op.Slice(x, [0], [dim], [-1]), cosine), op.Mul(rotated, sine))
    return op.Concat(prefix, op.Slice(x, [dim], [2147483647], [-1]), axis=-1)


class MiniMaxM3Attention(nn.Module):
    def __init__(self, c: MiniMaxM3GGUFConfig, sparse: bool):
        super().__init__()
        self.config = c
        self.q_proj = Linear(c.hidden_size, c.num_attention_heads * c.head_dim, bias=False)
        self.k_proj = Linear(c.hidden_size, c.num_key_value_heads * c.head_dim, bias=False)
        self.v_proj = Linear(c.hidden_size, c.num_key_value_heads * c.head_dim, bias=False)
        self.o_proj = Linear(c.num_attention_heads * c.head_dim, c.hidden_size, bias=False)
        self.q_norm = _Norm(c.head_dim, c.rms_norm_eps)
        self.k_norm = _Norm(c.head_dim, c.rms_norm_eps)
        self.indexer = _Indexer(c) if sparse else None

    def forward(self, op, x, positions, mask, past):
        c = self.config
        shape = op.Shape(x, start=0, end=2)

        def heads(projected, count, dim):
            return op.Transpose(
                op.Reshape(projected, op.Concat(shape, [count, dim], axis=0)),
                perm=[0, 2, 1, 3],
            )

        def rotate(x):
            return _rotary(
                op, x, positions, int(c.head_dim * c.partial_rotary_factor), c.rope_theta
            )

        q = rotate(
            self.q_norm(op, heads(self.q_proj(op, x), c.num_attention_heads, c.head_dim))
        )
        k = rotate(
            self.k_norm(op, heads(self.k_proj(op, x), c.num_key_value_heads, c.head_dim))
        )
        v = heads(self.v_proj(op, x), c.num_key_value_heads, c.head_dim)
        k, v = op.Concat(past[0], k, axis=2), op.Concat(past[1], v, axis=2)
        length = op.Squeeze(op.Shape(k, start=2, end=3), [0])
        key_positions = op.Range(0, length, 1)
        causal = op.LessOrEqual(
            op.Unsqueeze(key_positions, [0, 1, 2]), op.Unsqueeze(positions, [1, 3])
        )
        visible = op.And(causal, op.Unsqueeze(op.Cast(mask, to=ir.DataType.BOOL), [1, 2]))
        present: tuple[ir.Value, ...] = (k, v)
        if self.indexer is not None:
            iq, ik = self.indexer(op, x, positions)
            ik = op.Concat(past[2], ik, axis=2)
            present = (k, v, ik)
            # Selection scores are F32, unscaled, causal, then max-pooled by key block.
            scores = op.MatMul(
                op.Cast(iq, to=ir.DataType.FLOAT),
                op.Transpose(op.Cast(ik, to=ir.DataType.FLOAT), perm=[0, 1, 3, 2]),
            )
            scores = op.Where(causal, scores, float("-inf"))
            blocks = op.Div(op.Add(length, c.msa_block_size - 1), c.msa_block_size)
            padding = op.Sub(op.Mul(blocks, c.msa_block_size), length)
            scores = op.Pad(
                scores,
                op.Concat([0, 0, 0, 0, 0, 0, 0], op.Reshape(padding, [1]), axis=0),
                float("-inf"),
            )
            pool_shape = op.Concat(
                op.Shape(scores, start=0, end=3),
                op.Reshape(blocks, [1]),
                [c.msa_block_size],
                axis=0,
            )
            block_scores = op.ReduceMax(op.Reshape(scores, pool_shape), [-1], keepdims=0)
            block_ids = op.Range(0, blocks, 1)
            q_block = op.Unsqueeze(op.Div(positions, c.msa_block_size), [1, 3])
            distance = op.Sub(q_block, op.Unsqueeze(block_ids, [0, 1, 2]))
            local = op.And(
                op.GreaterOrEqual(distance, 0), op.Less(distance, c.msa_local_blocks)
            )
            block_scores = op.Where(local, float("inf"), block_scores)
            values, selected = op.TopK(
                block_scores, op.Reshape(op.Min(blocks, c.msa_topk), [1]), _outputs=2
            )
            tokens = op.Add(
                op.Mul(op.Unsqueeze(selected, [-1]), c.msa_block_size),
                op.Range(0, c.msa_block_size, 1),
            )
            selected_shape = op.Shape(tokens)
            token_shape = op.Concat(op.Shape(tokens, start=0, end=3), [-1], axis=0)
            tokens = op.Reshape(tokens, token_shape)  # (B, KV heads, queries, selected keys)
            valid = op.And(op.Less(tokens, length), op.GreaterOrEqual(tokens, 0))
            valid = op.And(
                valid,
                op.Reshape(
                    op.Expand(
                        op.Unsqueeze(op.Greater(values, float("-inf")), [-1]),
                        selected_shape,
                    ),
                    token_shape,
                ),
            )
            safe = op.Min(tokens, op.Sub(length, 1))
            indices = op.Unsqueeze(safe, [-1])
            # (B, KV heads, queries, selected keys, head dim), not a full score matrix.
            selected_k = op.GatherND(k, indices, batch_dims=2)
            selected_v = op.GatherND(v, indices, batch_dims=2)
            visible = op.And(
                valid,
                op.GatherElements(
                    op.Expand(
                        visible,
                        op.Concat(
                            op.Shape(iq, start=0, end=3), op.Reshape(length, [1]), axis=0
                        ),
                    ),
                    safe,
                    axis=-1,
                ),
            )
            groups = c.num_attention_heads // c.num_key_value_heads
            queries = op.Transpose(
                op.Reshape(
                    q,
                    op.Concat(
                        op.Shape(q, start=0, end=1),
                        [c.num_key_value_heads, groups],
                        op.Shape(q, start=2),
                        axis=0,
                    ),
                ),
                perm=[0, 1, 3, 2, 4],
            )
            logits = _main_scores(
                op, queries, op.Transpose(selected_k, perm=[0, 1, 2, 4, 3]), c.head_dim
            )
            weights = op.Softmax(
                op.Where(
                    op.Unsqueeze(visible, [3]),
                    op.Cast(logits, to=ir.DataType.FLOAT),
                    float("-inf"),
                ),
                axis=-1,
            )
            output = op.MatMul(op.CastLike(weights, selected_v), selected_v)
            output = op.Transpose(output, perm=[0, 2, 1, 3, 4])
        else:
            # Older M3 dense layers use the same BF16 score/FP32 softmax boundary.
            groups = c.num_attention_heads // c.num_key_value_heads
            head_ids = np.repeat(np.arange(c.num_key_value_heads, dtype=np.int64), groups)
            k_heads = op.Gather(k, op.Constant(value=ir.tensor(head_ids)), axis=1)
            v_heads = op.Gather(v, op.Constant(value=ir.tensor(head_ids)), axis=1)
            scores = _main_scores(op, q, op.Transpose(k_heads, perm=[0, 1, 3, 2]), c.head_dim)
            weights = op.Softmax(
                op.Where(visible, op.Cast(scores, to=ir.DataType.FLOAT), float("-inf")),
                axis=-1,
            )
            output = op.MatMul(op.CastLike(weights, v_heads), v_heads)
            output = op.Transpose(output, perm=[0, 2, 1, 3])
        output = op.Reshape(
            output, op.Concat(shape, [c.num_attention_heads * c.head_dim], axis=0)
        )
        return self.o_proj(op, output), present


class _Layer(nn.Module):
    def __init__(self, c: MiniMaxM3GGUFConfig, index: int):
        super().__init__()
        self.self_attn = MiniMaxM3Attention(c, c.msa_layers[index])
        self.input_layernorm = _Norm(c.hidden_size, c.rms_norm_eps)
        self.post_attention_layernorm = _Norm(c.hidden_size, c.rms_norm_eps)
        self.mlp = (
            _Dense(c.hidden_size, c.intermediate_size)
            if index < c.dense_layers
            else _MoE(c, index)
        )

    def forward(self, op, x, positions, mask, past):
        attention, present = self.self_attn(
            op, self.input_layernorm(op, x), positions, mask, past
        )
        x = op.Add(x, attention)
        return op.Add(x, self.mlp(op, self.post_attention_layernorm(op, x))), present


class _Text(nn.Module):
    def __init__(self, c: MiniMaxM3GGUFConfig):
        super().__init__()
        self.embed_tokens = Embedding(c.vocab_size, c.hidden_size)
        self.layers = nn.ModuleList([_Layer(c, i) for i in range(c.num_hidden_layers)])
        self.norm = _Norm(c.hidden_size, c.rms_norm_eps)
        self.config = c

    def forward(self, op, input_ids, attention_mask, position_ids, past_key_values):
        x = self.embed_tokens(op, input_ids)
        present, hidden = [], {}
        for i, (layer, past) in enumerate(zip(self.layers, past_key_values)):
            x, state = layer(op, x, position_ids, attention_mask, past)
            present.append(state)
            if i in (self.config.output_layer_indices or []):
                hidden[i] = x
        return self.norm(op, x), present, hidden


class MiniMaxM3GGUFCausalLMModel(nn.Module):
    """MiniMax-M3/M3.1 text decoder; physical indexer topology owns sparse layers."""

    default_task: str = "minimax-m3-gguf-text-generation"
    category: str = "Mixture of Experts"

    def __init__(self, config: MiniMaxM3GGUFConfig):
        super().__init__()
        self.config = config
        self.model = _Text(config)
        self.lm_head = Linear(config.hidden_size, config.vocab_size, bias=False)

    def forward(self, op, input_ids, attention_mask, position_ids, past_key_values):
        x, present, hidden = self.model(
            op, input_ids, attention_mask, position_ids, past_key_values
        )
        return self.lm_head(op, x), present, hidden

    def preprocess_weights(self, state_dict):
        return state_dict
