# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Final Hy4 text decoder in the original GGUF tensor layout.

Replicates final ``HYV4VLTextModel`` using compressed MLA caches, cross-layer DSA
selection, independent hyper-connections, and selected-expert GroupedMatMul.
Vision and the target-coupled DFly2 drafter are separate contracts.
"""

from __future__ import annotations

import dataclasses

import onnx_ir as ir
from onnxscript import nn

from mobius._configs import ArchitectureConfig
from mobius.components import apply_rotary_pos_emb, create_attention_bias, initialize_rope


@dataclasses.dataclass
class Hy4Config(ArchitectureConfig):
    """Concrete dimensions for the original-layout Hy4 decoder."""

    q_lora_rank: int = 0
    kv_lora_rank: int = 0
    qk_rope_head_dim: int = 0
    qk_nope_head_dim: int = 0
    v_head_dim: int = 0
    index_head_dim: int = 0
    index_n_heads: int = 0
    index_topk: int = 0
    indexer_types: list[str] = dataclasses.field(default_factory=list)
    num_local_experts: int = 0
    num_experts_per_tok: int = 0
    moe_intermediate_size: int = 0
    n_shared_experts: int = 1
    hy4_rope_interleaved: bool = False


def _linear(op, x, weight):
    return op.MatMul(x, op.Transpose(weight, perm=[1, 0]))


def _rms(op, x, weight, eps):
    value = op.Cast(x, to=ir.DataType.FLOAT)
    inverse = op.Reciprocal(
        op.Sqrt(op.Add(op.ReduceMean(op.Mul(value, value), [-1], keepdims=1), eps))
    )
    return op.Mul(weight, op.CastLike(op.Mul(value, inverse), x))


def _mix(op, streams, fn, scale, base, eps):
    # Normalize the *concatenation* of the residual streams, in fp32.
    flat = op.Cast(op.Reshape(streams, [0, 0, -1]), to=ir.DataType.FLOAT)
    inverse = op.Reciprocal(
        op.Sqrt(op.Add(op.ReduceMean(op.Mul(flat, flat), [-1], keepdims=1), eps))
    )
    return op.Add(op.Mul(op.Mul(_linear(op, flat, fn), inverse), scale), base)


class Hy4Layer(nn.Module):
    """Gated MLA/DSA and iHC block, with native split K/V-B and expert banks."""

    def __init__(self, config: Hy4Config, index: int, *, magnitude: float):
        super().__init__()
        self.config = config
        self.full_indexer = config.indexer_types[index] == "full"
        self.dense = index < config.first_k_dense_replace
        self.magnitude = magnitude
        h = config.hidden_size
        heads = config.num_attention_heads
        qr, kr = config.q_lora_rank, config.kv_lora_rank
        rope, nope, value = (
            config.qk_rope_head_dim,
            config.qk_nope_head_dim,
            config.v_head_dim,
        )
        self.attn_norm = nn.Parameter([h])
        self.attn_q_a = nn.Parameter([qr, h])
        self.attn_q_a_norm = nn.Parameter([qr])
        self.attn_q_b = nn.Parameter([heads * (nope + rope), qr])
        self.attn_kv_a_mqa = nn.Parameter([kr + rope, h])
        self.attn_kv_a_norm = nn.Parameter([kr])
        self.attn_k_b = nn.Parameter([heads, kr, nope])
        self.attn_v_b = nn.Parameter([heads, value, kr])
        self.attn_gate = nn.Parameter([heads * value, h])
        self.attn_output = nn.Parameter([h, heads * value])
        self.attn_sinks = nn.Parameter([heads])
        self.ffn_norm = nn.Parameter([h])
        for block in ("attn", "ffn"):
            setattr(
                self, f"hc_{block}_fn", nn.Parameter([2 * config.hc_mult, config.hc_mult * h])
            )
            setattr(self, f"hc_{block}_base", nn.Parameter([2 * config.hc_mult]))
            setattr(self, f"hc_{block}_scale", nn.Parameter([2]))
        if self.full_indexer:
            self.indexer_attn_q_b = nn.Parameter(
                [config.index_n_heads * config.index_head_dim, qr]
            )
            self.indexer_attn_k = nn.Parameter([config.index_head_dim, h])
            self.indexer_k_norm = nn.Parameter([config.index_head_dim])
            self.indexer_k_norm_bias = nn.Parameter([config.index_head_dim])
            self.indexer_proj = nn.Parameter([config.index_n_heads, h])
        if self.dense:
            width = config.intermediate_size
            self.ffn_gate = nn.Parameter([width, h])
            self.ffn_up = nn.Parameter([width, h])
            self.ffn_down = nn.Parameter([h, width])
        else:
            experts, width = config.num_local_experts, config.moe_intermediate_size
            self.ffn_gate_inp = nn.Parameter([experts, h])
            self.exp_probs_b = nn.Parameter([experts])
            self.ffn_gate_exps = nn.Parameter([experts, width, h])
            self.ffn_up_exps = nn.Parameter([experts, width, h])
            self.ffn_down_exps = nn.Parameter([experts, h, width])
            shared = width * config.n_shared_experts
            self.ffn_gate_shexp = nn.Parameter([shared, h])
            self.ffn_up_shexp = nn.Parameter([shared, h])
            self.ffn_down_shexp = nn.Parameter([h, shared])
        # Match upstream's explicitly fp32 modules, not the storage codec.
        for name, parameter in self.named_parameters():
            if name.startswith("hc_") or name in {
                "attn_sinks",
                "indexer_k_norm",
                "indexer_k_norm_bias",
                "indexer_proj",
                "ffn_gate_inp",
                "exp_probs_b",
            }:
                parameter._keep_float32 = True  # type: ignore[attr-defined]

    def _hc_pre(self, op, streams, block):
        c = self.config
        scale = op.Concat(
            op.Expand(op.Gather(getattr(self, f"hc_{block}_scale"), 0), [c.hc_mult]),
            op.Expand(op.Gather(getattr(self, f"hc_{block}_scale"), 1), [c.hc_mult]),
            axis=0,
        )
        logits = _mix(
            op,
            streams,
            getattr(self, f"hc_{block}_fn"),
            scale,
            getattr(self, f"hc_{block}_base"),
            c.rms_norm_eps,
        )
        pre, post = op.Split(logits, [c.hc_mult, c.hc_mult], axis=-1, _outputs=2)
        pre = op.Add(op.Sigmoid(pre), c.hc_eps)
        post = op.Add(op.Mul(op.Sigmoid(post), self.magnitude), c.hc_eps)
        reduced = op.ReduceSum(
            op.Mul(op.Unsqueeze(pre, [-1]), op.Cast(streams, to=ir.DataType.FLOAT)),
            [2],
            keepdims=0,
        )
        return op.CastLike(reduced, streams), post

    def _hc_post(self, op, streams, hidden, post):
        value = op.Add(
            op.Cast(streams, to=ir.DataType.FLOAT),
            op.Mul(
                op.Unsqueeze(post, [-1]),
                op.Unsqueeze(op.Cast(hidden, to=ir.DataType.FLOAT), [2]),
            ),
        )
        return op.CastLike(value, streams)

    def _rope(self, op, x, embeddings, heads):
        interleaved = self.config.hy4_rope_interleaved
        rotated = op.Reshape(
            apply_rotary_pos_emb(
                op,
                op.Reshape(x, [0, 0, -1]),
                embeddings,
                num_heads=heads,
                interleaved=interleaved,
            ),
            [0, 0, heads, self.config.qk_rope_head_dim],
        )
        if interleaved:
            # Keep persisted keys split-half even when source projection rows
            # use adjacent pairs; DFly2 consumes the same cache for both layouts.
            rotated = op.Reshape(rotated, [0, 0, heads, self.config.qk_rope_head_dim // 2, 2])
            rotated = op.Transpose(rotated, perm=[0, 1, 2, 4, 3])
            rotated = op.Reshape(rotated, [0, 0, heads, self.config.qk_rope_head_dim])
        return rotated

    def _index(self, op, hidden, qr, embeddings, past_index, bias):
        c = self.config
        dim, heads, rope = c.index_head_dim, c.index_n_heads, c.qk_rope_head_dim
        query = op.Reshape(_linear(op, qr, self.indexer_attn_q_b), [0, 0, heads, dim])
        key = _linear(op, hidden, self.indexer_attn_k)
        key = op.LayerNormalization(
            op.Cast(key, to=ir.DataType.FLOAT),
            self.indexer_k_norm,
            self.indexer_k_norm_bias,
            epsilon=c.rms_norm_eps,
        )
        key = op.Reshape(op.CastLike(key, hidden), [0, 0, 1, dim])
        rotated = []
        for tensor, count in ((query, heads), (key, 1)):
            passthrough, rotation = op.Split(tensor, [dim - rope, rope], axis=-1, _outputs=2)
            rotated.append(
                op.Concat(passthrough, self._rope(op, rotation, embeddings, count), axis=-1)
            )
        query, key = rotated
        key = op.Reshape(key, [0, 0, dim])
        key = op.Concat(past_index, key, axis=1)
        scores = op.Relu(
            op.MatMul(
                op.Cast(query, to=ir.DataType.FLOAT),
                op.Unsqueeze(
                    op.Transpose(op.Cast(key, to=ir.DataType.FLOAT), perm=[0, 2, 1]), [1]
                ),
            )
        )
        weights = op.Mul(
            _linear(op, op.Cast(hidden, to=ir.DataType.FLOAT), self.indexer_proj),
            heads**-0.5 * dim**-0.5,
        )
        scores = op.ReduceSum(op.Mul(scores, op.Unsqueeze(weights, [-1])), [2], keepdims=0)
        scores = op.Add(scores, op.Squeeze(bias, [1]))
        budget = op.Min(op.Shape(scores, start=2, end=3), [c.index_topk])
        _, indices = op.TopK(scores, budget, axis=-1, _outputs=2)
        # Selection is reused across layers, not persisted across decode calls.
        selected = op.ScatterElements(
            op.Expand(op.Constant(value_int=0), op.Shape(scores)),
            indices,
            op.Expand(op.Constant(value_int=1), op.Shape(indices)),
            axis=-1,
        )
        return key, op.Cast(selected, to=ir.DataType.BOOL)

    def _attention(self, op, hidden, embeddings, bias, past, selection):
        c = self.config
        heads, kr, rope, nope, vd = (
            c.num_attention_heads,
            c.kv_lora_rank,
            c.qk_rope_head_dim,
            c.qk_nope_head_dim,
            c.v_head_dim,
        )
        # Final VL attention passes block epsilon explicitly to both latent norms.
        qr = _rms(op, _linear(op, hidden, self.attn_q_a), self.attn_q_a_norm, c.rms_norm_eps)
        query = op.Reshape(_linear(op, qr, self.attn_q_b), [0, 0, heads, nope + rope])
        q_pass, q_rot = op.Split(query, [nope, rope], axis=-1, _outputs=2)
        query = op.Transpose(
            op.Concat(q_pass, self._rope(op, q_rot, embeddings, heads), axis=-1),
            perm=[0, 2, 1, 3],
        )
        latent, k_rot = op.Split(
            _linear(op, hidden, self.attn_kv_a_mqa), [kr, rope], axis=-1, _outputs=2
        )
        latent = _rms(op, latent, self.attn_kv_a_norm, c.rms_norm_eps)
        latent = op.Concat(op.Slice(op.Squeeze(past[0], [1]), [0], [kr], [2]), latent, axis=1)
        k_rot = op.Concat(
            op.Squeeze(past[1], [1]),
            op.Reshape(self._rope(op, k_rot, embeddings, 1), [0, 0, rope]),
            axis=1,
        )
        present_latent = latent
        if self.full_indexer:
            index_key, selection = self._index(
                op,
                hidden,
                qr,
                embeddings,
                op.Slice(op.Squeeze(past[0], [1]), [kr], [kr + c.index_head_dim], [2]),
                bias,
            )
            present_latent = op.Concat(latent, index_key, axis=-1)
        if selection is None:
            raise ValueError("Hy4 shared indexer requires a preceding full indexer")
        # Original rank-3 GGUF K-B/V-B tensors are consumed directly.
        key_pass = op.Einsum(latent, self.attn_k_b, equation="btr,hrd->bhtd")
        key_rot = op.Expand(
            op.Unsqueeze(k_rot, [1]),
            op.Concat(op.Shape(key_pass, start=0, end=3), [rope], axis=0),
        )
        key = op.Concat(key_pass, key_rot, axis=-1)
        value = op.Einsum(latent, self.attn_v_b, equation="btr,hvr->bhtv")
        raw_scores = op.MatMul(query, op.Transpose(key, perm=[0, 1, 3, 2]))
        scores = op.CastLike(
            op.Mul(op.Cast(raw_scores, to=ir.DataType.FLOAT), (nope + rope) ** -0.5),
            raw_scores,
        )
        sparse_bias = op.Where(op.Unsqueeze(selection, [1]), bias, float("-inf"))
        scores = op.Cast(
            op.Add(scores, op.CastLike(sparse_bias, scores)), to=ir.DataType.FLOAT
        )
        sinks = op.Expand(
            op.Reshape(self.attn_sinks, [1, heads, 1, 1]),
            op.Concat(op.Shape(scores, start=0, end=3), [1], axis=0),
        )
        probabilities = op.Softmax(op.Concat(scores, sinks, axis=-1), axis=-1)
        probabilities = op.Slice(probabilities, [0], op.Shape(scores, start=3, end=4), [3])
        attended = op.MatMul(op.CastLike(probabilities, value), value)
        attended = op.Reshape(op.Transpose(attended, perm=[0, 2, 1, 3]), [0, 0, heads * vd])
        attended = op.Mul(attended, op.Sigmoid(_linear(op, hidden, self.attn_gate)))
        return (
            _linear(op, attended, self.attn_output),
            (op.Unsqueeze(present_latent, [1]), op.Unsqueeze(k_rot, [1])),
            selection,
        )

    def _ffn(self, op, x):
        c = self.config
        if self.dense:
            return _linear(
                op,
                op.Mul(op.Swish(_linear(op, x, self.ffn_gate)), _linear(op, x, self.ffn_up)),
                self.ffn_down,
            )
        flat = op.Reshape(x, [-1, c.hidden_size])
        scores = op.Sigmoid(
            _linear(op, op.Cast(flat, to=ir.DataType.FLOAT), self.ffn_gate_inp)
        )
        _, ids = op.TopK(
            op.Add(scores, self.exp_probs_b), [c.num_experts_per_tok], axis=-1, _outputs=2
        )
        weights = op.GatherElements(scores, ids, axis=-1)
        weights = op.Mul(
            op.Div(weights, op.Add(op.ReduceSum(weights, [-1], keepdims=1), 1e-20)),
            c.routed_scaling_factor,
        )
        gate = op.GroupedMatMul(flat, self.ffn_gate_exps, ids, transB=1)
        up = op.GroupedMatMul(flat, self.ffn_up_exps, ids, transB=1)
        gate = op.Min(gate, op.CastLike(c.swiglu_limit, gate))
        up = op.Clip(up, op.CastLike(-c.swiglu_limit, up), op.CastLike(c.swiglu_limit, up))
        activated = op.Reshape(op.Mul(op.Swish(gate), up), [-1, c.moe_intermediate_size])
        routed = op.GroupedMatMul(
            activated, self.ffn_down_exps, op.Reshape(ids, [-1, 1]), transB=1
        )
        routed = op.Reshape(routed, [-1, c.num_experts_per_tok, c.hidden_size])
        # Reference casts each routed contribution back before index_add.
        routed = op.CastLike(
            op.Mul(op.Cast(routed, to=ir.DataType.FLOAT), op.Unsqueeze(weights, [-1])), x
        )
        if c.dtype == ir.DataType.BFLOAT16:
            # Upstream index_add visits experts in ascending ID order and
            # rounds each weighted contribution/addition to the residual dtype.
            _, order = op.TopK(ids, [c.num_experts_per_tok], axis=1, largest=0, _outputs=2)
            routed = op.GatherElements(
                routed, op.Expand(op.Unsqueeze(order, [-1]), op.Shape(routed)), axis=1
            )
            total = op.Gather(routed, 0, axis=1)
            for i in range(1, c.num_experts_per_tok):
                total = op.Add(total, op.Gather(routed, i, axis=1))
        else:
            total = op.ReduceSum(routed, [1], keepdims=0)
        routed = op.Reshape(total, op.Shape(x))
        shared = _linear(
            op,
            op.Mul(
                op.Swish(_linear(op, x, self.ffn_gate_shexp)),
                _linear(op, x, self.ffn_up_shexp),
            ),
            self.ffn_down_shexp,
        )
        return op.Add(routed, shared)

    def forward(self, op, streams, embeddings, bias, past, selection):
        hidden, post = self._hc_pre(op, streams, "attn")
        hidden = _rms(op, hidden, self.attn_norm, self.config.rms_norm_eps)
        hidden, present, selection = self._attention(
            op, hidden, embeddings, bias, past, selection
        )
        streams = self._hc_post(op, streams, hidden, post)
        hidden, post = self._hc_pre(op, streams, "ffn")
        hidden = _rms(op, hidden, self.ffn_norm, self.config.rms_norm_eps)
        return self._hc_post(op, streams, self._ffn(op, hidden), post), present, selection


class Hy4GGUFModel(nn.Module):
    """Final Hy4 GGUF decoder; original native parameter names/layouts."""

    category = "Mixture of Experts"
    default_task = "hy4-text-generation"

    def __init__(
        self,
        config: Hy4Config,
        *,
        magnitude: float = 2.0,
        draft_target_layers=(),
        multimodal=False,
    ):
        super().__init__()
        self.config = config
        self.draft_target_layers = tuple(draft_target_layers)
        self.multimodal = multimodal
        self.token_embd = nn.Parameter([config.vocab_size, config.hidden_size])
        self.output = nn.Parameter([config.vocab_size, config.hidden_size])
        self.output_norm = nn.Parameter([config.hidden_size])
        self.output_hc_fn = nn.Parameter([config.hc_mult, config.hc_mult * config.hidden_size])
        self.output_hc_base = nn.Parameter([config.hc_mult])
        self.output_hc_scale = nn.Parameter([1])
        for parameter in (
            self.output,
            self.output_hc_fn,
            self.output_hc_base,
            self.output_hc_scale,
        ):
            parameter._keep_float32 = True  # type: ignore[attr-defined]
        self.layers = nn.ModuleList(
            [Hy4Layer(config, i, magnitude=magnitude) for i in range(config.num_hidden_layers)]
        )
        rotary_emb = initialize_rope(
            dataclasses.replace(config, head_dim=config.qk_rope_head_dim)
        )
        if rotary_emb is None:
            raise ValueError("Hy4 requires rotary position embeddings")
        self.rotary_emb = rotary_emb

    def forward(
        self, op, input_ids, attention_mask, position_ids, past_key_values, inputs_embeds=None
    ):
        c = self.config
        hidden = inputs_embeds if self.multimodal else op.Gather(self.token_embd, input_ids)
        streams = op.Tile(op.Unsqueeze(hidden, [2]), [1, 1, c.hc_mult, 1])
        embeddings = self.rotary_emb(op, position_ids)
        bias = create_attention_bias(
            op, input_ids=input_ids, attention_mask=attention_mask, dtype=ir.DataType.FLOAT
        )
        selection = None
        presents = []
        selections = {}
        for i, (layer, past) in enumerate(zip(self.layers, past_key_values, strict=True)):
            streams, present, selection = layer(op, streams, embeddings, bias, past, selection)
            presents.append(present)
            if i in self.draft_target_layers:
                # Exclude padding/future entries even when TopK's budget exceeds valid keys.
                selections[i] = op.And(selection, op.Squeeze(op.Greater(bias, -1e20), [1]))
        pre = op.Add(
            op.Sigmoid(
                _mix(
                    op,
                    streams,
                    self.output_hc_fn,
                    self.output_hc_scale,
                    self.output_hc_base,
                    c.rms_norm_eps,
                )
            ),
            c.hc_eps,
        )
        hidden = op.CastLike(
            op.ReduceSum(
                op.Mul(op.Unsqueeze(pre, [-1]), op.Cast(streams, to=ir.DataType.FLOAT)),
                [2],
                keepdims=0,
            ),
            hidden,
        )
        hidden = _rms(op, hidden, self.output_norm, c.rms_norm_eps)
        logits = _linear(op, op.Cast(hidden, to=ir.DataType.FLOAT), self.output)
        return logits, presents, hidden, [selections[i] for i in self.draft_target_layers]
