# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Kimi K3.1 Pro gated DSA/KDA, selected latent SiTU, and MoonViT3d wiring.

Replicates the GGUF text contract in llama.cpp kimi-k31.cpp at
98c7da3730c48714ded9bb79cc74da276cebf0a0. Inputs are token IDs, a full-prefix
mask, and heterogeneous KDA/latent-DSA states; outputs are logits and states.
Native vision uses dedicated encoder/embedding/decoder graphs. Optional target
captures expose the pre-norm mixture read by the next consumer for released DSpark.
"""

from __future__ import annotations

import onnx_ir as ir
from onnxscript import OpBuilder, nn

from mobius._configs import ArchitectureConfig, KimiK31Config
from mobius._moe_policy import require_grouped_moe
from mobius.components import (
    GroupedMoELayer,
    LayerNorm,
    Linear,
    RMSNorm,
    create_attention_bias,
)
from mobius.models.base import embedding_for_config
from mobius.models.deepseek import DeepSeekMoEGate
from mobius.models.kimi_k3 import (
    KimiK3CausalLMModel,
    KimiK3DecoderLayer,
    KimiK3DeltaAttention,
    KimiK3MLAAttention,
    KimiK3TextModel,
    _DepthwiseConv1d,
    _KimiK3LatentMoE,
    _SiTUMLP,
)


class _KimiK31DepthwiseConv(_DepthwiseConv1d):
    def forward(self, op, x, state):
        output, present = super().forward(
            op, op.Cast(x, to=ir.DataType.FLOAT), op.Cast(state, to=ir.DataType.FLOAT)
        )
        return op.CastLike(output, x), op.CastLike(present, state)


class KimiK31DeltaAttention(KimiK3DeltaAttention):
    """BF16 convolution IO with original FP32 kernels, gates and recurrence."""

    def __init__(self, config: KimiK31Config):
        super().__init__(config)
        self._QK_NORM_EPS = config.rms_norm_eps
        for name in ("q_conv1d", "k_conv1d", "v_conv1d"):
            convolution = _KimiK31DepthwiseConv(
                self._projection_size, config.linear_conv_kernel_dim
            )
            convolution.weight._keep_float32 = True  # type: ignore[attr-defined]
            setattr(self, name, convolution)
        for parameter in (self.A_log, self.dt_bias, self.o_norm.weight):
            parameter._keep_float32 = True  # type: ignore[attr-defined]


class OriginalDecayKimiK31DeltaAttention(KimiK31DeltaAttention):
    """Consume GGUF's original negative decay without a log/exp round trip."""

    def _decay_scale(self, op: OpBuilder) -> ir.Value:
        return op.Neg(op.Cast(self.A_log, to=ir.DataType.FLOAT))


class KimiK31Indexer(nn.Module):
    """NoPE lightning indexer with its own cell-aligned key history."""

    def __init__(self, config: KimiK31Config):
        super().__init__()
        heads, dim, topk = config.index_n_heads, config.index_head_dim, config.index_topk
        if heads is None or dim is None or topk is None or min(heads, dim, topk) <= 0:
            raise ValueError("Kimi K3.1 requires positive DSA indexer dimensions")
        self._heads, self._dim, self._topk = heads, dim, topk
        assert config.q_lora_rank is not None
        self.wq_b = Linear(config.q_lora_rank, self._heads * self._dim, bias=False)
        self.wk = Linear(config.hidden_size, self._dim, bias=False)
        self.k_norm = LayerNorm(self._dim, eps=config.indexer_norm_eps)
        self.weights_proj = Linear(config.hidden_size, self._heads, bias=False)

    def forward(self, op, hidden, q_latent, past_index_key, attention_bias):
        key = self.k_norm(op, self.wk(op, hidden))
        keys = op.Concat(past_index_key, key, axis=1)  # (B, total, index_dim)
        query = op.Reshape(
            self.wq_b(op, q_latent), [0, 0, self._heads, self._dim]
        )  # (B, S, index_heads, index_dim)
        scores = op.Relu(
            op.MatMul(
                op.Cast(query, to=ir.DataType.FLOAT),
                op.Cast(
                    op.Unsqueeze(op.Transpose(keys, perm=[0, 2, 1]), [1]),
                    to=ir.DataType.FLOAT,
                ),
            )
        )
        weights = op.Mul(
            op.Cast(self.weights_proj(op, hidden), to=ir.DataType.FLOAT),
            (self._heads * self._dim) ** -0.5,
        )
        scores = op.ReduceSum(op.Mul(scores, op.Unsqueeze(weights, [-1])), [2], keepdims=False)
        causal = op.Cast(op.Squeeze(attention_bias, [1]), to=ir.DataType.FLOAT)
        scores = op.Add(scores, causal)
        count = op.Min(op.Shape(keys, start=1, end=2), [self._topk])
        _, selected = op.TopK(scores, count, axis=-1, sorted=0, _outputs=2)
        # Preserve causal/padding exclusion even when top-k includes masked cells.
        empty = op.Expand(op.Constant(value_float=float("-inf")), op.Shape(scores))
        selected_mask = op.ScatterElements(
            empty,
            selected,
            op.Expand(op.Constant(value_float=0.0), op.Shape(selected)),
            axis=-1,
        )
        return keys, op.Add(
            attention_bias, op.CastLike(op.Unsqueeze(selected_mask, [1]), attention_bias)
        )


class KimiK31DSAAttention(KimiK3MLAAttention):
    """Absorbed NoPE MLA, sparse index mask, latent KV and index-key caches."""

    def __init__(self, config: KimiK31Config):
        super().__init__(config)
        assert self._q_rank is not None and self._kv_rank is not None
        self.q_a_layernorm = RMSNorm(self._q_rank, eps=config.rms_norm_eps)
        self.kv_a_layernorm = RMSNorm(self._kv_rank, eps=config.rms_norm_eps)
        self.indexer = KimiK31Indexer(config)

    def forward(self, op, hidden_states, attention_bias, past_key_value):
        assert self._value_dim is not None
        q_latent = self.q_a_layernorm(op, self.q_a_proj(op, hidden_states))
        query = op.Reshape(self.q_b_proj(op, q_latent), [0, 0, self._heads, self._qk_dim])
        q_nope, q_extra = op.Split(query, [self._nope, self._extra], axis=-1, _outputs=2)
        compressed, extra = op.Split(
            self.kv_a_proj_with_mqa(op, hidden_states),
            [self._kv_rank, self._extra],
            axis=-1,
            _outputs=2,
        )
        compressed = self.kv_a_layernorm(op, compressed)
        latent = op.Concat(compressed, extra, axis=-1)
        present = op.Concat(past_key_value[0], latent, axis=1)
        index_keys, sparse_bias = self.indexer(
            op, hidden_states, q_latent, past_key_value[1], attention_bias
        )

        # Realize child projection parameters in their original scopes. The
        # unused expanded projections are eliminated; only absorbed math remains.
        self.k_b_proj(op, compressed)
        self.v_b_proj(op, compressed)
        key_weight = op.Reshape(self.k_b_proj.weight, [self._heads, self._nope, self._kv_rank])
        q_absorbed = op.Einsum(q_nope, key_weight, equation="bshd,hdr->bshr")
        query = op.Transpose(op.Concat(q_absorbed, q_extra, axis=-1), perm=[0, 2, 1, 3])
        key = op.Unsqueeze(present, [1])  # (B, 1, total, rank + extra)
        value = op.Slice(key, [0], [self._kv_rank], [3])
        output = op.Attention(
            query, key, value, sparse_bias, scale=self._qk_dim**-0.5
        )  # (B, heads, S, rank)
        output = op.Transpose(output, perm=[0, 2, 1, 3])
        value_weight = op.Reshape(
            self.v_b_proj.weight, [self._heads, self._value_dim, self._kv_rank]
        )
        output = op.Einsum(output, value_weight, equation="bshr,hvr->bshv")
        output = op.Reshape(output, [0, 0, self._heads * self._value_dim])
        output = op.Mul(output, op.Sigmoid(self.g_proj(op, hidden_states)))
        return self.o_proj(op, output), (present, index_keys)


class KimiK31RoutedMoE(GroupedMoELayer):
    """Sigmoid correction-bias routing on full width; selected SiTU on latent width."""

    def __init__(self, config: ArchitectureConfig):
        nn.Module.__init__(self)
        assert config.num_experts_per_tok is not None
        assert config.num_local_experts is not None
        assert config.routed_expert_hidden_size is not None
        assert config.moe_intermediate_size is not None
        assert config.activation_situ_linear_beta is not None
        self.gate = DeepSeekMoEGate(config)
        self.gate.e_score_correction_bias._keep_float32 = True  # type: ignore[attr-defined]
        self.top_k = config.num_experts_per_tok
        self._width = config.routed_expert_hidden_size
        self._intermediate = config.moe_intermediate_size
        self._beta = config.activation_situ_beta
        self._linear_beta = config.activation_situ_linear_beta
        self.experts = nn.ModuleList(
            [
                _SiTUMLP(
                    self._width,
                    self._intermediate,
                    self._width,
                    self._beta,
                    self._linear_beta,
                    Linear,
                )
                for _ in range(config.num_local_experts)
            ]
        )

    def forward(self, op: OpBuilder, routing_input: ir.Value, latent: ir.Value):
        require_grouped_moe()
        assert self.experts is not None
        routing, selected = self.gate(op, routing_input)
        banks: dict[str, list] = {name: [] for name in ("gate_proj", "up_proj", "down_proj")}
        for expert in self.experts:
            op.builder.push_module(expert.name or "expert", type(expert).__qualname__)
            try:
                for name in banks:
                    projection = getattr(expert, name)
                    op.builder.push_module(
                        projection.name or name, type(projection).__qualname__
                    )
                    try:
                        projection.weight._realize(op.builder)  # pylint: disable=protected-access
                    finally:
                        op.builder.pop_module()
                    banks[name].append(op.Unsqueeze(projection.weight, [0]))
            finally:
                op.builder.pop_module()
        weights = {name: op.Concat(*bank, axis=0) for name, bank in banks.items()}
        flat = op.Reshape(latent, [-1, self._width])
        ids = op.Reshape(selected, [-1, self.top_k])
        gate = op.GroupedMatMul(flat, weights["gate_proj"], ids, transB=1)
        up = op.GroupedMatMul(flat, weights["up_proj"], ids, transB=1)
        gate = op.Cast(gate, to=ir.DataType.FLOAT)
        up = op.Cast(up, to=ir.DataType.FLOAT)
        gate = op.Mul(op.Mul(self._beta, op.Tanh(op.Div(gate, self._beta))), op.Sigmoid(gate))
        up = op.Mul(self._linear_beta, op.Tanh(op.Div(up, self._linear_beta)))
        activated = op.Reshape(op.CastLike(op.Mul(gate, up), latent), [-1, self._intermediate])
        projected = op.GroupedMatMul(
            activated, weights["down_proj"], op.Reshape(ids, [-1, 1]), transB=1
        )
        projected = op.Reshape(projected, [-1, self.top_k, self._width])
        combined = op.ReduceSum(
            op.Mul(
                op.Cast(projected, to=ir.DataType.FLOAT),
                op.Reshape(routing, [-1, self.top_k, 1]),
            ),
            [1],
            keepdims=False,
        )
        return op.CastLike(op.Reshape(combined, op.Shape(latent)), latent)


class _KimiK31LatentMoE(_KimiK3LatentMoE):
    def __init__(self, config: ArchitectureConfig):
        nn.Module.__init__(self)
        assert config.routed_expert_hidden_size is not None
        assert config.moe_intermediate_size is not None
        assert config.activation_situ_linear_beta is not None
        width = config.routed_expert_hidden_size
        self.moe = KimiK31RoutedMoE(config)
        self.routed_down_proj = Linear(config.hidden_size, width, bias=False)
        self.routed_norm = RMSNorm(width, eps=config.rms_norm_eps)
        self.routed_up_proj = Linear(width, config.hidden_size, bias=False)
        self.shared_experts = _SiTUMLP(
            config.hidden_size,
            config.moe_intermediate_size * 2,
            config.hidden_size,
            config.activation_situ_beta,
            config.activation_situ_linear_beta,
            Linear,
        )


class KimiK31DecoderLayer(KimiK3DecoderLayer):
    def __init__(self, config: KimiK31Config, layer_idx: int):
        nn.Module.__init__(self)
        assert config.layer_types is not None
        assert config.activation_situ_linear_beta is not None
        self.layer_idx = layer_idx
        self._block_size = config.attn_res_block_size
        self._is_kda = config.layer_types[layer_idx] == "kimi_k3_attention"
        self.self_attn = (
            KimiK31DeltaAttention(config) if self._is_kda else KimiK31DSAAttention(config)
        )
        self.mlp = (
            _SiTUMLP(
                config.hidden_size,
                config.intermediate_size,
                config.hidden_size,
                config.activation_situ_beta,
                config.activation_situ_linear_beta,
                Linear,
            )
            if layer_idx == 0
            else None
        )
        self.block_sparse_moe = None if layer_idx == 0 else _KimiK31LatentMoE(config)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self._residual_eps = config.rms_norm_eps
        self.attn_res_score = Linear(config.hidden_size, 1, bias=False)
        self.ffn_res_score = Linear(config.hidden_size, 1, bias=False)
        self.attn_res_score.weight._keep_float32 = True  # type: ignore[attr-defined]
        self.ffn_res_score.weight._keep_float32 = True  # type: ignore[attr-defined]


class KimiK31TextModel(KimiK3TextModel):
    def __init__(self, config: KimiK31Config):
        nn.Module.__init__(self)
        self.config = config
        self.embed_tokens = embedding_for_config(config)
        self.layers = nn.ModuleList(
            [KimiK31DecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        )
        self._residual_eps = config.rms_norm_eps
        self.output_res_score = Linear(config.hidden_size, 1, bias=False)
        self.output_res_score.weight._keep_float32 = True  # type: ignore[attr-defined]
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self._dtype = config.dtype

    def forward(
        self,
        op,
        input_ids,
        attention_mask,
        position_ids,
        past_key_values,
        inputs_embeds=None,
    ):
        del position_ids
        hidden = self.embed_tokens(op, input_ids) if inputs_embeds is None else inputs_embeds
        shape_source = input_ids if input_ids is not None else op.Gather(hidden, 0, axis=-1)
        bias = create_attention_bias(op, shape_source, attention_mask, dtype=self._dtype)
        bank: list[ir.Value] = []
        present, captures = [], {}
        indices = self.config.output_layer_indices or []
        if len(set(indices)) != len(indices) or any(
            index < 0 or index >= len(self.layers) for index in indices
        ):
            raise ValueError("Kimi K3.1 capture indices must be unique decoder layer indices")
        for index, (layer, past) in enumerate(zip(self.layers, past_key_values)):
            hidden, bank, state = layer(op, hidden, bank, bias, attention_mask, past)
            present.append(state)
            if index in indices:
                if index + 1 < len(self.layers):
                    next_layer = self.layers[index + 1]
                    assert isinstance(next_layer, KimiK31DecoderLayer)
                    # The next consumer owns the mixture weights. Preserve its
                    # naming scope even though this is an auxiliary graph tap.
                    op.builder.push_module(
                        f"layers.{index + 1}", type(next_layer).__qualname__
                    )
                    try:
                        captures[index] = KimiK3DecoderLayer._mix(
                            op, hidden, bank, next_layer.attn_res_score, self._residual_eps
                        )
                    finally:
                        op.builder.pop_module()
                else:
                    captures[index] = KimiK3DecoderLayer._mix(
                        op, hidden, bank, self.output_res_score, self._residual_eps
                    )
        hidden = KimiK3DecoderLayer._mix(
            op, hidden, bank, self.output_res_score, self._residual_eps
        )
        result = self.norm(op, hidden), present
        return (*result, [captures[index] for index in indices]) if indices else result


class KimiK31CausalLMModel(KimiK3CausalLMModel):
    """Kimi K3.1 Pro GGUF text decoder: KDA, latent gated DSA and selected SiTU."""

    default_task = "kimi-k31-text-generation"
    category = "Mixture of Experts"
    config_class = KimiK31Config

    def __init__(self, config: KimiK31Config):
        nn.Module.__init__(self)
        if (
            config.layer_types is None
            or len(config.layer_types) != config.num_hidden_layers
            or set(config.layer_types) - {"kimi_k3_attention", "full_attention"}
            or not config.use_dsa
            or config.index_topk_freq != 1
            or config.index_skip_topk_offset != 1
        ):
            raise ValueError("Kimi K3.1 requires its complete per-layer KDA/NoPE-DSA schedule")
        if config.dtype not in (ir.DataType.FLOAT, ir.DataType.BFLOAT16):
            raise ValueError("Kimi K3.1 supports only f32/bf16 graph computation")
        if config.tie_word_embeddings or config.quantization is not None:
            raise ValueError("Kimi K3.1 requires untied, original-byte ONNX-standard weights")
        self.config = config
        # The base class infers a tied-head type even for untied configurations.
        self.lm_head = Linear(config.hidden_size, config.vocab_size, bias=False)  # type: ignore[assignment]
        self._replace_text_model(KimiK31TextModel(config))
        if config.vision_config_fields is not None:
            from mobius.models._kimi_k31_vision import KimiK31Projector, KimiK31VisionTower

            if (
                config.vision_config_fields["text_hidden_size"] != config.hidden_size
                or config.vision_config_fields["mm_hidden_size"]
                != config.vision_config_fields["vt_hidden_size"]
            ):
                raise ValueError("Kimi K3.1 vision/projector/decoder widths must align")
            self.vision_tower = KimiK31VisionTower(config.vision_config_fields, config.dtype)
            self.mm_projector = KimiK31Projector(config.vision_config_fields)

    def forward(
        self,
        op,
        input_ids,
        attention_mask,
        position_ids,
        past_key_values=None,
        inputs_embeds=None,
    ):
        if inputs_embeds is None:
            return super().forward(
                op, input_ids, attention_mask, position_ids, past_key_values
            )
        result = self.model(
            op,
            input_ids,
            attention_mask,
            position_ids,
            past_key_values,
            inputs_embeds=inputs_embeds,
        )
        hidden, present = result[:2]
        logits = self.lm_head(op, hidden)
        return (logits, present, result[2]) if len(result) == 3 else (logits, present)
