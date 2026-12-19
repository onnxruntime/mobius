# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Base causal language model for standard decoder-only transformers.

Provides TextModel (embedding + decoder layers + norm) and CausalLMModel
(TextModel + LM head). Directly used by Llama, Qwen2, Mistral, and other
architectures that follow the standard GQA + RoPE pattern.

Replicates HuggingFace's LlamaForCausalLM / MistralForCausalLM /
Qwen2ForCausalLM structure.
"""

from __future__ import annotations

import logging

import onnx_ir as ir
import torch
from onnxscript import OpBuilder, nn

from mobius._build_context import (
    ep_capabilities,
    get_build_dtype,
    is_prefill_prefix_pruning_enabled,
)
from mobius._configs import ArchitectureConfig, CausalLMConfig, QuantizedWeightFormat
from mobius._flags import flags
from mobius._weight_utils import preprocess_quantized_weights
from mobius.components import (
    DecoderLayer,
    Embedding,
    FusedGateUpMLP,
    LayerNorm,
    Linear,
    QuantizedEmbedding,
    RMSNorm,
    TiedQuantizedLMHead,
    create_padding_mask,
    create_static_cache_attention_bias,
    initialize_rope,
    make_quantized_linear_factory,
)
from mobius.components._attention import GQAContext, StaticCacheState
from mobius.components._rotary_embedding import BaseRope, _MRopeBase

logger = logging.getLogger(__name__)


def effective_tie_word_embeddings(config: ArchitectureConfig) -> bool:
    """Return the effective embedding/head tie declared by model or quantizer metadata.

    Olive may clear the top-level flag after quantizing a tied table, while
    preserving the tie in ``quantization.tie_word_embeddings``. A top-level
    false value therefore does not override an explicit quantization-level tie.
    """
    quantization = getattr(config, "quantization", None)
    return bool(
        getattr(config, "tie_word_embeddings", False)
        or (quantization is not None and getattr(quantization, "tie_word_embeddings", False))
    )


def linear_class_for_config(config: ArchitectureConfig):
    """Return the configured quantized linear factory, or ``None`` for float."""
    qc = getattr(config, "quantization", None)
    if (
        qc is None
        or qc.quant_method == "none"
        or qc.weight_format is not QuantizedWeightFormat.INTEGER_AFFINE
    ):
        return None
    zp_dtype = config.dtype if getattr(qc, "float_zero_point", False) else ir.DataType.UINT8
    return make_quantized_linear_factory(
        bits=qc.bits,
        block_size=qc.group_size,
        has_zero_point=not qc.sym,
        zero_point_dtype=zp_dtype,
    )


def embedding_for_config(config: ArchitectureConfig):
    """Create the float or block-quantized token embedding declared by config."""
    qc = getattr(config, "quantization", None)
    if qc is not None and getattr(qc, "quantize_embeddings", False):
        return QuantizedEmbedding(
            config.vocab_size,
            config.hidden_size,
            bits=qc.bits,
            block_size=qc.group_size,
            has_zero_point=not qc.sym,
            padding_idx=config.pad_token_id,
        )
    return Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)


class TextModel(nn.Module):
    """Base text model with embedding, decoder layers, and final norm."""

    def __init__(self, config: ArchitectureConfig, mlp_class: type | None = None):
        super().__init__()
        self.config = config
        self._dtype = config.dtype
        # When non-empty, the forward pass additionally returns the
        # post-residual outputs of the listed decoder layers (before the
        # final ``self.norm``).  See ``ArchitectureConfig.output_layer_indices``
        # for the index convention. ``None``/empty preserves the legacy
        # 2-tuple return.
        self.output_layer_indices: list[int] | None = (
            list(getattr(config, "output_layer_indices", None) or []) or None
        )

        # If the config has quantization, swap Linear for QuantizedLinear
        # in all decoder layer projections (Attention Q/K/V/O + MLP).
        linear_class = linear_class_for_config(config)
        self.embed_tokens = embedding_for_config(config)
        self.layers = nn.ModuleList(
            [
                DecoderLayer(config, linear_class=linear_class, mlp_class=mlp_class)
                for _ in range(config.num_hidden_layers)
            ]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = initialize_rope(config)

        # Sliding-window models declare a local-attention span; it drives the
        # optional static-cache float bias (flags.static_cache_bias). Standard
        # full-attention models leave this None, so the bias path is a no-op
        # for them even when the flag is set.
        self._sliding_window: int | None = getattr(config, "sliding_window", None)

    def _maybe_static_cache_bias(
        self,
        op: OpBuilder,
        seq_len_source: ir.Value,
        past_key_values: list | None,
    ) -> ir.Value | None:
        """Optionally build the static-cache float additive attention bias.

        Returns ``None`` (maskless ``is_causal=1`` default) unless ALL hold:
          * ``flags.static_cache_bias`` is set, AND
          * the model declares a bias need (``self._sliding_window`` is set), AND
          * the cache is the opset-24 external cache (``StaticCacheState``).

        When emitted, the bias is a ``(B, 1, S_q, max_seq_len)`` additive mask
        keyed on absolute query positions with KV validity
        ``slot < nonpad_kv_seqlen``; ``_apply_attention`` then pairs it with
        ``is_causal=0``. The ``write_indices`` / ``nonpad_kv_seqlen`` graph
        inputs are shared across all layers, so the first layer's cache state
        carries them.

        Args:
            seq_len_source: An always-present ``[B, S_q, ...]`` tensor (e.g.
                ``hidden_states``) whose dim 1 is the query length ``S_q``. Using
                this instead of ``input_ids`` keeps the bias enabled for
                ``inputs_embeds``-driven forwards (where ``input_ids`` is None).
        """
        if not flags.static_cache_bias or self._sliding_window is None:
            return None
        if not past_key_values:
            return None
        first = past_key_values[0]
        if not isinstance(first, StaticCacheState):
            return None

        # Static cache KV axis width is a concrete int: [B, max_seq_len, kv_hidden].
        # Guard against a symbolic dim, which would otherwise raise an opaque
        # TypeError downstream. Static-cache always allocates a fixed width today.
        max_seq_len = first.key_cache.shape[1]
        if not isinstance(max_seq_len, int):
            raise TypeError(
                "static-cache bias requires a concrete key_cache KV dimension "
                f"(axis 1), but got symbolic dim {max_seq_len!r}. The static "
                "cache must be allocated with a fixed max_seq_len."
            )
        # S_q lives at dim 1 of both input_ids ([B, S_q]) and hidden_states
        # ([B, S_q, hidden]), so the bias works for either forward entry point.
        seq_len = op.Shape(seq_len_source, start=1, end=2)  # (1,) int64 == [S_q]
        return create_static_cache_attention_bias(
            op,
            write_indices=first.write_indices,
            seq_len=seq_len,
            nonpad_kv_seqlen=first.nonpad_kv_seqlen,
            max_seq_len=max_seq_len,
            sliding_window=self._sliding_window,
            dtype=self._dtype,
        )

    def forward(
        self,
        op: OpBuilder,
        input_ids: ir.Value,
        attention_mask: ir.Value | None,
        position_ids: ir.Value,
        past_key_values: list | None = None,
        inputs_embeds: ir.Value | None = None,
        deepstack_embeds: list | None = None,
    ):
        from mobius.components._paged_attention import DensePagedState

        if inputs_embeds is not None:
            hidden_states = inputs_embeds
        else:
            hidden_states = self.embed_tokens(op, input_ids)

        paged = bool(past_key_values and isinstance(past_key_values[0], DensePagedState))
        attention_bias: GQAContext | ir.Value | None
        if paged:
            rope = self.rotary_emb
            if not isinstance(rope, BaseRope) or isinstance(rope, _MRopeBase):
                raise ValueError("Dense PagedAttention requires standard 1D RoPE tables.")
            # Realize the parameter tables without gathering per-token embeddings.
            rope(op, op.Unsqueeze(op.Constant(value_ints=[0]), [0]))
            cos = op.Cast(rope.cos_cache, to=self._dtype)
            sin = op.Cast(rope.sin_cache, to=self._dtype)
            assert past_key_values is not None
            past_key_values = [
                DensePagedState(
                    state.key_cache,
                    state.value_cache,
                    state.cumulative_sequence_lengths,
                    state.past_sequence_lengths,
                    state.block_table,
                    state.attention_metadata,
                    cos,
                    sin,
                )
                for state in past_key_values
            ]
            position_embeddings = None
            attention_bias = None
        # Determine whether to emit GroupQueryAttention directly.
        # Conditions:
        #  - attention_mask present: static-cache mode passes None; GQA requires seqlens_k.
        #  - EP gqa_dtypes: EP must declare GQA support for the build dtype (cuda/f16,
        #    cpu/f32, etc.). Default EP has gqa_dtypes={} so GQA is never emitted.
        #  - supports_fused_rope: EP must handle do_rotary=1 inside GQA. DML has
        #    gqa_dtypes={FLOAT16} but supports_fused_rope=False, so it uses the
        #    RotaryAttentionToGQA rewrite + SeparateRoPE path instead.
        #  - BaseRope (not _MRopeBase): standard 1D RoPE tables are required.
        #    _MRopeBase subclasses (ChunkedMRope for Qwen2.5-VL, InterleavedMRope for
        #    Qwen3-VL/Qwen3.5) use 3D position_ids; GQA do_rotary=1 only implements 1D
        #    RoPE, so those models must fall through to the RotaryAttentionToGQA rule.
        caps = ep_capabilities()
        dtype = get_build_dtype()
        use_gqa = (
            not paged
            and attention_mask is not None
            and dtype in caps.gqa_dtypes
            and caps.supports_fused_rope
            and isinstance(self.rotary_emb, BaseRope)
            and not isinstance(self.rotary_emb, _MRopeBase)
        )

        if use_gqa:
            # Call rotary_emb to realize cos_cache / sin_cache as ONNX graph
            # initializers (onnxscript registers parameters on module __call__).
            # The returned gathered embeddings are discarded — GroupQueryAttention
            # will index the full tables itself via do_rotary=1.
            self.rotary_emb(op, position_ids)

            # Build GQAContext from the cos/sin parameter tables and a
            # seqlens_k / total_seq_len pair derived from attention_mask.
            # Access cos_cache / sin_cache directly as ir.Value to avoid
            # creating dead Gather(cos_cache, position_ids) nodes.
            #
            # seqlens_k[b] = sum(attention_mask[b]) - 1 = last valid KV index.
            # total_seq_len = attention_mask.shape[1] = past + current len.
            one_i32 = op.Constant(value_int=1)
            seqlens_k = op.Cast(
                op.Sub(op.ReduceSum(attention_mask, [1], keepdims=0), one_i32),
                to=ir.DataType.INT32,
            )  # [batch] INT32
            total_seq_len = op.Cast(
                op.Gather(op.Shape(attention_mask), 1),
                to=ir.DataType.INT32,
            )  # scalar INT32

            cos_cache = self.rotary_emb.cos_cache  # [max_seq, rotary_dim]
            sin_cache = self.rotary_emb.sin_cache
            if getattr(self.rotary_emb, "has_long_cache", False):
                # LongRoPE stores [short | long] tables and GroupQueryAttention indexes rows by
                # absolute position, so slice the half HF would use for this forward: long once
                # the sequence exceeds the original context.
                original = self.rotary_emb.original_max_position_embeddings
                total_i64 = op.Gather(op.Shape(attention_mask), op.Constant(value_ints=[1]))
                start = op.Mul(
                    op.Cast(
                        op.Greater(total_i64, op.Constant(value_ints=[original])),
                        to=ir.DataType.INT64,
                    ),
                    op.Constant(value_ints=[original]),
                )
                end = op.Add(start, total_i64)
                axes = op.Constant(value_ints=[0])
                cos_cache = op.Slice(cos_cache, start, end, axes)
                sin_cache = op.Slice(sin_cache, start, end, axes)

            attention_bias = GQAContext(
                seqlens_k=seqlens_k,
                total_seq_len=total_seq_len,
                cos_cache=cos_cache,
                sin_cache=sin_cache,
                local_window_size=self._gqa_local_window_size(),
            )
            # position_embeddings not needed: GroupQueryAttention handles RoPE
            # internally via do_rotary=1. Passing None skips apply_rotary_pos_emb
            # in Attention.forward() (which checks `if position_embeddings is not None`).
            position_embeddings = None
        elif not paged:
            # This path (CPU fp32, DML, non-fused RoPE, mRoPE, static cache)
            # builds at most a bool padding mask; it has no way to express a
            # sliding window. Warn if the model expects one so the divergence
            # from HuggingFace for sequences longer than the window is not
            # silent. (For seq <= window the result is identical regardless.)
            if self._gqa_local_window_size() > 0:
                logger.warning(
                    "Model declares a uniform sliding window "
                    "(sliding_window=%s) but is being built through a non-GQA "
                    "attention path (build dtype=%s); the exported graph uses "
                    "full causal attention and will diverge from HuggingFace "
                    "for sequences longer than the window. Build with a "
                    "GQA-capable execution provider/dtype (e.g. CUDA or DML "
                    "with float16/bfloat16) to apply the window.",
                    getattr(self.config, "sliding_window", None),
                    dtype,
                )
            # NoPE models (e.g. NemotronH, GraniteMoeHybrid) have
            # ``rotary_emb = None`` because ``initialize_rope`` returned
            # ``None`` for ``config.rope_type is None``. Skip building
            # position_embeddings so that Attention.forward sees
            # ``position_embeddings=None`` and does not apply rotary encoding.
            if self.rotary_emb is not None:
                position_embeddings = self.rotary_emb(op, position_ids)
            else:
                position_embeddings = None

            # When attention_mask is None (static cache mode), skip mask
            # creation entirely — the Attention op uses is_causal=1 instead.
            # When present, create a bool padding mask. Causal masking is
            # handled by is_causal=1 on the Attention op (set in
            # _apply_attention), so we only need padding information here.
            if attention_mask is not None:
                attention_bias = create_padding_mask(
                    op,
                    input_ids=hidden_states if input_ids is None else input_ids,
                    attention_mask=attention_mask,
                )
            else:
                attention_bias = self._maybe_static_cache_bias(
                    op, hidden_states, past_key_values
                )

        present_key_values = []
        output_layer_indices = getattr(self, "output_layer_indices", None)
        if output_layer_indices is not None:
            num_layers = len(self.layers)
            if len(set(output_layer_indices)) != len(output_layer_indices):
                raise ValueError(
                    f"output_layer_indices must not contain duplicates: {output_layer_indices}"
                )
            out_of_range = [i for i in output_layer_indices if not 0 <= i < num_layers]
            if out_of_range:
                raise ValueError(
                    f"output_layer_indices {out_of_range} out of range [0, {num_layers})"
                )
        capture_set = set(output_layer_indices or ())
        captured_by_index: dict[int, ir.Value] = {}
        past_kvs = past_key_values or [None] * len(self.layers)
        for layer_idx, (layer, past_kv) in enumerate(zip(self.layers, past_kvs)):
            hidden_states, present_kv = layer(
                op,
                hidden_states=hidden_states,
                attention_bias=attention_bias,
                position_embeddings=position_embeddings,
                past_key_value=past_kv,
            )
            present_key_values.append(present_kv)

            # DeepStack (Qwen3-VL family): add pre-scattered intermediate
            # vision features to the hidden states of the first ``D`` decoder
            # layers, where ``D = len(deepstack_embeds)``.  Each entry is a
            # full-length ``[batch, seq, hidden]`` tensor that is zero at
            # non-image positions, so a plain Add reproduces HuggingFace's
            # "inject at visual token positions" semantics.  ``deepstack_embeds``
            # is ``None`` for every non-DeepStack model, making this inert.
            #
            # Injected BEFORE the intermediate-hidden-state capture below so
            # ``output_layer_indices`` observes the post-injection tensor that
            # the model actually propagates to the next layer.  This matches
            # HuggingFace ``output_hidden_states`` semantics, where
            # ``hidden_states[k + 1]`` is layer ``k``'s output with the DeepStack
            # contribution already added.
            if deepstack_embeds is not None and layer_idx < len(deepstack_embeds):
                hidden_states = op.Add(hidden_states, deepstack_embeds[layer_idx])

            if layer_idx in capture_set:
                captured_by_index[layer_idx] = hidden_states

        hidden_states = self.norm(op, hidden_states)
        if output_layer_indices is not None:
            # Build in the user-supplied order so the caller can rely on
            # ``zip(config.output_layer_indices, intermediate_hidden_states)``.
            # Indices are validated above, so every requested layer is present.
            ordered = [captured_by_index[idx] for idx in output_layer_indices]
            return hidden_states, present_key_values, ordered
        return hidden_states, present_key_values

    def _gqa_local_window_size(self) -> int:
        """Sliding-window size to pass to GroupQueryAttention, or -1 if unused.

        GQA's ``local_window_size=W`` masks each query to the most recent ``W``
        keys (positions ``[i-W+1, i]``), which matches HuggingFace's
        ``sliding_window=W`` semantics exactly. The global GQAContext built here
        is shared by every layer, so this only applies when the model uses a
        *uniform* sliding window across all layers. Models with alternating
        full/sliding layers (Gemma2/3/4, gpt-oss) use custom model classes with
        per-layer masks and do not take this path.

        ``-1`` is ORT's documented sentinel for "no local window" (full causal
        attention); it is returned whenever the window is absent, non-positive,
        or cannot be represented by a single global window.
        """
        sliding_window = getattr(self.config, "sliding_window", None)
        if not sliding_window or sliding_window <= 0:
            return -1
        # A single global window can only stand in for the per-layer schedule
        # when every layer slides. Treat an empty, partial, or mixed
        # ``layer_types`` (some "full_attention", some "sliding_attention") as
        # non-uniform and leave the window disabled.
        layer_types = getattr(self.config, "layer_types", None)
        if layer_types is not None:
            num_layers = getattr(self.config, "num_hidden_layers", None)
            if len(layer_types) != num_layers or any(
                t != "sliding_attention" for t in layer_types
            ):
                return -1
        return int(sliding_window)


class CausalLMModel(nn.Module):
    """Standard causal language model with TextModel backbone and LM head.

    Compatible with Llama 2/3, Mistral, Qwen2/2.5, and other architectures
    that follow the standard decoder-only transformer pattern with GQA and RoPE.

    Replicates HuggingFace's ``LlamaForCausalLM``, ``MistralForCausalLM``,
    ``Qwen2ForCausalLM``, etc.

    Inputs: input_ids, attention_mask, position_ids, past_key_values.
    Outputs: logits (batch, seq_len, vocab_size), present_key_values.
    """

    default_task: str = "text-generation"
    category: str = "Text Generation"
    config_class: type = CausalLMConfig

    def __init__(self, config: ArchitectureConfig):
        super().__init__()
        self.config = config
        self.model = TextModel(config)

        qc = getattr(config, "quantization", None)
        quantize_lm_head = qc is not None and getattr(qc, "quantize_lm_head", False)
        embed_quantized = qc is not None and getattr(qc, "quantize_embeddings", False)
        # Olive RTN may quantize+tie the head while clearing the model's
        # top-level tie flag; recover it from the quantization config.
        tie = effective_tie_word_embeddings(config)
        if tie and quantize_lm_head != embed_quantized:
            raise ValueError(
                "Tied embeddings and LM heads must use compatible storage: "
                "quantize_embeddings and quantize_lm_head must either both be true "
                "or both be false."
            )

        if quantize_lm_head and embed_quantized and tie:
            # Tied quantized head: share the embedding's packed table and quant
            # params (one initializer each), reshaping to the MatMulNBits layout.
            self.lm_head = TiedQuantizedLMHead(
                self.model.embed_tokens, config.hidden_size, config.vocab_size
            )
        elif quantize_lm_head:
            # Untied quantized head (Olive RTN lm_head: true, not tied).
            zp_dtype = (
                config.dtype if getattr(qc, "float_zero_point", False) else ir.DataType.UINT8
            )
            lm_head_class = make_quantized_linear_factory(
                bits=qc.bits,
                block_size=qc.group_size,
                has_zero_point=not qc.sym,
                zero_point_dtype=zp_dtype,
            )
            self.lm_head = lm_head_class(config.hidden_size, config.vocab_size, bias=False)
        else:
            self.lm_head = Linear(config.hidden_size, config.vocab_size, bias=False)
            # Share a single ONNX initializer: lm_head and embed_tokens point
            # to the same nn.Parameter so only one ir.Value appears in the
            # graph. Only valid when both are unquantized float tables;
            # quantized embed/head use different packed layouts and are tied
            # by sharing Parameters in TiedQuantizedLMHead above.
            if tie and not embed_quantized:
                self.lm_head.weight = self.model.embed_tokens.weight

    def _replace_text_model(self, model: nn.Module) -> None:
        """Replace the text model while preserving tied embedding/head parameters."""
        self.model = model
        if isinstance(self.lm_head, TiedQuantizedLMHead):
            self.lm_head = TiedQuantizedLMHead(
                self.model.embed_tokens,
                self.config.hidden_size,
                self.config.vocab_size,
            )
        elif (
            effective_tie_word_embeddings(self.config)
            and isinstance(self.lm_head, Linear)
            and isinstance(self.model.embed_tokens, Embedding)
        ):
            self.lm_head.weight = self.model.embed_tokens.weight

    def forward(
        self,
        op: OpBuilder,
        input_ids: ir.Value,
        attention_mask: ir.Value | None,
        position_ids: ir.Value,
        past_key_values: list | None = None,
    ):
        result = self.model(
            op,
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
        )
        emit_final_hidden = self.config.output_final_hidden_state
        if len(result) == 3:
            hidden_states, present_key_values, intermediate_hidden_states = result
            hidden_states = _retain_last_sequence_token(op, hidden_states)
            logits = self.lm_head(op, hidden_states)
            if emit_final_hidden:
                return logits, present_key_values, intermediate_hidden_states, hidden_states
            return logits, present_key_values, intermediate_hidden_states
        hidden_states, present_key_values = result
        hidden_states = _retain_last_sequence_token(op, hidden_states)
        logits = self.lm_head(op, hidden_states)
        if emit_final_hidden:
            return logits, present_key_values, None, hidden_states
        return logits, present_key_values

    def preprocess_weights(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """Preprocess the state_dict to match the model's expected keys."""
        qc = self.config.quantization_for("model")
        return preprocess_quantized_weights(
            state_dict,
            qc,
            tie_embeddings=effective_tie_word_embeddings(self.config),
            qmoe_target_path=None,
            defer_non_expert_sidecars=(
                self.config.component_quantization is not None
                or (qc is not None and qc.has_module_plan)
            ),
        )


def _retain_last_sequence_token(op: OpBuilder, hidden_states: ir.Value) -> ir.Value:
    """Retain only the final sequence position when prefill-prefix pruning is active."""
    if not is_prefill_prefix_pruning_enabled():
        return hidden_states
    last_hidden = op.Gather(hidden_states, op.Constant(value_int=-1), axis=1)
    return op.Unsqueeze(last_hidden, op.Constant(value_ints=[1]))


class LayerNormTextModel(TextModel):
    """TextModel variant that uses LayerNorm (with bias) instead of RMSNorm.

    Used by models such as Cohere, StarCoder2, and StableLM where HuggingFace
    uses ``nn.LayerNorm`` (mean-centering + std-normalisation with learnable
    weight and bias) rather than the bias-free RMS normalisation.
    """

    def __init__(self, config: ArchitectureConfig):
        super().__init__(config)
        # Replace per-layer norms: DecoderLayer defaults to RMSNorm; override with LayerNorm.
        qc = getattr(config, "quantization", None)
        linear_class = None
        if qc is not None and qc.quant_method != "none":
            zp_dtype = (
                config.dtype if getattr(qc, "float_zero_point", False) else ir.DataType.UINT8
            )
            linear_class = make_quantized_linear_factory(
                bits=qc.bits,
                block_size=qc.group_size,
                has_zero_point=not qc.sym,
                zero_point_dtype=zp_dtype,
            )
        self.layers = nn.ModuleList(
            [
                DecoderLayer(config, linear_class=linear_class, norm_class=LayerNorm)
                for _ in range(config.num_hidden_layers)
            ]
        )
        # Replace final norm with LayerNorm (weight + bias).
        self.norm = LayerNorm(config.hidden_size, eps=config.rms_norm_eps)


class LayerNormCausalLMModel(CausalLMModel):
    """CausalLM variant that uses LayerNorm instead of RMSNorm.

    Drop-in replacement for ``CausalLMModel`` for architectures where
    HuggingFace uses standard ``nn.LayerNorm`` (weight + bias) in place of the
    bias-free RMSNorm used by most Llama-family models.

    Used by: Cohere, Cohere2, StarCoder2, StableLM.

    Replicates HuggingFace's ``CohereForCausalLM``, ``Starcoder2ForCausalLM``,
    and ``StableLmForCausalLM``.
    """

    def __init__(self, config: ArchitectureConfig):
        super().__init__(config)
        # Replace TextModel with the LayerNorm-based variant.
        self._replace_text_model(LayerNormTextModel(config))


class FusedGateUpCausalLMModel(CausalLMModel):
    """CausalLM variant that keeps gate_up_proj fused (no weight splitting).

    Use this instead of ``CausalLMModel`` for architectures where HuggingFace
    stores the gate and up projections as a single fused ``gate_up_proj``
    weight — e.g. Phi-3, Phi-4, and GLM.

    The MLP forward pass does a single ``gate_up_proj`` MatMul and splits the
    resulting activations, rather than splitting the weights at load time.
    This is robust to GPTQ int32-packed weights where dimension 0 is
    ``original / pack_factor`` and weight splitting would fail.

    ``preprocess_weights`` does NOT need to split ``gate_up_proj``.
    """

    def __init__(self, config: ArchitectureConfig):
        super().__init__(config)
        # Parameterize TextModel to use FusedGateUpMLP for each decoder layer.
        self.model = TextModel(config, mlp_class=FusedGateUpMLP)
