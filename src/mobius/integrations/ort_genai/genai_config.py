# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Generate genai_config.json for onnxruntime-genai.

This module takes an ``ArchitectureConfig`` (or ``BaseModelConfig``) and a
model type string and produces the config dict that onnxruntime-genai
expects.
"""

from __future__ import annotations

import json
import os
from typing import Any

import onnx_ir as ir

from mobius._flags import flags
from mobius.components._paged_attention import PAGED_BLOCK_SIZE
from mobius.tasks._causal_lm import DENSE_PAGED_MODEL_TYPES


def _validate_dense_paged_engine_ep(ep: str, dtype: ir.DataType | None) -> None:
    if ep != "cuda":
        raise ValueError(
            "ORT GenAI dense PagedAttention Engine export requires CUDA; "
            "WebGPU page allocation is unsupported."
        )
    if dtype != ir.DataType.FLOAT16:
        raise ValueError(
            "ORT GenAI dense PagedAttention Engine export requires FP16; "
            "BF16 is disabled pending full-logit numerical parity validation."
        )


_SPECIALIZED_DECODER_MODEL_TYPES = {
    "gpt2": "gpt2",
    "lfm2": "lfm2",
    "lfm2_vl": "lfm2",
}
_LONGROPE_DECODER_MODEL_TYPES = frozenset({"phi3", "phi3small", "phimoe"})


def _default_decoder_inputs(
    *,
    is_vlm: bool,
) -> dict[str, str]:
    """Return decoder input name mapping for genai_config.json."""
    inputs: dict[str, str] = {
        "attention_mask": "attention_mask",
        "position_ids": "position_ids",
        "past_key_names": "past_key_values.%d.key",
        "past_value_names": "past_key_values.%d.value",
    }
    # VLM decoders receive inputs_embeds; LLM decoders receive input_ids
    if is_vlm:
        inputs["inputs_embeds"] = "inputs_embeds"
    else:
        inputs["input_ids"] = "input_ids"
    return inputs


def _default_decoder_outputs() -> dict[str, str]:
    """Return decoder output name mapping for genai_config.json."""
    return {
        "logits": "logits",
        "present_key_names": "present.%d.key",
        "present_value_names": "present.%d.value",
    }


_SHARE_BUFFER_MAX_LENGTH_CAP = 4096


def _default_search_params(
    *,
    ep: str,
    context_length: int,
    supports_in_place_kv_cache: bool | None = None,
) -> dict[str, Any]:
    """Return sensible default search parameters.

    Args:
        ep: Execution provider (``"cpu"``, ``"cuda"``, ``"dml"``,
            ``"webgpu"``, ``"trt-rtx"``).  Capability flags are read from
            :data:`~mobius._execution_providers.ep_registry`.
        context_length: Model context window; used as the default
            ``max_length`` for generation so the limit matches the model.
        supports_in_place_kv_cache: When ``True`` / ``False``, forces
            ``past_present_share_buffer`` regardless of the EP flag.
            ORT GenAI's shared-buffer mode requires the decoder graph to
            update the KV cache *in place* — only the
            ``com.microsoft.GroupQueryAttention`` op does that.  The
            standard ONNX ``Attention`` op concatenates past/new K,V into
            a dynamically-sized tensor, which is incompatible with the
            pre-allocated buffer mode. When ``None`` (legacy callers),
            falls back to the EP capability flag.
    """
    from mobius._execution_providers import ep_registry

    caps = ep_registry.get(ep)
    if supports_in_place_kv_cache is None:
        share_buffer = caps.supports_past_present_share_buffer if caps is not None else False
    else:
        share_buffer = supports_in_place_kv_cache
    cap_length = caps.cap_kv_buffer_max_length if caps is not None else False
    if share_buffer and cap_length:
        # Memory-constrained EPs (e.g. WebGPU on consumer GPUs) pre-allocate
        # KV-cache for the full max_length at load time.  Cap the default to
        # avoid pre-allocating huge buffers (~8 GB for 128K-token models).
        # Users can raise the limit in genai_config.json for their device.
        # The cap only applies when buffer sharing is also active — without
        # sharing, the runtime grows the cache on demand and no cap is needed.
        max_length = min(context_length, _SHARE_BUFFER_MAX_LENGTH_CAP)
    else:
        max_length = context_length
    return {
        "do_sample": True,
        "early_stopping": True,
        "max_length": max_length,
        "min_length": 0,
        "num_beams": 1,
        "num_return_sequences": 1,
        "past_present_share_buffer": share_buffer,
        "repetition_penalty": 1.0,
        "temperature": 1.0,
        "top_k": 1,
        "top_p": 1.0,
    }


def _make_session_options(
    ep: str,
    *,
    enable_graph_capture: bool | None = None,
    provider_options: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Return session options with EP-specific provider_options.

    Args:
        ep: Execution provider name (e.g. ``"cpu"``, ``"cuda"``,
            ``"dml"``, ``"trt-rtx"``).
    """
    from mobius.integrations.ort_genai.ep_config import make_provider_options

    options = make_provider_options(
        ep,
        enable_graph_capture=enable_graph_capture,
    )
    if provider_options and options:
        next(iter(options[0].values())).update(provider_options)

    return {
        "log_id": "onnxruntime-genai",
        "provider_options": options,
    }


def _resolve_decoder_graph_capture(
    requested: bool | None,
    *,
    search: dict[str, Any],
    emitted_model_type: str,
) -> bool | None:
    """Resolve graph capture against the final decoder KV-cache contract."""
    past_present_share_buffer = search["past_present_share_buffer"]
    if not isinstance(past_present_share_buffer, bool):
        raise TypeError("past_present_share_buffer must be a boolean")
    num_beams = search["num_beams"]
    if isinstance(num_beams, bool) or not isinstance(num_beams, int):
        raise TypeError(f"num_beams must be an integer, got {num_beams!r}")
    if not past_present_share_buffer or (num_beams != 1 and emitted_model_type != "whisper"):
        return False
    return requested


class GenaiConfigGenerator:
    """Generates genai_config.json dicts for onnxruntime-genai.

    This class takes config fields as plain values (not model internals)
    and assembles the nested dict structure that ORT-GenAI expects.

    Args:
        model_type: The source architecture or specialized ORT-GenAI model type.
            Decoder-only configs emit ``"decoder"`` unless this value identifies
            a runtime-specific state ABI, or LongRoPE is explicitly requested.
            Multimodal configs retain the supplied pipeline type.
        vocab_size: Model vocabulary size.
        hidden_size: Decoder hidden dimension.
        num_hidden_layers: Number of decoder transformer layers.
        num_attention_heads: Number of query attention heads.
        num_key_value_heads: Number of KV heads (for GQA).
        head_dim: Size per attention head.
        context_length: Minimum context length written to
            ``genai_config.json``. Overridden upward by
            ``max_position_embeddings`` from the model config when that
            value is larger. Defaults to 4096.
        ep: Execution provider for ``session_options`` (e.g. ``"cpu"``,
            ``"cuda"``, ``"dml"``, ``"trt-rtx"``). Defaults to ``"cpu"``.
        bos_token_id: Beginning-of-sequence token ID.
        eos_token_id: End-of-sequence token ID(s).
        pad_token_id: Padding token ID.
        decoder_inputs: Explicit decoder input name mapping. When
            provided (e.g. from ONNX graph introspection), used
            directly instead of the default mapping from
            :func:`_default_decoder_inputs`. Must already include KV
            cache template entries (``past_key_names``,
            ``past_value_names``).
        decoder_outputs: Explicit decoder output mapping derived from the
            graph, including logits and present-cache templates.
        uses_longrope: Preserve a Phi-3-family specialized type because the
            runtime must recompute LongRoPE caches across the context threshold.
        has_specialized_topology: Preserve the supplied type for packages with
            auxiliary graphs or runtime-managed pipelines.
        dtype: Decoder cache dtype. Required for direct dense paged Engine
            generation (FP16 only); ``from_config`` derives it from the
            model config.
    """

    def __init__(
        self,
        model_type: str,
        *,
        vocab_size: int,
        hidden_size: int,
        num_hidden_layers: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        head_dim: int,
        context_length: int = 4096,
        ep: str = "cpu",
        bos_token_id: int | None = None,
        eos_token_id: int | list[int] | None = None,
        pad_token_id: int | None = None,
        decoder_inputs: dict[str, str] | None = None,
        decoder_outputs: dict[str, str] | None = None,
        decoder_filename: str | None = None,
        supports_in_place_kv_cache: bool | None = None,
        decoder_graph_capture: bool | None = None,
        layer_types: list[str] | None = None,
        conv_cache_size: int | None = None,
        sliding_window: dict[str, Any] | None = None,
        uses_longrope: bool = False,
        has_specialized_topology: bool = False,
        dense_paged: bool = False,
        dtype: ir.DataType | None = None,
    ):
        self.model_type = model_type
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.context_length = context_length
        self.ep = ep
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.pad_token_id = pad_token_id

        # Explicit decoder inputs (from graph introspection); None -> use defaults
        self._decoder_inputs = decoder_inputs
        self._decoder_outputs = decoder_outputs
        # Explicit decoder filename; None -> use "model.onnx"
        self._decoder_filename = decoder_filename
        # Whether the exported decoder ONNX graph supports in-place KV-cache
        # updates (i.e. uses ``com.microsoft.GroupQueryAttention`` rather than
        # the standard ``Attention`` op that concatenates). ``None`` falls back
        # to the EP capability flag, preserving existing behaviour for callers
        # that don't introspect the graph.
        self._supports_in_place_kv_cache = supports_in_place_kv_cache
        self._decoder_graph_capture = decoder_graph_capture
        self._layer_types = layer_types
        self._conv_cache_size = conv_cache_size
        self._sliding_window = sliding_window
        self._uses_longrope = uses_longrope
        self._has_specialized_topology = has_specialized_topology
        self._dense_paged = dense_paged
        self._dtype = dtype

        # Optional VLM fields (set via with_vision())
        self._vision: dict[str, Any] | None = None
        self._embedding: dict[str, Any] | None = None
        self._vlm_token_ids: dict[str, int] = {}
        self._special_token_ids: dict[str, int] = {}

        # Optional audio fields (set via with_audio())
        self._audio: dict[str, Any] | None = None

        # Search config overrides applied in generate()
        self._search_overrides: dict[str, Any] = {}

    @classmethod
    def from_config(
        cls,
        config: Any,
        model_type: str,
        *,
        context_length: int | None = None,
        ep: str = "cpu",
        bos_token_id: int | None = None,
        eos_token_id: int | list[int] | None = None,
        pad_token_id: int | None = None,
        decoder_inputs: dict[str, str] | None = None,
        decoder_outputs: dict[str, str] | None = None,
        decoder_filename: str | None = None,
        supports_in_place_kv_cache: bool | None = None,
        num_cache_layer_slots: int | None = None,
        sliding_window: dict[str, Any] | None = None,
        has_specialized_topology: bool = False,
    ) -> GenaiConfigGenerator:
        """Create a generator from a BaseModelConfig-like dataclass.

        Reads ``vocab_size``, ``hidden_size``, ``num_hidden_layers``,
        ``num_attention_heads``, ``num_key_value_heads``, and ``head_dim``
        from the config object. Token IDs and context_length can be
        overridden since they are often not on the model config.

        Args:
            num_cache_layer_slots: Number of globally indexed cache slots the
                exported decoder graph requires. Overrides
                ``config.num_hidden_layers`` for the ``num_hidden_layers``
                field written to ``genai_config.json``. This is smaller than
                the architecture count for KV-sharing models and retains global
                indices for hybrid KV/recurrent-cache models. ``None`` uses the
                config value.
        """
        pad = pad_token_id
        if pad is None:
            raw_pad = getattr(config, "pad_token_id", None)
            if raw_pad is not None and raw_pad != -42:
                pad = raw_pad

        max_pos = getattr(config, "max_position_embeddings", None)
        dense_paged = bool(
            getattr(config, "export_paged_attention", False)
            and getattr(config, "model_type", None) in DENSE_PAGED_MODEL_TYPES
        )
        if dense_paged:
            _validate_dense_paged_engine_ep(ep, config.dtype)
            if max_pos is None or max_pos <= 0 or max_pos == -42:
                raise ValueError("Dense PagedAttention requires a positive RoPE cache length.")
            if context_length is None:
                context_length = max_pos
            elif not 0 < context_length <= max_pos:
                raise ValueError(
                    "Dense PagedAttention context_length must be positive and no greater "
                    f"than its RoPE cache length ({max_pos})."
                )
        else:
            if context_length is None:
                context_length = 4096
            if max_pos and max_pos > 0 and max_pos != -42:
                context_length = max(context_length, max_pos)

        return cls(
            model_type,
            vocab_size=config.vocab_size,
            hidden_size=config.hidden_size,
            num_hidden_layers=(
                num_cache_layer_slots
                if num_cache_layer_slots is not None
                else config.num_hidden_layers
            ),
            num_attention_heads=config.num_attention_heads,
            num_key_value_heads=config.num_key_value_heads,
            head_dim=config.head_dim,
            context_length=context_length,
            ep=ep,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            pad_token_id=pad,
            decoder_inputs=decoder_inputs,
            decoder_outputs=decoder_outputs,
            decoder_filename=decoder_filename,
            supports_in_place_kv_cache=supports_in_place_kv_cache,
            layer_types=getattr(config, "layer_types", None),
            conv_cache_size=(
                getattr(config, "short_conv_kernel", 1) - 1
                if hasattr(config, "short_conv_kernel")
                else None
            ),
            sliding_window=sliding_window,
            uses_longrope=(
                model_type in _LONGROPE_DECODER_MODEL_TYPES
                and getattr(config, "rope_type", None) == "longrope"
                and not flags.longrope_always_long
            ),
            has_specialized_topology=has_specialized_topology,
            dense_paged=dense_paged,
            dtype=config.dtype if dense_paged else None,
        )

    def with_vision(
        self,
        *,
        image_token_id: int,
        filename: str = "vision_encoder/model.onnx",
        embedding_filename: str = "embedding/model.onnx",
        spatial_merge_size: int | None = 2,
        config_filename: str = "image_processor.json",
        input_names: dict[str, str] | None = None,
        output_names: dict[str, str] | None = None,
        embedding_input_names: dict[str, str] | None = None,
        embedding_output_names: dict[str, str] | None = None,
        vision_start_token_id: int | None = None,
        video_token_id: int | None = None,
        tokens_per_second: float | None = None,
        patch_size: int | None = None,
        window_size: int | None = None,
        vision_provider_options: dict[str, str] | None = None,
        embedding_provider_options: dict[str, str] | None = None,
    ) -> GenaiConfigGenerator:
        """Add VLM vision + embedding sections.

        Args:
            image_token_id: Token ID for image placeholders. Required —
                ORT-GenAI crashes without it.
            filename: Vision ONNX model filename.
            embedding_filename: Embedding ONNX model filename.
            spatial_merge_size: Spatial merge size for position ID
                computation. Set to ``None`` to omit (e.g. for Phi4MM
                which doesn't use spatial merge).
            config_filename: Vision processor config filename.
            input_names: Override vision model input name mapping.
                Defaults to pixel_values + image_grid_thw.
            output_names: Override vision model output name mapping.
                Defaults to image_features.
            embedding_input_names: Override embedding model input name
                mapping.  When provided (e.g. from ONNX graph
                introspection), used directly.  Defaults to
                input_ids + image_features.
            embedding_output_names: Override embedding model output name
                mapping. Defaults to inputs_embeds.
            vision_start_token_id: Token ID for ``<|vision_start|>``.
            video_token_id: Token ID for video placeholders.
            tokens_per_second: Video/image timestamp rate for Qwen3-VL.
            patch_size: Vision patch size.
            window_size: Vision window size.
            vision_provider_options: Provider option overrides merged into
                the EP defaults for the vision encoder session.
            embedding_provider_options: Provider option overrides merged into
                the EP defaults for the embedding session.

        Returns self for chaining.
        """
        if input_names is None:
            input_names = {
                "pixel_values": "pixel_values",
                "image_grid_thw": "image_grid_thw",
            }
        if output_names is None:
            output_names = {
                "image_features": "image_features",
            }
        if embedding_input_names is None:
            embedding_input_names = {
                "input_ids": "input_ids",
                "image_features": "image_features",
            }

        self._vision = {
            "filename": filename,
            "config_filename": config_filename,
            "inputs": input_names,
            "outputs": output_names,
            "session_options": _make_session_options(
                self.ep,
                enable_graph_capture=False,
                provider_options=vision_provider_options,
            ),
        }
        if spatial_merge_size is not None:
            self._vision["spatial_merge_size"] = spatial_merge_size
        if tokens_per_second is not None:
            self._vision["tokens_per_second"] = tokens_per_second
        if patch_size is not None:
            self._vision["patch_size"] = patch_size
        if window_size is not None:
            self._vision["window_size"] = window_size

        self._embedding = {
            "filename": embedding_filename,
            "inputs": embedding_input_names,
            "outputs": embedding_output_names
            if embedding_output_names is not None
            else {
                "inputs_embeds": "inputs_embeds",
            },
            "session_options": _make_session_options(
                self.ep,
                enable_graph_capture=False,
                provider_options=embedding_provider_options,
            ),
        }
        self._vlm_token_ids["image_token_id"] = image_token_id
        if vision_start_token_id is not None:
            self._vlm_token_ids["vision_start_token_id"] = vision_start_token_id
        if video_token_id is not None:
            self._vlm_token_ids["video_token_id"] = video_token_id
        return self

    def with_embedding(
        self,
        *,
        filename: str = "embedding/model.onnx",
        input_names: dict[str, str] | None = None,
        output_names: dict[str, str] | None = None,
        provider_options: dict[str, str] | None = None,
    ) -> GenaiConfigGenerator:
        """Add a standalone multimodal embedding stage.

        Args:
            filename: Embedding ONNX model filename.
            input_names: Override embedding model input name mapping.
                Defaults to input_ids + audio_features.
            output_names: Override embedding model output name mapping.
                Defaults to inputs_embeds.
            provider_options: Provider option overrides merged into the EP
                defaults for the embedding session.

        Returns self for chaining.
        """
        self._embedding = {
            "filename": filename,
            "inputs": input_names
            if input_names is not None
            else {
                "input_ids": "input_ids",
                "audio_features": "audio_features",
            },
            "outputs": output_names
            if output_names is not None
            else {"inputs_embeds": "inputs_embeds"},
            "session_options": _make_session_options(
                self.ep,
                enable_graph_capture=False,
                provider_options=provider_options,
            ),
        }
        return self

    def with_audio(
        self,
        *,
        audio_token_id: int | None = None,
        boa_token_id: int | None = None,
        filename: str = "audio_encoder/model.onnx",
        config_filename: str = "audio_processor.json",
        input_names: dict[str, str] | None = None,
        output_names: dict[str, str] | None = None,
    ) -> GenaiConfigGenerator:
        """Add audio model section for multimodal models.

        Args:
            audio_token_id: Token ID for audio placeholders.
            boa_token_id: Beginning-of-audio token ID.
            filename: Audio ONNX model filename.
            config_filename: Audio processor config filename. Must name a file
                that is actually written: ORT-GenAI loads it through
                ``OrtxCreateSpeechFeatureExtractor``, and rejects a speech
                section that sets ``filename`` without ``config_filename``.
                Note this is a *separate* file from the vision
                ``config_filename`` — the two are parsed by different APIs with
                different schemas and cannot be merged.
            input_names: Override audio model input name mapping.
                Defaults to audio_embeds + audio_sizes +
                audio_projection_mode.
            output_names: Override audio model output name mapping.
                Defaults to audio_features.

        Returns self for chaining.
        """
        if input_names is None:
            input_names = {
                "audio_embeds": "audio_embeds",
                "audio_sizes": "audio_sizes",
                "audio_projection_mode": "audio_projection_mode",
            }
        if output_names is None:
            output_names = {
                "audio_features": "audio_features",
            }

        self._audio = {
            "filename": filename,
            "config_filename": config_filename,
            "inputs": input_names,
            "outputs": output_names,
            "session_options": _make_session_options(
                self.ep,
                enable_graph_capture=False,
            ),
        }

        if audio_token_id is not None:
            self._vlm_token_ids["audio_token_id"] = audio_token_id
        if boa_token_id is not None:
            self._vlm_token_ids["boa_token_id"] = boa_token_id

        return self

    def with_special_tokens(self, **token_ids: int) -> GenaiConfigGenerator:
        """Add model-specific special token IDs."""
        reserved_token_ids = {"bos_token_id", "eos_token_id", "pad_token_id"}
        if reserved := reserved_token_ids & token_ids.keys():
            raise ValueError(f"Special tokens cannot override {', '.join(sorted(reserved))}")
        self._special_token_ids.update(token_ids)
        return self

    def generate(self) -> dict[str, Any]:
        """Generate the full genai_config.json dict."""
        is_multimodal = self._vision is not None or self._audio is not None
        if is_multimodal or self._has_specialized_topology:
            emitted_model_type = self.model_type
        elif self.model_type in _SPECIALIZED_DECODER_MODEL_TYPES:
            emitted_model_type = _SPECIALIZED_DECODER_MODEL_TYPES[self.model_type]
        elif self.model_type in _LONGROPE_DECODER_MODEL_TYPES and self._uses_longrope:
            emitted_model_type = self.model_type
        else:
            emitted_model_type = "decoder"

        search = _default_search_params(
            ep=self.ep,
            context_length=self.context_length,
            supports_in_place_kv_cache=self._supports_in_place_kv_cache,
        )
        if self.model_type in {"lfm2", "lfm2_vl"}:
            # ORT GenAI's LFM2 cache mixes fixed convolution windows with
            # dynamic attention KV; shared in-place KV buffers are unsupported.
            search["past_present_share_buffer"] = False
        search.update(self._search_overrides)
        if self._dense_paged:
            _validate_dense_paged_engine_ep(self.ep, self._dtype)
            if search["max_length"] > self.context_length:
                raise ValueError(
                    "Dense PagedAttention search.max_length cannot exceed the "
                    "exported RoPE context_length."
                )
            required_inputs = {
                "input_ids": "input_ids",
                "block_table": "block_table",
                "cumulative_sequence_lengths": "cumulative_sequence_lengths",
                "past_sequence_lengths": "past_sequence_lengths",
                "attention_metadata": "attention_metadata",
                "past_key_names": "past_key_values.%d.key",
                "past_value_names": "past_key_values.%d.value",
            }
            required_outputs = {
                "logits": "logits",
                "present_key_names": "present.%d.key",
                "present_value_names": "present.%d.value",
            }
            if (
                self._decoder_inputs != required_inputs
                or self._decoder_outputs != required_outputs
            ):
                raise ValueError(
                    "Dense PagedAttention requires complete graph-derived decoder "
                    "inputs and outputs."
                )
            search["past_present_share_buffer"] = True

        # Decoder section — use explicit inputs when available (from
        # graph introspection), otherwise fall back to defaults.
        if self._decoder_inputs is not None:
            decoder_inputs = dict(self._decoder_inputs)
        else:
            decoder_inputs = _default_decoder_inputs(is_vlm=is_multimodal)
        # ORT GenAI rejects CUDA graph capture with dynamically growing
        # past/present tensors, so resolve capture only after model-specific
        # rules and caller overrides finalize the shared-buffer setting.
        decoder_graph_capture = _resolve_decoder_graph_capture(
            self._decoder_graph_capture,
            search=search,
            emitted_model_type=emitted_model_type,
        )
        decoder_filename = "decoder/model.onnx" if is_multimodal else "model.onnx"
        decoder: dict[str, Any] = {
            "session_options": _make_session_options(
                self.ep,
                enable_graph_capture=decoder_graph_capture,
            ),
            "filename": self._decoder_filename or decoder_filename,
            "head_size": self.head_dim,
            "hidden_size": self.hidden_size,
            "inputs": decoder_inputs,
            "outputs": (
                dict(self._decoder_outputs)
                if self._decoder_outputs is not None
                else _default_decoder_outputs()
            ),
            "num_attention_heads": self.num_attention_heads,
            "num_hidden_layers": self.num_hidden_layers,
            "num_key_value_heads": self.num_key_value_heads,
        }
        if self.model_type in {"lfm2", "lfm2_vl"}:
            decoder["layer_types"] = self._layer_types or []
            decoder["conv_cache_size"] = (
                self._conv_cache_size if self._conv_cache_size is not None else 3
            )
            decoder["inputs"].setdefault("past_conv_names", "past_key_values.%d.conv_state")
            decoder["outputs"].setdefault("present_conv_names", "present.%d.conv_state")
        if self._sliding_window is not None:
            decoder["sliding_window"] = self._sliding_window
        # Model section
        model: dict[str, Any] = {
            "type": emitted_model_type,
            "vocab_size": self.vocab_size,
            "context_length": self.context_length,
            "decoder": decoder,
        }

        if self.bos_token_id is not None:
            model["bos_token_id"] = self.bos_token_id
        if self.eos_token_id is not None:
            model["eos_token_id"] = self.eos_token_id
        if self.pad_token_id is not None:
            model["pad_token_id"] = self.pad_token_id
        model.update(self._special_token_ids)

        # VLM sections
        if self._vision is not None:
            model["vision"] = self._vision
        if self._embedding is not None:
            # Add audio_features to embedding inputs when speech is
            # enabled and not already present (graph-introspected
            # inputs already include it).
            if self._audio is not None and "audio_features" not in self._embedding["inputs"]:
                self._embedding["inputs"]["audio_features"] = "audio_features"
            model["embedding"] = self._embedding
        if self._audio is not None:
            model["speech"] = self._audio
        model.update(self._vlm_token_ids)

        result = {
            "model": model,
            "search": search,
        }
        if self._dense_paged:
            result["engine"] = {
                "dynamic_batching": {
                    "block_size": PAGED_BLOCK_SIZE,
                    "gpu_utilization_factor": 0.6,
                    "max_batch_size": 100,
                }
            }
        return result

    def write(self, output_dir: str) -> str:
        """Write genai_config.json to the output directory.

        Returns the path to the written file.
        """
        config = self.generate()
        path = os.path.join(output_dir, "genai_config.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=4)
        return path
