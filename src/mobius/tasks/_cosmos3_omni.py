# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Graph builder tasks for Wan VAE, Cosmos3 AVAE Audio Decoder, and Cosmos3 MoT.

All tasks emit standard ONNX graphs respecting the active build opset
(including opset 29 via ``override_flags(experimental_opset29=True)`` or
``opset_version=29``).
"""

from __future__ import annotations

from typing import ClassVar

import onnx_ir as ir

from mobius._model_package import ModelPackage
from mobius.models.cosmos3_audio_vae import Cosmos3AudioVAEConfig
from mobius.models.cosmos3_omni import (
    Cosmos3EmbedTokensModel,
    Cosmos3MoTContextPrefillModel,
    Cosmos3MoTDenoiserModel,
    Cosmos3MoTReasonerModel,
    Cosmos3OmniConfig,
    Cosmos3OmniTransformerModel,
)
from mobius.models.wan_vae import (
    AutoencoderKLWanDecoderModel,
    AutoencoderKLWanEncoderModel,
    WanVAEConfig,
)
from mobius.tasks._base import ModelTask, _make_graph, _make_model


class WanVAETask(ModelTask):
    """Build Wan 2.1 / 2.2 3D Causal VAE encoder and/or decoder ONNX graphs."""

    model_roles: ClassVar[dict[str, str]] = {"encoder": "encoder", "decoder": "encoder"}

    def build(
        self,
        module,
        config: WanVAEConfig,
        *,
        dtype: ir.DataType | None = None,
    ) -> ModelPackage:
        resolved_dtype = dtype or getattr(config, "dtype", ir.DataType.FLOAT)
        models: dict[str, ir.Model] = {}
        if isinstance(module, AutoencoderKLWanEncoderModel):
            models["encoder"] = self._build_encoder(module, config, dtype=resolved_dtype)
        elif isinstance(module, AutoencoderKLWanDecoderModel):
            models["decoder"] = self._build_decoder(module, config, dtype=resolved_dtype)
        else:
            if hasattr(module, "encoder") and hasattr(module, "quant_conv"):
                enc = AutoencoderKLWanEncoderModel(config)
                enc.encoder = module.encoder
                enc.quant_conv = module.quant_conv
                models["encoder"] = self._build_encoder(enc, config, dtype=resolved_dtype)
            if hasattr(module, "decoder") and hasattr(module, "post_quant_conv"):
                dec = AutoencoderKLWanDecoderModel(config)
                dec.decoder = module.decoder
                dec.post_quant_conv = module.post_quant_conv
                models["decoder"] = self._build_decoder(dec, config, dtype=resolved_dtype)
        return ModelPackage(models, config=config)

    @staticmethod
    def _build_encoder(
        module: AutoencoderKLWanEncoderModel,
        config: WanVAEConfig,
        *,
        dtype: ir.DataType = ir.DataType.FLOAT,
    ) -> ir.Model:
        graph, builder = _make_graph(name="wan_vae_encoder")
        sample = builder.input(
            "sample", dtype=dtype, shape=["batch", 3, "frames", "height", "width"]
        )
        latents = module(builder.op, sample)
        builder.add_output(latents, "latents")
        return _make_model(graph)

    @staticmethod
    def _build_decoder(
        module: AutoencoderKLWanDecoderModel,
        config: WanVAEConfig,
        *,
        dtype: ir.DataType = ir.DataType.FLOAT,
    ) -> ir.Model:
        graph, builder = _make_graph(name="wan_vae_decoder")
        latent = builder.input(
            "latent",
            dtype=dtype,
            shape=["batch", config.z_dim, "latent_frames", "latent_height", "latent_width"],
        )
        sample = module(builder.op, latent)
        builder.add_output(sample, "sample")
        return _make_model(graph)


class Cosmos3AudioDecoderTask(ModelTask):
    """Build 48 kHz Stereo Oobleck / AVAE audio decoder ONNX graph."""

    model_roles: ClassVar[dict[str, str]] = {"audio_decoder": "encoder"}

    def build(
        self,
        module,
        config: Cosmos3AudioVAEConfig,
        *,
        dtype: ir.DataType | None = None,
    ) -> ModelPackage:
        resolved_dtype = dtype or getattr(config, "dtype", ir.DataType.FLOAT)
        graph, builder = _make_graph(name="cosmos3_audio_decoder")
        latents = builder.input(
            "latents",
            dtype=resolved_dtype,
            shape=["batch", config.vocoder_input_dim, "latent_frames"],
        )
        waveform = module(builder.op, latents)
        builder.add_output(waveform, "waveform")
        return ModelPackage({"audio_decoder": _make_model(graph)}, config=config)


class Cosmos3MoTContextPrefillTask(ModelTask):
    """Build prompt-once understanding KV prefill ONNX graph."""

    model_roles: ClassVar[dict[str, str]] = {"context_prefill": "encoder"}

    def build(
        self,
        module: Cosmos3MoTContextPrefillModel,
        config: Cosmos3OmniConfig,
        *,
        dtype: ir.DataType | None = None,
    ) -> ModelPackage:
        _ = dtype
        graph, builder = _make_graph(name="cosmos3_mot_context_prefill")
        input_ids = builder.input("input_ids", dtype=ir.DataType.INT64, shape=["und_len"])
        und_position_ids = builder.input(
            "und_position_ids", dtype=ir.DataType.FLOAT, shape=[3, "und_len"]
        )
        kv_outputs = module(builder.op, input_ids, und_position_ids)
        for layer_idx in range(config.num_hidden_layers):
            builder.add_output(kv_outputs[2 * layer_idx], f"und_kv.{layer_idx}.key")
            builder.add_output(kv_outputs[2 * layer_idx + 1], f"und_kv.{layer_idx}.value")
        return ModelPackage({"context_prefill": _make_model(graph)}, config=config)


class Cosmos3MoTDenoiserTask(ModelTask):
    """Build per-step MoT generation denoiser ONNX graph consuming cached understanding KV."""

    model_roles: ClassVar[dict[str, str]] = {"denoiser": "encoder"}

    def build(
        self,
        module: Cosmos3MoTDenoiserModel,
        config: Cosmos3OmniConfig,
        *,
        dtype: ir.DataType | None = None,
    ) -> ModelPackage:
        resolved_dtype = dtype or getattr(config, "dtype", ir.DataType.FLOAT)
        graph, builder = _make_graph(name="cosmos3_mot_denoiser")
        vision_patches = builder.input(
            "vision_patches",
            dtype=resolved_dtype,
            shape=["num_vision", config.patch_latent_dim],
        )
        vision_timesteps = builder.input(
            "vision_timesteps", dtype=ir.DataType.FLOAT, shape=["num_vision"]
        )
        vision_noisy_mask = builder.input(
            "vision_noisy_mask", dtype=resolved_dtype, shape=["num_vision", 1]
        )
        gen_position_ids = builder.input(
            "gen_position_ids", dtype=ir.DataType.FLOAT, shape=[3, "gen_len"]
        )
        extra: list[ir.Value] = []
        if config.sound_gen:
            extra.append(
                builder.input(
                    "sound_tokens", dtype=resolved_dtype, shape=["num_sound", config.sound_dim]
                )
            )
            extra.append(
                builder.input("sound_timesteps", dtype=ir.DataType.FLOAT, shape=["num_sound"])
            )
            extra.append(
                builder.input("sound_noisy_mask", dtype=resolved_dtype, shape=["num_sound", 1])
            )
        if config.action_gen:
            extra.append(
                builder.input(
                    "action_tokens",
                    dtype=resolved_dtype,
                    shape=["num_action", config.action_dim],
                )
            )
            extra.append(
                builder.input(
                    "action_timesteps", dtype=ir.DataType.FLOAT, shape=["num_action"]
                )
            )
            extra.append(
                builder.input(
                    "action_noisy_mask", dtype=resolved_dtype, shape=["num_action", 1]
                )
            )
            extra.append(
                builder.input(
                    "action_domain_ids", dtype=ir.DataType.INT64, shape=["num_action"]
                )
            )
        for layer_idx in range(config.num_hidden_layers):
            extra.append(
                builder.input(
                    f"und_kv.{layer_idx}.key",
                    dtype=resolved_dtype,
                    shape=[1, config.num_key_value_heads, "und_len", config.head_dim],
                )
            )
            extra.append(
                builder.input(
                    f"und_kv.{layer_idx}.value",
                    dtype=resolved_dtype,
                    shape=[1, config.num_key_value_heads, "und_len", config.head_dim],
                )
            )

        outputs = module(
            builder.op,
            vision_patches,
            vision_timesteps,
            vision_noisy_mask,
            gen_position_ids,
            *extra,
        )
        out_cursor = 0
        builder.add_output(outputs[out_cursor], "vision_velocity")
        out_cursor += 1
        if config.sound_gen:
            builder.add_output(outputs[out_cursor], "sound_velocity")
            out_cursor += 1
        if config.action_gen:
            builder.add_output(outputs[out_cursor], "action_velocity")
        return ModelPackage({"denoiser": _make_model(graph)}, config=config)


class Cosmos3EmbedTokensTask(ModelTask):
    """Build zero-copy BF16 token embedding lookup graph."""

    model_roles: ClassVar[dict[str, str]] = {"embed_tokens": "encoder"}

    def build(
        self,
        module: Cosmos3EmbedTokensModel,
        config: Cosmos3OmniConfig,
        *,
        dtype: ir.DataType | None = None,
    ) -> ModelPackage:
        resolved_dtype = dtype or getattr(config, "dtype", ir.DataType.FLOAT)
        graph, builder = _make_graph(name="cosmos3_embed_tokens")
        input_ids = builder.input(
            "input_ids", dtype=ir.DataType.INT64, shape=["batch", "sequence"]
        )
        embeds = module(builder.op, input_ids)
        embeds.shape = ir.Shape(["sequence", config.hidden_size])
        embeds.type = ir.TensorType(resolved_dtype)
        builder.add_output(embeds, "inputs_embeds")
        return ModelPackage({"embed_tokens": _make_model(graph)}, config=config)


class Cosmos3MoTReasonerTask(ModelTask):
    """Build fixed-capacity FP16 in-place KV autoregressive understanding ONNX graph.

    Shares transformer safetensors zero-copy.
    """

    model_roles: ClassVar[dict[str, str]] = {"reasoner": "decoder"}

    def build(
        self,
        module: Cosmos3MoTReasonerModel,
        config: Cosmos3OmniConfig,
        *,
        dtype: ir.DataType | None = None,
    ) -> ModelPackage:
        resolved_dtype = dtype or getattr(config, "dtype", ir.DataType.FLOAT)
        cap = module.kv_cache_capacity
        graph, builder = _make_graph(name="cosmos3_mot_reasoner")
        inputs_embeds = builder.input(
            "inputs_embeds", dtype=resolved_dtype, shape=["sequence", config.hidden_size]
        )
        position_ids = builder.input(
            "position_ids", dtype=ir.DataType.INT64, shape=[1, "sequence"]
        )
        past_kv: list[ir.Value] = []
        for layer_idx in range(config.num_hidden_layers):
            past_kv.append(
                builder.input(
                    f"past_kv.{layer_idx}.key",
                    dtype=ir.DataType.FLOAT16,
                    shape=[1, config.num_key_value_heads, cap, config.head_dim],
                )
            )
            past_kv.append(
                builder.input(
                    f"past_kv.{layer_idx}.value",
                    dtype=ir.DataType.FLOAT16,
                    shape=[1, config.num_key_value_heads, cap, config.head_dim],
                )
            )
        outputs = module(builder.op, inputs_embeds, position_ids, *past_kv)
        outputs[0].shape = ir.Shape([1, config.vocab_size])
        outputs[0].type = ir.TensorType(resolved_dtype)
        builder.add_output(outputs[0], "logits")
        kv_shape = ir.Shape([1, config.num_key_value_heads, cap, config.head_dim])
        for layer_idx in range(config.num_hidden_layers):
            pk = outputs[1 + 2 * layer_idx]
            pv = outputs[1 + 2 * layer_idx + 1]
            pk.shape = kv_shape
            pk.type = ir.TensorType(ir.DataType.FLOAT16)
            pv.shape = kv_shape
            pv.type = ir.TensorType(ir.DataType.FLOAT16)
            builder.add_output(pk, f"present_kv.{layer_idx}.key")
            builder.add_output(pv, f"present_kv.{layer_idx}.value")
        return ModelPackage({"reasoner": _make_model(graph)}, config=config)


class Cosmos3OmniTransformerTask(ModelTask):
    """Build both ``context_prefill`` and ``denoiser`` graphs from ``Cosmos3OmniTransformerModel``."""

    model_roles: ClassVar[dict[str, str]] = {
        "context_prefill": "encoder",
        "denoiser": "encoder",
    }

    def build(
        self,
        module: Cosmos3OmniTransformerModel,
        config: Cosmos3OmniConfig,
        *,
        dtype: ir.DataType | None = None,
    ) -> ModelPackage:
        resolved_dtype = dtype or getattr(config, "dtype", ir.DataType.FLOAT)
        prefill_pkg = Cosmos3MoTContextPrefillTask().build(
            module.context_prefill, config, dtype=resolved_dtype
        )
        denoiser_pkg = Cosmos3MoTDenoiserTask().build(
            module.denoiser, config, dtype=resolved_dtype
        )
        return ModelPackage(
            {
                "context_prefill": prefill_pkg["context_prefill"],
                "denoiser": denoiser_pkg["denoiser"],
            },
            config=config,
        )


__all__ = [
    "Cosmos3AudioDecoderTask",
    "Cosmos3EmbedTokensTask",
    "Cosmos3MoTContextPrefillTask",
    "Cosmos3MoTDenoiserTask",
    "Cosmos3MoTReasonerTask",
    "Cosmos3OmniTransformerTask",
    "WanVAETask",
]
