# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Graph I/O contract for the exact Qwen4-Exp heterogeneous text cache."""

from __future__ import annotations

import json

import onnx_ir as ir
from onnxscript import nn

from mobius._configs import Qwen4ExpConfig
from mobius._model_package import ModelPackage
from mobius.functions._component_functions import register_component_bodies
from mobius.tasks._base import (
    ModelTask,
    _make_graph,
    _make_model,
    build_embedding_from_features,
)
from mobius.tasks._cache_utils import _register_linear_attention_functions
from mobius.tasks._vision_language_3model import QwenVLTask


def _require_layer_types(config: Qwen4ExpConfig) -> list[str]:
    if config.layer_types is None:
        raise ValueError("Qwen4-Exp requires explicit layer_types")
    return config.layer_types


def _make_qwen4_state_inputs(
    builder,
    config: Qwen4ExpConfig,
    batch: ir.SymbolicDim,
    past_seq_len: ir.SymbolicDim,
    past_position_ids: ir.Value,
) -> list[tuple[ir.Value, ...]]:
    """Create every Qwen4-Exp recurrent, PLE, QSA, and KV state input."""
    layer_types = _require_layer_types(config)
    linear_key_dim = (
        config.linear_num_key_heads * config.linear_key_head_dim
        if config.linear_num_key_heads is not None and config.linear_key_head_dim is not None
        else 0
    )
    linear_value_dim = (
        config.linear_num_value_heads * config.linear_value_head_dim
        if config.linear_num_value_heads is not None
        and config.linear_value_head_dim is not None
        else 0
    )
    linear_conv_dim = 2 * linear_key_dim + linear_value_dim
    states = []
    for layer_idx, layer_type in enumerate(layer_types):
        if layer_type == "linear_attention":
            if not linear_key_dim or not linear_value_dim:
                raise ValueError("Qwen4-Exp linear-attention dimensions must be configured")
            conv_state = builder.input(
                f"past_key_values.{layer_idx}.conv_state",
                dtype=config.dtype,
                shape=[
                    batch,
                    linear_conv_dim,
                    config.linear_conv_kernel_dim,
                ],
            )
            recurrent_state = builder.input(
                f"past_key_values.{layer_idx}.recurrent_state",
                dtype=config.mamba_ssm_dtype,
                shape=[
                    batch,
                    config.linear_num_value_heads,
                    config.linear_key_head_dim,
                    config.linear_value_head_dim,
                ],
            )
            layer_states: tuple[ir.Value, ...] = (
                conv_state,
                recurrent_state,
            )
            if layer_idx + 1 in (config.ple_layer_ids or []):
                ple_state_len = (config.ple_conv_kernel_size - 1) * config.ngram_size
                ple_conv_state = builder.input(
                    f"past_key_values.{layer_idx}.ple_conv_state",
                    dtype=config.dtype,
                    shape=[
                        batch,
                        config.hc_count * config.hidden_size,
                        ple_state_len,
                    ],
                )
                ple_context = builder.input(
                    f"past_key_values.{layer_idx}.ple_context",
                    dtype=ir.DataType.INT64,
                    shape=[batch, config.ngram_size - 1],
                )
                eos_token_id = (
                    config.eos_token_id[0]
                    if isinstance(config.eos_token_id, list)
                    else config.eos_token_id
                )
                assert eos_token_id is not None
                empty_prefix = builder.op.Equal(
                    builder.op.Shape(past_position_ids, start=-1),
                    builder.op.Constant(value_ints=[0]),
                )
                ple_context = builder.op.Where(
                    empty_prefix,
                    builder.op.Expand(
                        builder.op.Constant(value_int=eos_token_id),
                        builder.op.Shape(ple_context),
                    ),
                    ple_context,
                )
                layer_states += (ple_conv_state, ple_context)
        else:
            key = builder.input(
                f"past_key_values.{layer_idx}.key",
                dtype=config.dtype,
                shape=[
                    batch,
                    config.num_key_value_heads,
                    past_seq_len,
                    config.head_dim,
                ],
            )
            value = builder.input(
                f"past_key_values.{layer_idx}.value",
                dtype=config.dtype,
                shape=[
                    batch,
                    config.num_key_value_heads,
                    past_seq_len,
                    config.head_dim,
                ],
            )
            index_key = builder.input(
                f"past_key_values.{layer_idx}.index_key",
                dtype=config.dtype,
                shape=[batch, past_seq_len, config.indexer_head_dim],
            )
            layer_states = (key, value, index_key)
        states.append(layer_states)
    return states


def _register_qwen4_outputs(
    builder,
    config: Qwen4ExpConfig,
    logits: ir.Value,
    presents: list[tuple[ir.Value, ...]],
    present_position_ids: ir.Value,
) -> None:
    """Register the complete heterogeneous state ABI without dropping roles."""
    batch = ir.SymbolicDim("batch")
    total_seq_len = ir.SymbolicDim("past_sequence_len + sequence_len")

    def add_typed_output(value: ir.Value, name: str, shape: ir.Shape) -> None:
        # Compact component calls may not be visible to symbolic shape inference.
        if value.type is None:
            value.type = ir.TensorType(config.dtype)
        if value.shape is None:
            value.shape = shape
        builder.add_output(value, name)

    layer_types = _require_layer_types(config)
    add_typed_output(logits, "logits", ir.Shape([batch, "sequence_len", config.vocab_size]))
    builder.add_output(present_position_ids, "present_position_ids")
    for layer_idx, (layer_type, present) in enumerate(zip(layer_types, presents)):
        if layer_type == "linear_attention":
            builder.add_output(present[0], f"present.{layer_idx}.conv_state")
            builder.add_output(present[1], f"present.{layer_idx}.recurrent_state")
            if len(present) == 4:
                builder.add_output(present[2], f"present.{layer_idx}.ple_conv_state")
                builder.add_output(present[3], f"present.{layer_idx}.ple_context")
        else:
            kv_shape = ir.Shape(
                [batch, config.num_key_value_heads, total_seq_len, config.head_dim]
            )
            add_typed_output(present[0], f"present.{layer_idx}.key", kv_shape)
            add_typed_output(present[1], f"present.{layer_idx}.value", kv_shape.copy())
            add_typed_output(
                present[2],
                f"present.{layer_idx}.index_key",
                ir.Shape([batch, total_seq_len, config.indexer_head_dim]),
            )


def _finalize_qwen4_decoder(
    graph,
    config: Qwen4ExpConfig,
    *,
    position_axes: list[str],
) -> ir.Model:
    model = _make_model(graph)
    _register_linear_attention_functions(model, config)
    register_component_bodies(model)
    model.metadata_props["mobius.cache_abi"] = (
        "qwen4-exp:position_ids;"
        "linear=conv_state,recurrent_state[,ple_conv_state,ple_context];"
        "qsa=key,value,index_key"
    )
    model.metadata_props["mobius.semantic_reference_revision"] = (
        (
            "Qwen/Qwen4-35B-A3B@849378c8db0d4537b7c6731738147378729d8920;"
            "transformers@c7dbc44b01662fbf53f9e39bd0ab1902f3e4a20c"
        )
        if config.model_type in {"qwen4_moe", "qwen4_moe_text"}
        else (
            "Qwen/Qwen3.8-Flash-Next@f5d08274bafd880402bd16f5e3e6c514136ec06c;"
            "transformers@598d8ba8baaec7fec5a22da0e2844c7bf4ea20e1"
        )
    )
    layer_types = _require_layer_types(config)
    layers = []
    for layer_index, layer_type in enumerate(layer_types):
        if layer_type == "linear_attention":
            roles = ["conv_state", "recurrent_state"]
            if layer_index + 1 in (config.ple_layer_ids or []):
                roles.extend(["ple_conv_state", "ple_context"])
        else:
            roles = ["key", "value", "index_key"]
        layers.append(
            {
                "index": layer_index,
                "type": layer_type,
                "roles": roles,
                "update": {
                    role: "append" if role in {"key", "value"} else "replace" for role in roles
                },
            }
        )
    model.metadata_props["mobius.state_manifest"] = json.dumps(
        {
            "schema_version": 1,
            "position_state": {
                "input": "past_position_ids",
                "output": "present_position_ids",
                "axes": position_axes,
                "update": "replace",
            },
            "layers": layers,
        },
        separators=(",", ":"),
    )
    return model


class Qwen4ExpCausalLMTask(ModelTask):
    """Build Qwen4-Exp with DeltaNet, PLE, QSA, and position cache states."""

    def build(self, module: nn.Module, config: Qwen4ExpConfig) -> ModelPackage:
        batch = ir.SymbolicDim("batch")
        seq_len = ir.SymbolicDim("sequence_len")
        past_seq_len = ir.SymbolicDim("past_sequence_len")
        graph, builder = _make_graph("qwen4_exp")

        input_ids = builder.input("input_ids", dtype=ir.DataType.INT64, shape=[batch, seq_len])
        attention_mask = builder.input(
            "attention_mask",
            dtype=ir.DataType.INT64,
            shape=[batch, "past_sequence_len + sequence_len"],
        )
        position_ids = builder.input(
            "position_ids", dtype=ir.DataType.INT64, shape=[batch, seq_len]
        )
        past_position_ids = builder.input(
            "past_position_ids",
            dtype=ir.DataType.INT64,
            shape=[batch, past_seq_len],
        )

        states = _make_qwen4_state_inputs(
            builder, config, batch, past_seq_len, past_position_ids
        )

        logits, presents, present_position_ids = module(
            builder.op,
            input_ids,
            attention_mask,
            position_ids,
            past_position_ids,
            states,
        )
        _register_qwen4_outputs(builder, config, logits, presents, present_position_ids)
        model = _finalize_qwen4_decoder(graph, config, position_axes=["text"])
        return ModelPackage({"model": model}, config=config)


class Qwen4ExpVisionLanguageTask(QwenVLTask):
    """Build the Qwen4-Exp decoder, shared Qwen vision tower, and embedding mixer."""

    def build(self, module: nn.Module, config: Qwen4ExpConfig) -> ModelPackage:
        self._validate_components(module)
        if config.deepstack_visual_indexes or (
            config.vision is not None and config.vision.deepstack_visual_indexes
        ):
            raise ValueError("Qwen4-Exp multimodal export does not support DeepStack")
        embedding = build_embedding_from_features(
            module.embedding,
            config,
            feature_name="image_features",
            feature_dim=config.hidden_size,
        )
        embedding.metadata_props["mobius.unsupported_token_ids"] = json.dumps(
            {"video": config.unsupported_video_token_id},
            separators=(",", ":"),
        )
        models = {
            "decoder": self._build_decoder(module.decoder, config),
            "vision_encoder": self._build_vision(module.vision_encoder, config),
            "embedding": embedding,
        }
        return ModelPackage(models, config=config)

    @staticmethod
    def _build_decoder(decoder: nn.Module, config: Qwen4ExpConfig) -> ir.Model:
        batch = ir.SymbolicDim("batch")
        seq_len = ir.SymbolicDim("sequence_len")
        past_seq_len = ir.SymbolicDim("past_sequence_len")
        graph, builder = _make_graph("qwen4_exp_decoder")

        inputs_embeds = builder.input(
            "inputs_embeds",
            dtype=config.dtype,
            shape=[batch, seq_len, config.hidden_size],
        )
        # PLE hashes the exact token stream independently of image feature
        # replacement, so it must not be inferred from inputs_embeds.
        ple_input_ids = builder.input(
            "ple_input_ids",
            dtype=ir.DataType.INT64,
            shape=[batch, seq_len],
        )
        attention_mask = builder.input(
            "attention_mask",
            dtype=ir.DataType.INT64,
            shape=[batch, "past_sequence_len + sequence_len"],
        )
        position_ids = builder.input(
            "position_ids",
            dtype=ir.DataType.INT64,
            shape=[4, batch, seq_len],
        )
        past_position_ids = builder.input(
            "past_position_ids",
            dtype=ir.DataType.INT64,
            shape=[4, batch, past_seq_len],
        )
        states = _make_qwen4_state_inputs(
            builder, config, batch, past_seq_len, past_position_ids
        )

        outputs = decoder(
            builder.op,
            input_ids=None,
            inputs_embeds=inputs_embeds,
            ple_input_ids=ple_input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_position_ids=past_position_ids,
            past_key_values=states,
        )
        logits, presents, present_position_ids = outputs[:3]
        _register_qwen4_outputs(builder, config, logits, presents, present_position_ids)
        if len(outputs) == 4:
            builder.add_output(outputs[3], "mtp_seed")
        model = _finalize_qwen4_decoder(
            graph,
            config,
            position_axes=["text", "temporal", "height", "width"],
        )
        if len(outputs) == 4:
            model.metadata_props["mobius.mtp_seed"] = "unmixed-hyper-connection-residual"
        return model
