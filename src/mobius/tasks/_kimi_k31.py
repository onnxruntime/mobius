# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Explicit Kimi K3.1 KDA and latent-DSA state contract."""

from __future__ import annotations

import onnx_ir as ir
from onnxscript import nn

from mobius._configs import ArchitectureConfig
from mobius._model_package import ModelPackage
from mobius.functions import causal_conv_nd_with_state, linear_attention
from mobius.tasks._base import ModelTask, _make_graph, _make_model


class KimiK31CausalLMTask(ModelTask):
    """Text-only dynamic states, with cell-aligned latent and index-key histories."""

    def __init__(self, *, static_cache: bool = False, **_: object):
        if static_cache:
            raise ValueError("Kimi K3.1 requires dynamic heterogeneous KDA/DSA state")

    def build(self, module: nn.Module, config: ArchitectureConfig) -> ModelPackage:
        graph, builder = _make_graph()
        batch, seq, past = "batch", "sequence_len", "past_sequence_len"
        ids = builder.input("input_ids", dtype=ir.DataType.INT64, shape=[batch, seq])
        mask = builder.input(
            "attention_mask", dtype=ir.DataType.INT64, shape=[batch, "total_sequence_len"]
        )
        positions = builder.input("position_ids", dtype=ir.DataType.INT64, shape=[batch, seq])
        assert config.linear_num_key_heads is not None
        assert config.linear_num_value_heads is not None
        assert config.linear_key_head_dim is not None
        assert config.linear_value_head_dim is not None
        assert config.kv_lora_rank is not None and config.qk_rope_head_dim is not None
        assert config.layer_types is not None
        width = config.linear_num_key_heads * config.linear_key_head_dim
        history = config.linear_conv_kernel_dim - 1
        states, names = [], []
        for i, kind in enumerate(config.layer_types):
            specs: list[tuple[str, ir.DataType, list[int | str | None]]]
            if kind == "kimi_k3_attention":
                specs = [
                    (name, config.dtype, [batch, width, history])
                    for name in ("q_conv_state", "k_conv_state", "v_conv_state")
                ]
                specs.append(
                    (
                        "recurrent_state",
                        ir.DataType.FLOAT,
                        [
                            batch,
                            config.linear_num_key_heads,
                            config.linear_key_head_dim,
                            config.linear_value_head_dim,
                        ],
                    )
                )
            else:
                specs = [
                    (
                        "latent",
                        config.dtype,
                        [batch, past, config.kv_lora_rank + config.qk_rope_head_dim],
                    ),
                    ("index_key", config.dtype, [batch, past, config.index_head_dim]),
                ]
            names.append([name for name, _, _ in specs])
            states.append(
                tuple(
                    builder.input(f"past_key_values.{i}.{name}", dtype=dtype, shape=shape)
                    for name, dtype, shape in specs
                )
            )
        logits, present = module(
            builder.op,
            input_ids=ids,
            attention_mask=mask,
            position_ids=positions,
            past_key_values=states,
        )
        builder.add_output(logits, "logits")
        for i, (state_names, values) in enumerate(zip(names, present)):
            for name, value in zip(state_names, values):
                builder.add_output(value, f"present.{i}.{name}")
        model = _make_model(graph)
        if model.opset_imports.get("", 0) != 29:
            raise ValueError("Kimi K3.1 requires opset 29")
        conv = causal_conv_nd_with_state(
            opset_version=29,
            kernel_size=config.linear_conv_kernel_dim,
            channels=width,
            activation="silu",
        )
        recurrence = linear_attention(
            opset_version=29,
            q_num_heads=config.linear_num_key_heads,
            kv_num_heads=config.linear_num_value_heads,
            update_rule="gated_delta",
            scale=config.linear_key_head_dim**-0.5,
            stash_type=ir.DataType.FLOAT,
        )
        model.functions[conv.identifier()] = conv
        model.functions[recurrence.identifier()] = recurrence
        model.metadata_props["mobius.cache_abi"] = (
            "KDA:q_conv_state,k_conv_state,v_conv_state,recurrent_state;"
            "DSA:latent,index_key(cell-aligned-growing-prefix);batch-axis=0;"
            "rollback=whole-state;replay=exact-prior-state"
        )
        model.metadata_props["mobius.runtime_support"] = (
            "Text graph only. No generic ORT GenAI heterogeneous cache adapter, "
            "vision/image pipeline, or speculative draft head is provided."
        )
        return ModelPackage({"model": model}, config=config)
