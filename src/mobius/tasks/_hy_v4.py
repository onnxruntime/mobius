# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Final Hy4 compressed latent and full-indexer-key dynamic cache ABI."""

from __future__ import annotations

import onnx_ir as ir

from mobius._model_package import ModelPackage
from mobius.tasks._base import ModelTask, _make_graph, _make_model


class Hy4Task(ModelTask):
    """Text tokens/positions to fp32 logits and compressed per-layer state."""

    def build(self, module, config):
        graph, builder = _make_graph("hy_v4")
        input_ids = builder.input(
            "input_ids", dtype=ir.DataType.INT64, shape=["batch", "sequence"]
        )
        mask = builder.input(
            "attention_mask", dtype=ir.DataType.INT64, shape=["batch", "total_sequence"]
        )
        positions = builder.input(
            "position_ids",
            dtype=ir.DataType.INT64,
            shape=[3, "batch", "sequence"] if module.multimodal else ["batch", "sequence"],
        )
        inputs_embeds = (
            builder.input(
                "inputs_embeds",
                dtype=config.dtype,
                shape=["batch", "sequence", config.hidden_size],
            )
            if module.multimodal
            else None
        )
        past = []
        widths = []
        for i, indexer in enumerate(config.indexer_types):
            key_width = config.kv_lora_rank + (
                config.index_head_dim if indexer == "full" else 0
            )
            widths.append(key_width)
            past.append(
                (
                    builder.input(
                        f"past_key_values.{i}.key",
                        dtype=config.dtype,
                        shape=["batch", 1, "past_sequence", key_width],
                    ),
                    builder.input(
                        f"past_key_values.{i}.value",
                        dtype=config.dtype,
                        shape=["batch", 1, "past_sequence", config.qk_rope_head_dim],
                    ),
                )
            )
        result = module(builder.op, input_ids, mask, positions, past, inputs_embeds)
        logits, present = result[:2]
        builder.add_output(logits, "logits")
        for i, (key, value) in enumerate(present):
            for kind, output, width in (
                ("key", key, widths[i]),
                ("value", value, config.qk_rope_head_dim),
            ):
                output.shape = ir.Shape(["batch", 1, "total_sequence", width])
                output.type = ir.TensorType(config.dtype)
                builder.add_output(output, f"present.{i}.{kind}")
        if module.draft_target_layers:
            hidden, selections = result[2:]
            builder.add_output(hidden, "hidden_states")
            for i, selected in zip(module.draft_target_layers, selections, strict=True):
                builder.add_output(selected, f"index_selection.{i}")
        model = _make_model(graph)
        scope = "vision+text;3-axis-mrope" if module.multimodal else "text-only;no-vision"
        scope += ";dfly2-target-state" if module.draft_target_layers else ";no-dfly2"
        model.metadata_props.update(
            {
                "mobius.cache_abi": "hy4:compressed-latent[+indexer-key-on-full-layers],rotated-key;dynamic-concat",
                "mobius.hy4.scope": scope,
                "mobius.runtime_support": "opset29-reference;full-checkpoint-runtime-unvalidated",
            }
        )
        return ModelPackage({"model": model}, config=config)
