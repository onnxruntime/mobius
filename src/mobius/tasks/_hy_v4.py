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
            "position_ids", dtype=ir.DataType.INT64, shape=["batch", "sequence"]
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
        logits, present = module(builder.op, input_ids, mask, positions, past)
        builder.add_output(logits, "logits")
        for i, (key, value) in enumerate(present):
            for kind, output, width in (
                ("key", key, widths[i]),
                ("value", value, config.qk_rope_head_dim),
            ):
                output.shape = ir.Shape(["batch", 1, "total_sequence", width])
                output.type = ir.TensorType(config.dtype)
                builder.add_output(output, f"present.{i}.{kind}")
        model = _make_model(graph)
        model.metadata_props.update(
            {
                "mobius.cache_abi": "hy4:compressed-latent[+indexer-key-on-full-layers],rotated-key;dynamic-concat",
                "mobius.hy4.scope": "text-only;no-vision;no-dfly2",
                "mobius.runtime_support": "opset29-reference;full-checkpoint-runtime-unvalidated",
            }
        )
        return ModelPackage({"model": model}, config=config)
