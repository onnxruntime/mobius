# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Append-only MiniMax MSA state, independent of engine speculative scheduling."""

from __future__ import annotations

import onnx_ir as ir

from mobius._model_package import ModelPackage
from mobius.models.gguf_minimax_m3 import MiniMaxM3GGUFConfig
from mobius.tasks._base import ModelTask, _make_graph, _make_model


class MiniMaxM3GGUFTask(ModelTask):
    """Dynamic K/V plus a separate index-key cache for every sparse layer.

    All caches use sequence axis 2 and batch axis 0. Rollback truncates every
    state to the same prefix; beam reordering applies the same batch gather
    to every state and the full-history attention mask. No paged/cache-cell
    remapping or speculative acceptance policy is implied.
    """

    def build(self, module, config: MiniMaxM3GGUFConfig) -> ModelPackage:
        graph, builder = _make_graph("minimax_m3_gguf")
        ids = builder.input("input_ids", dtype=ir.DataType.INT64, shape=["batch", "sequence"])
        positions = builder.input(
            "position_ids", dtype=ir.DataType.INT64, shape=["batch", "sequence"]
        )
        mask = builder.input(
            "attention_mask", dtype=ir.DataType.INT64, shape=["batch", "total_sequence"]
        )
        states = []
        for i, sparse in enumerate(config.msa_layers):
            entries = []
            slots = [
                ("key", config.num_key_value_heads, config.head_dim),
                ("value", config.num_key_value_heads, config.head_dim),
            ]
            if sparse:
                slots.append(("index_key", 1, config.msa_head_dim))
            for name, heads, dim in slots:
                entries.append(
                    builder.input(
                        f"past_key_values.{i}.{name}",
                        dtype=config.dtype,
                        shape=["batch", heads, "past_sequence", dim],
                    )
                )
            states.append(tuple(entries))
        logits, present, hidden = module(builder.op, ids, mask, positions, states)
        builder.add_output(logits, "logits")
        for i, state in enumerate(present):
            for name, value in zip(("key", "value", "index_key"), state):
                heads = 1 if name == "index_key" else config.num_key_value_heads
                dim = config.msa_head_dim if name == "index_key" else config.head_dim
                value.type = ir.TensorType(config.dtype)
                value.shape = ir.Shape(["batch", heads, "total_sequence", dim])
                builder.add_output(value, f"present.{i}.{name}")
        for index, value in hidden.items():
            builder.add_output(value, f"hidden_states.{index}")
        model = _make_model(graph)
        model.metadata_props["mobius.cache_abi"] = (
            "minimax-m3:dynamic-append-only;batch-axis=0;sequence-axis=2;"
            "sparse-layer=key,value,index_key;dense-layer=key,value;"
            "rollback=truncate-all-state;reorder=gather-all-state;"
            "positions=contiguous-cache-slots;right-padding-only"
        )
        model.metadata_props["mobius.runtime_support"] = (
            "opset29 graph; full-checkpoint, ORT kernels, multimodal insertion, "
            "DSpark and engine speculative scheduling are not qualified"
        )
        return ModelPackage({"model": model}, config=config)
