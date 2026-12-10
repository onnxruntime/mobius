# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""DFly2 draft/correction graphs; target cache commitment belongs to the caller."""

from __future__ import annotations

import copy

import onnx_ir as ir

from mobius._model_package import ModelPackage
from mobius.tasks._base import ModelTask, _make_graph, _make_model


class Hy4DFly2Task(ModelTask):
    def build(self, module, config):
        # Parameters are realized once per module: each graph needs its own IR values.
        correction_module = copy.deepcopy(module)
        graph, builder = _make_graph("hy4_dfly2")
        ids = builder.input(
            "input_ids", dtype=ir.DataType.INT64, shape=["batch", "draft_sequence"]
        )
        positions = builder.input(
            "position_ids",
            dtype=ir.DataType.INT64,
            shape=[3, "batch", "draft_sequence"]
            if config.mrope_section
            else ["batch", "draft_sequence"],
        )
        previous = builder.input(
            "target_hidden", dtype=config.dtype, shape=["batch", config.hidden_size]
        )
        context, selections = [], []
        for i in config.target_kv_layers:
            width = config.kv_lora_rank + (
                config.index_head_dim if config.indexer_types[i] == "full" else 0
            )
            context.append(
                tuple(
                    builder.input(
                        f"target_cache.{i}.{kind}",
                        dtype=config.dtype,
                        shape=["batch", 1, "context_sequence", size],
                    )
                    for kind, size in (("key", width), ("value", config.qk_rope_head_dim))
                )
            )
            selections.append(
                builder.input(
                    f"target_selection.{i}",
                    dtype=ir.DataType.BOOL,
                    shape=["batch", "context_sequence"],
                )
            )
        hidden, logits, confidence = module(
            builder.op, ids, positions, previous, context, selections
        )
        for value, name in (
            (hidden, "hidden_states"),
            (logits, "logits"),
            (confidence, "confidence_logits"),
        ):
            builder.add_output(value, name)
        draft = _make_model(graph)
        draft.metadata_props["mobius.hy4.dfly2"] = (
            "read-only-target-cache;last-accepted-selection;slot0-fusion;causal-draft-block;"
            "confidence-logits;no-private-kv-cache;caller-owned-acceptance"
        )
        correction_graph, correction = _make_graph("hy4_dfly2_correction")
        hidden = correction.input(
            "hidden_states",
            dtype=config.dtype,
            shape=["batch", "draft_sequence", config.hidden_size],
        )
        previous = correction.input(
            "previous_token_ids", dtype=ir.DataType.INT64, shape=["batch", "draft_sequence"]
        )
        correction.add_output(
            correction_module(correction.op, hidden, previous, correction=True), "logits"
        )
        return ModelPackage(
            {"draft": draft, "draft_correction": _make_model(correction_graph)}, config=config
        )
