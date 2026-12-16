# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Text-position MTP input/output contracts for Qwen4 GGUF packages."""

from __future__ import annotations

import onnx_ir as ir

from mobius._model_package import ModelPackage
from mobius.tasks._base import ModelTask, _make_graph
from mobius.tasks._qwen4_exp import (
    _finalize_qwen4_decoder,
    _make_qwen4_state_inputs,
    _register_qwen4_outputs,
)


class Qwen4MTPSeedTask(ModelTask):
    """Expose the unmixed HC residual used by the attached MTP head."""

    def _extra_inputs(self, builder, config, batch, seq):
        return []

    def build(self, module, config):
        batch, seq, past = map(ir.SymbolicDim, ("batch", "sequence_len", "past_sequence_len"))
        graph, builder = _make_graph("qwen4_mtp")
        input_ids = builder.input("input_ids", dtype=ir.DataType.INT64, shape=[batch, seq])
        mask = builder.input(
            "attention_mask",
            dtype=ir.DataType.INT64,
            shape=[batch, "past_sequence_len + sequence_len"],
        )
        axes = [4] if config.vision is not None else []
        positions = builder.input(
            "position_ids", dtype=ir.DataType.INT64, shape=[*axes, batch, seq]
        )
        past_positions = builder.input(
            "past_position_ids", dtype=ir.DataType.INT64, shape=[*axes, batch, past]
        )
        states = _make_qwen4_state_inputs(builder, config, batch, past, past_positions)
        extra = self._extra_inputs(builder, config, batch, seq)
        logits, present, all_positions, seed = module(
            builder.op, input_ids, mask, positions, past_positions, states, *extra
        )
        _register_qwen4_outputs(builder, config, logits, present, all_positions)
        builder.add_output(seed, "mtp_seed")
        model = _finalize_qwen4_decoder(
            graph,
            config,
            position_axes=["text", "temporal", "height", "width"] if axes else ["text"],
        )
        model.metadata_props["mobius.mtp_seed"] = "unmixed-hyper-connection-residual"
        if isinstance(self, Qwen4MTPTask):
            model.metadata_props["mobius.semantic_reference_revision"] = (
                "llama.cpp@59b716523f1ba73be12a9f0f51eb4c072b7fa523:qwen4exp.cpp:graph_mtp"
            )
        return ModelPackage({"model": model}, config=config)


class Qwen4MTPTask(Qwen4MTPSeedTask):
    """Consume and return HC-wide residuals with independent QSA state."""

    def _extra_inputs(self, builder, config, batch, seq):
        return [
            builder.input(
                "hidden_states",
                dtype=config.dtype,
                shape=[batch, seq, config.hc_count * config.hidden_size],
            )
        ]
