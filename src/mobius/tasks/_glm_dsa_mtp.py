# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Independent expanded MLA cache contract for the GLM NextN sidecar."""

from __future__ import annotations

import onnx_ir as ir

from mobius._configs import ArchitectureConfig
from mobius._model_package import ModelPackage
from mobius.models.glm_dsa_mtp import GlmDsaMtpModel
from mobius.tasks._base import ModelTask, _make_graph, _make_model


class GlmDsaMtpTask(ModelTask):
    """Expose shared-table embedding/seed inputs and post-norm hidden output."""

    def build(self, module: GlmDsaMtpModel, config: ArchitectureConfig) -> ModelPackage:
        graph, builder = _make_graph("glm_dsa_mtp")
        shape: list[str | int] = ["batch", "sequence_len", config.hidden_size]
        embedding = builder.input("inputs_embeds", dtype=config.dtype, shape=shape)
        hidden = builder.input("hidden_states", dtype=config.dtype, shape=shape)
        mask = builder.input(
            "attention_mask", dtype=ir.DataType.INT64, shape=["batch", "total_sequence_len"]
        )
        positions = builder.input(
            "position_ids", dtype=ir.DataType.INT64, shape=["batch", "sequence_len"]
        )
        nope_dim, rope_dim = config.qk_nope_head_dim, config.qk_rope_head_dim
        if nope_dim is None or rope_dim is None:
            raise ValueError("GLM-DSA NextN requires explicit MLA key dimensions")
        key_dim = nope_dim + rope_dim
        key = builder.input(
            "past_key_values.0.key",
            dtype=config.dtype,
            shape=["batch", config.num_attention_heads, "past_sequence_len", key_dim],
        )
        value = builder.input(
            "past_key_values.0.value",
            dtype=config.dtype,
            shape=[
                "batch",
                config.num_attention_heads,
                "past_sequence_len",
                config.v_head_dim,
            ],
        )
        output, present = module(
            builder.op, embedding, hidden, mask, positions, [(key, value)]
        )
        builder.add_output(output, "mtp_hidden")
        builder.add_output(present[0][0], "present.0.key")
        builder.add_output(present[0][1], "present.0.value")
        model = _make_model(graph)
        model.metadata_props["mobius.cache_abi"] = (
            "glm-dsa-mtp:independent-expanded-mla;dynamic-concat;dense-attention"
        )
        return ModelPackage({"model": model}, config=config)
