# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Qwen3-VL vision attention shares one block-diagonal bias across all blocks."""

from __future__ import annotations

import numpy as np
import onnx_ir as ir
import pytest

from mobius._testing import create_test_builder, create_test_input
from mobius.components._qwen3_vl_vision import Qwen3VLVisionAttention, Qwen3VLVisionModel

_DEPTH = 3


def _vision_graph(share_bias: bool = True) -> ir.Model:
    module = Qwen3VLVisionModel(
        depth=_DEPTH,
        hidden_size=16,
        intermediate_size=32,
        num_heads=2,
        patch_size=2,
        temporal_patch_size=2,
        out_hidden_size=24,
        num_position_embeddings=16,
    )
    builder, op, graph = create_test_builder()
    pixels = create_test_input(builder, "pixel_values", ["patches", 24])
    grid = create_test_input(builder, "image_grid_thw", ["images", 3], ir.DataType.INT64)
    if share_bias:
        outputs = module(op, pixels, grid)
    else:
        # Reference: rebuild the bias in every block, as before sharing.
        original = Qwen3VLVisionAttention._block_diagonal_bias

        def fresh(op_, query, cu_seqlens, hidden_states):
            cu_seqlens.meta.pop("mobius.block_diagonal_bias", None)
            return original(op_, query, cu_seqlens, hidden_states)

        Qwen3VLVisionAttention._block_diagonal_bias = staticmethod(fresh)
        try:
            outputs = module(op, pixels, grid)
        finally:
            Qwen3VLVisionAttention._block_diagonal_bias = staticmethod(original)
    outputs = outputs if isinstance(outputs, tuple) else (outputs,)
    for index, value in enumerate(outputs):
        value.name = f"output_{index}"
        graph.outputs.append(value)
    rng = np.random.default_rng(0)
    for init in graph.initializers.values():
        if init.const_value is None:
            data = (rng.standard_normal(tuple(init.shape)) * 0.2).astype(np.float32)
            init.const_value = ir.Tensor(data)
    return ir.Model(graph, ir_version=10)


def test_attention_blocks_share_one_bias():
    graph = _vision_graph().graph
    attention = [node for node in graph if node.op_type == "Attention"]
    assert len(attention) == _DEPTH
    assert len({id(node.inputs[3]) for node in attention}) == 1


def test_shared_bias_matches_per_block_bias():
    ort = pytest.importorskip("onnxruntime")
    feeds = {
        "pixel_values": np.random.default_rng(1).standard_normal((20, 24)).astype(np.float32),
        # Two images, so the bias is genuinely block diagonal.
        "image_grid_thw": np.array([[1, 2, 2], [1, 4, 4]], dtype=np.int64),
    }
    results = []
    for share in (True, False):
        model = _vision_graph(share)
        session = ort.InferenceSession(
            ir.to_proto(model).SerializeToString(), providers=["CPUExecutionProvider"]
        )
        results.append(session.run(None, feeds))
    for shared, per_block in zip(*results, strict=True):
        np.testing.assert_array_equal(shared, per_block)
