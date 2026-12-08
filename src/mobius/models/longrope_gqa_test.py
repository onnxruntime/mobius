# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""LongRoPE through fused-rotary GroupQueryAttention matches the reference Attention path."""

from __future__ import annotations

import zlib

import numpy as np
import onnx_ir as ir
import pytest

from mobius._builder import build_from_module
from mobius._registry import registry
from mobius._testing import make_config

ort = pytest.importorskip("onnxruntime")

_ORIGINAL = 16


def _config():
    return make_config(
        max_position_embeddings=64,
        original_max_position_embeddings=_ORIGINAL,
        rope_type="longrope",
        rope_scaling={"short_factor": [1.0] * 8, "long_factor": [4.0] * 8},
    )


def _session(execution_provider: str, expect_op: str):
    model = build_from_module(
        registry.get("phi3")(_config()), _config(), execution_provider=execution_provider
    )["model"]
    assert any(node.op_type == expect_op for node in model.graph)
    for name, init in model.graph.initializers.items():
        if init.const_value is None:
            # Seed by name so both builds get identical weights; large enough that attention
            # is peaked and the rotary tables reach the logits.
            rng = np.random.default_rng(zlib.crc32(name.encode()))
            shape = tuple(init.shape)
            init.const_value = ir.Tensor((rng.standard_normal(shape) * 0.5).astype(np.float32))
    return ort.InferenceSession(
        ir.to_proto(model).SerializeToString(), providers=["CPUExecutionProvider"]
    )


def _logits(session, input_ids: np.ndarray) -> np.ndarray:
    batch, length = input_ids.shape
    feeds = {}
    for value in session.get_inputs():
        if value.name == "input_ids":
            feeds[value.name] = input_ids
        elif value.name == "attention_mask":
            feeds[value.name] = np.ones((batch, length), np.int64)
        elif value.name == "position_ids":
            feeds[value.name] = np.arange(length, dtype=np.int64)[None].repeat(batch, 0)
        else:
            heads, head_dim = value.shape[1], value.shape[3]
            feeds[value.name] = np.zeros((batch, heads, 0, head_dim), np.float32)
    return session.run(["logits"], feeds)[0]


@pytest.mark.parametrize("length", [_ORIGINAL - 4, _ORIGINAL, _ORIGINAL + 8])
def test_gqa_longrope_matches_reference_across_original_length(length):
    gqa = _session("cpu", "GroupQueryAttention")
    reference = _session("default", "Attention")
    input_ids = np.random.default_rng(0).integers(1, 100, size=(1, length)).astype(np.int64)
    np.testing.assert_allclose(
        _logits(gqa, input_ids), _logits(reference, input_ids), rtol=1e-4, atol=1e-4
    )
