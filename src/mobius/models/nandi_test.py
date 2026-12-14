# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""NandiBERT graph, raw-config and reduced-precision contracts."""

from __future__ import annotations

from contextlib import closing
from types import SimpleNamespace

import numpy as np
import onnx_ir as ir
import pytest
import torch

from mobius import build_from_module
from mobius._registry import registry
from mobius._testing import create_test_builder, create_test_input
from mobius._testing.ort_inference import OnnxModelSession
from mobius.models.nandi import NandiConfig, NandiForMaskedLM, _scale_bf16_scores
from mobius.tasks._base import _make_model


def tiny_nandi_config(**overrides):
    fields = dict(
        model_type="nandi_encoder",
        vocab_size=128,
        hidden_size=48,
        intermediate_size=64,
        num_attention_heads=6,
        num_key_value_heads=2,
        head_dim=8,
        num_hidden_layers=2,
        embedding_rank=12,
        max_position_embeddings=128,
        rope_theta=1_000_000.0,
        rope_type="default",
        hidden_act="silu",
        tie_word_embeddings=False,
    )
    fields.update(overrides)
    return NandiConfig(**fields)


@pytest.mark.parametrize("raw", [True, False])
def test_nandi_pinned_config_extraction(raw):
    fields = dict(
        model_type="nandi_encoder",
        vocab_size=100352,
        hidden_size=768,
        intermediate_size=1280,
        num_attention_heads=6,
        num_key_value_heads=2,
        head_dim=128,
        num_hidden_layers=28,
        max_position_embeddings=16384,
        embedding_rank=192,
        factorized_embedding=True,
        qk_norm=True,
        mlm_head="dense",
        tie_word_embeddings=False,
        attention_bias=False,
        torch_dtype="bfloat16",
        rope_parameters={"rope_type": "default", "rope_theta": 1_000_000.0},
    )
    config = NandiConfig.from_transformers(fields if raw else SimpleNamespace(**fields))
    assert config.embedding_rank == 192
    assert config.hidden_size == 768
    assert config.num_attention_heads == 6
    assert config.num_key_value_heads == 2
    assert config.rope_theta == pytest.approx(1_000_000.0)
    assert not config.attn_o_bias
    assert config.qk_norm
    assert registry.get("nandi_encoder") is NandiForMaskedLM


@pytest.mark.parametrize("dtype", [ir.DataType.FLOAT, ir.DataType.BFLOAT16])
def test_nandi_graph_preserves_compute_dtype(dtype):
    config = tiny_nandi_config(dtype=dtype)
    package = build_from_module(NandiForMaskedLM(config), config, task="fill-mask")
    graph = package["model"].graph
    assert [value.name for value in graph.outputs] == ["logits"]
    assert graph.outputs[0].dtype == dtype
    matmuls = [node for node in graph if node.op_type == "MatMul"]
    assert matmuls
    assert all(node.inputs[0].dtype == dtype for node in matmuls)
    attention = [node for node in graph if node.op_type == "Attention"]
    assert len(attention) == (0 if dtype == ir.DataType.BFLOAT16 else 2)
    assert all(node.attributes["is_causal"].as_int() == 0 for node in attention)
    assert all(node.inputs[0].dtype == dtype for node in attention)
    assert not any(value.name.startswith("past") for value in graph.inputs)


@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"embedding_rank": 0}, "embedding_rank"),
        ({"layer_sharing_repeats": 0}, "layer_sharing_repeats"),
        ({"mlm_head": "other"}, "mlm_head"),
        ({"rope_type": "linear"}, "rope_type"),
    ],
)
def test_nandi_rejects_invalid_architecture(overrides, match):
    with pytest.raises(ValueError, match=match):
        NandiForMaskedLM(tiny_nandi_config(**overrides))


def test_nandi_bf16_python_scalar_rounding():
    builder, op, graph = create_test_builder()
    value = create_test_input(builder, "scores", [3])
    scores = op.Cast(value, to=ir.DataType.BFLOAT16)
    scaled = _scale_bf16_scores(op, scores, 128**-0.5)
    builder.add_output(op.Cast(scaled, to=ir.DataType.FLOAT), "scaled")
    values = np.asarray([67.0, -67.0, 3.125], dtype=np.float32)
    with closing(OnnxModelSession(_make_model(graph), intra_op_num_threads=2)) as session:
        actual = session.run({"scores": values})["scaled"]
    expected = (torch.from_numpy(values).bfloat16() * (128**-0.5)).float().numpy()
    np.testing.assert_array_equal(actual, expected)
