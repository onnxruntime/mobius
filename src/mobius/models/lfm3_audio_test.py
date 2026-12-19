# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Graph and precision-contract checks for the LFM3 Audio frontend."""

from __future__ import annotations

import sys
from pathlib import Path

import onnx_ir as ir
import pytest

from mobius import build_from_module
from mobius._configs import Lfm2Config, Lfm3AudioConfig
from mobius._testing import create_test_builder, create_test_input
from mobius.integrations.onnx_genai import write_onnx_genai_config
from mobius.integrations.ort_genai import write_ort_genai_config
from mobius.models.lfm3_audio import Lfm3AudioEncoder, Lfm3AudioForConditionalGeneration

# tests/_test_configs.py provides the tiny LFM3-Audio config.
_TESTS_DIR = Path(__file__).resolve().parents[3] / "tests"
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))

from _test_configs import lfm3_audio_config  # noqa: E402


def _config(**kwargs):
    return Lfm2Config(
        hidden_size=32,
        intermediate_size=64,
        block_auto_adjust_ff_dim=False,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=2,
        head_dim=8,
        layer_types=["conv", "full_attention"],
        short_conv_kernel=3,
        rope_type="default",
        max_position_embeddings=128,
        **kwargs,
    )


@pytest.mark.parametrize("conv_kind", ["conv", "linear_attention"])
def test_audio_config_normalizes_encoder_convolution(conv_kind):
    backbone = {
        "model_type": "lfm2",
        "hidden_size": 32,
        "intermediate_size": 64,
        "vocab_size": 125_100,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "num_hidden_layers": 2,
        "layer_types": [conv_kind, "full_attention"],
    }
    config = Lfm3AudioConfig.from_transformers(
        {
            "text_config": {**backbone, "model_type": "lfm3"},
            "audio_encoder_config": {
                "text_config": {
                    **backbone,
                    "rope_parameters": {"rope_type": "default", "rope_theta": 10_000.0},
                },
            },
            "depth_config": {**backbone, "model_type": "lfm3"},
        }
    )
    assert config.encoder_config is not None
    assert config.encoder_config.layer_types == ["conv", "full_attention"]
    assert backbone["layer_types"] == [conv_kind, "full_attention"]
    Lfm3AudioEncoder(config.encoder_config, conv_channels=4)


@pytest.mark.parametrize("dtype", [ir.DataType.FLOAT16, ir.DataType.BFLOAT16])
def test_encoder_rejects_unqualified_compute_dtype(dtype):
    with pytest.raises(ValueError, match="requires float32 compute"):
        Lfm3AudioEncoder(_config(dtype=dtype), conv_channels=4)


@pytest.mark.parametrize("dtype", [ir.DataType.FLOAT16, ir.DataType.BFLOAT16])
def test_encoder_rejects_reduced_precision_processor_boundary(dtype):
    module = Lfm3AudioEncoder(_config(), conv_channels=4)
    builder, op, _ = create_test_builder()
    features = create_test_input(builder, "input_features", [2, 128, 25], dtype=dtype)
    lengths = create_test_input(builder, "feature_lengths", [2], dtype=ir.DataType.INT64)
    with pytest.raises(ValueError, match="input_features must be float32"):
        module(op, features, lengths)


def test_encoder_builds_dynamic_batch_and_frames():
    module = Lfm3AudioEncoder(_config(), conv_channels=4)
    builder, op, graph = create_test_builder()
    features = create_test_input(builder, "input_features", ["batch", 128, "frames"])
    lengths = create_test_input(builder, "feature_lengths", ["batch"], dtype=ir.DataType.INT64)
    output, output_lengths = module(op, features, lengths)
    builder.add_output(output, "audio_features")
    builder.add_output(output_lengths, "audio_feature_lengths")
    assert len(graph.outputs) == 2
    assert any(node.op_type == "Attention" for node in graph)
    assert any(node.op_type == "CausalConvWithState" for node in graph)


def test_audio_has_no_ort_genai_config(tmp_path):
    config = lfm3_audio_config()
    package = build_from_module(
        Lfm3AudioForConditionalGeneration(config), config, task="lfm3-audio"
    )
    with pytest.raises(ValueError, match="Lfm3AudioPipeline"):
        write_ort_genai_config(package, str(tmp_path))
    assert not list(tmp_path.iterdir())


def test_audio_has_no_onnx_genai_metadata(tmp_path):
    config = lfm3_audio_config()
    package = build_from_module(
        Lfm3AudioForConditionalGeneration(config), config, task="lfm3-audio"
    )
    with pytest.raises(ValueError, match="Lfm3AudioPipeline"):
        write_onnx_genai_config(package, str(tmp_path))
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("ep", ["cpu", "onnx-standard"])
def test_audio_builds_four_component_package(ep):
    config = lfm3_audio_config()
    package = build_from_module(
        Lfm3AudioForConditionalGeneration(config),
        config,
        task="lfm3-audio",
        execution_provider=ep,
    )
    assert set(package) == {"audio_encoder", "embedding", "decoder", "depth_decoder"}
    assert [value.name for value in package["decoder"].graph.outputs][:2] == [
        "logits",
        "hidden_states",
    ]
    depth_attention = [
        node for node in package["depth_decoder"].graph if node.op_type == "Attention"
    ]
    assert len(depth_attention) == 1
    assert depth_attention[0].attributes.get_int("is_causal") == 0
    decoder_ops = {node.op_type for node in package["decoder"].graph}
    assert "Attention" in decoder_ops
    assert "GroupQueryAttention" not in decoder_ops
    if ep == "onnx-standard":
        encoder_nodes = list(package["audio_encoder"].graph.all_nodes())
        assert all(not node.domain for node in encoder_nodes)
        assert not any(node.op_type == "CausalConvWithState" for node in encoder_nodes)
