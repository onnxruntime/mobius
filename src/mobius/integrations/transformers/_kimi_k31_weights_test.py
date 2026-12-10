# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

from __future__ import annotations

import hashlib
import json
import re
import types

import numpy as np
import onnx
import onnx_ir as ir
import pytest
import torch
from onnx.reference import ReferenceEvaluator
from safetensors.torch import save_file

from mobius import ModelPackage, build, build_from_module
from mobius._configs import KimiK31Config
from mobius._flags import override_flags
from mobius.integrations._original_safetensors_test import _BLOCK
from mobius.integrations.compressed_tensors._mxfp4 import decode_sglang_mxfp4
from mobius.models.kimi_k3_test import _text_config
from mobius.models.kimi_k31 import KimiK31CausalLMModel
from mobius.models.kimi_k31_test import _weights
from mobius.tasks import KimiK31CausalLMTask
from mobius.tasks._base import _make_graph, _make_model

pytestmark = pytest.mark.opset29
requires_target_schemas = pytest.mark.skipif(
    not all(onnx.defs.has(name, 29) for name in ("GroupedMatMul", "LinearAttention")),
    reason="Native K3.1 graph tests require GroupedMatMul/LinearAttention-29 schemas.",
)


def _native_fixture(directory, *, vision=False):
    quantization = {
        "quant_method": "compressed-tensors",
        "format": "mxfp4-pack-quantized",
        "quantization_status": "compressed",
        "config_groups": {
            "group_0": {
                "format": "mxfp4-pack-quantized",
                "targets": ["Linear"],
                "input_activations": None,
                "output_activations": None,
                "weights": {
                    "group_size": 32,
                    "num_bits": 4,
                    "type": "float",
                    "strategy": "group",
                    "scale_dtype": "torch.uint8",
                    "symmetric": True,
                    "dynamic": False,
                },
            }
        },
    }
    text = _text_config(
        routed_expert_hidden_size=32,
        moe_intermediate_size=32,
        quantization_config=quantization,
        dsa_config={
            "dsa_layers": [2],
            "index_num_heads": 2,
            "index_head_dim": 8,
            "index_topk": 2,
            "index_rope_dim": 0,
            "index_k_norm_type": "layernorm",
            "index_topk_freq": 1,
            "index_skip_topk_offset": 1,
        },
    )
    raw = {"model_type": "kimi_k31", "text_config": vars(text), "tie_word_embeddings": False}
    if vision:
        from mobius.models._kimi_k31_vision_test import _vision_config

        raw["vision_config"] = _vision_config()
    config = KimiK31Config.from_transformers(types.SimpleNamespace(**raw))
    with override_flags(experimental_opset29=True):
        package = build_from_module(
            KimiK31CausalLMModel(config),
            config,
            KimiK31CausalLMTask(),
            execution_provider="onnx-standard",
        )
    weights = {}
    for graph in package.values():
        weights.update(_weights(graph))
    original = {}
    for name, value in weights.items():
        source = (
            name
            if name.startswith(("vision_tower.", "mm_projector."))
            else "language_model." + name
        )
        if ".experts." in name:
            for ours, native in (("gate_proj", "w1"), ("down_proj", "w2"), ("up_proj", "w3")):
                source = re.sub(rf"(\.experts\.\d+)\.{ours}\.", rf"\1.{native}.", source)
            source = source.replace(".block_sparse_moe.moe.", ".block_sparse_moe.")
            root = source.removesuffix(".weight")
            original[root + ".weight_packed"] = (
                torch.frombuffer(bytearray(_BLOCK * (value.numel() // 32)), dtype=torch.uint8)
                .reshape(value.shape[0], value.shape[1] // 2)
                .clone()
            )
            original[root + ".weight_scale"] = torch.full(
                (value.shape[0], value.shape[1] // 32), 121, dtype=torch.uint8
            )
        elif name.endswith(("k_b_proj.weight", "v_b_proj.weight")):
            continue
        elif "res_score.weight" in name:
            suffix = name.rsplit(".", 2)[-2]
            norm, proj = {
                "attn_res_score": ("self_attention_res_norm", "self_attention_res_proj"),
                "ffn_res_score": ("mlp_res_norm", "mlp_res_proj"),
                "output_res_score": ("output_attn_res_norm", "output_attn_res_proj"),
            }[suffix]
            root = source.removesuffix(suffix + ".weight")
            original[root + norm + ".weight"] = torch.ones(
                value.shape[-1], dtype=torch.bfloat16
            )
            original[root + proj + ".weight"] = value.bfloat16()
        else:
            source = source.replace(".block_sparse_moe.moe.", ".block_sparse_moe.")
            source = source.replace(".routed_down_proj.", ".routed_expert_down_proj.")
            source = source.replace(".routed_up_proj.", ".routed_expert_up_proj.")
            source = source.replace(".routed_norm.", ".routed_expert_norm.")
            if name.endswith(".A_log"):
                value = torch.cat(
                    (value, torch.zeros(config.linear_key_head_dim - value.numel()))
                )
            if "conv1d.weight" in name:
                value = value.unsqueeze(1)
            keep_float = any(
                key in name
                for key in ("A_log", "dt_bias", "conv1d", "o_norm", "correction_bias")
            )
            original[source] = value.float() if keep_float else value.bfloat16()
    root = "model.layers.1.self_attn."
    k = weights[root + "k_b_proj.weight"].reshape(2, 8, 16)
    v = weights[root + "v_b_proj.weight"].reshape(2, 8, 16)
    original["language_model." + root + "kv_b_proj.weight"] = (
        torch.cat((k, v), 1).reshape(32, 16).bfloat16()
    )
    directory.mkdir()
    (directory / "config.json").write_text(json.dumps(raw))
    save_file(original, directory / "model.safetensors")
    return config


@pytest.mark.parametrize("dtype", ["f32", "bf16"])
@requires_target_schemas
def test_public_native_original_byte_prefill_and_cached_replay(tmp_path, dtype):
    import ml_dtypes

    source_dir = tmp_path / "native"
    _native_fixture(source_dir)
    source = source_dir / "model.safetensors"
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    with override_flags(experimental_opset29=True):
        package = build(str(source_dir), dtype=dtype, execution_provider="onnx-standard")
    package.save(source_dir)
    restored = ModelPackage.load(source_dir)
    manifest = json.loads((source_dir / "original-safetensors.json").read_text())
    model_path = source_dir / manifest["models"]["model"]
    onnx.checker.check_model(str(model_path), full_check=True)
    model = restored["model"]
    assert sum(node.op_type == "GroupedMatMul" for node in model.graph) == 6
    assert any(
        value.dtype == ir.DataType.FLOAT4E2M1 for value in model.graph.initializers.values()
    )
    evaluator = ReferenceEvaluator(str(model_path))
    cache_dtype = ml_dtypes.bfloat16 if dtype == "bf16" else np.float32
    state = {}
    for value in model.graph.inputs:
        if not value.name.startswith("past_key_values."):
            continue
        shape = [
            dim if isinstance(dim, int) else 2 if str(dim) == "batch" else 0
            for dim in value.shape
        ]
        state[value.name] = np.zeros(
            shape, np.float32 if "recurrent_state" in value.name else cache_dtype
        )
    ids = np.asarray([[1, 2, 3, 4], [0, 5, 6, 7]], np.int64)
    mask = np.asarray([[1, 1, 1, 1], [0, 1, 1, 1]], np.int64)

    def run(start, end, cache):
        return evaluator.run(
            None,
            {
                "input_ids": ids[:, start:end],
                "attention_mask": mask[:, :end],
                "position_ids": np.broadcast_to(np.arange(start, end), (2, end - start)),
                **cache,
            },
        )

    full = run(0, 4, state)
    outputs = [value.name for value in model.graph.outputs]
    chunks = []
    for start, end in ((0, 2), (2, 3), (3, 4)):
        values = run(start, end, state)
        chunks.append(values[0])
        state = {
            name.replace("present.", "past_key_values."): value
            for name, value in zip(outputs[1:], values[1:], strict=True)
        }
    tol = 0.02 if dtype == "bf16" else 3e-5
    np.testing.assert_allclose(
        full[0].astype(np.float32),
        np.concatenate(chunks, 1).astype(np.float32),
        atol=tol,
        rtol=tol,
    )
    for expected, actual in zip(full[1:], values[1:], strict=True):
        np.testing.assert_allclose(
            actual.astype(np.float32), expected.astype(np.float32), atol=tol, rtol=tol
        )
    assert hashlib.sha256(source.read_bytes()).hexdigest() == digest


@requires_target_schemas
def test_native_default_bf16_vision_pipeline_and_text_only(tmp_path):
    import ml_dtypes

    source_dir = tmp_path / "multimodal"
    _native_fixture(source_dir, vision=True)
    original = hashlib.sha256((source_dir / "model.safetensors").read_bytes()).hexdigest()
    with override_flags(experimental_opset29=True):
        package = build(str(source_dir), execution_provider="onnx-standard")
        text_only = build(str(source_dir), text_only=True, execution_provider="onnx-standard")
    assert package.config.dtype == ir.DataType.BFLOAT16
    assert set(package) == {"decoder", "vision_encoder", "embedding"}
    assert set(text_only) == {"model"}
    assert text_only.config.dtype == ir.DataType.BFLOAT16
    package.save(source_dir)
    restored = ModelPackage.load(source_dir)
    manifest = json.loads((source_dir / "original-safetensors.json").read_text())
    sessions = {}
    for role, filename in manifest["models"].items():
        path = source_dir / filename
        onnx.checker.check_model(str(path), full_check=True)
        sessions[role] = ReferenceEvaluator(str(path))
    rng = np.random.default_rng(42)
    features = sessions["vision_encoder"].run(
        None,
        {
            "pixel_values": rng.uniform(-1, 1, (4, 3, 14, 14)).astype(np.float32),
            "grid_thw": np.array([1, 2, 2], np.int64),
        },
    )[0]
    ids = np.array([[1, 163605, 2], [3, 163605, 4]], np.int64)
    embeds = sessions["embedding"].run(
        None,
        {
            "input_ids": ids,
            "image_features": np.concatenate((features, -features)),
        },
    )[0]
    decoder = restored["decoder"]
    state = {}
    for value in decoder.graph.inputs:
        if value.name.startswith("past_key_values."):
            shape = [
                d if isinstance(d, int) else 2 if str(d) == "batch" else 0 for d in value.shape
            ]
            state[value.name] = np.zeros(
                shape, np.float32 if "recurrent_state" in value.name else ml_dtypes.bfloat16
            )

    def run(start, end, cache):
        return sessions["decoder"].run(
            None,
            {
                "inputs_embeds": embeds[:, start:end],
                "attention_mask": np.ones((2, end), np.int64),
                "position_ids": np.broadcast_to(np.arange(start, end), (2, end - start)),
                **cache,
            },
        )

    full = run(0, 3, state)
    prefix = run(0, 2, state)
    state = {
        value.name.replace("present.", "past_key_values."): data
        for value, data in zip(decoder.graph.outputs[1:], prefix[1:], strict=True)
    }
    last = run(2, 3, state)
    np.testing.assert_allclose(
        full[0].astype(np.float32),
        np.concatenate((prefix[0], last[0]), 1).astype(np.float32),
        atol=0.02,
        rtol=0.02,
    )
    for expected, actual in zip(full[1:], last[1:], strict=True):
        np.testing.assert_allclose(
            expected.astype(np.float32), actual.astype(np.float32), atol=0.02, rtol=0.02
        )
    assert (
        hashlib.sha256((source_dir / "model.safetensors").read_bytes()).hexdigest() == original
    )


@requires_target_schemas
@pytest.mark.parametrize(
    "change", ["scale_shape", "source_precision", "dense_uint8", "extra_packed"]
)
def test_native_invalid_layout_precision_and_packed_closure_fail_closed(tmp_path, change):
    from safetensors.torch import load_file

    directory = tmp_path / "source"
    _native_fixture(directory)
    path = directory / "model.safetensors"
    tensors = load_file(path)
    if change == "scale_shape":
        name = next(name for name in tensors if name.endswith(".weight_scale"))
        tensors[name] = tensors[name][:, :0].contiguous()
    elif change == "source_precision":
        name = next(name for name in tensors if name.endswith(".q_conv1d.weight"))
        tensors[name] = tensors[name].bfloat16()
    elif change == "dense_uint8":
        name = next(name for name in tensors if name.endswith(".q_conv1d.weight"))
        tensors[name] = tensors[name].to(torch.uint8)
    else:
        tensors["unknown.weight_packed"] = torch.zeros((2, 16), dtype=torch.uint8)
    save_file(tensors, path)
    message = {
        "scale_shape": "logical matrix",
        "source_precision": "source dtype",
        "dense_uint8": "only supported for explicit native MXFP4",
        "extra_packed": "Unbound",
    }[change]
    with override_flags(experimental_opset29=True), pytest.raises(ValueError, match=message):
        build(str(directory), execution_provider="onnx-standard")


def test_native_mxfp4_zero_scale_saturation_nan_and_bf16_rounding():
    with override_flags(experimental_opset29=True):
        graph, builder = _make_graph()
        packed = builder.input("packed", dtype=ir.DataType.FLOAT4E2M1, shape=[4, 32])
        scales = builder.input("scale", dtype=ir.DataType.FLOAT8E8M0, shape=[4, 1])
        raw = builder.input("raw", dtype=ir.DataType.UINT8, shape=[4, 1])
        builder.add_output(
            decode_sglang_mxfp4(builder.op, packed, scales, raw, dtype=ir.DataType.BFLOAT16),
            "decoded",
        )
        model = _make_model(graph)
    import ml_dtypes

    fp4 = np.tile(np.asarray([6.0, -6.0], np.float32), (4, 16)).astype(ml_dtypes.float4_e2m1fn)
    raw_scale = np.asarray([[0], [1], [254], [255]], np.uint8)
    result = (
        ReferenceEvaluator(ir.serde.serialize_model(model))
        .run(
            None,
            {
                "packed": fp4,
                "scale": raw_scale.view(ml_dtypes.float8_e8m0fnu),
                "raw": raw_scale,
            },
        )[0]
        .astype(np.float32)
    )
    expected_scale = np.ldexp(np.ones(4, np.float32), np.asarray([-127, -126, 127, 0]))
    expected_scale[0] = 0
    with np.errstate(over="ignore"):
        expected = (
            np.tile(np.asarray([6.0, -6.0], np.float32), (4, 16)) * expected_scale[:, None]
        )
    expected = np.clip(
        expected,
        -float(torch.finfo(torch.bfloat16).max),
        float(torch.finfo(torch.bfloat16).max),
    )
    expected[3] = np.nan
    expected = expected.astype(ml_dtypes.bfloat16).astype(np.float32)
    np.testing.assert_array_equal(result, expected)
