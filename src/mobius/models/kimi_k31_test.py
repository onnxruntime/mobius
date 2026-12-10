# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

from __future__ import annotations

import dataclasses
import types

import numpy as np
import onnx
import onnx_ir as ir
import pytest
import torch
from onnx.reference import ReferenceEvaluator

from mobius import build_from_module
from mobius._build_context import build_context
from mobius._configs import KimiK31Config
from mobius._execution_providers import ep_registry
from mobius._flags import override_flags
from mobius._testing.ort_inference import OnnxModelSession
from mobius.functions._lowering_test_utils import expand_grouped_matmul
from mobius.integrations._weight_loading import apply_weights
from mobius.models.kimi_k3_test import _config as _k3_config
from mobius.models.kimi_k3_test import _text_config
from mobius.models.kimi_k31 import (
    KimiK31CausalLMModel,
    KimiK31DeltaAttention,
    KimiK31DSAAttention,
    KimiK31RoutedMoE,
    OriginalDecayKimiK31DeltaAttention,
)
from mobius.tasks import KimiK31CausalLMTask
from mobius.tasks._base import _make_graph, _make_model

pytestmark = [
    pytest.mark.opset29,
    pytest.mark.skipif(
        not all(onnx.defs.has(name, 29) for name in ("GroupedMatMul", "LinearAttention")),
        reason="K3.1 numerical regressions require the experimental opset-29 schemas.",
    ),
]


def _config(**overrides) -> KimiK31Config:
    fields = dataclasses.asdict(_k3_config())
    fields.update(
        model_type="kimi_k31",
        index_n_heads=2,
        index_head_dim=8,
        index_topk=2,
        use_dsa=True,
        index_topk_freq=1,
        index_skip_topk_offset=1,
        indexer_norm_eps=1e-5,
    )
    fields.update(overrides)
    return KimiK31Config(**fields)


def _weights(model: ir.Model, seed: int = 73) -> dict[str, torch.Tensor]:
    rng = np.random.default_rng(seed)
    weights = {}
    for name, value in model.graph.initializers.items():
        if value.const_value is not None:
            continue
        data = rng.normal(0, 0.2, tuple(value.shape)).astype(np.float32)
        if "norm" in name and name.endswith(".weight"):
            data += 1
        weights[name] = torch.from_numpy(data).to(
            torch.bfloat16 if value.dtype == ir.DataType.BFLOAT16 else torch.float32
        )
    apply_weights(model, weights)
    return weights


@pytest.mark.parametrize("as_object", [False, True])
def test_nested_config_preserves_k31_dsa_schedule_and_norm(as_object) -> None:
    dsa = {
        "dsa_layers": [2],
        "index_num_heads": 2,
        "index_head_dim": 8,
        "index_topk": 2,
        "index_rope_dim": 0,
        "index_k_norm_type": "layernorm",
        "index_topk_freq": 1,
        "index_skip_topk_offset": 1,
    }
    text = _text_config(dsa_config=types.SimpleNamespace(**dsa) if as_object else dsa)
    parent = types.SimpleNamespace(model_type="kimi_k31", text_config=text)
    config = KimiK31Config.from_transformers(parent)
    assert config.layer_types == ["kimi_k3_attention", "full_attention", "kimi_k3_attention"]
    assert (config.index_n_heads, config.index_head_dim, config.index_topk) == (2, 8, 2)
    assert config.indexer_norm_eps == pytest.approx(1e-5)
    dsa["index_topk_freq"] = 2
    text.dsa_config = dsa
    with pytest.raises(ValueError, match="all-full NoPE"):
        KimiK31Config.from_transformers(parent)


@pytest.mark.parametrize(
    "attention_class", [KimiK31DeltaAttention, OriginalDecayKimiK31DeltaAttention]
)
def test_kda_qk_normalization_uses_configured_epsilon(attention_class) -> None:
    from mobius.functions import causal_conv_nd_with_state

    config = _config(rms_norm_eps=0.02)
    with (
        override_flags(experimental_opset29=True),
        build_context(ep_registry.require("onnx-standard")),
    ):
        graph, builder = _make_graph()
        module = attention_class(config)
        heads, dim = config.linear_num_key_heads, config.linear_key_head_dim
        width = heads * dim
        hidden = builder.input(
            "hidden", dtype=ir.DataType.FLOAT, shape=[1, 2, config.hidden_size]
        )
        mask = builder.input("mask", dtype=ir.DataType.INT64, shape=[1, 2])
        conv = builder.input(
            "conv",
            dtype=ir.DataType.FLOAT,
            shape=[1, width, config.linear_conv_kernel_dim - 1],
        )
        recurrent = builder.input(
            "recurrent",
            dtype=ir.DataType.FLOAT,
            shape=[1, heads, dim, config.linear_value_head_dim],
        )
        module(builder.op, hidden, mask, conv, conv, conv, recurrent)
        normalizations = [
            node
            for node in graph
            if node.op_type == "Div"
            and node.inputs[1].producer() is not None
            and node.inputs[1].producer().op_type == "Sqrt"
        ]
        assert len(normalizations) == 2
        for index, node in enumerate(normalizations):
            builder.add_output(node.inputs[0], f"raw{index}")
            builder.add_output(node.outputs[0], f"normalized{index}")
        model = _make_model(graph)
        convolution = causal_conv_nd_with_state(
            opset_version=29,
            kernel_size=config.linear_conv_kernel_dim,
            channels=width,
            activation="silu",
        )
        model.functions[convolution.identifier()] = convolution
    _weights(model)
    feeds = {
        "hidden": np.random.default_rng(42)
        .normal(size=(1, 2, config.hidden_size))
        .astype(np.float32),
        "mask": np.ones((1, 2), np.int64),
        "conv": np.zeros((1, width, config.linear_conv_kernel_dim - 1), np.float32),
        "recurrent": np.zeros((1, heads, dim, config.linear_value_head_dim), np.float32),
    }
    results = ReferenceEvaluator(ir.serde.serialize_model(model)).run(None, feeds)
    for raw, actual in zip(results[::2], results[1::2], strict=True):
        expected = raw / np.sqrt(
            np.sum(raw * raw, axis=-1, keepdims=True) + config.rms_norm_eps
        )
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-7)
        old = raw / np.sqrt(np.sum(raw * raw, axis=-1, keepdims=True) + 1e-6)
        assert not np.allclose(actual, old, rtol=1e-4, atol=1e-5)


def test_dsa_prefill_decode_and_index_cache_match_pinned_equations() -> None:
    """llama.cpp 98c7da3 kimi-k31.cpp build_dsa_layer, without backend KV quantization."""
    config = _config()
    with (
        override_flags(experimental_opset29=True),
        build_context(ep_registry.require("onnx-standard")),
    ):
        graph, builder = _make_graph()
        module = KimiK31DSAAttention(config)
        x = builder.input("x", dtype=ir.DataType.FLOAT, shape=[2, "S", 32])
        bias = builder.input("bias", dtype=ir.DataType.FLOAT, shape=[2, 1, "S", "T"])
        latent = builder.input("latent", dtype=ir.DataType.FLOAT, shape=[2, "P", 20])
        index = builder.input("index", dtype=ir.DataType.FLOAT, shape=[2, "P", 8])
        output, states = module(builder.op, x, bias, (latent, index))
        builder.add_output(output, "output")
        for value, name in zip(states, ("present_latent", "present_index")):
            builder.add_output(value, name)
        model = _make_model(graph)
    weights = _weights(model)
    session = ReferenceEvaluator(ir.serde.serialize_model(model))
    rng = np.random.default_rng(42)
    values = rng.normal(0, 1, (2, 7, 32)).astype(np.float32)
    actual_state = [np.zeros((2, 0, 20), np.float32), np.zeros((2, 0, 8), np.float32)]
    expected_state = [torch.from_numpy(value.copy()) for value in actual_state]

    def linear(x, name):
        return x @ weights[name + ".weight"].T

    def rms(x, name):
        return (
            x
            * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-5)
            * weights[name + ".weight"]
        )

    past = 0
    for count in (3, 1, 3):
        total = past + count
        blocked = np.arange(total)[None, :] > np.arange(past, total)[:, None]
        attention_bias = np.broadcast_to(
            np.where(blocked, -np.inf, 0).astype(np.float32), (2, 1, count, total)
        ).copy()
        attention_bias[1, :, :, 0] = -np.inf  # Left-padded history, batch != query length.
        actual = session.run(
            None,
            {
                "x": values[:, past:total],
                "bias": attention_bias,
                "latent": actual_state[0],
                "index": actual_state[1],
            },
        )
        x = torch.from_numpy(values[:, past:total])
        qr = rms(linear(x, "q_a_proj"), "q_a_layernorm")
        q = linear(qr, "q_b_proj").reshape(2, count, 2, 12)
        compressed = linear(x, "kv_a_proj_with_mqa")
        latent_now = torch.cat(
            (rms(compressed[..., :16], "kv_a_layernorm"), compressed[..., 16:]), -1
        )
        all_latent = torch.cat((expected_state[0], latent_now), 1)
        ik = torch.nn.functional.layer_norm(
            linear(x, "indexer.wk"),
            (8,),
            weights["indexer.k_norm.weight"],
            weights["indexer.k_norm.bias"],
            eps=1e-5,
        )
        all_index = torch.cat((expected_state[1], ik), 1)
        iq = linear(qr, "indexer.wq_b").reshape(2, count, 2, 8)
        iw = linear(x, "indexer.weights_proj") / np.sqrt(16)
        scores = torch.einsum("bshd,btd->bsht", iq, all_index).relu()
        scores = (scores * iw.unsqueeze(-1)).sum(2) + torch.from_numpy(attention_bias[:, 0])
        selected = scores.topk(min(2, total), dim=-1).indices
        selection = torch.full_like(scores, -torch.inf).scatter_(-1, selected, 0)
        kb = weights["k_b_proj.weight"].reshape(2, 8, 16)
        qa = torch.einsum("bshd,hdr->bshr", q[..., :8], kb)
        qa = torch.cat((qa, q[..., 8:]), -1)
        logits = torch.einsum("bshd,btd->bhst", qa, all_latent) / np.sqrt(12)
        logits += torch.from_numpy(attention_bias) + selection.unsqueeze(1)
        probs = logits.softmax(-1).nan_to_num()
        out = torch.einsum("bhst,btr->bshr", probs, all_latent[..., :16])
        out = torch.einsum("bshr,hvr->bshv", out, weights["v_b_proj.weight"].reshape(2, 8, 16))
        out = out.reshape(2, count, 16) * linear(x, "g_proj").sigmoid()
        expected = linear(out, "o_proj")
        for observed, reference in zip(actual, (expected, all_latent, all_index), strict=True):
            np.testing.assert_allclose(observed, reference.numpy(), atol=2e-6, rtol=2e-5)
        actual_state = actual[1:]
        expected_state = [all_latent, all_index]
        past = total


def test_situ_requires_standard_grouped_opset() -> None:
    from mobius._moe_policy import SparseMoEExportError

    with override_flags(experimental_opset29=False):
        _, builder = _make_graph()
        module = KimiK31RoutedMoE(_config())
        route = builder.input("route", dtype=ir.DataType.FLOAT, shape=[1, 1, 32])
        latent = builder.input("latent", dtype=ir.DataType.FLOAT, shape=[1, 1, 16])
        with pytest.raises(SparseMoEExportError, match="No exact native route"):
            module(builder.op, route, latent)


def test_grouped_situ_routes_on_full_input_without_executing_unselected_experts() -> None:
    config = _config(num_local_experts=4, num_experts_per_tok=2, routed_scaling_factor=1.7)
    with (
        override_flags(experimental_opset29=True),
        build_context(ep_registry.require("onnx-standard")),
    ):
        graph, builder = _make_graph()
        module = KimiK31RoutedMoE(config)
        route = builder.input("route", dtype=ir.DataType.FLOAT, shape=[2, 3, 32])
        latent = builder.input("latent", dtype=ir.DataType.FLOAT, shape=[2, 3, 16])
        builder.add_output(module(builder.op, route, latent), "output")
        model = _make_model(graph)
    weights = _weights(model)
    weights["gate.e_score_correction_bias"] = torch.tensor([4.0, 2.0, -4.0, -2.0])
    for name in weights:
        if ".2." in name or ".3." in name:
            weights[name] = torch.full_like(weights[name], torch.nan)
    apply_weights(model, weights)
    assert sum(node.op_type == "GroupedMatMul" for node in graph) == 3
    session = OnnxModelSession(expand_grouped_matmul(model.clone()), device="cpu")
    rng = np.random.default_rng(86)
    route_values = rng.normal(size=(2, 3, 32)).astype(np.float32)
    latent_values = rng.normal(0, 20, size=(2, 3, 16)).astype(np.float32)
    actual = session.run({"route": route_values, "latent": latent_values})["output"]
    route = torch.from_numpy(route_values)
    latent = torch.from_numpy(latent_values)
    probs = (route @ weights["gate.weight"].T).sigmoid()
    ids = (probs + weights["gate.e_score_correction_bias"]).topk(2).indices
    scale = probs.gather(-1, ids)
    scale = scale / (scale.sum(-1, keepdim=True) + 1e-20) * 1.7
    expected = torch.zeros_like(latent)
    for expert in (0, 1):
        prefix = f"experts.{expert}."
        g = latent @ weights[prefix + "gate_proj.weight"].T
        u = latent @ weights[prefix + "up_proj.weight"].T
        activated = 4 * (g / 4).tanh() * g.sigmoid() * 25 * (u / 25).tanh()
        out = activated @ weights[prefix + "down_proj.weight"].T
        expected += out * (scale * (ids == expert)).sum(-1, keepdim=True)
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(actual, expected.numpy(), atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("dtype", [ir.DataType.FLOAT, ir.DataType.BFLOAT16])
def test_full_hybrid_state_is_chunk_invariant(dtype) -> None:
    import ml_dtypes

    config = _config(dtype=dtype)
    cache_dtype = ml_dtypes.bfloat16 if dtype == ir.DataType.BFLOAT16 else np.float32
    with override_flags(experimental_opset29=True):
        package = build_from_module(
            KimiK31CausalLMModel(config),
            config,
            KimiK31CausalLMTask(),
            execution_provider="onnx-standard",
        )
    model = package["model"]
    _weights(model)
    evaluator = ReferenceEvaluator(ir.serde.serialize_model(model))
    state = {
        **{
            f"past_key_values.{layer}.{kind}": np.zeros((2, 32, 3), cache_dtype)
            for layer in (0, 2)
            for kind in ("q_conv_state", "k_conv_state", "v_conv_state")
        },
        **{
            f"past_key_values.{layer}.recurrent_state": np.zeros((2, 2, 16, 16), np.float32)
            for layer in (0, 2)
        },
        "past_key_values.1.latent": np.zeros((2, 0, 20), cache_dtype),
        "past_key_values.1.index_key": np.zeros((2, 0, 8), cache_dtype),
    }
    ids = np.asarray([[1, 2, 3, 4, 5], [0, 7, 8, 9, 10]], np.int64)
    mask = np.asarray([[1, 1, 1, 1, 1], [0, 1, 1, 1, 1]], np.int64)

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

    full = run(0, 5, state)
    outputs = [value.name for value in model.graph.outputs]
    chunks = []
    for start, end in ((0, 3), (3, 4), (4, 5)):
        values = run(start, end, state)
        chunks.append(values[0])
        state = {
            name.replace("present.", "past_key_values."): value
            for name, value in zip(outputs[1:], values[1:], strict=True)
        }
    tolerance = 0.02 if dtype == ir.DataType.BFLOAT16 else 3e-5
    np.testing.assert_allclose(
        full[0].astype(np.float32),
        np.concatenate(chunks, 1).astype(np.float32),
        atol=tolerance,
        rtol=tolerance,
    )
    for expected, actual in zip(full[1:], values[1:], strict=True):
        np.testing.assert_allclose(
            actual.astype(np.float32),
            expected.astype(np.float32),
            atol=tolerance,
            rtol=tolerance,
        )
    onnx.checker.check_model(ir.serde.serialize_model(model), full_check=True)


@pytest.mark.parametrize("dtype", [ir.DataType.FLOAT16])
def test_unqualified_compute_dtypes_fail_closed(dtype) -> None:
    with pytest.raises(ValueError, match="only f32/bf16"):
        KimiK31CausalLMModel(_config(dtype=dtype))


def test_bf16_state_contract_preserves_float32_recurrence_and_parameters() -> None:
    config = _config(dtype=ir.DataType.BFLOAT16)
    with override_flags(experimental_opset29=True):
        package = build_from_module(
            KimiK31CausalLMModel(config),
            config,
            KimiK31CausalLMTask(),
            execution_provider="onnx-standard",
        )
    model = package["model"]
    _weights(model)
    for value in (*model.graph.inputs, *model.graph.outputs):
        if "recurrent_state" in value.name:
            assert value.dtype == ir.DataType.FLOAT
        elif "state" in value.name or "latent" in value.name or "index_key" in value.name:
            assert value.dtype == ir.DataType.BFLOAT16
    for name, value in model.graph.initializers.items():
        if any(
            part in name
            for part in ("A_log", "dt_bias", "conv1d", "res_score", "correction_bias")
        ):
            assert value.dtype == ir.DataType.FLOAT, name
    onnx.checker.check_model(ir.serde.serialize_model(model), full_check=True)
