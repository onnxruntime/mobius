# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

from __future__ import annotations

import numpy as np
import onnx
import onnx_ir as ir
import pytest
from onnx.reference import ReferenceEvaluator
from onnxscript import nn

from mobius._build_context import build_context
from mobius._configs import JetMoeConfig, LongcatFlashConfig
from mobius._execution_providers import ep_registry
from mobius._flags import override_flags
from mobius._testing import create_test_builder, create_test_input, make_config
from mobius.components import FCMLP, MLP, grouped_expert_slots
from mobius.models.deepseek_v4 import _DeepSeekV4Expert
from mobius.models.jetmoe import _JetMoeAttention
from mobius.models.kimi_k3 import _SiTUMLP
from mobius.models.kimi_linear import _KimiExpertMLP
from mobius.models.longcat_flash import _LongcatFlashMoE

pytestmark = [
    pytest.mark.opset29,
    pytest.mark.skipif(not onnx.defs.has("GroupedMatMul", 29), reason="requires opset 29"),
]


def _weights(module: nn.Module, graph: ir.Graph) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(41)
    weights = {}
    for name, parameter in module.named_parameters():
        weight = rng.normal(0, 0.5, size=tuple(parameter.shape)).astype(np.float32)
        graph.initializers[name].const_value = ir.tensor(weight)
        weights[name] = weight
    return weights


def _evaluate(graph, feeds, outputs):
    for value, shape in outputs:
        if value.dtype is None:
            value.type = ir.TensorType(ir.DataType.FLOAT)
        value.shape = ir.Shape(shape)
        graph.outputs.append(value)
    graph.opset_imports[""] = 29
    model = ir.serde.serialize_model(ir.Model(graph, ir_version=11))
    onnx.checker.check_model(model, full_check=True)
    return ReferenceEvaluator(model).run(None, feeds)


def _softmax(x):
    exp = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


@pytest.mark.parametrize("variant", ["clipped", "situ", "silu", "reglu", "relu2", "gelu"])
def test_grouped_specialized_ffn_slots_match_independent_projections(variant):
    config = make_config(
        hidden_size=4,
        intermediate_size=5,
        hidden_act="relu",
        mlp_bias=True,
        swiglu_limit=0.3,
    )

    def expert():
        if variant == "clipped":
            return _DeepSeekV4Expert(config, 5)
        if variant == "situ":
            return _SiTUMLP(4, 5, 4, 0.5, 0.8, None)
        if variant == "silu":
            return _KimiExpertMLP(config, None)
        if variant == "reglu":
            return MLP(config)
        return FCMLP(4, 5, "relu2" if variant == "relu2" else "gelu_pytorch_tanh")

    class Slots(nn.Module):
        def __init__(self):
            super().__init__()
            self.experts = nn.ModuleList([expert() for _ in range(3)])

        def forward(self, op, x, ids):
            return grouped_expert_slots(op, self.experts, x, ids, 2)

    module = Slots()
    builder, op, graph = create_test_builder()
    hidden = create_test_input(builder, "hidden", [2, 4])
    selection = create_test_input(builder, "ids", [2, 2], ir.DataType.INT64)
    with (
        override_flags(experimental_opset29=True),
        build_context(ep_registry.require("onnx-standard")),
    ):
        output = module(op, hidden, selection)
    weights = _weights(module, graph)
    x = np.array([[0.5, -1, 0.3, 1.2], [-0.2, 0.4, -0.8, 0.7]], np.float32)
    selected = np.array([[2, 0], [0, 2]], np.int64)

    def linear(v, idx, projection):
        stem = f"experts.{idx}.{projection}_proj"
        return v @ weights[f"{stem}.weight"].T + weights.get(f"{stem}.bias", 0)

    expected = np.empty((2, 2, 4), np.float32)
    for i, row in enumerate(x):
        for j, idx in enumerate(selected[i]):
            up = linear(row, idx, "up")
            if variant == "relu2":
                activated = np.maximum(up, 0) ** 2
            elif variant == "gelu":
                activated = (
                    0.5 * up * (1 + np.tanh(np.sqrt(2 / np.pi) * (up + 0.044715 * up**3)))
                )
            else:
                gate = linear(row, idx, "gate")
                if variant == "reglu":
                    activated = np.maximum(gate, 0) * up
                elif variant == "situ":
                    activated = (
                        0.5
                        * np.tanh(gate / 0.5)
                        / (1 + np.exp(-gate))
                        * 0.8
                        * np.tanh(up / 0.8)
                    )
                else:
                    if variant == "clipped":
                        gate = np.minimum(gate, 0.3)
                        up = np.clip(up, -0.3, 0.3)
                    activated = gate / (1 + np.exp(-gate)) * up
            expected[i, j] = linear(activated, idx, "down")
    assert not any(node.op_type == "MatMul" for node in graph)
    (actual,) = _evaluate(graph, {"hidden": x, "ids": selected}, [(output, expected.shape)])
    np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("mode", ["mixed", "all_identity", "empty"])
def test_longcat_only_projects_real_slots(mode):
    config = LongcatFlashConfig(
        hidden_size=4,
        moe_intermediate_size=3,
        num_local_experts=2,
        num_experts_per_tok=2,
        zero_expert_num=2,
        routed_scaling_factor=1.3,
        hidden_act="silu",
        mlp_bias=False,
    )
    module = _LongcatFlashMoE(config)
    builder, op, graph = create_test_builder()
    hidden = create_test_input(builder, "hidden", [1, "sequence", 4])
    with (
        override_flags(experimental_opset29=True),
        build_context(ep_registry.require("onnx-standard")),
    ):
        output = module(op, hidden)
    weights = _weights(module, graph)
    all_identity = mode == "all_identity"
    bias = np.array([-2 if all_identity else 2, -3, 3, 0 if all_identity else -2], np.float32)
    graph.initializers["router.e_score_correction_bias"].const_value = ir.tensor(bias)
    x = np.array([[[0.5, -1, 0.3, 1.2], [-0.2, 0.4, -0.8, 0.7]]], np.float32)
    if mode == "empty":
        x = x[:, :0]
    probs = _softmax(x @ weights["router.classifier.weight"].T)
    selected = np.argsort(-(probs + bias), axis=-1)[..., :2]
    expected = np.zeros_like(x)
    for token, row in enumerate(x[0]):
        for expert in selected[0, token]:
            result = row
            if expert < 2:
                prefix = f"experts.{expert}"
                g = row @ weights[f"{prefix}.gate_proj.weight"].T
                u = row @ weights[f"{prefix}.up_proj.weight"].T
                result = (g / (1 + np.exp(-g)) * u) @ weights[f"{prefix}.down_proj.weight"].T
            expected[0, token] += (
                probs[0, token, expert] * config.routed_scaling_factor * result
            )
    grouped = [node for node in graph if node.op_type == "GroupedMatMul"]
    assert len(grouped) == 3
    ids = grouped[0].inputs[2]
    ids.type = ir.TensorType(ir.DataType.INT64)
    actual, ids = _evaluate(
        graph, {"hidden": x}, [(output, x.shape), (ids, ["real_slots", 1])]
    )
    np.testing.assert_array_equal(ids[:, 0], selected[selected < 2])
    np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-5)


def test_jetmoe_routes_q_and_o_across_two_kv_heads_with_cache():
    config = JetMoeConfig(
        hidden_size=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=2,
        num_local_experts=3,
        num_experts_per_tok=2,
    )
    module = _JetMoeAttention(config)
    builder, op, graph = create_test_builder()
    hidden = create_test_input(builder, "hidden", [1, 1, 4])
    cos = create_test_input(builder, "cos", [1, 1, 1])
    sin = create_test_input(builder, "sin", [1, 1, 1])
    past_k = create_test_input(builder, "past_k", [1, 2, 2, 2])
    past_v = create_test_input(builder, "past_v", [1, 2, 2, 2])
    with (
        override_flags(experimental_opset29=True),
        build_context(ep_registry.require("onnx-standard")),
    ):
        output, (key, value) = module(op, hidden, None, (cos, sin), (past_k, past_v))
    weights = _weights(module, graph)
    rng = np.random.default_rng(17)
    x = rng.normal(size=(1, 1, 4)).astype(np.float32)
    k_cache, v_cache = rng.normal(size=(2, 1, 2, 2, 2)).astype(np.float32)
    c, s = np.cos(np.float32(0.3)), np.sin(np.float32(0.3))

    def rotate(rows):
        return c * rows + s * np.stack((-rows[..., 1], rows[..., 0]), axis=-1)

    row = x[0, 0]
    k, v = (row @ weights["kv_proj.weight"].T).reshape(2, 2, 2)
    expected_k = np.concatenate([k_cache, rotate(k)[None, :, None, :]], axis=2)
    expected_v = np.concatenate([v_cache, v[None, :, None, :]], axis=2)
    logits = row @ weights["router.weight"].T
    ids = np.argsort(-logits)[:2]
    expected = weights["bias"].copy()
    for expert, weight in zip(ids, _softmax(logits[ids]), strict=True):
        q = rotate((row @ weights[f"q_proj_experts.{expert}.weight"].T).reshape(2, 2))
        attention = _softmax(np.einsum("hd,htd->ht", q, expected_k[0]) / np.sqrt(2))
        attended = np.einsum("ht,htd->hd", attention, expected_v[0]).reshape(-1)
        expected += weight * (attended @ weights[f"o_proj_experts.{expert}.weight"].T)
    assert sum(node.op_type == "GroupedMatMul" for node in graph) == 2
    actual, actual_k, actual_v = _evaluate(
        graph,
        {
            "hidden": x,
            "cos": c.reshape(1, 1, 1),
            "sin": s.reshape(1, 1, 1),
            "past_k": k_cache,
            "past_v": v_cache,
        },
        [(output, x.shape), (key, expected_k.shape), (value, expected_v.shape)],
    )
    np.testing.assert_allclose(actual[0, 0], expected, atol=1e-6, rtol=1e-5)
    np.testing.assert_allclose(actual_k, expected_k, atol=1e-6, rtol=1e-5)
    np.testing.assert_allclose(actual_v, expected_v, atol=1e-6, rtol=1e-5)
