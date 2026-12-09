# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

from __future__ import annotations

from types import SimpleNamespace

import onnx_ir as ir
import pytest
import torch

from mobius._build_context import build_context
from mobius._configs import QuantizationConfig
from mobius._execution_providers import ep_registry
from mobius._flags import override_flags
from mobius._moe_policy import SparseMoEExportError
from mobius._optimizations import optimize_model
from mobius._testing import create_test_builder, create_test_input, make_config
from mobius.components import MoELayer
from mobius.functions import register_function_bodies
from mobius.integrations._weight_loading import apply_weights
from mobius.integrations.gguf._builder import _reject_packed_routed_experts


@pytest.mark.parametrize(("ep", "opset"), [("cpu", 24), ("onnx-standard", 29)])
def test_optimize_rejects_retired_block_quantized_moe(ep, opset):
    hidden = ir.Value(
        name="hidden", shape=ir.Shape([2, 4]), type=ir.TensorType(ir.DataType.FLOAT)
    )
    retired = ir.node("BlockQuantizedMoE", inputs=[hidden], domain="pkg.nxrt")
    graph = ir.Graph(
        [hidden],
        retired.outputs,
        nodes=[retired],
        opset_imports={"": opset, "pkg.nxrt": 1},
    )
    model = ir.Model(graph, ir_version=11)
    with (
        override_flags(experimental_opset29=opset == 29),
        pytest.raises(
            SparseMoEExportError, match=r"pkg\.nxrt::BlockQuantizedMoE is not an export route"
        ),
    ):
        optimize_model(model, ep=ep)
    assert list(graph) == [retired]


@pytest.mark.parametrize("ep", ["default", "onnx-standard"])
def test_plain_moe_rejects_before_expert_compute_without_opset29(ep):
    config = make_config(num_local_experts=4, num_experts_per_tok=2)
    builder, op, graph = create_test_builder()
    hidden = create_test_input(builder, "hidden", [1, 2, 64])
    with (
        build_context(ep_registry.require(ep)),
        pytest.raises(SparseMoEExportError, match="experimental_opset29"),
    ):
        MoELayer(config)(op, hidden)
    assert not any(node.op_type == "MatMul" for node in graph)


def test_native_qmoe_takes_packed_input_and_cannot_register_full_bank_decode():
    config = make_config(
        num_local_experts=4,
        num_experts_per_tok=2,
        quantization=QuantizationConfig(bits=4, group_size=16, quant_method="gptq"),
    )
    builder, op, graph = create_test_builder()
    hidden = create_test_input(builder, "hidden", [1, 2, 64])
    with build_context(ep_registry.require("cpu")):
        graph.outputs.append(MoELayer(config)(op, hidden))
    native = next(node for node in graph if node.op_type == "QMoE")
    assert native.domain == "com.microsoft"
    assert native.inputs[2].dtype == native.inputs[5].dtype == ir.DataType.UINT8
    assert native.inputs[5].is_initializer()
    assert not any(node.op_type in {"DequantizeLinear", "DequantizePacked"} for node in graph)

    graph.opset_imports[""] = 29
    model = ir.Model(graph, ir_version=11)
    with (
        override_flags(experimental_opset29=True),
        pytest.raises(SparseMoEExportError, match="selected-expert QDQ registration"),
    ):
        register_function_bodies(model, moe_fallback=True)
    assert not model.functions and not native.overload
    with pytest.raises(SparseMoEExportError, match="cannot execute native QMoE"):
        optimize_model(model, ep="onnx-standard")
    assert native.inputs[2].dtype == native.inputs[5].dtype == ir.DataType.UINT8
    native.attributes["expert_weight_bits"] = ir.AttrInt64("expert_weight_bits", 3)
    with pytest.raises(SparseMoEExportError, match="no qualified packed bit-width ABI"):
        optimize_model(model, ep="cpu")


def test_gptoss_decode_option_rejected_before_weight_io():
    from mobius.integrations.transformers._builder import _validate_gptoss_mxfp4_source_policy

    with pytest.raises(SparseMoEExportError, match="keep_quantized=False"):
        _validate_gptoss_mxfp4_source_policy(
            SimpleNamespace(dtype=ir.DataType.FLOAT16),
            is_gptoss_mxfp4_source=True,
            keep_quantized=False,
            execution_provider="cuda",
        )


def test_direct_weight_binding_rejects_casting_packed_experts_to_float():
    name = "model.layers.0.mlp.experts.gate_up_proj"
    bank = ir.Value(
        name=name, shape=ir.Shape([2, 2, 2]), type=ir.TensorType(ir.DataType.FLOAT)
    )
    graph = ir.Graph([], [bank], nodes=[], initializers=[bank], opset_imports={"": 29})
    model = ir.Model(graph, ir_version=11)
    with pytest.raises(SparseMoEExportError, match="requires packed decoding"):
        apply_weights(model, {name: torch.zeros((2, 2, 2), dtype=torch.uint8)})
    assert bank.const_value is None


def test_gguf_blocks_mtp_expert_storage_using_headers_only():
    quantized = "blk.4.ffn_down_exps.weight"
    source = SimpleNamespace(
        architecture="qwen35moe",
        tensor_names=["blk.4.ffn_down_shexp.weight", quantized],
        get_tensor_type=lambda name: SimpleNamespace(
            name="Q4_K" if name == quantized else "F32"
        ),
    )
    with pytest.raises(SparseMoEExportError, match=r"blk\.4\.ffn_down_exps\.weight.*Q4_K"):
        _reject_packed_routed_experts(source)
