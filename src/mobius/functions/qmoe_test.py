# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""IR-only construction, independent scalar reference, and native QMoE parity."""

from __future__ import annotations

import itertools

import numpy as np
import onnx
import onnx_ir as ir
import pytest
import torch
from onnxscript import nn

from mobius import SparseMoEExportError
from mobius._builder import build_from_module
from mobius._configs import QuantizationConfig
from mobius._constants import OPSET_VERSION
from mobius._flags import override_flags
from mobius._optimizations import optimize_model
from mobius._testing import make_config
from mobius.components import Embedding, MoELayer
from mobius.functions import register_function_bodies
from mobius.functions.matmul_nbits import (
    FUNCTION_BODY_METADATA_KEY,
    FUNCTION_BODY_METADATA_VALUE,
)
from mobius.functions.qmoe import QMoEFunctionConfig, qmoe, validate_call

ort = pytest.importorskip("onnxruntime")
pytestmark = pytest.mark.opset29
_requires_opset29 = pytest.mark.skipif(
    not onnx.defs.has("GroupedMatMul", 29),
    reason="Official ONNX opset-29 GroupedMatMul schema is required (ONNX >=1.24)",
)
_requires_native_cpu_qmoe = pytest.mark.skipif(
    not any(
        kernel.op_name == "QMoE" and kernel.provider == "CPUExecutionProvider"
        for kernel in ort.capi._pybind_state.get_all_opkernel_def()
    ),
    reason="ORT CPU QMoE kernel is required for native parity",
)


@pytest.mark.parametrize(
    "changes,message",
    [
        ({"experts": 0}, "dimensions"),
        ({"hidden": -1}, "dimensions"),
        ({"intermediate": 1.5}, "dimensions"),
        ({"block": 0}, "power of two"),
        ({"block": 8}, "power of two"),
        ({"block": 24}, "power of two"),
        ({"block": 16.0}, "power of two"),
        ({"hidden": 31}, "divisible"),
        ({"intermediate": 47}, "divisible"),
        ({"k": 0}, "k must"),
        ({"k": 4}, "k must"),
        ({"alpha": float("inf")}, "finite"),
        ({"beta": float("nan")}, "finite"),
        ({"limit": float("nan")}, "nonnegative"),
        ({"limit": -0.1}, "nonnegative"),
        ({"limit": -1e-100}, "nonnegative"),
        ({"dtype": ir.DataType.BFLOAT16}, "FLOAT"),
    ],
)
def test_direct_factory_rejects_invalid_config_before_build(changes, message):
    kwargs = dict(
        experts=3,
        hidden=32,
        intermediate=48,
        block=16,
        k=2,
        normalize=True,
        alpha=1.0,
        beta=0.0,
        limit=float("inf"),
    )
    kwargs.update(changes)
    with pytest.raises(ValueError, match=message):
        qmoe(QMoEFunctionConfig(**kwargs))


def _pack(codes):
    if codes.shape[-1] % 2:
        codes = np.pad(codes, [(0, 0)] * (codes.ndim - 1) + [(0, 1)])
    return codes[..., ::2] | (codes[..., 1::2] << 4)


def _value(name, array):
    tensor = ir.tensor(array)
    return ir.Value(
        name=name,
        shape=ir.Shape(array.shape),
        type=ir.TensorType(tensor.dtype),
        const_value=tensor,
    )


def _model(
    *,
    rank=2,
    k=2,
    zero_points=True,
    router_weights=True,
    normalize=1,
    clipped=False,
    dtype=ir.DataType.FLOAT,
    opset=29,
):
    rng = np.random.default_rng(42)
    experts, hidden, inter, block = 3, 32, 48, 16  # odd down-projection block count
    tokens = "tokens"
    shape: list[str | int] = [tokens, hidden] if rank == 2 else ["batch", "sequence", hidden]
    x = ir.Value(name="x", shape=ir.Shape(shape), type=ir.TensorType(dtype))
    router = ir.Value(
        name="router",
        shape=ir.Shape([tokens, experts]),
        type=ir.TensorType(dtype),
    )
    rw = ir.Value(name="routing_weights", shape=router.shape, type=ir.TensorType(dtype))
    inputs = [
        x,
        router,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        rw if router_weights else None,
    ]
    initializers: list[ir.Value] = []
    for wi, si, zi, n, width in ((2, 3, 11, 2 * inter, hidden), (5, 6, 12, hidden, inter)):
        codes = rng.integers(0, 16, (experts, n, width), dtype=np.uint8)
        scales = rng.uniform(0.005, 0.04, (experts, n, width // block)).astype(np.float32)
        if dtype == ir.DataType.FLOAT16:
            scales = scales.astype(np.float16)
        zps = rng.integers(2, 14, scales.shape, dtype=np.uint8)
        for index, array in ((wi, _pack(codes)), (si, scales)):
            value = _value(f"original_{index}", array)
            inputs[index] = value
            initializers.append(value)
        if zero_points:
            value = _value(f"original_{zi}", _pack(zps))
            inputs[zi] = value
            initializers.append(value)
    attrs = {
        "k": k,
        "expert_weight_bits": 4,
        "block_size": block,
        "quant_type": "int",
        "weights_prepacked": 0,
        "activation_type": "swiglu",
        "swiglu_fusion": 1,
        "normalize_routing_weights": normalize,
    }
    if clipped:
        attrs.update(activation_alpha=1.7, activation_beta=0.3, swiglu_limit=0.2)
    y = ir.Value(name="y", shape=x.shape, type=x.type)
    node = ir.Node(
        "com.microsoft",
        "QMoE",
        inputs=inputs,
        outputs=[y],
        attributes=ir.convenience.convert_attributes(attrs),
    )
    graph_inputs = [x, router] + ([rw] if router_weights else [])
    graph = ir.Graph(
        inputs=graph_inputs,
        outputs=[y],
        nodes=[node],
        initializers=initializers,
        opset_imports={"": opset, "com.microsoft": 1},
        name="qmoe",
    )
    return ir.Model(graph, ir_version=10)


def _feeds(*, rank=2, count=4, router_weights=True, case="normal", dtype=np.float32):
    rng = np.random.default_rng(53 + count)
    hidden_shape = (count, 32) if rank == 2 else (2, count, 32)
    x = rng.standard_normal(hidden_shape).astype(np.float32)
    tokens = x.size // 32
    logits = rng.standard_normal((tokens, 3)).astype(np.float32)
    weights = rng.uniform(0.1, 0.8, (tokens, 3)).astype(np.float32)
    if case == "ties":
        logits[:] = 1
    if case == "zero":
        weights[:] = 0
    if case == "negative":
        weights[:] = [-0.5, 0.2, 1e-10]
    if case == "cancellation":
        logits[:] = [3, 2, 1]
        weights[:] = [0.5, -0.5, 0]
    if case == "masked":
        logits[:, 0] = -np.inf
    feeds = {"x": x.astype(dtype), "router": logits.astype(dtype)}
    if router_weights:
        feeds["routing_weights"] = weights.astype(dtype)
    return feeds


def _reference(model, feeds):
    """Scalar expert-loop reference: decode each code by byte index and shift.

    Intentionally does not use the graph's nibble interleaving, GroupedMatMul,
    tensor reshape/deinterleave algorithm, or production lowering helpers.
    """
    node = next(iter(model.graph))
    attrs = node.attributes

    def weight(wi, si, zi):
        packed = node.inputs[wi].const_value.numpy()
        scales = node.inputs[si].const_value.numpy()
        zp_value = node.inputs[zi]
        zp = None if zp_value is None else zp_value.const_value.numpy()
        result = np.empty((*packed.shape[:-1], packed.shape[-1] * 2), dtype=np.float64)
        for expert, row, column in np.ndindex(result.shape):
            block = column // attrs.get_int("block_size")
            code = (int(packed[expert, row, column // 2]) >> (4 * (column % 2))) & 15
            zero = (
                8
                if zp is None
                else (int(zp[expert, row, block // 2]) >> (4 * (block % 2))) & 15
            )
            result[expert, row, column] = (code - zero) * float(scales[expert, row, block])
        return result

    fc1, fc2 = weight(2, 3, 11), weight(5, 6, 12)
    x = feeds["x"].reshape(-1, 32).astype(np.float64)
    result = np.zeros_like(x)
    limit = attrs.get_float("swiglu_limit", np.inf)
    alpha = attrs.get_float("activation_alpha", 1.0)
    beta = attrs.get_float("activation_beta", 0.0)
    for token, hidden in enumerate(x):
        logits = feeds["router"][token]
        selected = sorted(range(3), key=lambda expert: (logits[expert], expert), reverse=True)
        selected = selected[: attrs.get_int("k")]
        if "routing_weights" in feeds:
            weights = feeds["routing_weights"][token, selected].astype(np.float64)
            if attrs.get_int("normalize_routing_weights"):
                total = weights.sum()
                weights = weights / total if total != 0 else np.zeros_like(weights)
        else:
            weights = np.exp(logits[selected].astype(np.float64) - max(logits[selected]))
            weights /= weights.sum()
        for expert, route_weight in zip(selected, weights, strict=True):
            if route_weight <= 1e-8:
                continue
            middle = np.empty(48, dtype=np.float64)
            for row in range(48):
                gate = min(np.dot(fc1[expert, 2 * row], hidden), limit)
                up = np.clip(np.dot(fc1[expert, 2 * row + 1], hidden), -limit, limit)
                middle[row] = gate / (1 + np.exp(-alpha * gate)) * (up + beta)
            result[token] += route_weight * (fc2[expert] @ middle)
    return result.reshape(feeds["x"].shape).astype(feeds["x"].dtype)


def _run(model, feeds, path):
    ir.save(model, path)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    return session.run(None, feeds)[0]


@pytest.mark.parametrize(
    "ep",
    [
        pytest.param("cpu", marks=_requires_native_cpu_qmoe),
        pytest.param("onnx-standard", marks=_requires_opset29),
    ],
)
def test_multilayer_build_then_bind_packed_checkpoint(tmp_path, ep):
    """Build consecutive routed layers before binding their original packed weights."""
    config = make_config(
        hidden_size=32,
        intermediate_size=48,
        num_local_experts=3,
        num_experts_per_tok=2,
        quantization=QuantizationConfig(bits=4, group_size=16, quant_method="olive", sym=True),
    )

    class TinyQuantizedEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = Embedding(config.vocab_size, config.hidden_size)
            self.layers = nn.ModuleList([MoELayer(config) for _ in range(2)])

        def forward(self, op, input_ids, attention_mask, token_type_ids):
            hidden = self.embed_tokens(op, input_ids)  # (batch, sequence, hidden)
            for layer in self.layers:
                hidden = layer(op, hidden)
            return hidden

    module = TinyQuantizedEncoder()
    assert all(parameter.const_value is None for parameter in module.parameters())
    with override_flags(experimental_opset29=ep == "onnx-standard"):
        package = build_from_module(
            module, config, task="feature-extraction", execution_provider=ep
        )
    model = package["model"]
    if ep == "cpu":
        assert model.graph.opset_imports[""] == 24
        assert sum(node.op_type == "QMoE" for node in model.graph) == 2
        assert not any(node.op_type == "DequantizeLinear" for node in model.graph.all_nodes())
    else:
        assert model.graph.opset_imports[""] == 29
        assert not any(node.op_type == "QMoE" for node in model.graph.all_nodes())
        assert sum(node.op_type == "DequantizeLinear" for node in model.graph) == 4
    assert not any(fn.name in {"QMoE", "MoE"} for fn in model.functions.values())

    rng = np.random.default_rng(814)
    checkpoint = {
        "embed_tokens.weight": torch.from_numpy(
            rng.normal(0, 0.3, (config.vocab_size, 32)).astype(np.float32)
        )
    }
    for index in range(2):
        prefix = f"layers.{index}."
        checkpoint[prefix + "gate.weight"] = torch.from_numpy(
            rng.normal(0, 0.2, (3, 32)).astype(np.float32)
        )
        for projection, rows, width in (("fc1", 96, 32), ("fc2", 32, 48)):
            codes = rng.integers(0, 16, (3, rows, width), dtype=np.uint8)
            checkpoint[prefix + projection + "_experts_weights"] = torch.from_numpy(
                _pack(codes)
            )
            checkpoint[prefix + projection + "_scales"] = torch.from_numpy(
                rng.uniform(0.005, 0.04, (3, rows, width // 16)).astype(np.float32)
            )
    # Optimization may also create shape constants; checkpoint parameters must survive.
    assert set(checkpoint) <= set(model.graph.initializers)
    assert all(model.graph.initializers[name].const_value is None for name in checkpoint)
    assert package.apply_weights(checkpoint) == set(checkpoint)

    def dequantize(prefix, projection):
        packed = checkpoint[prefix + projection + "_experts_weights"].numpy()
        scales = checkpoint[prefix + projection + "_scales"].numpy()
        # Decode by byte/column, independently of the lowering's UINT4 reshape.
        columns = np.arange(packed.shape[-1] * 2)
        codes = (packed[..., columns // 2] >> (4 * (columns % 2))) & 15
        # Raw INT4 with omitted zero points is centered at 8, not DQ's zero 0.
        return (codes.astype(np.float64) - 8) * scales[..., columns // 16]

    ids = np.array([[1, 7, 3], [4, 2, 9]], dtype=np.int64)
    hidden = checkpoint["embed_tokens.weight"].numpy()[ids].astype(np.float64)
    for index in range(2):
        prefix = f"layers.{index}."
        fc1, fc2 = (dequantize(prefix, projection) for projection in ("fc1", "fc2"))
        flat = hidden.reshape(-1, 32)
        logits = flat @ checkpoint[prefix + "gate.weight"].numpy().T
        result = np.zeros_like(flat)
        for token, row in enumerate(flat):
            selected = np.argsort(logits[token])[-2:]
            scores = logits[token, selected]
            weights = np.exp(scores - scores.max())
            weights /= weights.sum()
            for expert, weight in zip(selected, weights, strict=True):
                # Checkpoint FC1 rows are gate-then-up, before component interleaving.
                gate, up = np.split(fc1[expert] @ row, 2)
                middle = gate / (1 + np.exp(-gate)) * up
                result[token] += weight * (fc2[expert] @ middle)
        hidden = result.reshape(hidden.shape)
    # This attention-free encoder does not consume the task's optional masks.
    feeds = {"input_ids": ids}
    path = tmp_path / "multilayer_executable.onnx"
    if ep == "cpu":
        actual = _run(model, feeds, path)
    else:
        from onnx.reference import ReferenceEvaluator

        ir.save(model, path)
        onnx.checker.check_model(str(path), full_check=True)
        actual = ReferenceEvaluator(str(path)).run(None, feeds)[0]
    np.testing.assert_allclose(actual, hidden.astype(np.float32), rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize(
    "router_weights,normalize,clipped",
    list(itertools.product((False, True), (0, 1), (False, True))),
)
@pytest.mark.parametrize("dtype", [ir.DataType.FLOAT, ir.DataType.FLOAT16])
@_requires_native_cpu_qmoe
def test_native_cpu_parity(tmp_path, router_weights, normalize, clipped, dtype):
    numpy_dtype = np.float16 if dtype == ir.DataType.FLOAT16 else np.float32
    feeds = _feeds(router_weights=router_weights, dtype=numpy_dtype)
    rtol, atol = (2e-3, 2e-4) if dtype == ir.DataType.FLOAT16 else (3e-5, 3e-6)
    native24 = _model(
        router_weights=router_weights,
        normalize=normalize,
        clipped=clipped,
        dtype=dtype,
        opset=24,
    )
    actual = _run(native24, feeds, tmp_path / "native.onnx")
    np.testing.assert_allclose(actual, _reference(native24, feeds), rtol=rtol, atol=atol)


@pytest.mark.parametrize(
    "attributes,message",
    [
        ({"quant_type": "fp4"}, "quant_type"),
        ({"weights_prepacked": 1}, "weights_prepacked"),
        ({"weights_prepacked": -1}, "weights_prepacked"),
        ({"accuracy_level": 4}, "accuracy_level"),
        ({"expert_weight_bits": 2}, "INT4"),
        ({"fc2_expert_weight_bits": 8}, "INT4"),
        ({"fc1_expert_weight_bits": 0}, "INT4"),
        ({"activation_type": "gelu"}, "activation_type"),
        ({"swiglu_fusion": 2}, "swiglu_fusion"),
        ({"use_sparse_mixer": 1}, "sparse_mixer"),
        ({"swiglu_limit_after_activation": 1}, "after_activation"),
        ({"k": 0}, "k must"),
        ({"k": 4}, "k must"),
        ({"block_size": 24}, "power of two"),
        ({"block_size": 64}, "divisible"),
        ({"normalize_routing_weights": 2}, "normalize_routing_weights"),
        ({"swiglu_limit": -1.0}, "nonnegative"),
        ({"activation_alpha": float("nan")}, "finite"),
        ({"unknown": 1}, "unsupported QMoE attributes"),
        ({"k": "two"}, "literal INT"),
    ],
)
def test_reject_attributes_before_any_mutation(tmp_path, attributes, message):
    model = _model()
    first = next(iter(model.graph))
    second = ir.Node(
        "com.microsoft",
        "QMoE",
        inputs=first.inputs,
        outputs=[ir.Value(name="second_output")],
        attributes=first.attributes,
    )
    for attr in ir.convenience.convert_attributes(attributes):
        second.attributes[attr.name] = attr
    model.graph.append(second)
    before = tmp_path / "before.onnx"
    after = tmp_path / "after.onnx"
    ir.save(model, before)
    with pytest.raises(ValueError, match=message):
        validate_call(second)
    ir.save(model, after)
    assert before.read_bytes() == after.read_bytes()


@pytest.mark.parametrize("index", [4, 7, 8, 9, 10, 13, 15])
def test_reject_unsupported_optional_inputs(index):
    model = _model()
    node = next(iter(model.graph))
    if index == 15:
        # Reconstruct the node to add an extended optional input.
        replacement = ir.Node(
            node.domain,
            node.op_type,
            inputs=[*node.inputs, node.inputs[0]],
            num_outputs=1,
            attributes=node.attributes.values(),
        )
        model.graph.append(replacement)
    else:
        node.replace_input_with(index, node.inputs[0])
    with pytest.raises(ValueError, match=f"unsupported QMoE input {index}"):
        validate_call(next(reversed(list(model.graph))))
    assert model.graph.opset_imports[""] == 29


@pytest.mark.parametrize(
    "index,shape,dtype,message",
    [
        (0, [2, 2, 2, 32], ir.DataType.FLOAT, "rank 2 or 3"),
        (0, [2, "hidden"], ir.DataType.FLOAT, "static hidden"),
        (0, [2, 32], ir.DataType.BFLOAT16, "only FLOAT"),
        (3, [3, 96, 2], ir.DataType.FLOAT16, "same dtype"),
        (1, [2, 4], ir.DataType.FLOAT, "router_probs"),
        (2, [3, 96, 17], ir.DataType.UINT8, "raw"),
        (3, [3, 96, 1], ir.DataType.FLOAT, "scales"),
        (6, [3, 32], ir.DataType.FLOAT, "scales"),
        (11, [3, 96, 2], ir.DataType.UINT8, "zero points"),
        (12, [3, 32, 1], ir.DataType.UINT8, "zero points"),
        (14, [2, 4], ir.DataType.FLOAT, "router_weights"),
    ],
)
def test_reject_shapes_and_types(index, shape, dtype, message):
    model = _model()
    value = next(iter(model.graph)).inputs[index]
    value.shape = ir.Shape(shape)
    value.dtype = dtype
    with pytest.raises(ValueError, match=message):
        validate_call(next(reversed(list(model.graph))))
    assert model.graph.opset_imports[""] == 29


def test_packed_lowering_fails_atomically(tmp_path):
    model = _model()
    before, after = tmp_path / "before.onnx", tmp_path / "after.onnx"
    ir.save(model, before)
    with (
        override_flags(experimental_opset29=True),
        pytest.raises(SparseMoEExportError, match="selected-expert QDQ registration"),
    ):
        register_function_bodies(model, moe_fallback=True)
    ir.save(model, after)
    assert before.read_bytes() == after.read_bytes()


def _int3_model(fc1_bits, fc2_bits):
    model = _model(dtype=ir.DataType.FLOAT16, clipped=True, k=2, zero_points=False)
    node = next(iter(model.graph))
    for name, value in (
        ("block_size", 32),
        ("fc1_expert_weight_bits", fc1_bits),
        ("fc2_expert_weight_bits", fc2_bits),
        ("fc3_expert_weight_bits", fc1_bits),
    ):
        node.attributes[name] = ir.AttrInt64(name, value)
    rng = np.random.default_rng(3)
    dense = []
    for weight_slot, scale_slot, zero_slot, rows, width, bits in (
        (2, 3, 11, 128, 32, fc1_bits),
        (5, 6, 12, 32, 64, fc2_bits),
    ):

        def pack(codes, bits):
            packed = [
                list(
                    sum(int(code) << (bits * i) for i, code in enumerate(row)).to_bytes(
                        (codes.shape[-1] * bits + 7) // 8, "little"
                    )
                )
                for row in codes.reshape(-1, codes.shape[-1])
            ]
            return np.asarray(packed, dtype=np.uint8).reshape(*codes.shape[:-1], -1)

        def bind(index, values):
            previous = node.inputs[index]
            if previous is not None:
                del model.graph.initializers[previous.name]
            value = _value(f"packed_{index}", values)
            model.graph.initializers.add(value)
            node.replace_input_with(index, value)

        codes = rng.integers(0, 1 << bits, (3, rows, width), dtype=np.uint8)
        if bits == 3:
            codes[2, 0, :8] = np.arange(8, dtype=np.uint8)
        scales = (
            rng.uniform(0.001, 0.04, (3, rows, width // 32)) * min(1, 8 / (1 << bits))
        ).astype(np.float16)
        zeros = np.full(scales.shape, 1 << (bits - 1), dtype=np.uint8)
        if bits != 3:
            zeros = rng.integers(0, 1 << bits, scales.shape, dtype=np.uint8)
            bind(zero_slot, pack(zeros, bits))
        bind(weight_slot, pack(codes, bits))
        bind(scale_slot, scales)
        dense.append(
            (codes.astype(np.float64) - np.repeat(zeros, 32, axis=-1))
            * np.repeat(scales.astype(np.float64), 32, axis=-1)
        )
    return model, dense


@pytest.mark.skipif(not onnx.defs.has("Unpack", 29), reason="requires Unpack-29")
@pytest.mark.parametrize("bits", [(3, 3), (4, 3), (3, 2), (8, 3)])
def test_int3_selected_unpack_qdq_matches_independent_reference(tmp_path, bits):
    from onnx.reference import ReferenceEvaluator

    model, (fc1, fc2) = _int3_model(*bits)
    feeds = _feeds(count=3, dtype=np.float16)
    feeds["router"][:] = [[0, -1, 2], [2, -1, 0], [1, -1, 1]]
    expected = []
    for x, logits, weights in zip(
        feeds["x"], feeds["router"], feeds["routing_weights"], strict=True
    ):
        ids = sorted((0, 2), key=lambda i: (logits[i], i), reverse=True)
        routing = weights[ids].astype(np.float64)
        routing /= routing.sum()
        result = np.zeros(32)
        for expert, weight in zip(ids, routing, strict=True):
            gate, up = (fc1[expert] @ x).reshape(64, 2).T
            gate = np.minimum(gate, 0.2)
            up = np.clip(up, -0.2, 0.2) + 0.3
            result += weight * (fc2[expert] @ (gate / (1 + np.exp(-1.7 * gate)) * up))
        expected.append(result)
    original = {
        name: value.const_value.tobytes() for name, value in model.graph.initializers.items()
    }
    with override_flags(experimental_opset29=True):
        optimize_model(model, ep="onnx-standard", dtype=ir.DataType.FLOAT16)
    graph = model.graph
    nodes = list(graph)
    assert not model.functions and not any(node.domain for node in nodes)
    gathered_ids = next(node.outputs[0] for node in nodes if node.op_type == "Unique")
    for name, payload in original.items():
        original_value = graph.initializers[name]
        assert original_value.const_value.tobytes() == payload
        (gather,) = original_value.consumers()
        assert gather.op_type == "Gather" and gather.inputs[1] is gathered_ids
    unpack = [
        node
        for node in nodes
        if node.op_type == "Unpack" and node.attributes["bits"].value == 3
    ]
    assert len(unpack) == bits.count(3)
    for node in unpack:
        assert node.inputs[0].producer().op_type == "Gather"
        assert node.attributes["axis"].value == -1
        count = node.inputs[1].const_value.numpy()
        assert count.shape == () and count.dtype == np.int64 and count.item() in {32, 64}
        (dq,) = node.outputs[0].consumers()
        assert dq.op_type == "DequantizeLinear" and dq.attributes["block_size"].value == 32
        (gmm,) = dq.outputs[0].consumers()
        assert gmm.op_type == "GroupedMatMul" and gmm.inputs[1] is dq.outputs[0]
    path = tmp_path / "int3.onnx"
    ir.save(model, path)
    onnx.checker.check_model(str(path), full_check=True)
    evaluator = ReferenceEvaluator(str(path))
    (actual,) = evaluator.run(None, feeds)
    np.testing.assert_allclose(actual, np.asarray(expected, np.float16), atol=4e-5, rtol=5e-4)
    (empty,) = evaluator.run(None, _feeds(count=0, dtype=np.float16))
    assert empty.shape == (0, 32)


def test_int3_rejects_noncanonical_layout_and_native_export():
    model, _ = _int3_model(3, 4)
    with pytest.raises(SparseMoEExportError, match="no qualified packed bit-width ABI"):
        optimize_model(model, ep="cpu", dtype=ir.DataType.FLOAT16)
    node = next(iter(model.graph))
    node.replace_input_with(11, node.inputs[12])
    with pytest.raises(ValueError, match="implicit symmetric zero point 4"):
        validate_call(node)
    node.replace_input_with(11, None)
    node.inputs[2].shape = ir.Shape([3, 128, 16])
    with pytest.raises(ValueError, match="packed weights along the last axis"):
        validate_call(node)


@_requires_opset29
@pytest.mark.parametrize("dtype", [ir.DataType.FLOAT, ir.DataType.FLOAT16])
@pytest.mark.parametrize("router_weights", [False, True])
def test_selected_qdq_matches_reference_without_fusion(tmp_path, dtype, router_weights):
    from onnx.reference import ReferenceEvaluator

    model = _model(
        dtype=dtype,
        rank=3,
        k=2 if router_weights else 1,
        clipped=True,
        zero_points=router_weights,
        router_weights=router_weights,
    )
    np_dtype = np.float16 if dtype == ir.DataType.FLOAT16 else np.float32
    feeds = _feeds(rank=3, router_weights=router_weights, dtype=np_dtype)
    # Repeated tokens select two out of three experts (including logit ties).
    feeds["router"][::2] = [2, 1, 2]
    feeds["router"][1::2] = [3, 1, 2]
    if router_weights:
        feeds["routing_weights"][0] = [0.5, 0, -0.5]
    expected = _reference(model, feeds)
    original = {
        name: value.const_value.numpy().copy()
        for name, value in model.graph.initializers.items()
    }
    with override_flags(experimental_opset29=True):
        optimize_model(model, ep="onnx-standard", dtype=dtype)
    graph = model.graph
    assert not any(node.domain == "com.microsoft" for node in graph)
    assert not model.functions
    for name, array in original.items():
        np.testing.assert_array_equal(graph.initializers[name].const_value.numpy(), array)
    unique = next(node for node in graph if node.op_type == "Unique")
    packed_gathers = [
        node for node in graph if node.op_type == "Gather" and node.inputs[0].name in original
    ]
    assert len(packed_gathers) == len(original)
    assert all(node.inputs[1] is unique.outputs[0] for node in packed_gathers)
    dq = [node.outputs[0] for node in graph if node.op_type == "DequantizeLinear"]
    assert len(dq) == 2
    for output, rows, width in zip(dq, (96, 32), (32, 48), strict=True):
        output.type = ir.TensorType(ir.DataType.FLOAT)
        output.shape = ir.Shape(["selected_experts", rows, width])
        graph.outputs.append(output)
    path = tmp_path / "selected_qdq.onnx"
    ir.save(model, path)
    onnx.checker.check_model(str(path), full_check=True)
    evaluator = ReferenceEvaluator(str(path))
    actual, first, down = evaluator.run(None, feeds)
    assert first.shape == (2, 96, 32)
    assert down.shape == (2, 32, 48)
    assert actual.dtype == np_dtype
    np.testing.assert_allclose(actual, expected, rtol=5e-4, atol=4e-5)
    empty = _feeds(rank=3, count=0, router_weights=router_weights, dtype=np_dtype)
    actual, first, down = evaluator.run(None, empty)
    assert actual.shape == (2, 0, 32)
    assert first.shape[0] == down.shape[0] == 0


@pytest.mark.parametrize(
    "attribute,value,match",
    [
        ("expert_weight_bits", 8, "only uniform INT4"),
        ("quant_type", "fp4", "FP4 is not supported"),
        ("weights_prepacked", 1, "weights_prepacked must be 0"),
    ],
)
def test_selected_qdq_rejects_unqualified_packed_abis(attribute, value, match):
    model = _model()
    node = next(iter(model.graph))
    node.attributes[attribute] = ir.convenience.convert_attributes({attribute: value})[0]
    with (
        override_flags(experimental_opset29=True),
        pytest.raises(SparseMoEExportError, match=match),
    ):
        optimize_model(model, ep="onnx-standard")
    assert not node.overload
    assert not model.functions
    assert next(iter(model.graph)) is node


def test_selected_qdq_does_not_reuse_legacy_specialization():
    model = _model()
    node = next(iter(model.graph))
    config = validate_call(node)
    legacy = qmoe(config)
    legacy.overload = node.overload = "legacy_qmoe"
    legacy.metadata_props[FUNCTION_BODY_METADATA_KEY] = FUNCTION_BODY_METADATA_VALUE
    model.functions[legacy.identifier()] = legacy
    with (
        override_flags(experimental_opset29=True),
        pytest.raises(ValueError, match="specialization config mismatch"),
    ):
        register_function_bodies(model, moe_fallback=True, qmoe_fallback=True)
    assert model.functions[legacy.identifier()] is legacy
    assert node.overload == "legacy_qmoe"


def test_native_serialization_no_automatic_opset29(tmp_path):
    model = _model(opset=24)
    path = tmp_path / "native.onnx"
    ir.save(model, path)
    before = path.read_bytes()
    register_function_bodies(model)
    assert OPSET_VERSION == 24
    assert model.graph.opset_imports[""] == 24
    assert next(iter(model.graph)).op_type == "QMoE"
    assert not any(fn.name == "QMoE" for fn in model.functions.values())
    assert all(fn.opset_imports.get("", 0) <= 24 for fn in model.functions.values())
    # Registration is allowed to attach existing non-QMoE bodies; the native
    # node itself, its optional slots, attributes, and weights remain untouched.
    model.functions.clear()
    ir.save(model, path)
    assert path.read_bytes() == before


@pytest.mark.parametrize("index", [0, 1, 2, 3, 5, 6])
def test_missing_required_inputs_are_rejected(index):
    model = _model()
    node = next(iter(model.graph))
    node.replace_input_with(index, None)
    with pytest.raises(ValueError, match=f"required QMoE input {index}"):
        validate_call(next(reversed(list(model.graph))))
    assert model.graph.opset_imports[""] == 29


def test_missing_shape_metadata_is_rejected():
    model = _model()
    next(iter(model.graph)).inputs[0].shape = None
    with pytest.raises(ValueError, match="shape metadata"):
        validate_call(next(reversed(list(model.graph))))


def test_prepacked_default_is_not_assumed_raw():
    model = _model()
    del next(iter(model.graph)).attributes["weights_prepacked"]
    with pytest.raises(ValueError, match="weights_prepacked must be 0"):
        validate_call(next(reversed(list(model.graph))))
