# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Selected-expert QDQ lowering for raw blockwise affine MoE weights."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
import onnx_ir as ir
from onnxscript import OpBuilder
from onnxscript._internal.builder import build_function

from mobius.functions._moe_utils import (
    validate_block,
    validate_config_parameters,
    validate_output_metadata,
)


@dataclass(frozen=True)
class QMoEFunctionConfig:
    experts: int
    hidden: int
    intermediate: int
    block: int
    k: int
    normalize: bool
    alpha: float
    beta: float
    limit: float
    dtype: ir.DataType = ir.DataType.FLOAT
    zero_points1: bool = False
    zero_points2: bool = False
    router_weights: bool = False
    fc1_bits: int = 4
    fc2_bits: int = 4

    @property
    def has_int3(self) -> bool:
        return 3 in (self.fc1_bits, self.fc2_bits)


def _input(node: ir.Node, index: int) -> ir.Value | None:
    return node.inputs[index] if index < len(node.inputs) else None


def _error(message: str) -> ValueError:
    return ValueError(f"QMoE fallback: {message}")


def _validate_config(config: QMoEFunctionConfig) -> QMoEFunctionConfig:
    widths = (config.fc1_bits, config.fc2_bits)
    allowed_dtypes = (ir.DataType.FLOAT, ir.DataType.FLOAT16)
    if config.has_int3:
        if any(type(bits) is not int or bits not in {2, 3, 4, 8} for bits in widths):
            raise _error("INT3 companions must use raw affine INT2, INT3, INT4, or INT8")
        if config.block not in {32, 64, 128}:
            raise _error("INT3 block_size must be 32, 64, or 128")
        allowed_dtypes = (ir.DataType.FLOAT16, ir.DataType.BFLOAT16)
        if (config.fc1_bits == 3 and config.zero_points1) or (
            config.fc2_bits == 3 and config.zero_points2
        ):
            raise _error("INT3 requires implicit symmetric zero point 4")
    elif widths != (4, 4):
        raise _error(
            "only uniform INT4 or layouts with a symmetric INT3 projection are supported"
        )
    alpha, beta, limit = validate_config_parameters(
        experts=config.experts,
        hidden=config.hidden,
        intermediate=config.intermediate,
        k=config.k,
        alpha=config.alpha,
        beta=config.beta,
        limit=config.limit,
        dtype=config.dtype,
        caller="QMoE fallback",
        allowed_dtypes=allowed_dtypes,
    )
    validate_block(config.block, config.hidden, config.intermediate)
    return replace(config, alpha=alpha, beta=beta, limit=limit)


def _shape(value: ir.Value, name: str) -> tuple[int | ir.SymbolicDim, ...]:
    if value.shape is None:
        raise _error(f"{name} requires shape metadata")
    return tuple(value.shape)


def validate_call(node: ir.Node) -> QMoEFunctionConfig:
    """Validate the entire supported ABI without creating or changing any nodes."""
    allowed = {
        "k",
        "activation_type",
        "normalize_routing_weights",
        "use_sparse_mixer",
        "swiglu_fusion",
        "swiglu_limit",
        "activation_alpha",
        "activation_beta",
        "swiglu_limit_after_activation",
        "expert_weight_bits",
        "block_size",
        "quant_type",
        "weights_prepacked",
        "fc1_expert_weight_bits",
        "fc2_expert_weight_bits",
        "fc3_expert_weight_bits",
        "accuracy_level",
    }
    unknown = set(node.attributes) - allowed
    if unknown:
        raise _error(f"unsupported QMoE attributes: {sorted(unknown)}")
    for name, attr in node.attributes.items():
        expected = ir.AttributeType.INT
        if name in {"quant_type", "activation_type"}:
            expected = ir.AttributeType.STRING
        elif name in {"activation_alpha", "activation_beta", "swiglu_limit"}:
            expected = ir.AttributeType.FLOAT
        if attr.is_ref() or attr.type != expected:
            raise _error(f"attribute {name} must be a literal {expected.name}")
    attrs = node.attributes
    if attrs.get_string("quant_type", "int") != "int":
        raise _error("only quant_type='int' is supported; FP4 is not supported")
    if attrs.get_int("weights_prepacked", -1) != 0:
        raise _error("weights_prepacked must be 0")
    if attrs.get_int("accuracy_level", 0) not in (0, 1):
        raise _error("accuracy_level must be 0 or 1 (FLOAT GEMM)")
    bits = attrs.get_int("expert_weight_bits", 4)
    fc1_bits = attrs.get_int("fc1_expert_weight_bits", bits)
    fc2_bits = attrs.get_int("fc2_expert_weight_bits", bits)
    fc3_bits = attrs.get_int("fc3_expert_weight_bits", bits)
    has_int3 = 3 in (fc1_bits, fc2_bits)
    if (
        fc3_bits != fc1_bits
        or bits not in {3, 4}
        or (not has_int3 and (bits, fc1_bits, fc2_bits) != (4, 4, 4))
    ):
        raise _error(
            "only uniform INT4 or symmetric INT3 with FC3 width matching FC1 is supported"
        )
    if has_int3 and any(width not in {2, 3, 4, 8} for width in (fc1_bits, fc2_bits)):
        raise _error("INT3 companions must use raw affine INT2, INT3, INT4, or INT8")
    if attrs.get_string("activation_type", "") != "swiglu":
        raise _error("activation_type must be 'swiglu'")
    if attrs.get_int("swiglu_fusion", 0) != 1:
        raise _error("only interleaved swiglu_fusion=1 is supported")
    if attrs.get_int("use_sparse_mixer", 0) != 0:
        raise _error("use_sparse_mixer is not supported")
    if attrs.get_int("swiglu_limit_after_activation", 0) != 0:
        raise _error("swiglu_limit_after_activation is not supported")
    normalize = attrs.get_int("normalize_routing_weights", 0)
    if normalize not in (0, 1):
        raise _error("normalize_routing_weights must be 0 or 1")
    alpha = attrs.get_float("activation_alpha", 1.0)
    beta = attrs.get_float("activation_beta", 0.0)
    limit = attrs.get_float("swiglu_limit", math.inf)
    if len(node.outputs) != 1:
        raise _error("QMoE must have exactly one output")
    if len(node.inputs) > 15:
        raise _error("unsupported QMoE input 15 (extended ABI)")
    for index in (0, 1, 2, 3, 5, 6):
        if _input(node, index) is None:
            raise _error(f"required QMoE input {index} is absent")
    for index in (4, 7, 8, 9, 10, 13):
        if _input(node, index) is not None:
            raise _error(f"unsupported QMoE input {index} (bias, fc3, or extended ABI)")

    x, router = node.inputs[:2]
    assert x is not None and router is not None
    input_shape = _shape(x, "input")
    if (
        len(input_shape) not in (2, 3)
        or not isinstance(input_shape[-1], int)
        or input_shape[-1] <= 0
    ):
        raise _error("input must be rank 2 or 3 with a positive static hidden dimension")
    hidden = input_shape[-1]
    # The raw CPU kernel lifts half inputs/scales to FLOAT and keeps both GEMMs,
    # SwiGLU, and routing accumulation in FLOAT, casting only the final output.
    if has_int3 and x.dtype not in {ir.DataType.FLOAT16, ir.DataType.BFLOAT16}:
        raise _error("INT3 requires FLOAT16 or BFLOAT16")
    if not has_int3 and x.dtype not in (ir.DataType.FLOAT, ir.DataType.FLOAT16):
        raise _error("only FLOAT and FLOAT16 hidden inputs are supported")
    assert x.dtype is not None
    for index in (0, 1, 3, 6, 14):
        value = _input(node, index)
        if value is not None and value.dtype != x.dtype:
            raise _error(f"input {index} must have the same dtype as hidden input")
    w1, w2 = node.inputs[2], node.inputs[5]
    assert w1 is not None and w2 is not None
    first_weight_shape = _shape(w1, "fc1 weights")
    down_weight_shape = _shape(w2, "fc2 weights")
    if (
        len(first_weight_shape) != 3
        or len(down_weight_shape) != 3
        or any(
            not isinstance(d, int) or d <= 0 for d in (*first_weight_shape, *down_weight_shape)
        )
    ):
        raise _error("packed weights require positive static rank-3 shapes")
    experts, twice_intermediate, _ = first_weight_shape
    assert isinstance(experts, int) and isinstance(twice_intermediate, int)
    intermediate = twice_intermediate // 2
    block = attrs.get_int("block_size", 0)
    validate_block(block, hidden, intermediate)
    if first_weight_shape != (experts, 2 * intermediate, (hidden * fc1_bits + 7) // 8) or (
        down_weight_shape != (experts, hidden, (intermediate * fc2_bits + 7) // 8)
    ):
        raise _error("expected raw [E,N,ceil(K*bits/8)] packed weights along the last axis")
    k = attrs.get_int("k", 0)
    if not 1 <= k <= experts:
        raise _error(f"k must be between 1 and num_experts ({experts})")
    router_shape = _shape(router, "router_probs")
    if len(router_shape) != 2 or router_shape[1] != experts:
        raise _error("router_probs must have shape [tokens, experts]")
    if all(isinstance(d, int) for d in input_shape[:-1]) and isinstance(router_shape[0], int):
        if math.prod(input_shape[:-1]) != router_shape[0]:
            raise _error("router_probs token dimension does not match input")
    router_weights = _input(node, 14)
    if router_weights is not None:
        router_weight_shape = _shape(router_weights, "router_weights")
        # Symbol names are annotations, not proof of unequal runtime counts.
        # Feeds must have equal token counts even when metadata cannot prove it.
        if (
            len(router_weight_shape) != 2
            or router_weight_shape[1] != experts
            or (
                isinstance(router_weight_shape[0], int)
                and isinstance(router_shape[0], int)
                and router_weight_shape[0] != router_shape[0]
            )
            or (
                isinstance(router_weight_shape[0], int)
                and all(isinstance(d, int) for d in input_shape[:-1])
                and math.prod(input_shape[:-1]) != router_weight_shape[0]
            )
        ):
            raise _error(
                "router_weights must be rank 2 with E experts and compatible token counts"
            )
    for weight_index, scale_index, zero_point_index, rows, width, projection_bits in (
        (2, 3, 11, 2 * intermediate, hidden, fc1_bits),
        (5, 6, 12, hidden, intermediate, fc2_bits),
    ):
        weight, scale = node.inputs[weight_index], node.inputs[scale_index]
        assert weight is not None and scale is not None
        if weight.dtype != ir.DataType.UINT8:
            raise _error(f"input {weight_index} must be packed UINT8")
        blocks = width // block
        if _shape(scale, f"input {scale_index} scales") != (experts, rows, blocks):
            raise _error(f"input {scale_index} scales must have shape [E,N,K/block_size]")
        zero_points = _input(node, zero_point_index)
        if zero_points is not None:
            if projection_bits == 3:
                raise _error("INT3 requires implicit symmetric zero point 4")
            if zero_points.dtype != ir.DataType.UINT8 or _shape(
                zero_points, f"input {zero_point_index} zero points"
            ) != (experts, rows, (blocks * projection_bits + 7) // 8):
                raise _error(
                    f"input {zero_point_index} zero points must be UINT8 "
                    "[E,N,ceil(nblocks*bits/8)]"
                )
    validate_output_metadata(node, x, caller="QMoE fallback")
    return _validate_config(
        QMoEFunctionConfig(
            experts,
            hidden,
            intermediate,
            block,
            k,
            bool(normalize),
            alpha,
            beta,
            limit,
            x.dtype,
            _input(node, 11) is not None,
            _input(node, 12) is not None,
            router_weights is not None,
            fc1_bits,
            fc2_bits,
        )
    )


def qmoe(config: QMoEFunctionConfig) -> ir.Function:
    """Build an opset-29 function that dequantizes only distinct selected experts."""
    c = _validate_config(config)

    def body(op: OpBuilder, x, router, w1, s1, b1, w2, s2, b2, w3, s3, b3, z1, z2, z3, rw):
        promote = c.dtype != ir.DataType.FLOAT

        def ints(values: list[int]):
            return op.Constant(value_ints=values)

        def scalar(value: float):
            return op.Constant(value_float=float(value))

        def compute(value):
            return op.Cast(value, to=ir.DataType.FLOAT) if promote else value

        reversed_router = op.Slice(
            compute(router),
            ints([c.experts - 1]),
            ints([-c.experts - 1]),
            ints([1]),
            ints([-1]),
        )
        logits, indices = op.TopK(reversed_router, ints([c.k]), axis=1, sorted=1, _outputs=2)
        selected = op.Sub(ints([c.experts - 1]), indices)
        if c.router_weights:
            routing = op.GatherElements(compute(rw), selected, axis=1)
            if c.normalize:
                total = op.ReduceSum(routing, ints([1]), keepdims=1)
                zero = op.Equal(total, scalar(0))
                routing = op.Where(
                    zero, scalar(0), op.Div(routing, op.Where(zero, scalar(1), total))
                )
        else:
            routing = op.Softmax(logits, axis=1)
        active = op.Greater(routing, scalar(1e-8))

        # Compact the bank without duplicating weights when tokens share an expert.
        # This also makes full-bank DQ impossible unless all experts are selected.
        experts, _, inverse = op.Unique(op.Reshape(selected, ints([-1])), _outputs=3)
        remapped = op.Reshape(inverse, ints([-1, c.k]))
        mask = op.Constant(value=ir.tensor(np.uint8(15)))
        shift = op.Constant(value=ir.tensor(np.uint8(4)))

        def unpack_int4(packed, rows: int, width: int):
            low = op.BitwiseAnd(packed, mask)
            high = op.BitShift(packed, shift, direction="RIGHT")
            pairs = op.Concat(
                op.Unsqueeze(low, ints([-1])), op.Unsqueeze(high, ints([-1])), axis=-1
            )
            # Copy the runtime expert dimension, including a zero-length selection.
            return op.Reshape(pairs, ints([0, rows, width]))

        def dequantize(packed, scale, zp, has_zp: bool, rows: int, width: int, bits: int):
            def unpack(data, count: int):
                selected_rows = op.Gather(data, experts, axis=0)
                if bits == 8:
                    return selected_rows
                if bits == 4:
                    codes = unpack_int4(selected_rows, rows, 2 * ((count + 1) // 2))
                    if count % 2:
                        codes = op.Slice(codes, ints([0]), ints([count]), ints([2]))
                    return op.Cast(codes, to=ir.DataType.UINT4)
                # Olive packs each K row LSB-first with no padding between blocks.
                return op.Unpack(
                    selected_rows, op.Constant(value_int=count), axis=-1, bits=bits
                )

            codes = unpack(packed, width)
            scale = compute(op.Gather(scale, experts, axis=0))
            if has_zp:
                zeros = unpack(zp, width // c.block)
            else:
                zeros = op.ConstantOfShape(
                    op.Shape(scale),
                    value=ir.tensor(np.array([1 << (bits - 1)], dtype=np.uint8)),
                )
                if bits == 4:
                    zeros = op.Cast(zeros, to=ir.DataType.UINT4)
            return op.DequantizeLinear(
                codes,
                scale,
                zeros,
                axis=2,
                block_size=c.block,
            )

        first_weights = dequantize(
            w1, s1, z1, c.zero_points1, 2 * c.intermediate, c.hidden, c.fc1_bits
        )
        down_weights = dequantize(
            w2, s2, z2, c.zero_points2, c.hidden, c.intermediate, c.fc2_bits
        )
        flat = op.Reshape(compute(x), ints([-1, c.hidden]))
        first = op.GroupedMatMul(flat, first_weights, remapped, transB=1)
        gate = op.Slice(first, ints([0]), ints([2 * c.intermediate]), ints([2]), ints([2]))
        up = op.Slice(first, ints([1]), ints([2 * c.intermediate]), ints([2]), ints([2]))
        if math.isfinite(c.limit):
            gate = op.Min(gate, scalar(c.limit))
            up = op.Clip(up, scalar(-c.limit), scalar(c.limit))
        activated = op.SwiGLU(gate, op.Add(up, scalar(c.beta)), alpha=c.alpha)
        down = op.GroupedMatMul(
            op.Reshape(activated, ints([-1, c.intermediate])),
            down_weights,
            op.Reshape(inverse, ints([-1, 1])),
            transB=1,
        )
        weighted = op.Mul(
            op.Reshape(down, ints([-1, c.k, c.hidden])), op.Unsqueeze(routing, ints([2]))
        )
        weighted = op.Where(op.Unsqueeze(active, ints([2])), weighted, scalar(0))
        result = op.Reshape(
            op.ReduceSum(weighted, ints([1]), keepdims=0), op.Shape(x), allowzero=1
        )
        return op.Cast(result, to=c.dtype) if promote else result

    return build_function(
        body,
        [
            ir.Value(name=name)
            for name in (
                "input",
                "router_probs",
                "fc1_experts_weights",
                "fc1_scales",
                "fc1_bias",
                "fc2_experts_weights",
                "fc2_scales",
                "fc2_bias",
                "fc3_experts_weights",
                "fc3_scales",
                "fc3_bias",
                "fc1_zero_points",
                "fc2_zero_points",
                "fc3_zero_points",
                "router_weights",
            )
        ],
        domain="com.microsoft",
        name="QMoE",
        opset_imports={"": 29},
    )
