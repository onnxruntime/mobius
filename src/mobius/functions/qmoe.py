# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Validation for the native raw blockwise INT4 QMoE ABI."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import onnx_ir as ir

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


def _input(node: ir.Node, index: int) -> ir.Value | None:
    return node.inputs[index] if index < len(node.inputs) else None


def _error(message: str) -> ValueError:
    return ValueError(f"QMoE fallback: {message}")


def _validate_config(config: QMoEFunctionConfig) -> QMoEFunctionConfig:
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
    if bits != 4 or any(
        attrs.get_int(f"fc{i}_expert_weight_bits", bits) != 4 for i in (1, 2, 3)
    ):
        raise _error("only uniform INT4 expert_weight_bits are supported")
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
    if x.dtype not in (ir.DataType.FLOAT, ir.DataType.FLOAT16):
        raise _error("only FLOAT and FLOAT16 hidden inputs are supported")
    for index in (0, 1, 3, 6, 14):
        value = _input(node, index)
        if value is not None and value.dtype != x.dtype:
            raise _error(
                f"input {index} must have the same FLOAT/FLOAT16 dtype as hidden input"
            )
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
    if first_weight_shape != (experts, 2 * intermediate, hidden // 2) or down_weight_shape != (
        experts,
        hidden,
        intermediate // 2,
    ):
        raise _error("only raw [E,2I,H/2] and [E,H,I/2] packed weights are supported")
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
    for weight_index, scale_index, zero_point_index, rows, width in (
        (2, 3, 11, 2 * intermediate, hidden),
        (5, 6, 12, hidden, intermediate),
    ):
        weight, scale = node.inputs[weight_index], node.inputs[scale_index]
        assert weight is not None and scale is not None
        if weight.dtype != ir.DataType.UINT8:
            raise _error(f"input {weight_index} must be packed UINT8")
        blocks = width // block
        if _shape(scale, f"input {scale_index} scales") != (experts, rows, blocks):
            raise _error(f"input {scale_index} scales must have shape [E,N,K/block_size]")
        zero_points = _input(node, zero_point_index)
        if zero_points is not None and (
            zero_points.dtype != ir.DataType.UINT8
            or _shape(zero_points, f"input {zero_point_index} zero points")
            != (experts, rows, (blocks + 1) // 2)
        ):
            raise _error(
                f"input {zero_point_index} zero points must be UINT8 [E,N,ceil(nblocks/2)]"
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
        )
    )


def qmoe(config: QMoEFunctionConfig) -> ir.Function:
    """Reject lowering a native packed QMoE call to standard ONNX."""
    from mobius._moe_policy import unsupported_moe

    _validate_config(config)
    raise unsupported_moe(
        "QMoE has no standard packed lowering: GroupedMatMul-29 "
        "accepts floating expert banks only."
    )
