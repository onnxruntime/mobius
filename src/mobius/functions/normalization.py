# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Standard bodies preserving offset and post-gated RMSNorm rounding order."""

from __future__ import annotations

import onnx_ir as ir
from onnxscript._internal.builder import build_function

from mobius._constants import OPSET_VERSION


def offset_rms_norm(
    *,
    epsilon: float,
    groups: int = 1,
    group_size: int = 0,
    opset_version: int = OPSET_VERSION,
) -> ir.Function:
    """Normalize/scale in float32, then round to the activation dtype."""

    def body(op, hidden_states, weight):
        hidden_f32 = op.Cast(hidden_states, to=ir.DataType.FLOAT)
        if group_size:
            original_shape = op.Shape(hidden_states)
            hidden_f32 = op.Reshape(hidden_f32, [-1, groups, group_size])
        scale = op.Add(op.Cast(weight, to=ir.DataType.FLOAT), op.Constant(value_float=1.0))
        if group_size:
            scale = op.Reshape(scale, [groups, group_size])
        result = op.RMSNormalization(hidden_f32, scale, epsilon=epsilon)
        if group_size:
            result = op.Reshape(result, original_shape)
        return op.CastLike(result, hidden_states)

    return build_function(
        body,
        [ir.Value(name="hidden_states"), ir.Value(name="weight")],
        domain="com.microsoft",
        name="GroupedOffsetRMSNorm" if group_size else "OffsetRMSNorm",
        opset_imports={"": opset_version},
    )


def post_gated_rms_norm(
    *,
    epsilon: float,
    activation: str,
    opset_version: int = OPSET_VERSION,
) -> ir.Function:
    """Round normalized activations before native-dtype scaling and FP32 gating."""

    def body(op, hidden_states, weight, gate):
        hidden_f32 = op.Cast(hidden_states, to=ir.DataType.FLOAT)
        unit_scale = op.Constant(value_float=1.0)
        normalized_f32 = op.RMSNormalization(hidden_f32, unit_scale, epsilon=epsilon)
        # Preserve the rounding boundary before multiplying by the learned weight.
        weighted = op.Mul(op.CastLike(normalized_f32, hidden_states), weight)
        gate_f32 = op.Cast(gate, to=ir.DataType.FLOAT)
        activated = op.Sigmoid(gate_f32) if activation == "sigmoid" else op.Swish(gate_f32)
        return op.CastLike(
            op.Mul(op.Cast(weighted, to=ir.DataType.FLOAT), activated), hidden_states
        )

    return build_function(
        body,
        [
            ir.Value(name="hidden_states"),
            ir.Value(name="weight"),
            ir.Value(name="gate"),
        ],
        domain="com.microsoft",
        name="PostGatedRMSNorm",
        opset_imports={"": opset_version},
    )
