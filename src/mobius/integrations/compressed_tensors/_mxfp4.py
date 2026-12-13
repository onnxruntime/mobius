# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Separate-payload MXFP4 adapter for the pinned SGLang W4A16 decoder ABI.

This is not generic E8M0 DQ semantics: SGLang 3517ced's
kernels/jit/csrc/gemm/mxfp4_dequant.cuh uses exponent zero as zero,
saturates to BF16 finite bounds, and rounds decoded weights to BF16.
GGUF interleaved scale/payload blocks must use their own layout adapter.
"""

from __future__ import annotations

import onnx_ir as ir


def decode_sglang_mxfp4(op, packed, scale, raw_scale, *, dtype):
    """Decode external E2M1 and E8M0 views; raw_scale aliases original scale bytes."""
    value = op.DequantizeLinear(
        packed, scale, axis=1, block_size=32, output_dtype=ir.DataType.FLOAT
    )
    shape = op.Shape(value)
    grouped = op.Reshape(value, op.Concat(op.Shape(raw_scale), [32], axis=0))
    grouped = op.Where(
        op.Unsqueeze(op.Equal(raw_scale, op.CastLike(0, raw_scale)), [-1]),
        op.Mul(grouped, 0.0),
        grouped,
    )
    finite = 3.3895313892515355e38
    decoded = op.Cast(
        op.Clip(op.Reshape(grouped, shape), -finite, finite), to=ir.DataType.BFLOAT16
    )
    return op.Cast(decoded, to=dtype)
