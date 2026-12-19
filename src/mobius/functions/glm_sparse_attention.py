# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Selected-key attention for GLM DSA, including causal and padding masks."""

from __future__ import annotations

import onnx_ir as ir
from onnxscript._internal.builder import build_function

from mobius._constants import OPSET_VERSION


def glm_sparse_attention(*, opset_version: int = OPSET_VERSION) -> ir.Function:
    """Gather selected K/V before attention; never evaluate the dense QK product."""

    def body(op, query, key, value, indices, attention_bias, scale):
        # B,H,T,D -> B,T,H,D -> B,S,K,H,D -> B,H,S,K,D.
        gather_indices = op.Unsqueeze(indices, [-1])
        selected_key = op.GatherND(
            op.Transpose(key, perm=[0, 2, 1, 3]), gather_indices, batch_dims=1
        )
        selected_value = op.GatherND(
            op.Transpose(value, perm=[0, 2, 1, 3]), gather_indices, batch_dims=1
        )
        selected_key = op.Transpose(selected_key, perm=[0, 3, 1, 2, 4])
        selected_value = op.Transpose(selected_value, perm=[0, 3, 1, 2, 4])
        scores = op.ReduceSum(
            op.Mul(
                op.Unsqueeze(op.Cast(query, to=ir.DataType.FLOAT), [3]),
                op.Cast(selected_key, to=ir.DataType.FLOAT),
            ),
            [-1],
            keepdims=False,
        )
        # Match eager BF16 matmul/scaling boundaries while retaining FP32 dot
        # reductions and softmax. F32 inputs leave these boundaries unchanged.
        scores = op.Cast(op.CastLike(scores, query), to=ir.DataType.FLOAT)
        scores = op.CastLike(op.Mul(scores, scale), query)
        scores = op.Cast(scores, to=ir.DataType.FLOAT)
        # TopK may include masked keys when a query has fewer than K valid keys.
        # Selection alone therefore cannot encode causality or padding.
        mask = op.GatherElements(attention_bias, op.Unsqueeze(indices, [1]), axis=3)
        probabilities = op.Softmax(op.Add(scores, mask), axis=-1)
        probabilities = op.Cast(op.CastLike(probabilities, query), to=ir.DataType.FLOAT)
        output = op.ReduceSum(
            op.Mul(
                op.Unsqueeze(probabilities, [-1]),
                op.Cast(selected_value, to=ir.DataType.FLOAT),
            ),
            [3],
            keepdims=False,
        )
        return op.CastLike(output, query)

    return build_function(
        body,
        [
            ir.Value(name=name)
            for name in ("query", "key", "value", "indices", "attention_bias", "scale")
        ],
        domain="mobius",
        name="GlmSparseAttention",
        opset_imports={"": opset_version},
    )
