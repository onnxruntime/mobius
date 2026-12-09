# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Final HYV4VLVisionModel, consuming the published mmproj tensor layout.

Flat channel-first patches and processor grid_thw rows produce packed encoder
states and projected image/video tokens. Attention is frame-local, not causal;
this tower has learned bilinear positions, *not* 2-D rotary embeddings.
"""

from __future__ import annotations

import dataclasses

import onnx_ir as ir
from onnxscript import nn

from mobius._configs import ArchitectureConfig


@dataclasses.dataclass
class Hy4VisionConfig(ArchitectureConfig):
    """Final vision geometry; image_size describes the learned position grid."""

    image_size: int = 2048
    patch_size: int = 16
    num_channels: int = 3
    spatial_merge_size: int = 2
    out_hidden_size: int = 6144
    layer_norm_eps: float = 1e-5


def _linear(op, x, weight, bias):
    return op.Add(op.MatMul(x, op.Transpose(weight, perm=[1, 0])), bias)


class _Float32Parameter(nn.Parameter):
    _keep_float32 = True


def _parameter(shape, *, fp32=False):
    return _Float32Parameter(shape) if fp32 else nn.Parameter(shape)


class _Affine(nn.Module):
    def __init__(self, shape, *, fp32=False):
        super().__init__()
        self.weight = _parameter(shape, fp32=fp32)
        self.bias = _parameter([shape[0]], fp32=fp32)
        self.kernel_shape = shape

    def forward(self, op, x):
        weight = self.weight
        if len(self.kernel_shape) > 2:
            weight = op.Reshape(weight, [self.kernel_shape[0], -1])
        return _linear(op, x, weight, self.bias)


class _Norm(_Affine):
    def __init__(self, width, eps):
        super().__init__([width], fp32=True)
        self.eps = eps

    def forward(self, op, x):
        y = op.LayerNormalization(
            op.Cast(x, to=ir.DataType.FLOAT),
            self.weight,
            self.bias,
            axis=-1,
            epsilon=self.eps,
        )
        return op.CastLike(y, x)


class Hy4VisionLayer(nn.Module):
    """Pre-LN frame-isolated attention and exact-GELU feed-forward residuals."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        h = config.hidden_size
        self.ln1 = _Norm(h, config.layer_norm_eps)
        self.ln2 = _Norm(h, config.layer_norm_eps)
        self.attn_q = _Affine([h, h])
        self.attn_k = _Affine([h, h])
        self.attn_v = _Affine([h, h])
        self.attn_out = _Affine([h, h])
        self.ffn_up = _Affine([config.intermediate_size, h])
        self.ffn_down = _Affine([h, config.intermediate_size])

    def forward(self, op, x, mask):
        c = self.config
        normalized = self.ln1(op, x)
        q, k, v = [
            op.Transpose(
                op.Reshape(proj(op, normalized), [-1, c.num_attention_heads, c.head_dim]),
                perm=[1, 0, 2],
            )
            for proj in (self.attn_q, self.attn_k, self.attn_v)
        ]
        scores = op.Mul(
            op.MatMul(q, op.Transpose(k, perm=[0, 2, 1])),
            op.CastLike(c.head_dim**-0.5, q),
        )
        scores = op.Where(mask, scores, op.CastLike(float("-inf"), scores))
        # Upstream subtracts the maximum in model dtype before softmax.
        scores = op.Sub(scores, op.ReduceMax(scores, [-1], keepdims=1))
        probs = op.CastLike(op.Softmax(op.Cast(scores, to=ir.DataType.FLOAT), axis=-1), v)
        attended = op.Reshape(
            op.Transpose(op.MatMul(probs, v), perm=[1, 0, 2]), [-1, c.hidden_size]
        )
        x = op.Add(x, self.attn_out(op, attended))
        mlp = self.ffn_up(op, self.ln2(op, x))
        return op.Add(x, self.ffn_down(op, op.Gelu(mlp, approximate="none")))


def _segments(op, lengths):
    """Packed segment IDs and local offsets without an unrolled media loop."""
    ends = op.CumSum(lengths, 0)
    starts = op.Sub(ends, lengths)
    total = op.ReduceSum(lengths, [0], keepdims=0)
    indices = op.Range(0, total, 1)
    segment = op.ReduceSum(
        op.Cast(
            op.GreaterOrEqual(op.Unsqueeze(indices, [1]), op.Unsqueeze(ends, [0])),
            to=ir.DataType.INT64,
        ),
        [1],
        keepdims=0,
    )
    return segment, op.Sub(indices, op.Gather(starts, segment)), starts


class Hy4VisionModel(nn.Module):
    """Native 649-tensor final mmproj closure; no weight-side layout rewrites."""

    def __init__(self, config: Hy4VisionConfig):
        super().__init__()
        self.config = config
        h, p, s = config.hidden_size, config.patch_size, config.spatial_merge_size
        self.patch_embd = _Affine([h, config.num_channels, p, p])
        # Published GGUF omits HF's unused first (CLS) embedding row.
        self.position_embd = _parameter([(config.image_size // p) ** 2, h], fp32=True)
        self.layers = nn.ModuleList(
            [Hy4VisionLayer(config) for _ in range(config.num_hidden_layers)]
        )
        self.pre_norm = _parameter([h], fp32=True)
        self.proj_conv = _Affine([h * s * s, h, s, s])
        self.proj_out = _Affine([config.out_hidden_size, h * s * s, 1, 1])
        self.image_newline = nn.Parameter([config.out_hidden_size])

    def _positions(self, op, local, height, width):
        edge = self.config.image_size // self.config.patch_size
        row = op.Mod(op.Div(local, width), height)
        col = op.Mod(local, width)
        coords = []
        for index, size in ((row, height), (col, width)):
            # HF uses explicit (size + .1)/edge scales, not target-size resize.
            scale = op.Div(op.Add(op.Cast(size, to=ir.DataType.FLOAT), 0.1), float(edge))
            coordinate = op.Sub(
                op.Div(op.Add(op.Cast(index, to=ir.DataType.FLOAT), 0.5), scale), 0.5
            )
            # Torch's bilinear kernel copies an unchanged-size axis verbatim,
            # even when the caller supplied a non-unit explicit scale factor.
            coordinate = op.Where(
                op.Equal(size, edge), op.Cast(index, to=ir.DataType.FLOAT), coordinate
            )
            coordinate = op.Clip(coordinate, 0.0, float(edge - 1))
            low = op.Cast(op.Floor(coordinate), to=ir.DataType.INT64)
            high = op.Min(op.Add(low, 1), edge - 1)
            fraction = op.Unsqueeze(
                op.Sub(coordinate, op.Cast(low, to=ir.DataType.FLOAT)), [1]
            )
            coords.append((low, high, fraction))
        y0, y1, fy = coords[0]
        x0, x1, fx = coords[1]

        def sample(y, x):
            return op.Gather(self.position_embd, op.Add(op.Mul(y, edge), x))

        top = op.Add(op.Mul(sample(y0, x0), op.Sub(1.0, fx)), op.Mul(sample(y0, x1), fx))
        bottom = op.Add(op.Mul(sample(y1, x0), op.Sub(1.0, fx)), op.Mul(sample(y1, x1), fx))
        return op.Add(op.Mul(top, op.Sub(1.0, fy)), op.Mul(bottom, fy))

    def forward(self, op, pixel_values, grid_thw):
        c = self.config
        t, heights, widths = [op.Gather(grid_thw, i, axis=1) for i in range(3)]
        area = op.Mul(heights, widths)
        media, local, starts = _segments(op, op.Mul(t, area))
        h, w = op.Gather(heights, media), op.Gather(widths, media)
        # Conv patch kernels remain OIHW; flattening is an ONNX expression only.
        pixels = op.Cast(pixel_values, to=c.dtype)
        x = self.patch_embd(op, pixels)
        x = op.Add(x, op.CastLike(self._positions(op, local, h, w), x))
        frames = op.Add(
            op.Gather(op.Sub(op.CumSum(t, 0), t), media), op.Div(local, op.Mul(h, w))
        )
        mask = op.Equal(op.Unsqueeze(frames, [1]), op.Unsqueeze(frames, [0]))
        for layer in self.layers:
            x = layer(op, x, mask)
        encoder_states = op.Unsqueeze(x, [0])
        # RMS variance is FP32, followed by a model-dtype scale product.
        xf = op.Cast(x, to=ir.DataType.FLOAT)
        inverse = op.Reciprocal(
            op.Sqrt(op.Add(op.ReduceMean(op.Mul(xf, xf), [-1], keepdims=1), c.rms_norm_eps))
        )
        x = op.Mul(op.CastLike(op.Mul(xf, inverse), x), op.CastLike(self.pre_norm, x))
        s = c.spatial_merge_size
        mh, mw = op.Div(heights, s), op.Div(widths, s)
        # Output rows include one learned newline after EACH merged visual row.
        out_lengths = op.Mul(op.Mul(t, mh), op.Add(mw, 1))
        out_media, out_local, _ = _segments(op, out_lengths)
        ow = op.Gather(mw, out_media)
        out_col = op.Mod(out_local, op.Add(ow, 1))
        out_row = op.Div(out_local, op.Add(ow, 1))
        newline = op.Equal(out_col, ow)
        # Clamp newline columns for safe gathers; those values are replaced below.
        base = op.Add(
            op.Gather(starts, out_media),
            op.Add(
                op.Mul(op.Mul(out_row, s), op.Gather(widths, out_media)),
                op.Mul(op.Min(out_col, op.Sub(ow, 1)), s),
            ),
        )
        patches = []
        for row in range(s):
            for col in range(s):
                index = op.Add(base, op.Add(op.Mul(row, op.Gather(widths, out_media)), col))
                patches.append(op.Gather(x, index))
        # Gathered NHWC blocks -> NCHW kernel order, matching original OIHW bytes.
        merged = op.Reshape(
            op.Transpose(
                op.Concat(*[op.Unsqueeze(p, [1]) for p in patches], axis=1), perm=[0, 2, 1]
            ),
            [-1, c.hidden_size * s * s],
        )
        projected = self.proj_conv(op, merged)
        projected = self.proj_out(op, op.Gelu(projected, approximate="none"))
        features = op.Where(op.Unsqueeze(newline, [1]), self.image_newline, projected)
        return encoder_states, op.Unsqueeze(features, [0])
