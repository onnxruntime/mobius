# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""MoonViT3d and PatchMergerMLPV2 from SGLang 3517ced kimi_k3_vl.py.

One processor-native media grid is evaluated per call. Packed patch rows use
time/height/width order; output rows use spatial 2x2 merging and temporal mean.
"""

from __future__ import annotations

import numpy as np
import onnx_ir as ir
from onnxscript import nn

from mobius.components import Linear, RMSNorm


class _PositionEmbedding(nn.Module):
    def __init__(self, config, dtype):
        super().__init__()
        self._width = config["vt_hidden_size"]
        self._frames = config["init_pos_emb_time"]
        self.weight = nn.Parameter(
            [config["init_pos_emb_height"], config["init_pos_emb_width"], self._width]
        )
        self._dtype = dtype

    def forward(self, op, grid):
        time, height, width = (op.Gather(grid, [i], axis=0) for i in range(3))
        sizes = op.Concat([1, self._width], height, width, axis=0)
        table = op.Unsqueeze(op.Transpose(self.weight, perm=[2, 0, 1]), [0])
        table = op.Resize(
            op.Cast(table, to=ir.DataType.FLOAT),
            None,
            None,
            sizes,
            mode="linear",
            coordinate_transformation_mode="half_pixel",
        )
        table = op.Cast(table, to=self._dtype)
        table = op.Reshape(op.Transpose(table, perm=[0, 2, 3, 1]), [-1, self._width])
        count = op.Squeeze(op.Mul(time, op.Mul(height, width)), [0])
        index = op.Range(0, count, 1)
        spatial = op.Gather(table, op.Mod(index, op.Mul(height, width)), axis=0)
        # Divided-fixed temporal sin/cos is absent for still images (T=1).
        omega = 1.0 / (
            10000 ** (np.arange(self._width // 2, dtype=np.float32) / (self._width / 2))
        )
        angles = np.arange(self._frames, dtype=np.float32)[:, None] * omega[None, :]
        temporal = np.concatenate((np.sin(angles), np.cos(angles)), axis=1).astype(np.float32)
        temporal = op.Gather(
            op.Constant(value=ir.tensor(temporal)), op.Div(index, op.Mul(height, width))
        )
        temporal = op.Cast(temporal, to=self._dtype)
        temporal = op.Where(
            op.Equal(time, [1]), op.Mul(temporal, op.CastLike(0.0, temporal)), temporal
        )
        return op.Add(spatial, temporal)


class _PatchEmbedding(nn.Module):
    def __init__(self, config, dtype):
        super().__init__()
        self._width, self._patch = config["vt_hidden_size"], config["patch_size"]
        self.proj = _PatchProjection(self._width, self._patch)
        self.pos_emb = _PositionEmbedding(config, dtype)
        self._dtype = dtype

    def forward(self, op, pixels, grid):
        projected = self.proj(op, op.Cast(pixels, to=self._dtype))
        return op.Add(op.Reshape(projected, [-1, self._width]), self.pos_emb(op, grid))


class _PatchProjection(nn.Module):
    def __init__(self, width, patch):
        super().__init__()
        self.weight = nn.Parameter([width, 3, patch, patch])
        self._patch = patch

    def forward(self, op, pixels):
        return op.Conv(pixels, self.weight, strides=[self._patch, self._patch])


class _MLP(nn.Module):
    def __init__(self, width, intermediate):
        super().__init__()
        self.fc0 = Linear(width, intermediate, bias=False)
        self.fc1 = Linear(intermediate, width, bias=False)

    def forward(self, op, x):
        return self.fc1(op, op.Gelu(self.fc0(op, x), approximate="tanh"))


class _VisionBlock(nn.Module):
    def __init__(self, config, dtype):
        super().__init__()
        width, qkv = config["vt_hidden_size"], config["qkv_hidden_size"]
        self._heads = config["vt_num_attention_heads"]
        self._dim = qkv // self._heads
        self._qkv = qkv
        # Upstream torch.nn.RMSNorm leaves epsilon unset: it follows input dtype.
        eps = 2.0 ** (-7 if dtype == ir.DataType.BFLOAT16 else -23)
        self.norm0, self.norm1 = RMSNorm(width, eps), RMSNorm(width, eps)
        self.wqkv = Linear(width, 3 * qkv, bias=False)
        self.wo = Linear(qkv, width, bias=False)
        self.mlp = _MLP(width, config["vt_intermediate_size"])

    def forward(self, op, hidden, cosine, sine):
        normalized = self.norm0(op, hidden)
        qkv = op.Reshape(self.wqkv(op, normalized), [-1, 3, self._heads, self._dim])
        query, key, value = (
            op.Squeeze(x, [1]) for x in op.Split(qkv, [1, 1, 1], axis=1, _outputs=3)
        )

        def rotate(x):
            pairs = op.Reshape(
                op.Cast(x, to=ir.DataType.FLOAT), [-1, self._heads, self._dim // 2, 2]
            )
            real = op.Gather(pairs, 0, axis=-1)
            imag = op.Gather(pairs, 1, axis=-1)
            rotated = op.Concat(
                op.Unsqueeze(op.Sub(op.Mul(real, cosine), op.Mul(imag, sine)), [-1]),
                op.Unsqueeze(op.Add(op.Mul(real, sine), op.Mul(imag, cosine)), [-1]),
                axis=-1,
            )
            return op.CastLike(op.Reshape(rotated, [-1, self._heads, self._dim]), x)

        q, k = rotate(query), rotate(key)
        q, k, v = (op.Unsqueeze(op.Transpose(x, perm=[1, 0, 2]), [0]) for x in (q, k, value))
        output = op.Attention(q, k, v, scale=self._dim**-0.5)
        output = op.Reshape(
            op.Transpose(op.Squeeze(output, [0]), perm=[1, 0, 2]), [-1, self._qkv]
        )
        hidden = op.Add(hidden, self.wo(op, output))
        return op.Add(hidden, self.mlp(op, self.norm1(op, hidden)))


class _Encoder(nn.Module):
    def __init__(self, config, dtype):
        super().__init__()
        self.blocks = nn.ModuleList(
            [_VisionBlock(config, dtype) for _ in range(config["vt_num_hidden_layers"])]
        )
        eps = 2.0 ** (-7 if dtype == ir.DataType.BFLOAT16 else -23)
        self.final_layernorm = RMSNorm(config["vt_hidden_size"], eps)
        self._dim = config["qkv_hidden_size"] // config["vt_num_attention_heads"]

    def forward(self, op, hidden, grid):
        height, width = op.Gather(grid, [1]), op.Gather(grid, [2])
        count = op.Squeeze(op.Shape(hidden, start=0, end=1), [0])
        index = op.Range(0, count, 1)
        x = op.Cast(op.Mod(index, width), to=ir.DataType.FLOAT)
        y = op.Cast(op.Mod(op.Div(index, width), height), to=ir.DataType.FLOAT)
        frequencies = np.power(
            np.float32(10000), -np.arange(0, self._dim, 4, dtype=np.float32) / self._dim
        ).astype(np.float32)
        frequencies = op.Constant(value=ir.tensor(frequencies))
        angles = op.Concat(
            op.Unsqueeze(op.Mul(op.Unsqueeze(x, [-1]), frequencies), [-1]),
            op.Unsqueeze(op.Mul(op.Unsqueeze(y, [-1]), frequencies), [-1]),
            axis=-1,
        )
        angles = op.Unsqueeze(op.Reshape(angles, [-1, self._dim // 2]), [1])
        cosine, sine = op.Cos(angles), op.Sin(angles)
        for block in self.blocks:
            hidden = block(op, hidden, cosine, sine)
        return self.final_layernorm(op, hidden)


class KimiK31VisionTower(nn.Module):
    def __init__(self, config, dtype):
        super().__init__()
        required = {
            "pos_emb_type": "divided_fixed",
            "pos_emb_interpolation_mode": "bilinear",
            "merge_type": "sd2_tpool",
            "merge_kernel_size": [2, 2],
            "norm_type": "rmsnorm",
            "mlp_type": "mlp2",
            "activation_func": "gelu_pytorch_tanh",
            "attn_bias": False,
            "linear_bias": False,
            "patch_embed_proj_bias": False,
        }
        if any(config.get(name) != expected for name, expected in required.items()):
            raise ValueError("Kimi K3.1 requires its released MoonViT3d vision contract")
        heads = config["vt_num_attention_heads"]
        qkv = config["qkv_hidden_size"]
        if (
            heads <= 0
            or qkv % heads
            or (qkv // heads) % 4
            or config["vt_hidden_size"] % 2
            or config["init_pos_emb_time"] <= 0
        ):
            raise ValueError("Invalid MoonViT3d head/position geometry")
        self.patch_embed = _PatchEmbedding(config, dtype)
        self.encoder = _Encoder(config, dtype)
        self._width = config["vt_hidden_size"]

    def forward(self, op, pixels, grid):
        hidden = self.encoder(op, self.patch_embed(op, pixels, grid), grid)
        time, height, width = (op.Gather(grid, [i]) for i in range(3))
        shape = op.Concat(
            time, op.Div(height, [2]), [2], op.Div(width, [2]), [2, self._width], axis=0
        )
        grouped = op.Transpose(op.Reshape(hidden, shape), perm=[0, 1, 3, 2, 4, 5])
        pooled = op.ReduceMean(op.Cast(grouped, to=ir.DataType.FLOAT), [0], keepdims=False)
        return op.CastLike(op.Reshape(pooled, [-1, 4 * self._width]), hidden)


class _Gelu(nn.Module):
    def forward(self, op, x):
        return op.Gelu(x)


class KimiK31Projector(nn.Module):
    def __init__(self, config):
        super().__init__()
        if (
            config["mm_projector_type"] != "patchmergerv2"
            or config["projector_hidden_act"] != "gelu"
        ):
            raise ValueError("Kimi K3.1 requires its released PatchMergerMLPV2")
        width, text = 4 * config["mm_hidden_size"], config["text_hidden_size"]
        self.proj = nn.ModuleList(
            [Linear(width, width, bias=False), _Gelu(), Linear(width, text, bias=False)]
        )
        self.post_norm = RMSNorm(text, config["projector_ln_eps"])

    def forward(self, op, features):
        for layer in self.proj:
            features = layer(op, features)
        return self.post_norm(op, features)
