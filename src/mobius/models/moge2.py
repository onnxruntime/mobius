# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Declarative equivalent of Microsoft MoGe-2's raw RGB-to-geometry forward.

Reference: Microsoft MoGe (MIT), with Meta DINOv2 (Apache-2.0).
Camera recovery, depth alignment, and masking in upstream ``infer`` are not
part of this graph.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from copy import deepcopy
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
import onnx_ir as ir
from onnxscript import OpBuilder, nn

from mobius._configs import BaseModelConfig
from mobius.components import Conv2d, ConvTranspose2d, LayerNorm, Linear

if TYPE_CHECKING:
    import torch

_RESAMPLERS = ["conv_transpose", "conv_transpose", "conv_transpose", "bilinear"]
_HEADS = {"points_head": 3, "normal_head": 3, "mask_head": 1}
_MASK_TOKEN = "encoder.backbone.mask_token"


def _native_config(width: int = 384, layers: tuple[int, ...] = (5, 11)) -> dict[str, Any]:
    channels = [width, 256, 128, 64, 32] if width == 384 else [width, 8, 8, 4, 4]

    def stack(dim_in: list[int], dim_out: list[int | None] | None) -> dict[str, Any]:
        return {
            "dim_in": dim_in,
            "dim_out": dim_out,
            "dim_res_blocks": channels.copy(),
            "num_res_blocks": [0, 1, 1, 1, 0],
            "res_block_in_norm": "none",
            "res_block_hidden_norm": "none",
            "resamplers": _RESAMPLERS.copy(),
        }

    return {
        "encoder": {
            "backbone": "dinov2_vits14",
            "intermediate_layers": list(layers),
            "dim_out": width,
        },
        "neck": stack([width + 2, 2, 2, 2, 2], None),
        **{
            name: stack(channels.copy(), [None, None, None, None, out])
            for name, out in _HEADS.items()
        },
        "scale_head": {"dims": [width, width, width, 1]},
        "remap_output": "exp",
        "num_tokens_range": [1200, 3600],
    }


def _unwrap_native_config(value: Any) -> Any:
    """Undo the HF resolver's attribute normalization for native mappings."""
    if isinstance(value, SimpleNamespace):
        value = vars(value)
    if isinstance(value, Mapping):
        return {key: _unwrap_native_config(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_unwrap_native_config(item) for item in value]
    return value


def _matches_config(value: Any, expected: Any) -> bool:
    if type(value) is not type(expected):
        return False
    if isinstance(expected, dict):
        return value.keys() == expected.keys() and all(
            _matches_config(value[key], item) for key, item in expected.items()
        )
    if isinstance(expected, list):
        return len(value) == len(expected) and all(
            _matches_config(item, target) for item, target in zip(value, expected)
        )
    return bool(value == expected)


@dataclasses.dataclass
class MoGe2Config(BaseModelConfig):
    """MoGe-2 ViT-S/14 with fixed image dimensions and token budget."""

    model_type: str | None = "moge2"
    model_config: dict[str, Any] = dataclasses.field(default_factory=_native_config)
    image_height: int = 224
    image_width: int = 224
    num_tokens: int = 1200
    _synthetic: bool = dataclasses.field(default=False, repr=False)

    @classmethod
    def from_native(
        cls,
        model_config: dict[str, Any],
        *,
        image_height: int = 224,
        image_width: int = 224,
        num_tokens: int = 1200,
        dtype: ir.DataType = ir.DataType.FLOAT,
    ) -> MoGe2Config:
        config = cls(
            model_config=deepcopy(model_config),
            image_height=image_height,
            image_width=image_width,
            num_tokens=num_tokens,
            dtype=dtype,
        )
        config.validate()
        return config

    @classmethod
    def from_transformers(cls, config: Any, parent_config: Any = None) -> MoGe2Config:
        """Adapt a mapping or object wrapping the native checkpoint configuration."""

        def field(source: Any, name: str, default: Any = None) -> Any:
            if isinstance(source, Mapping):
                return source.get(name, default)
            return getattr(source, name, default)

        source = config if field(config, "model_config") is not None else parent_config
        native = _unwrap_native_config(field(source, "model_config"))
        if not isinstance(native, dict):
            raise TypeError("MoGe-2 requires the native checkpoint model_config mapping")
        dtype = field(source, "dtype")
        if dtype is None:
            dtype = field(source, "torch_dtype")
        if (
            dtype is not None
            and dtype != ir.DataType.FLOAT
            and str(dtype)
            not in {
                "auto",
                "float32",
                "torch.float32",
            }
        ):
            raise ValueError("MoGe-2 supports only float32")
        return cls.from_native(
            native,
            image_height=field(source, "image_height", 224),
            image_width=field(source, "image_width", 224),
            num_tokens=field(source, "num_tokens", 1200),
        )

    def to_native(self) -> dict[str, Any]:
        """Return the native checkpoint topology, excluding export geometry settings."""
        return deepcopy(self.model_config)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the native topology and export settings for config adapters."""
        self.validate()
        return {
            "model_type": self.model_type,
            "model_config": self.to_native(),
            "image_height": self.image_height,
            "image_width": self.image_width,
            "num_tokens": self.num_tokens,
            "dtype": "float32",
        }

    @classmethod
    def tiny(cls, **kwargs: Any) -> MoGe2Config:
        """Reduced synthetic graph, not compatible with published checkpoint weights."""
        kwargs.setdefault("image_height", 28)
        kwargs.setdefault("image_width", 42)
        kwargs.setdefault("num_tokens", 6)
        return cls(model_config=_native_config(12, (0, 1)), _synthetic=True, **kwargs)

    @property
    def token_grid(self) -> tuple[int, int]:
        ratio = self.image_width / self.image_height
        return round((self.num_tokens / ratio) ** 0.5), round((self.num_tokens * ratio) ** 0.5)

    def validate(self) -> None:
        if self.dtype != ir.DataType.FLOAT:
            raise ValueError("MoGe-2 supports only float32")
        if (
            any(
                type(n) is not int or n <= 0
                for n in (self.image_height, self.image_width, self.num_tokens)
            )
            or min(self.token_grid) < 1
        ):
            raise ValueError(
                "MoGe-2 requires positive image dimensions and a nonempty token grid"
            )
        expected = _native_config(12, (0, 1)) if self._synthetic else _native_config()
        if not _matches_config(self.model_config, expected):
            raise ValueError("Unsupported MoGe-2 topology; expected the ViT-S/14 normal model")


def _resize(
    op: OpBuilder, x: ir.Value, h: int, w: int, *, antialias: bool = False
) -> ir.Value:
    return op.Resize(
        x,
        None,
        None,
        [h, w],
        axes=[2, 3],
        mode="linear",
        coordinate_transformation_mode="half_pixel",
        antialias=int(antialias),
        exclude_outside=int(antialias),
    )


class _Identity(nn.Module):
    def forward(self, op: OpBuilder, x: ir.Value) -> ir.Value:
        return x


class _Relu(nn.Module):
    def forward(self, op: OpBuilder, x: ir.Value) -> ir.Value:
        return op.Relu(x)


class _EdgeConv(Conv2d):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__(in_channels, out_channels, 3)

    def forward(self, op: OpBuilder, x: ir.Value) -> ir.Value:
        x = op.Pad(x, [0, 0, 1, 1, 0, 0, 1, 1], mode="edge")
        return super().forward(op, x)


class _DoubleResolution(nn.Module):
    def forward(self, op: OpBuilder, x: ir.Value) -> ir.Value:
        return op.Resize(
            x,
            None,
            [1.0, 1.0, 2.0, 2.0],
            mode="linear",
            coordinate_transformation_mode="half_pixel",
        )


class _ResidualConv(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.layers = nn.Sequential(
            _Identity(),
            _Relu(),
            _EdgeConv(channels, channels),
            _Identity(),
            _Relu(),
            _EdgeConv(channels, channels),
        )

    def forward(self, op: OpBuilder, x: ir.Value) -> ir.Value:
        return op.Add(x, self.layers(op, x))


class _ConvPyramid(nn.Module):
    def __init__(self, spec: dict[str, Any]):
        super().__init__()
        channels = spec["dim_res_blocks"]
        self.input_blocks = nn.ModuleList(
            [Conv2d(cin, c, 1) for cin, c in zip(spec["dim_in"], channels)]
        )
        self.output_blocks = nn.ModuleList(
            [
                _Identity() if cout is None else Conv2d(c, cout, 1)
                for c, cout in zip(channels, spec["dim_out"] or [None] * 5)
            ]
        )
        self.res_blocks = nn.ModuleList(
            [
                nn.Sequential(*[_ResidualConv(c) for _ in range(count)])
                if count
                else _Identity()
                for c, count in zip(channels, spec["num_res_blocks"])
            ]
        )
        self.resamplers = nn.ModuleList(
            [
                nn.Sequential(ConvTranspose2d(cin, cout, 2, stride=2), _EdgeConv(cout, cout))
                if mode == "conv_transpose"
                else nn.Sequential(_DoubleResolution(), _EdgeConv(cin, cout))
                for cin, cout, mode in zip(channels, channels[1:], spec["resamplers"])
            ]
        )

    def forward(self, op: OpBuilder, features: list[ir.Value]) -> list[ir.Value]:
        # At each doubled resolution, merge the projected lateral input.
        outputs = []
        x = self.input_blocks[0](op, features[0])
        for i, block in enumerate(self.res_blocks):
            if i:
                x = self.resamplers[i - 1](op, x)
                x = op.Add(x, self.input_blocks[i](op, features[i]))
            x = block(op, x)
            outputs.append(self.output_blocks[i](op, x))
        return outputs


class _PatchEmbed(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.proj = Conv2d(3, width, 14, stride=14)

    def forward(self, op: OpBuilder, x: ir.Value) -> ir.Value:
        return op.Transpose(op.Reshape(self.proj(op, x), [0, 0, -1]), perm=[0, 2, 1])


class _Attention(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        self.heads = heads
        self.head_dim = width // heads
        self.qkv = Linear(width, width * 3)
        self.proj = Linear(width, width)

    def forward(self, op: OpBuilder, x: ir.Value) -> ir.Value:
        # Packed QKV: (B, tokens, 3, heads, head_dim) -> three (B, heads, tokens, D).
        qkv = op.Reshape(self.qkv(op, x), [0, 0, 3, self.heads, self.head_dim])
        qkv = op.Transpose(qkv, perm=[2, 0, 3, 1, 4])
        q, k, v = (op.Gather(qkv, i, axis=0) for i in range(3))
        y = op.Attention(q, k, v)
        y = op.Transpose(y, perm=[0, 2, 1, 3])
        return self.proj(op, op.Reshape(y, [0, 0, -1]))


class _LayerScale(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.gamma = nn.Parameter([width])

    def forward(self, op: OpBuilder, x: ir.Value) -> ir.Value:
        return op.Mul(x, self.gamma)


class _TransformerMLP(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.fc1 = Linear(width, width * 4)
        self.fc2 = Linear(width * 4, width)

    def forward(self, op: OpBuilder, x: ir.Value) -> ir.Value:
        return self.fc2(op, op.Gelu(self.fc1(op, x)))


class _DinoBlock(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        self.norm1 = LayerNorm(width)
        self.attn = _Attention(width, heads)
        self.ls1 = _LayerScale(width)
        self.norm2 = LayerNorm(width)
        self.mlp = _TransformerMLP(width)
        self.ls2 = _LayerScale(width)

    def forward(self, op: OpBuilder, x: ir.Value) -> ir.Value:
        x = op.Add(x, self.ls1(op, self.attn(op, self.norm1(op, x))))
        return op.Add(x, self.ls2(op, self.mlp(op, self.norm2(op, x))))


class _DinoBackbone(nn.Module):
    def __init__(self, config: MoGe2Config):
        super().__init__()
        self.width, heads, depth = (12, 3, 2) if config._synthetic else (384, 6, 12)
        self.position_grid = 4 if config._synthetic else 37
        self.rows, self.cols = config.token_grid
        self.layers = tuple(config.model_config["encoder"]["intermediate_layers"])
        self.cls_token = nn.Parameter([1, 1, self.width])
        self.pos_embed = nn.Parameter([1, self.position_grid**2 + 1, self.width])
        self.patch_embed = _PatchEmbed(self.width)
        self.blocks = nn.ModuleList([_DinoBlock(self.width, heads) for _ in range(depth)])
        self.norm = LayerNorm(self.width)

    def _positions(self, op: OpBuilder) -> ir.Value:
        g = self.position_grid
        if self.rows == self.cols == g:
            return self.pos_embed
        cls = op.Slice(self.pos_embed, [0], [1], [1])
        patches = op.Slice(self.pos_embed, [1], [g * g + 1], [1])
        patches = op.Transpose(op.Reshape(patches, [1, g, g, self.width]), perm=[0, 3, 1, 2])
        # DINO's native bicubic coordinates use scale=(grid + 0.1)/pretrain_grid.
        patches = op.Resize(
            patches,
            None,
            [1.0, 1.0, (self.rows + 0.1) / g, (self.cols + 0.1) / g],
            mode="cubic",
            coordinate_transformation_mode="half_pixel",
            cubic_coeff_a=-0.75,
        )
        patches = op.Reshape(op.Transpose(patches, perm=[0, 2, 3, 1]), [1, -1, self.width])
        return op.Concat(cls, patches, axis=1)

    def forward(self, op: OpBuilder, x: ir.Value) -> list[ir.Value]:
        patches = self.patch_embed(op, x)
        cls = op.Expand(self.cls_token, op.Concat(op.Shape(x, start=0, end=1), [1, 1], axis=0))
        x = op.Add(op.Concat(cls, patches, axis=1), self._positions(op))
        outputs = []
        for i, block in enumerate(self.blocks):
            x = block(op, x)
            if i in self.layers:
                outputs.append(self.norm(op, x))
        return outputs


class _ImageEncoder(nn.Module):
    def __init__(self, config: MoGe2Config):
        super().__init__()
        self.rows, self.cols = config.token_grid
        self.image_mean = nn.Parameter([1, 3, 1, 1])
        self.image_std = nn.Parameter([1, 3, 1, 1])
        self.backbone = _DinoBackbone(config)
        spec = config.model_config["encoder"]
        self.output_projections = nn.ModuleList(
            [
                Conv2d(self.backbone.width, spec["dim_out"], 1)
                for _ in spec["intermediate_layers"]
            ]
        )

    def forward(self, op: OpBuilder, x: ir.Value) -> tuple[ir.Value, ir.Value]:
        x = _resize(op, x, self.rows * 14, self.cols * 14, antialias=True)
        x = op.Div(op.Sub(x, self.image_mean), self.image_std)
        features = self.backbone(op, x)
        projected = []
        for projection, tokens in zip(self.output_projections, features):
            patches = op.Slice(tokens, [1], [self.rows * self.cols + 1], [1])
            patches = op.Transpose(patches, perm=[0, 2, 1])
            patches = op.Reshape(patches, [0, 0, self.rows, self.cols])
            projected.append(projection(op, patches))
        return op.Sum(*projected), op.Gather(features[-1], 0, axis=1)


class MoGe2Model(nn.Module):
    """MoGe-2 ViT-S/14 predicts raw points, normals, mask and metric scale."""

    config_class = MoGe2Config
    default_task = "moge2"
    category = "vision"

    def __init__(self, config: MoGe2Config):
        super().__init__()
        config.validate()
        self.config = config
        spec = config.model_config
        self.encoder = _ImageEncoder(config)
        self.neck = _ConvPyramid(spec["neck"])
        self.points_head = _ConvPyramid(spec["points_head"])
        self.normal_head = _ConvPyramid(spec["normal_head"])
        self.mask_head = _ConvPyramid(spec["mask_head"])
        a, b, c, d = spec["scale_head"]["dims"]
        self.scale_head = nn.Sequential(
            Linear(a, b), _Relu(), Linear(b, c), _Relu(), Linear(c, d)
        )

    def preprocess_weights(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """Drop only the DINO mask token, which is not read by image inference."""
        return {name: tensor for name, tensor in state_dict.items() if name != _MASK_TOKEN}

    def forward(
        self, op: OpBuilder, pixel_values: ir.Value
    ) -> tuple[ir.Value, ir.Value, ir.Value, ir.Value]:
        features, cls = self.encoder(op, pixel_values)
        batch = op.Shape(pixel_values, start=0, end=1)
        h, w = self.config.image_height, self.config.image_width
        base_h, base_w = self.config.token_grid
        ratio = w / h
        diagonal = (1 + ratio**2) ** 0.5
        pyramid = []
        # Pixel-center UVs on the original aspect ratio, at every decoder level.
        for level in range(5):
            rows, cols = base_h << level, base_w << level
            u = (np.arange(cols, dtype=np.float32) * (2 / cols) + (1 / cols - 1)) * (
                ratio / diagonal
            )
            v = (np.arange(rows, dtype=np.float32) * (2 / rows) + (1 / rows - 1)) / diagonal
            uv = np.stack(np.meshgrid(u, v), axis=0)[None, ...]
            grid = op.Constant(value=ir.tensor(uv.astype(np.float32, copy=False)))
            grid = op.Expand(grid, op.Concat(batch, [2, rows, cols], axis=0))
            pyramid.append(grid if level else op.Concat(features, grid, axis=1))
        pyramid = self.neck(op, pyramid)

        # Heads decode BCHW at the finest pyramid level, then resize to input resolution.
        points = _resize(op, self.points_head(op, pyramid)[-1], h, w)
        normal = _resize(op, self.normal_head(op, pyramid)[-1], h, w)
        mask = _resize(op, self.mask_head(op, pyramid)[-1], h, w)
        points = op.Transpose(points, perm=[0, 2, 3, 1])
        xy, z = op.Split(points, [2, 1], axis=-1, _outputs=2)
        z = op.Exp(z)
        points = op.Concat(op.Mul(xy, z), z, axis=-1)
        normal = op.Transpose(normal, perm=[0, 2, 3, 1])
        norm = op.Sqrt(op.ReduceSumSquare(normal, [-1], keepdims=1))
        normal = op.Div(normal, op.Max(norm, 1e-12))
        mask = op.Sigmoid(op.Squeeze(mask, [1]))
        metric_scale = op.Exp(op.Squeeze(self.scale_head(op, cls), [1]))
        return points, normal, mask, metric_scale
