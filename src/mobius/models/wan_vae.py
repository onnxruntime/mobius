# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Wan 2.1 / 2.2 3D Causal VAE (`AutoencoderKLWan`) for video and image latents.

Generic ONNX-standard implementation supporting both Wan 2.1 (`is_residual=False`,
`patch_size=1`) and Wan 2.2 / Cosmos3-Nano (`is_residual=True`, `patch_size=2`,
`z_dim=48`, `AvgDown3D` / `DupUp3D` residual shortcuts).

HF diffusers class: ``AutoencoderKLWan``
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import onnx_ir as ir
import torch
from onnxscript import OpBuilder, nn

from mobius.components import Conv2d as _Conv2d
from mobius.components import SiLU as _SiLU
from mobius.models.qwen_image_vae import (
    _CausalConv3d,
    _ResidualBlock,
    _RMSNorm3d,
    _SequentialConv2d,
)


class _WanAttentionBlock(nn.Module):
    """Single-head spatial self-attention using standard rank-4 ONNX ``Attention``.

    Omits ``q_num_heads``/``kv_num_heads`` on rank-4 Q/K/V so both opset 24 and
    opset 29 ONNX schema checkers accept the exported graph.
    """

    def __init__(self, dim: int):
        super().__init__()
        self.norm = _RMSNorm3d(dim, images=True)
        self.to_qkv = _Conv2d(dim, dim * 3, kernel_size=1)
        self.proj = _Conv2d(dim, dim, kernel_size=1)
        self._dim = dim

    def forward(self, op: OpBuilder, x: ir.Value) -> ir.Value:
        identity = x
        b = op.Shape(x, start=0, end=1)
        c = op.Shape(x, start=1, end=2)
        t = op.Shape(x, start=2, end=3)
        h = op.Shape(x, start=3, end=4)
        w = op.Shape(x, start=4, end=5)

        bt = op.Mul(b, t)
        hw = op.Mul(h, w)
        x_2d = op.Reshape(
            op.Transpose(x, perm=[0, 2, 1, 3, 4]),
            op.Concat(bt, c, h, w, axis=0),
        )
        x_2d = self.norm(op, x_2d)
        qkv = self.to_qkv(op, x_2d)
        c3 = op.Mul(c, op.Constant(value_ints=[3]))
        one = op.Constant(value_ints=[1])
        qkv = op.Reshape(qkv, op.Concat(bt, one, c3, hw, axis=0))
        qkv = op.Transpose(qkv, perm=[0, 1, 3, 2])
        q, k, v = op.Split(qkv, num_outputs=3, axis=-1, _outputs=3)
        attn = op.Attention(q, k, v, scale=self._dim**-0.5)
        attn = op.Transpose(op.Reshape(attn, op.Concat(bt, hw, c, axis=0)), perm=[0, 2, 1])
        attn = op.Reshape(attn, op.Concat(bt, c, h, w, axis=0))
        attn = self.proj(op, attn)
        out = op.Transpose(
            op.Reshape(attn, op.Concat(b, t, c, h, w, axis=0)),
            perm=[0, 2, 1, 3, 4],
        )
        return op.Add(out, identity)


class _WanMidBlock(nn.Module):
    """Middle block: ResNet -> (_WanAttentionBlock -> ResNet) x num_layers."""

    def __init__(self, dim: int, num_layers: int = 1):
        super().__init__()
        self.resnets = nn.ModuleList([_ResidualBlock(dim, dim)])
        self.attentions = nn.ModuleList([])
        for _ in range(num_layers):
            self.attentions.append(_WanAttentionBlock(dim))
            self.resnets.append(_ResidualBlock(dim, dim))

    def forward(self, op: OpBuilder, x: ir.Value) -> ir.Value:
        x = self.resnets[0](op, x)
        for i in range(len(self.attentions)):
            x = self.attentions[i](op, x)
            x = self.resnets[i + 1](op, x)
        return x

if TYPE_CHECKING:
    from collections.abc import Sequence


@dataclasses.dataclass
class WanVAEConfig:
    """Configuration for ``AutoencoderKLWan`` (Wan 2.1 / Wan 2.2 / Cosmos3)."""

    in_channels: int = 12
    out_channels: int = 12
    base_dim: int = 160
    decoder_base_dim: int = 256
    z_dim: int = 48
    dim_mult: tuple[int, ...] = (1, 2, 4, 4)
    num_res_blocks: int = 2
    temperal_downsample: tuple[bool, ...] = (False, True, True)
    is_residual: bool = True
    patch_size: int = 2
    scale_factor_spatial: int = 16
    scale_factor_temporal: int = 4
    latents_mean: tuple[float, ...] = ()
    latents_std: tuple[float, ...] = ()
    dtype: ir.DataType = ir.DataType.FLOAT

    @classmethod
    def from_diffusers(cls, config: dict) -> WanVAEConfig:
        if hasattr(config, "to_dict"):
            config = dict(config.items())
        base_dim = int(config.get("base_dim", 96))
        decoder_base_dim = int(config.get("decoder_base_dim") or base_dim)
        patch_size = int(config.get("patch_size") or 1)
        return cls(
            in_channels=int(config.get("in_channels", 3)),
            out_channels=int(config.get("out_channels", 3)),
            base_dim=base_dim,
            decoder_base_dim=decoder_base_dim,
            z_dim=int(config.get("z_dim", 16)),
            dim_mult=tuple(config.get("dim_mult", (1, 2, 4, 4))),
            num_res_blocks=int(config.get("num_res_blocks", 2)),
            temperal_downsample=tuple(config.get("temperal_downsample", (False, True, True))),
            is_residual=bool(config.get("is_residual", False)),
            patch_size=patch_size,
            scale_factor_spatial=int(config.get("scale_factor_spatial", 8)),
            scale_factor_temporal=int(config.get("scale_factor_temporal", 4)),
            latents_mean=tuple(float(v) for v in config.get("latents_mean", ())),
            latents_std=tuple(float(v) for v in config.get("latents_std", ())),
        )


def _patchify(op: OpBuilder, x: ir.Value, patch_size: int) -> ir.Value:
    """Spatial patchify matching ``diffusers.models.autoencoders.autoencoder_kl_wan.patchify``."""
    if patch_size <= 1:
        return x
    b = op.Shape(x, start=0, end=1)
    c = op.Shape(x, start=1, end=2)
    t = op.Shape(x, start=2, end=3)
    h = op.Shape(x, start=3, end=4)
    w = op.Shape(x, start=4, end=5)
    p = op.Constant(value_ints=[patch_size])
    p2 = op.Constant(value_ints=[patch_size * patch_size])
    hp = op.Div(h, p)
    wp = op.Div(w, p)
    x = op.Reshape(x, op.Concat(b, c, t, hp, p, wp, p, axis=0))
    x = op.Transpose(x, perm=[0, 1, 6, 4, 2, 3, 5])
    return op.Reshape(x, op.Concat(b, op.Mul(c, p2), t, hp, wp, axis=0))


def _unpatchify(op: OpBuilder, x: ir.Value, patch_size: int) -> ir.Value:
    """Spatial unpatchify matching ``diffusers.models.autoencoders.autoencoder_kl_wan.unpatchify``."""
    if patch_size <= 1:
        return x
    b = op.Shape(x, start=0, end=1)
    cp = op.Shape(x, start=1, end=2)
    t = op.Shape(x, start=2, end=3)
    h = op.Shape(x, start=3, end=4)
    w = op.Shape(x, start=4, end=5)
    p = op.Constant(value_ints=[patch_size])
    p2 = op.Constant(value_ints=[patch_size * patch_size])
    c = op.Div(cp, p2)
    x = op.Reshape(x, op.Concat(b, c, p, p, t, h, w, axis=0))
    x = op.Transpose(x, perm=[0, 1, 4, 5, 3, 6, 2])
    return op.Reshape(x, op.Concat(b, c, t, op.Mul(h, p), op.Mul(w, p), axis=0))


class _AvgDown3D(nn.Module):
    """Parameter-free channel-grouped 3D average downsampling shortcut (Wan 2.2)."""

    def __init__(self, in_channels: int, out_channels: int, factor_t: int, factor_s: int = 1):
        super().__init__()
        self._in_channels = in_channels
        self._out_channels = out_channels
        self._factor_t = factor_t
        self._factor_s = factor_s
        factor = factor_t * factor_s * factor_s
        if (in_channels * factor) % out_channels != 0:
            raise ValueError(
                f"in_channels ({in_channels}) * factor ({factor}) must be divisible by out_channels ({out_channels})"
            )
        self._group_size = (in_channels * factor) // out_channels

    def forward(self, op: OpBuilder, x: ir.Value) -> ir.Value:
        ft = self._factor_t
        fs = self._factor_s
        if ft > 1:
            t = op.Shape(x, start=2, end=3)
            ft_c = op.Constant(value_ints=[ft])
            rem = op.Mod(t, ft_c)
            pad_t = op.Mod(op.Sub(ft_c, rem), ft_c)
            z = op.Constant(value_ints=[0])
            pads = op.Concat(z, z, pad_t, z, z, z, z, z, z, z, axis=0)
            x = op.Pad(x, pads, op.CastLike(0.0, x))
        b = op.Shape(x, start=0, end=1)
        c = op.Shape(x, start=1, end=2)
        t = op.Shape(x, start=2, end=3)
        h = op.Shape(x, start=3, end=4)
        w = op.Shape(x, start=4, end=5)
        ft_c = op.Constant(value_ints=[ft])
        fs_c = op.Constant(value_ints=[fs])
        td = op.Div(t, ft_c)
        hd = op.Div(h, fs_c)
        wd = op.Div(w, fs_c)
        x = op.Reshape(x, op.Concat(b, c, td, ft_c, hd, fs_c, wd, fs_c, axis=0))
        x = op.Transpose(x, perm=[0, 1, 3, 5, 7, 2, 4, 6])
        oc_c = op.Constant(value_ints=[self._out_channels])
        gs_c = op.Constant(value_ints=[self._group_size])
        x = op.Reshape(x, op.Concat(b, oc_c, gs_c, td, hd, wd, axis=0))
        return op.ReduceMean(x, op.Constant(value_ints=[2]), keepdims=0)


class _DupUp3D(nn.Module):
    """Parameter-free channel-duplicated 3D upsampling shortcut (Wan 2.2)."""

    def __init__(self, in_channels: int, out_channels: int, factor_t: int, factor_s: int = 1):
        super().__init__()
        self._in_channels = in_channels
        self._out_channels = out_channels
        self._factor_t = factor_t
        self._factor_s = factor_s
        factor = factor_t * factor_s * factor_s
        if (out_channels * factor) % in_channels != 0:
            raise ValueError(
                f"out_channels ({out_channels}) * factor ({factor}) must be divisible by in_channels ({in_channels})"
            )
        self._repeats = (out_channels * factor) // in_channels

    def forward(self, op: OpBuilder, x: ir.Value, *, trim_first_temporal: bool = False) -> ir.Value:
        b = op.Shape(x, start=0, end=1)
        c = op.Shape(x, start=1, end=2)
        t = op.Shape(x, start=2, end=3)
        h = op.Shape(x, start=3, end=4)
        w = op.Shape(x, start=4, end=5)
        rep = self._repeats
        if rep > 1:
            # repeat_interleave along dim=1
            x = op.Unsqueeze(x, [2])
            x = op.Tile(x, op.Constant(value_ints=[1, 1, rep, 1, 1, 1]))
            x = op.Reshape(x, op.Concat(b, op.Mul(c, op.Constant(value_ints=[rep])), t, h, w, axis=0))
        ft_c = op.Constant(value_ints=[self._factor_t])
        fs_c = op.Constant(value_ints=[self._factor_s])
        oc_c = op.Constant(value_ints=[self._out_channels])
        x = op.Reshape(x, op.Concat(b, oc_c, ft_c, fs_c, fs_c, t, h, w, axis=0))
        x = op.Transpose(x, perm=[0, 1, 5, 2, 6, 3, 7, 4])
        x = op.Reshape(
            x,
            op.Concat(b, oc_c, op.Mul(t, ft_c), op.Mul(h, fs_c), op.Mul(w, fs_c), axis=0),
        )
        if trim_first_temporal and self._factor_t > 1:
            t_out = op.Shape(x, start=2, end=3)
            x = op.Slice(
                x,
                op.Constant(value_ints=[self._factor_t - 1]),
                t_out,
                op.Constant(value_ints=[2]),
            )
        return x


class _WanResample(nn.Module):
    """2D/3D spatial (+ optional causal temporal) resampler matching ``WanResample``."""

    def __init__(self, dim: int, mode: str, upsample_out_dim: int | None = None):
        super().__init__()
        self._mode = mode
        if upsample_out_dim is None:
            upsample_out_dim = dim // 2
        if mode in ("upsample2d", "upsample3d"):
            self.resample = _SequentialConv2d(
                _Conv2d(dim, upsample_out_dim, kernel_size=3, stride=1, padding=1),
                asymmetric_pad=False,
            )
            if mode == "upsample3d":
                self.time_conv = _CausalConv3d(dim, dim * 2, (3, 1, 1), padding=(1, 0, 0))
            else:
                self.time_conv = None
        elif mode in ("downsample2d", "downsample3d"):
            self.resample = _SequentialConv2d(
                _Conv2d(dim, dim, kernel_size=3, stride=2, padding=0),
                asymmetric_pad=True,
            )
            if mode == "downsample3d":
                self.time_conv = _CausalConv3d(
                    dim, dim, (3, 1, 1), stride=(2, 1, 1), padding=(0, 0, 0)
                )
            else:
                self.time_conv = None
        else:
            self.resample = None
            self.time_conv = None

    def forward(self, op: OpBuilder, x: ir.Value) -> ir.Value:
        b = op.Shape(x, start=0, end=1)
        c = op.Shape(x, start=1, end=2)
        t = op.Shape(x, start=2, end=3)
        h = op.Shape(x, start=3, end=4)
        w = op.Shape(x, start=4, end=5)

        if self._mode == "upsample3d" and self.time_conv is not None:
            # Upstream WanVAE keeps frame 0 verbatim without putting it into time_conv's
            # causal history cache, then runs time_conv on frames 1..T with zero history.
            # Replacing frame 0 with zeros on the time_conv path guarantees T >= 1 (so
            # Conv never sees an empty axis at T=1) while giving frame 1 exact zero history.
            zero_i = op.Constant(value_ints=[0])
            one_i = op.Constant(value_ints=[1])
            two_i = op.Constant(value_ints=[2])
            first = op.Slice(x, zero_i, one_i, two_i)
            rest = op.Slice(x, one_i, t, two_i)
            zero_first = op.Mul(first, op.CastLike(0.0, first))
            tc_in = op.Concat(zero_first, rest, axis=2)
            tc_full = self.time_conv(op, tc_in)
            tc_tail_raw = op.Slice(tc_full, one_i, t, two_i)
            t_tail = op.Shape(tc_tail_raw, start=2, end=3)
            tc_tail = op.Reshape(
                tc_tail_raw,
                op.Concat(b, two_i, c, t_tail, h, w, axis=0),
                allowzero=1,
            )
            tc_tail = op.Transpose(tc_tail, perm=[0, 2, 3, 1, 4, 5])
            tc_tail = op.Reshape(
                tc_tail,
                op.Concat(b, c, op.Mul(t_tail, two_i), h, w, axis=0),
                allowzero=1,
            )
            x = op.Concat(first, tc_tail, axis=2)
            t = op.Shape(x, start=2, end=3)

        if self._mode in ("upsample2d", "upsample3d"):
            bt = op.Mul(b, t)
            x_2d = op.Reshape(
                op.Transpose(x, perm=[0, 2, 1, 3, 4]),
                op.Concat(bt, c, h, w, axis=0),
            )
            x_2d = op.Resize(
                x_2d,
                None,
                op.Constant(value_floats=[1.0, 1.0, 2.0, 2.0]),
                mode="nearest",
                coordinate_transformation_mode="asymmetric",
                nearest_mode="floor",
            )
            x_2d = self.resample(op, x_2d)
            c_out = op.Shape(x_2d, start=1, end=2)
            h_out = op.Shape(x_2d, start=2, end=3)
            w_out = op.Shape(x_2d, start=3, end=4)
            x = op.Transpose(
                op.Reshape(x_2d, op.Concat(b, t, c_out, h_out, w_out, axis=0)),
                perm=[0, 2, 1, 3, 4],
            )
        elif self._mode in ("downsample2d", "downsample3d"):
            bt = op.Mul(b, t)
            x_2d = op.Reshape(
                op.Transpose(x, perm=[0, 2, 1, 3, 4]),
                op.Concat(bt, c, h, w, axis=0),
            )
            x_2d = self.resample(op, x_2d)
            c_out = op.Shape(x_2d, start=1, end=2)
            h_out = op.Shape(x_2d, start=2, end=3)
            w_out = op.Shape(x_2d, start=3, end=4)
            x = op.Transpose(
                op.Reshape(x_2d, op.Concat(b, t, c_out, h_out, w_out, axis=0)),
                perm=[0, 2, 1, 3, 4],
            )
            if self._mode == "downsample3d" and self.time_conv is not None:
                # Frame 0 passes through; each subsequent pair downsamples via stride-2 kernel-3
                # time_conv. Right-pad by 2 frames before Conv so T=1/2 never underflows kernel=3,
                # then slice the exact expected tail length (T - 1) // 2.
                zero_i = op.Constant(value_ints=[0])
                one_i = op.Constant(value_ints=[1])
                two_i = op.Constant(value_ints=[2])
                t_cur = op.Shape(x, start=2, end=3)
                first = op.Slice(x, zero_i, one_i, two_i)
                padded = op.Pad(
                    x,
                    op.Constant(value_ints=[0, 0, 0, 0, 0, 0, 0, 2, 0, 0]),
                    op.CastLike(0.0, x),
                )
                tc_full = self.time_conv(op, padded)
                tail_len = op.Div(op.Sub(t_cur, one_i), two_i)
                tc_out = op.Slice(tc_full, zero_i, tail_len, two_i)
                x = op.Concat(first, tc_out, axis=2)
        return x


class _WanResidualDownBlock(nn.Module):
    """Wan 2.2 residual downsample block with ``AvgDown3D`` shortcut."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        num_res_blocks: int,
        temperal_downsample: bool,
        down_flag: bool,
    ):
        super().__init__()
        self.avg_shortcut = _AvgDown3D(
            in_dim,
            out_dim,
            factor_t=2 if temperal_downsample else 1,
            factor_s=2 if down_flag else 1,
        )
        resnets = []
        cur = in_dim
        for _ in range(num_res_blocks):
            resnets.append(_ResidualBlock(cur, out_dim))
            cur = out_dim
        self.resnets = nn.ModuleList(resnets)
        if down_flag:
            mode = "downsample3d" if temperal_downsample else "downsample2d"
            self.downsampler = _WanResample(out_dim, mode=mode)
        else:
            self.downsampler = None

    def forward(self, op: OpBuilder, x: ir.Value) -> ir.Value:
        shortcut = self.avg_shortcut(op, x)
        for resnet in self.resnets:
            x = resnet(op, x)
        if self.downsampler is not None:
            x = self.downsampler(op, x)
        return op.Add(x, shortcut)


class _WanResidualUpBlock(nn.Module):
    """Wan 2.2 residual upsample block with ``DupUp3D`` shortcut."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        num_res_blocks: int,
        temperal_upsample: bool,
        up_flag: bool,
    ):
        super().__init__()
        if up_flag:
            self.avg_shortcut = _DupUp3D(
                in_dim,
                out_dim,
                factor_t=2 if temperal_upsample else 1,
                factor_s=2,
            )
            self._temperal_upsample = temperal_upsample
        else:
            self.avg_shortcut = None
            self._temperal_upsample = False
        resnets = []
        cur = in_dim
        for _ in range(num_res_blocks + 1):
            resnets.append(_ResidualBlock(cur, out_dim))
            cur = out_dim
        self.resnets = nn.ModuleList(resnets)
        if up_flag:
            mode = "upsample3d" if temperal_upsample else "upsample2d"
            self.upsampler = _WanResample(out_dim, mode=mode, upsample_out_dim=out_dim)
        else:
            self.upsampler = None

    def forward(self, op: OpBuilder, x: ir.Value) -> ir.Value:
        x_in = x
        for resnet in self.resnets:
            x = resnet(op, x)
        if self.upsampler is not None:
            x = self.upsampler(op, x)
        if self.avg_shortcut is not None:
            x = op.Add(
                x,
                self.avg_shortcut(op, x_in, trim_first_temporal=self._temperal_upsample),
            )
        return x


class _WanUpBlock(nn.Module):
    """Wan 2.1 non-residual upsample block matching Diffusers ``WanUpBlock`` weights."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        num_res_blocks: int,
        upsample_mode: str | None = None,
    ):
        super().__init__()
        resnets = []
        cur = in_dim
        for _ in range(num_res_blocks + 1):
            resnets.append(_ResidualBlock(cur, out_dim))
            cur = out_dim
        self.resnets = nn.ModuleList(resnets)
        if upsample_mode is not None:
            self.upsamplers = nn.ModuleList([_WanResample(out_dim, mode=upsample_mode)])
        else:
            self.upsamplers = None

    def forward(self, op: OpBuilder, x: ir.Value) -> ir.Value:
        for resnet in self.resnets:
            x = resnet(op, x)
        if self.upsamplers is not None:
            x = self.upsamplers[0](op, x)
        return x


class _WanEncoder3d(nn.Module):
    def __init__(self, config: WanVAEConfig):
        super().__init__()
        dims = [config.base_dim * u for u in (1, *config.dim_mult)]
        self.conv_in = _CausalConv3d(config.in_channels, dims[0], 3, padding=1)
        down_blocks: list[nn.Module] = []
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            is_last = i == len(config.dim_mult) - 1
            if config.is_residual:
                down_blocks.append(
                    _WanResidualDownBlock(
                        in_dim,
                        out_dim,
                        config.num_res_blocks,
                        temperal_downsample=config.temperal_downsample[i] if not is_last else False,
                        down_flag=not is_last,
                    )
                )
            else:
                cur = in_dim
                for _ in range(config.num_res_blocks):
                    down_blocks.append(_ResidualBlock(cur, out_dim))
                    cur = out_dim
                if not is_last:
                    mode = "downsample3d" if config.temperal_downsample[i] else "downsample2d"
                    down_blocks.append(_WanResample(out_dim, mode=mode))
        self.down_blocks = nn.ModuleList(down_blocks)
        self.mid_block = _WanMidBlock(dims[-1], num_layers=1)
        self.norm_out = _RMSNorm3d(dims[-1])
        self.conv_out = _CausalConv3d(dims[-1], config.z_dim * 2, 3, padding=1)
        self._silu = _SiLU()

    def forward(self, op: OpBuilder, x: ir.Value) -> ir.Value:
        x = self.conv_in(op, x)
        for layer in self.down_blocks:
            x = layer(op, x)
        x = self.mid_block(op, x)
        x = self.norm_out(op, x)
        x = self._silu(op, x)
        return self.conv_out(op, x)


class _WanDecoder3d(nn.Module):
    def __init__(self, config: WanVAEConfig):
        super().__init__()
        dims = [config.decoder_base_dim * u for u in (config.dim_mult[-1], *reversed(config.dim_mult))]
        temperal_upsample = tuple(reversed(config.temperal_downsample))
        self.conv_in = _CausalConv3d(config.z_dim, dims[0], 3, padding=1)
        self.mid_block = _WanMidBlock(dims[0], num_layers=1)
        up_blocks: list[nn.Module] = []
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            is_last = i == len(config.dim_mult) - 1
            if config.is_residual:
                up_blocks.append(
                    _WanResidualUpBlock(
                        in_dim,
                        out_dim,
                        config.num_res_blocks,
                        temperal_upsample=temperal_upsample[i] if not is_last else False,
                        up_flag=not is_last,
                    )
                )
            else:
                if i > 0:
                    in_dim = in_dim // 2
                upsample_mode = (
                    ("upsample3d" if temperal_upsample[i] else "upsample2d")
                    if not is_last
                    else None
                )
                up_blocks.append(
                    _WanUpBlock(
                        in_dim,
                        out_dim,
                        config.num_res_blocks,
                        upsample_mode=upsample_mode,
                    )
                )
        self.up_blocks = nn.ModuleList(up_blocks)
        self.norm_out = _RMSNorm3d(dims[-1])
        self.conv_out = _CausalConv3d(dims[-1], config.out_channels, 3, padding=1)
        self._silu = _SiLU()

    def forward(self, op: OpBuilder, x: ir.Value) -> ir.Value:
        x = self.conv_in(op, x)
        x = self.mid_block(op, x)
        for layer in self.up_blocks:
            x = layer(op, x)
        x = self.norm_out(op, x)
        x = self._silu(op, x)
        return self.conv_out(op, x)


class AutoencoderKLWanEncoderModel(nn.Module):
    """Standalone Wan 2.1 / 2.2 3D VAE Encoder: `[B, 3, T, H, W]` -> normalized latents `[B, z_dim, T', H', W']`."""

    config_class = WanVAEConfig
    category = "Diffusion"

    def __init__(self, config: WanVAEConfig, *, normalize_latents: bool = True):
        super().__init__()
        self.config = config
        self._normalize = normalize_latents
        self.encoder = _WanEncoder3d(config)
        self.quant_conv = _CausalConv3d(config.z_dim * 2, config.z_dim * 2, 1)

    def forward(self, op: OpBuilder, sample: ir.Value) -> ir.Value:
        # Match upstream AutoencoderKLWan._encode: truncate incomplete trailing temporal
        # chunk beyond 1 + k * t_factor before encoding so AvgDown3D and time_conv align.
        t_factor = 1 << sum(1 for flag in self.config.temperal_downsample if flag)
        if t_factor > 1:
            t_in = op.Shape(sample, start=2, end=3)
            one_i = op.Constant(value_ints=[1])
            tf_i = op.Constant(value_ints=[t_factor])
            valid_t = op.Add(one_i, op.Mul(op.Div(op.Sub(t_in, one_i), tf_i), tf_i))
            sample = op.Slice(sample, op.Constant(value_ints=[0]), valid_t, op.Constant(value_ints=[2]))
        x = _patchify(op, sample, self.config.patch_size)
        h = self.encoder(op, x)
        moments = self.quant_conv(op, h)
        mean, _logvar = op.Split(moments, num_outputs=2, axis=1, _outputs=2)
        if self._normalize and self.config.latents_mean and self.config.latents_std:
            lat_mean = op.CastLike(
                op.Reshape(
                    op.Constant(value_floats=list(self.config.latents_mean)),
                    op.Constant(value_ints=[1, self.config.z_dim, 1, 1, 1]),
                ),
                mean,
            )
            inv_std = op.CastLike(
                op.Reshape(
                    op.Constant(value_floats=[1.0 / s for s in self.config.latents_std]),
                    op.Constant(value_ints=[1, self.config.z_dim, 1, 1, 1]),
                ),
                mean,
            )
            mean = op.Mul(op.Sub(mean, lat_mean), inv_std)
        return mean

    def preprocess_weights(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        return {
            k: v
            for k, v in state_dict.items()
            if k.startswith(("encoder.", "quant_conv."))
        }


class AutoencoderKLWanDecoderModel(nn.Module):
    """Standalone Wan 2.1 / 2.2 3D VAE Decoder: normalized latents `[B, z_dim, T', H', W']` -> `[B, 3, T, H, W]`."""

    config_class = WanVAEConfig
    category = "Diffusion"

    def __init__(self, config: WanVAEConfig, *, denormalize_latents: bool = True):
        super().__init__()
        self.config = config
        self._denormalize = denormalize_latents
        self.post_quant_conv = _CausalConv3d(config.z_dim, config.z_dim, 1)
        self.decoder = _WanDecoder3d(config)

    def forward(self, op: OpBuilder, latent: ir.Value) -> ir.Value:
        z = latent
        if self._denormalize and self.config.latents_mean and self.config.latents_std:
            lat_mean = op.CastLike(
                op.Reshape(
                    op.Constant(value_floats=list(self.config.latents_mean)),
                    op.Constant(value_ints=[1, self.config.z_dim, 1, 1, 1]),
                ),
                z,
            )
            lat_std = op.CastLike(
                op.Reshape(
                    op.Constant(value_floats=list(self.config.latents_std)),
                    op.Constant(value_ints=[1, self.config.z_dim, 1, 1, 1]),
                ),
                z,
            )
            z = op.Add(op.Mul(z, lat_std), lat_mean)
        z = self.post_quant_conv(op, z)
        decoded = self.decoder(op, z)
        out = _unpatchify(op, decoded, self.config.patch_size)
        return op.Clip(out, op.CastLike(-1.0, out), op.CastLike(1.0, out))

    def preprocess_weights(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        return {
            k: v
            for k, v in state_dict.items()
            if k.startswith(("decoder.", "post_quant_conv."))
        }


__all__ = [
    "AutoencoderKLWanDecoderModel",
    "AutoencoderKLWanEncoderModel",
    "WanVAEConfig",
]
