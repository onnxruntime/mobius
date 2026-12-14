# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Oobleck / AVAE 1D Audio Autoencoder (`Cosmos3AVAEAudioTokenizer`).

Reusable ONNX-standard building blocks for neural audio VAEs:
- :class:`Snake1d`: log-scale SnakeBeta activation ``x + (exp(beta) + 1e-9)^-1 * sin(exp(alpha) * x)^2``.
- :class:`OobleckAudioDecoder`: weight-norm-folded 1D ``ConvTranspose`` + dilated residual units.
- :class:`SpecConvNeXtAudioEncoder`: 1D ConvNeXt spectrogram encoder.

Weight normalization (`weight_g`, `weight_v`) is folded into plain `weight`
tensors during :meth:`preprocess_weights`, so exported ONNX graphs contain only
standard ``Conv`` and ``ConvTranspose`` operators with zero runtime weight-norm
overhead.

HF diffusers class: ``Cosmos3AVAEAudioTokenizer``
"""

from __future__ import annotations

import dataclasses
import math

import onnx_ir as ir
import torch
from onnxscript import OpBuilder, nn

from mobius.components._common import LayerNorm


@dataclasses.dataclass
class Cosmos3AudioVAEConfig:
    """Configuration for ``Cosmos3AVAEAudioTokenizer``."""

    sampling_rate: int = 48000
    vocoder_input_dim: int = 64
    dec_dim: int = 320
    dec_c_mults: tuple[int, ...] = (1, 2, 4, 8, 16)
    dec_strides: tuple[int, ...] = (2, 4, 5, 6, 8)
    dec_out_channels: int = 2
    stereo: bool = True
    hop_size: int = 1920
    input_channels: int = 1
    enc_dim: int = 192
    enc_num_blocks: int = 2
    enc_n_fft: int = 64
    enc_hop_length: int = 16
    enc_latent_dim: int = 128
    enc_c_mults: tuple[int, ...] = (1, 2, 4)
    enc_strides: tuple[int, ...] = (4, 5, 6)
    enc_use_snake: bool = True
    weight_norm: bool = False
    dtype: ir.DataType = ir.DataType.FLOAT

    @classmethod
    def from_diffusers(cls, config: dict) -> Cosmos3AudioVAEConfig:
        if hasattr(config, "to_dict"):
            config = dict(config.items())
        dec_strides = tuple(int(s) for s in config.get("dec_strides", (2, 4, 5, 6, 8)))
        hop_size = int(config.get("hop_size") or math.prod(dec_strides))
        return cls(
            sampling_rate=int(config.get("sampling_rate", 48000)),
            vocoder_input_dim=int(config.get("vocoder_input_dim", 64)),
            dec_dim=int(config.get("dec_dim", 320)),
            dec_c_mults=tuple(int(m) for m in config.get("dec_c_mults", (1, 2, 4, 8, 16))),
            dec_strides=dec_strides,
            dec_out_channels=int(config.get("dec_out_channels", 2)),
            stereo=bool(config.get("stereo", True)),
            hop_size=hop_size,
            input_channels=int(config.get("input_channels", 1)),
            enc_dim=int(config.get("enc_dim", 192)),
            enc_num_blocks=int(config.get("enc_num_blocks", 2)),
            enc_n_fft=int(config.get("enc_n_fft", 64)),
            enc_hop_length=int(config.get("enc_hop_length", 16)),
            enc_latent_dim=int(config.get("enc_latent_dim", 128)),
            enc_c_mults=tuple(int(m) for m in config.get("enc_c_mults", (1, 2, 4))),
            enc_strides=tuple(int(s) for s in config.get("enc_strides", (4, 5, 6))),
            enc_use_snake=bool(config.get("enc_use_snake", True)),
        )


def fold_weight_norm_state_dict(
    state_dict: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Fold PyTorch ``weight_norm`` (``weight_g`` + ``weight_v``) pairs into ``weight``."""
    folded: dict[str, torch.Tensor] = {}
    consumed: set[str] = set()
    for key, value in state_dict.items():
        if key.endswith(".weight_g"):
            prefix = key[: -len(".weight_g")]
            v_key = f"{prefix}.weight_v"
            if v_key in state_dict:
                g = value.float()
                v = state_dict[v_key].float()
                # weight_norm default dim=0: normalize over all trailing dims (1..ndim)
                norm = v.flatten(1).norm(p=2, dim=1).view([-1] + [1] * (v.ndim - 1))
                w = (g * (v / norm.clamp(min=1e-12))).to(value.dtype)
                folded[f"{prefix}.weight"] = w
                consumed.add(key)
                consumed.add(v_key)
                continue
        if key not in consumed and not (
            key.endswith(".weight_v") and f"{key[: -len('.weight_v')]}.weight_g" in state_dict
        ):
            folded[key] = value
    return folded


class Snake1d(nn.Module):
    """1D SnakeBeta activation: ``x + (exp(beta) + 1e-9)^-1 * sin(exp(alpha) * x)^2``."""

    def __init__(self, hidden_dim: int, *, logscale: bool = True):
        super().__init__()
        self.alpha = nn.Parameter((1, hidden_dim, 1))
        self.beta = nn.Parameter((1, hidden_dim, 1))
        self._logscale = logscale

    def forward(self, op: OpBuilder, x: ir.Value) -> ir.Value:
        alpha = op.Exp(self.alpha) if self._logscale else self.alpha
        beta = op.Exp(self.beta) if self._logscale else self.beta
        sin_term = op.Sin(op.Mul(alpha, x))
        sin_sq = op.Mul(sin_term, sin_term)
        inv_beta = op.Reciprocal(op.Add(beta, op.CastLike(1e-9, beta)))
        return op.Add(x, op.Mul(inv_beta, sin_sq))


def _apply_weight_norm(op: OpBuilder, weight_g: ir.Value, weight_v: ir.Value) -> ir.Value:
    """In-graph PyTorch ``weight_norm`` (``dim=0``): ``g * v / max(||v||_2, 1e-12)``.

    Computes the L2 norm and scaling in float32 to prevent FP16 underflow/overflow
    and casts back to ``weight_v``'s dtype once, while keeping ``weight_g`` and
    ``weight_v`` untouched in the original SafeTensors checkpoint.
    """
    v_f32 = op.Cast(weight_v, to=int(ir.DataType.FLOAT))
    g_f32 = op.Cast(weight_g, to=int(ir.DataType.FLOAT))
    sq = op.Mul(v_f32, v_f32)
    norm_sq = op.ReduceSum(sq, op.Constant(value_ints=[1, 2]), keepdims=1)
    norm = op.Max(op.Sqrt(norm_sq), op.Constant(value_float=1e-12))
    out_f32 = op.Mul(g_f32, op.Div(v_f32, norm))
    return op.CastLike(out_f32, weight_v)


class _Conv1d(nn.Module):
    """Standard 1D convolution with explicit padding, stride, dilation, and groups."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        *,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = True,
        weight_norm: bool = False,
    ):
        super().__init__()
        self._weight_norm = weight_norm
        if weight_norm:
            self.weight_g = nn.Parameter((out_channels, 1, 1))
            self.weight_v = nn.Parameter((out_channels, in_channels // groups, kernel_size))
            self.weight = None
        else:
            self.weight = nn.Parameter((out_channels, in_channels // groups, kernel_size))
            self.weight_g = None
            self.weight_v = None
        self.bias = nn.Parameter((out_channels,)) if bias else None
        self._kernel_size = kernel_size
        self._stride = stride
        self._padding = padding
        self._dilation = dilation
        self._groups = groups

    def forward(self, op: OpBuilder, x: ir.Value) -> ir.Value:
        weight = (
            _apply_weight_norm(op, self.weight_g, self.weight_v)
            if self._weight_norm
            else self.weight
        )
        return op.Conv(
            x,
            weight,
            self.bias,
            kernel_shape=[self._kernel_size],
            strides=[self._stride],
            pads=[self._padding, self._padding],
            dilations=[self._dilation],
            group=self._groups,
        )


class _ConvTranspose1d(nn.Module):
    """Standard 1D transposed convolution with output_padding (Oobleck upsampling)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        *,
        stride: int = 1,
        padding: int = 0,
        output_padding: int = 0,
        bias: bool = True,
        weight_norm: bool = False,
    ):
        super().__init__()
        self._weight_norm = weight_norm
        if weight_norm:
            self.weight_g = nn.Parameter((in_channels, 1, 1))
            self.weight_v = nn.Parameter((in_channels, out_channels, kernel_size))
            self.weight = None
        else:
            self.weight = nn.Parameter((in_channels, out_channels, kernel_size))
            self.weight_g = None
            self.weight_v = None
        self.bias = nn.Parameter((out_channels,)) if bias else None
        self._kernel_size = kernel_size
        self._stride = stride
        self._padding = padding
        self._output_padding = output_padding

    def forward(self, op: OpBuilder, x: ir.Value) -> ir.Value:
        weight = (
            _apply_weight_norm(op, self.weight_g, self.weight_v)
            if self._weight_norm
            else self.weight
        )
        return op.ConvTranspose(
            x,
            weight,
            self.bias,
            kernel_shape=[self._kernel_size],
            strides=[self._stride],
            pads=[self._padding, self._padding],
            output_padding=[self._output_padding],
        )


class _OobleckResidualUnit(nn.Module):
    def __init__(self, dimension: int, dilation: int, *, weight_norm: bool = False):
        super().__init__()
        pad = ((7 - 1) * dilation) // 2
        self.snake1 = Snake1d(dimension)
        self.conv1 = _Conv1d(
            dimension,
            dimension,
            kernel_size=7,
            dilation=dilation,
            padding=pad,
            weight_norm=weight_norm,
        )
        self.snake2 = Snake1d(dimension)
        self.conv2 = _Conv1d(dimension, dimension, kernel_size=1, weight_norm=weight_norm)

    def forward(self, op: OpBuilder, x: ir.Value) -> ir.Value:
        y = self.conv1(op, self.snake1(op, x))
        y = self.conv2(op, self.snake2(op, y))
        return op.Add(x, y)


class _OobleckDecoderBlock(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        stride: int,
        output_padding: int,
        *,
        weight_norm: bool = False,
    ):
        super().__init__()
        self.snake1 = Snake1d(input_dim)
        self.conv_t1 = _ConvTranspose1d(
            input_dim,
            output_dim,
            kernel_size=2 * stride,
            stride=stride,
            padding=math.ceil(stride / 2),
            output_padding=output_padding,
            weight_norm=weight_norm,
        )
        self.res_unit1 = _OobleckResidualUnit(output_dim, dilation=1, weight_norm=weight_norm)
        self.res_unit2 = _OobleckResidualUnit(output_dim, dilation=3, weight_norm=weight_norm)
        self.res_unit3 = _OobleckResidualUnit(output_dim, dilation=9, weight_norm=weight_norm)

    def forward(self, op: OpBuilder, x: ir.Value) -> ir.Value:
        x = self.snake1(op, x)
        x = self.conv_t1(op, x)
        x = self.res_unit1(op, x)
        x = self.res_unit2(op, x)
        return self.res_unit3(op, x)


class _Cosmos3AudioDecoder(nn.Module):
    def __init__(self, config: Cosmos3AudioVAEConfig):
        super().__init__()
        wn = config.weight_norm
        strides = list(reversed(config.dec_strides))
        c_mults = [1, *config.dec_c_mults]
        self.conv1 = _Conv1d(
            config.vocoder_input_dim,
            config.dec_dim * c_mults[-1],
            kernel_size=7,
            padding=3,
            weight_norm=wn,
        )
        blocks = []
        for idx, stride in enumerate(strides):
            in_dim = config.dec_dim * c_mults[len(strides) - idx]
            out_dim = config.dec_dim * c_mults[len(strides) - idx - 1]
            blocks.append(
                _OobleckDecoderBlock(
                    input_dim=in_dim,
                    output_dim=out_dim,
                    stride=stride,
                    output_padding=stride % 2,
                    weight_norm=wn,
                )
            )
        self.block = nn.ModuleList(blocks)
        self.snake1 = Snake1d(config.dec_dim)
        self.conv2 = _Conv1d(
            config.dec_dim,
            config.dec_out_channels,
            kernel_size=7,
            padding=3,
            bias=False,
            weight_norm=wn,
        )

    def forward(self, op: OpBuilder, x: ir.Value) -> ir.Value:
        x = self.conv1(op, x)
        for layer in self.block:
            x = layer(op, x)
        x = self.snake1(op, x)
        return self.conv2(op, x)


class _AudioConvNeXtBlock(nn.Module):
    """1D ConvNeXt block used by the Cosmos3 SpecConvNeXt audio encoder."""

    def __init__(self, hidden_dim: int, intermediate_dim: int, *, use_snake: bool = True):
        super().__init__()
        # Matches nn.Sequential(ConstantPad1d((3,3),0), Conv1d(..., kernel_size=7, groups=hidden_dim))
        self.dwconv = nn.Module()
        setattr(
            self.dwconv,
            "1",
            _Conv1d(
                hidden_dim,
                hidden_dim,
                kernel_size=7,
                padding=3,
                groups=hidden_dim,
            ),
        )
        self.norm = LayerNorm(hidden_dim, eps=1e-5, bias=False)
        self.pwconv1 = _Conv1d(hidden_dim, intermediate_dim, kernel_size=1)
        self.act = Snake1d(intermediate_dim) if use_snake else None
        self.pwconv2 = _Conv1d(intermediate_dim, hidden_dim, kernel_size=1)

    def forward(self, op: OpBuilder, x: ir.Value) -> ir.Value:
        residual = x
        x = getattr(self.dwconv, "1")(op, x)
        x = op.Transpose(x, perm=[0, 2, 1])
        x = self.norm(op, x)
        x = op.Transpose(x, perm=[0, 2, 1])
        x = self.pwconv1(op, x)
        x = self.act(op, x) if self.act is not None else op.Gelu(x)
        x = self.pwconv2(op, x)
        return op.Add(residual, x)


class Cosmos3AudioDecoderModel(nn.Module):
    """Standalone 48 kHz Stereo AVAE / Oobleck Audio Decoder.

    Input: ``latents`` of shape ``[batch, vocoder_input_dim, latent_frames]``.
    Output: ``waveform`` of shape ``[batch, dec_out_channels, num_samples]`` clamped to ``[-1, 1]``.
    """

    config_class = Cosmos3AudioVAEConfig
    category = "Audio"

    def __init__(self, config: Cosmos3AudioVAEConfig):
        super().__init__()
        self.config = config
        self.decoder = _Cosmos3AudioDecoder(config)

    def forward(self, op: OpBuilder, latents: ir.Value) -> ir.Value:
        audio = self.decoder(op, latents)
        return op.Clip(audio, op.CastLike(-1.0, audio), op.CastLike(1.0, audio))

    def preprocess_weights(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        source = (
            state_dict if self.config.weight_norm else fold_weight_norm_state_dict(state_dict)
        )
        return {k: v for k, v in source.items() if k.startswith("decoder.")}


__all__ = [
    "Cosmos3AudioDecoderModel",
    "Cosmos3AudioVAEConfig",
    "Snake1d",
    "fold_weight_norm_state_dict",
]
