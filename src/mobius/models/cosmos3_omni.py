# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""NVIDIA Cosmos3-Omni understanding tower ("Reasoner").

Cosmos3-Omni (``nvidia/Cosmos3-Nano`` 16B, ``nvidia/Cosmos3-Super`` 64B and
their Text2Image / Image2Video / Policy-DROID variants) is a unified
world-foundation model that ships a **single** checkpoint containing three
towers:

1. **Reasoner** (understanding tower) — a vision-language decoder that is
   *architecturally identical to Qwen3-VL* (the HuggingFace modeling code is
   literally ``class Cosmos3OmniForConditionalGeneration(Qwen3VLForConditionalGeneration)``).
   Its ``text_config.model_type`` is ``qwen3_vl_text`` and its
   ``vision_config.model_type`` is ``qwen3_vl``.
2. **Generator** — a rectified-flow diffusion transformer
   (``Cosmos3OmniTransformer``) for image/video synthesis.
3. **Sound / Action** towers — cross-modal adapters for audio generation and
   robot-action prediction.

This module exports **only the Reasoner** as an ONNX-deployable
vision-language model, reusing the existing Qwen3-VL 3-model split
(``decoder`` + ``vision_encoder`` + ``embedding``).  The generator, sound and
action parameters that share the unified checkpoint are dropped during weight
preprocessing (mirroring HuggingFace's
``_keys_to_ignore_on_load_unexpected``).

The published checkpoint stores the Reasoner weights under NVIDIA's native
(diffusers-style) parameter names rather than the HuggingFace Qwen3-VL names.
:meth:`Cosmos3OmniReasonerModel.preprocess_weights` translates the native
names into the HuggingFace Qwen3-VL layout and then defers to the base
Qwen3-VL routing logic.
"""

from __future__ import annotations

import dataclasses
import math
import re

import onnx_ir as ir
import torch
from onnxscript import OpBuilder, nn

from mobius.components import Linear, RMSNorm, SiLU
from mobius.components._diffusion import TimestepEmbedding
from mobius.models.qwen_vl import Qwen3VL3ModelCausalLMModel

# --- Unified-checkpoint keys that belong to the Generator / Sound / Action
#     towers (NOT the Reasoner).  Dropped when exporting the understanding
#     tower.  Mirrors transformers'
#     ``_COSMOS3_DROPPED_UNIFIED_CHECKPOINT_KEYS``.
_DROPPED_UNIFIED_KEY_PATTERNS = [
    # Generator (image/video diffusion) MoT expert branch + joint attention
    r"\.add_q_proj\.",
    r"\.add_k_proj\.",
    r"\.add_v_proj\.",
    r"\.to_add_out\.",
    r"\.norm_added_q\.",
    r"\.norm_added_k\.",
    r"moe_gen",
    r"^proj_out\.",
    r"^proj_in\.",
    r"^time_embedder\.",
    # Sound tower
    r"^audio_proj_out\.",
    r"^audio_proj_in\.",
    r"^audio_modality_embed$",
    # Action tower
    r"^action_proj_out\.",
    r"^action_proj_in\.",
    r"^action_modality_embed$",
]

_DROPPED_UNIFIED_KEY_RE = re.compile("|".join(_DROPPED_UNIFIED_KEY_PATTERNS))

# --- Reasoner self-attention: native (diffusers-style) -> HuggingFace Qwen3-VL
# NOTE: order matters — the loop below applies the first matching rename and
# stops, so the more specific ``to_out.0.`` (diffusers wraps the output
# projection in an ``nn.Sequential`` [Linear, Dropout]) must precede the plain
# ``to_out.`` entry.  Both collapse to the single HF ``o_proj`` Linear.
_TEXT_ATTN_RENAMES = {
    ".self_attn.to_out.0.": ".self_attn.o_proj.",
    ".self_attn.to_q.": ".self_attn.q_proj.",
    ".self_attn.to_k.": ".self_attn.k_proj.",
    ".self_attn.to_v.": ".self_attn.v_proj.",
    ".self_attn.to_out.": ".self_attn.o_proj.",
    ".self_attn.norm_q.": ".self_attn.q_norm.",
    ".self_attn.norm_k.": ".self_attn.k_norm.",
}

# --- Vision-tower top-level keys in the native checkpoint.  These are exactly
#     the Qwen3-VL vision submodule names *without* the ``model.visual.``
#     prefix that HuggingFace uses.
_VISION_TOP_LEVEL_PREFIXES = (
    "blocks.",
    "patch_embed.",
    "pos_embed",
    "merger.",
    "deepstack_merger_list.",
)


class Cosmos3OmniReasonerModel(Qwen3VL3ModelCausalLMModel):
    """Cosmos3-Omni understanding tower (Qwen3-VL 3-model split).

    Identical graph to :class:`Qwen3VL3ModelCausalLMModel`; only weight
    preprocessing differs because the unified Cosmos3 checkpoint uses NVIDIA's
    native parameter names and carries the extra Generator / Sound / Action
    towers.

    .. note::
       **DeepStack is preserved.** The Qwen3-VL 3-model split packs the
       intermediate maps (from ``deepstack_visual_indexes`` — ``[8, 16, 24]``
       for Cosmos3) into ``image_features``. The embedding model scatters and
       flattens them into ORT GenAI's rank-3 ``per_layer_inputs`` contract,
       and the decoder restores and injects one map into each of its first
       ``D`` layers — matching HuggingFace's per-layer injection. The 18
       ``deepstack_merger_list.*`` weights are therefore exported and routed
       to ``vision_encoder``.
    """

    default_task: str = "qwen-vl"
    category: str = "Multimodal"

    def preprocess_weights(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """Translate the native Cosmos3 checkpoint to the Qwen3-VL layout.

        Steps:

        1. Drop Generator / Sound / Action tower parameters.
        2. Reasoner text tower -> ``model.language_model.*`` with
           ``to_{q,k,v,out}`` -> ``{q,k,v,o}_proj`` and
           ``norm_{q,k}`` -> ``{q,k}_norm``.
        3. Vision tower -> ``model.visual.*`` (names otherwise unchanged).

        The translated HuggingFace-style dict is then handed to the base
        Qwen3-VL routing (which prefixes each sub-model initializer with
        ``decoder.`` / ``vision_encoder.`` / ``embedding.`` and handles the
        ``mlp.linear_fc1/fc2`` -> ``up_proj/down_proj`` vision rename).
        """
        hf_style: dict[str, torch.Tensor] = {}
        for key, value in state_dict.items():
            # 1. Drop the non-Reasoner towers.
            if _DROPPED_UNIFIED_KEY_RE.search(key):
                continue

            # 2. Vision tower: prepend the HF ``model.visual.`` prefix.
            if key.startswith(_VISION_TOP_LEVEL_PREFIXES):
                hf_style[f"model.visual.{key}"] = value
                continue

            # 3. Text (Reasoner) tower.
            renamed = key
            for src, dst in _TEXT_ATTN_RENAMES.items():
                if src in renamed:
                    renamed = renamed.replace(src, dst)
                    break
            hf_style[f"model.language_model.{renamed}"] = value

        return super().preprocess_weights(hf_style)


# ---------------------------------------------------------------------------
# Omnimodal Mixture-of-Transformers (MoT) Generator:
#   - Cosmos3MoTContextPrefillModel: runs the causal understanding pathway ONCE
#     per prompt, outputting per-layer post-RoPE (k_und, v_und) KV cache.
#   - Cosmos3MoTDenoiserModel: runs ONLY the generation pathway per denoising
#     step, cross-attending q_gen against concat(k_und, k_gen) / concat(v_und, v_gen),
#     supporting vision + optional sound + optional action tokens dynamically.
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class Cosmos3OmniConfig:
    """Configuration for ``Cosmos3OmniTransformer`` (MoT understanding + generation)."""

    hidden_size: int = 4096
    intermediate_size: int = 12288
    num_hidden_layers: int = 36
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    vocab_size: int = 151936
    rms_norm_eps: float = 1e-6
    rope_theta: float = 5000000.0
    rope_axes_dim: tuple[int, int, int] = (24, 20, 20)
    hidden_act: str = "silu"
    attention_bias: bool = False
    qk_norm_for_text: bool = True
    use_und_k_norm_for_gen: bool = False
    patch_latent_dim: int = 192
    latent_channel: int = 48
    latent_patch_size: int = 2
    timestep_scale: float = 0.001
    sound_gen: bool = True
    sound_dim: int = 64
    action_gen: bool = True
    action_dim: int = 64
    num_embodiment_domains: int = 32
    dtype: ir.DataType = ir.DataType.FLOAT

    @classmethod
    def from_diffusers(cls, config: dict) -> Cosmos3OmniConfig:
        if hasattr(config, "to_dict"):
            config = dict(config.items())
        rope_axes = config.get("rope_axes_dim")
        if rope_axes is None:
            rope_scaling = config.get("rope_scaling") or {}
            rope_axes = rope_scaling.get("mrope_section", (24, 20, 20))
        return cls(
            hidden_size=int(config.get("hidden_size", 4096)),
            intermediate_size=int(config.get("intermediate_size", 12288)),
            num_hidden_layers=int(config.get("num_hidden_layers", 36)),
            num_attention_heads=int(config.get("num_attention_heads", 32)),
            num_key_value_heads=int(config.get("num_key_value_heads", 8)),
            head_dim=int(config.get("head_dim", 128)),
            vocab_size=int(config.get("vocab_size", 151936)),
            rms_norm_eps=float(config.get("rms_norm_eps", 1e-6)),
            rope_theta=float(config.get("rope_theta", 5000000.0)),
            rope_axes_dim=tuple(int(x) for x in rope_axes),
            hidden_act=str(config.get("hidden_act", "silu")),
            attention_bias=bool(config.get("attention_bias", False)),
            qk_norm_for_text=bool(config.get("qk_norm_for_text", True)),
            use_und_k_norm_for_gen=bool(config.get("use_und_k_norm_for_gen", False)),
            patch_latent_dim=int(config.get("patch_latent_dim", 192)),
            latent_channel=int(config.get("latent_channel", 48)),
            latent_patch_size=int(config.get("latent_patch_size", 2)),
            timestep_scale=float(config.get("timestep_scale", 0.001)),
            sound_gen=bool(config.get("sound_gen", False)),
            sound_dim=int(config.get("sound_dim") or 64),
            action_gen=bool(config.get("action_gen", False)),
            action_dim=int(config.get("action_dim") or 64),
            num_embodiment_domains=int(config.get("num_embodiment_domains", 32)),
        )


def _interleaved_mrope_cos_sin(
    op: OpBuilder,
    position_ids: ir.Value,
    *,
    head_dim: int,
    rope_theta: float,
    rope_axes_dim: tuple[int, int, int],
    like: ir.Value,
) -> tuple[ir.Value, ir.Value]:
    """Compute interleaved 3D mRoPE ``(cos, sin)`` of shape ``[seq, 1, head_dim]``.

    Matches ``Cosmos3VLTextRotaryEmbedding``: computes freqs in float32 to avoid
    bf16 integer collapse past 256, interleaves ``[T, H, W, ...]`` according to
    ``rope_axes_dim``, duplicates to ``head_dim``, then casts to ``like`` dtype.
    """
    half = head_dim // 2
    inv_freq_vals = [1.0 / (rope_theta ** (2.0 * i / head_dim)) for i in range(half)]
    inv_freq = op.Constant(value_floats=inv_freq_vals)  # [half]
    # Build gather index table mapping each slot in 0..half to (axis * half + slot)
    # in the flattened [3, seq, half] -> [seq, 3 * half] layout.
    axis_for_slot = [0] * half
    for axis, offset in ((1, 1), (2, 2)):
        length = min(rope_axes_dim[axis] * 3, half)
        for idx in range(offset, length, 3):
            axis_for_slot[idx] = axis
    gather_indices = [axis_for_slot[i] * half + i for i in range(half)]

    pos_f32 = op.Cast(position_ids, to=ir.DataType.FLOAT)  # [3, seq]
    # [3, seq, 1] * [1, 1, half] -> [3, seq, half]
    freqs = op.Mul(
        op.Unsqueeze(pos_f32, [2]),
        op.Reshape(inv_freq, op.Constant(value_ints=[1, 1, half])),
    )
    # Transpose to [seq, 3, half] -> reshape [seq, 3 * half] -> Gather along axis=1
    freqs_s = op.Transpose(freqs, perm=[1, 0, 2])
    seq_dim = op.Shape(freqs_s, start=0, end=1)
    freqs_flat = op.Reshape(
        freqs_s,
        op.Concat(seq_dim, op.Constant(value_ints=[3 * half]), axis=0),
    )
    interleaved = op.Gather(
        freqs_flat,
        op.Constant(value_ints=gather_indices),
        axis=1,
    )  # [seq, half]
    emb = op.Concat(interleaved, interleaved, axis=-1)  # [seq, head_dim]
    cos = op.CastLike(op.Unsqueeze(op.Cos(emb), [1]), like)  # [seq, 1, head_dim]
    sin = op.CastLike(op.Unsqueeze(op.Sin(emb), [1]), like)  # [seq, 1, head_dim]
    return cos, sin


def _apply_rotary_half(
    op: OpBuilder, x: ir.Value, cos: ir.Value, sin: ir.Value, head_dim: int
) -> ir.Value:
    """Apply rotary embedding ``x * cos + rotate_half(x) * sin`` on ``[seq, heads, head_dim]``."""
    half = head_dim // 2
    axis = op.Constant(value_ints=[-1])
    x1 = op.Slice(x, op.Constant(value_ints=[0]), op.Constant(value_ints=[half]), axis)
    x2 = op.Slice(x, op.Constant(value_ints=[half]), op.Constant(value_ints=[head_dim]), axis)
    rot = op.Concat(op.Neg(x2), x1, axis=-1)
    return op.Add(op.Mul(x, cos), op.Mul(rot, sin))


def _sinusoidal_timesteps(
    op: OpBuilder,
    timesteps: ir.Value,
    *,
    num_channels: int = 256,
    timestep_scale: float = 0.001,
) -> ir.Value:
    """Diffusers ``Timesteps(num_channels=256, flip_sin_to_cos=True, downscale_freq_shift=0)``."""
    half = num_channels // 2
    freqs = [math.exp(-math.log(10000.0) * i / half) for i in range(half)]
    t_f32 = op.Mul(
        op.Cast(timesteps, to=ir.DataType.FLOAT),
        op.Constant(value_float=timestep_scale),
    )  # [N]
    args = op.Mul(
        op.Unsqueeze(t_f32, [1]),
        op.Reshape(op.Constant(value_floats=freqs), op.Constant(value_ints=[1, half])),
    )  # [N, half]
    return op.Concat(op.Cos(args), op.Sin(args), axis=-1)  # [N, 256]


class _Cosmos3MLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, hidden_act: str = "silu"):
        super().__init__()
        self._hidden_act = hidden_act
        if hidden_act == "silu":
            self.gate_proj = Linear(hidden_size, intermediate_size, bias=False)
        else:
            self.gate_proj = None
        self.up_proj = Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = Linear(intermediate_size, hidden_size, bias=False)
        self._silu = SiLU() if hidden_act == "silu" else None

    def forward(self, op: OpBuilder, x: ir.Value) -> ir.Value:
        if self._hidden_act == "relu2":
            h = op.Relu(self.up_proj(op, x))
            return self.down_proj(op, op.Mul(h, h))
        assert self.gate_proj is not None and self._silu is not None
        return self.down_proj(
            op, op.Mul(self._silu(op, self.gate_proj(op, x)), self.up_proj(op, x))
        )


class _Embedding(nn.Module):
    """Named embedding table matching ``nn.Embedding`` weight path (``*.weight``)."""

    def __init__(self, num_embeddings: int, embedding_dim: int):
        super().__init__()
        self.weight = nn.Parameter((num_embeddings, embedding_dim))

    def forward(self, op: OpBuilder, indices: ir.Value) -> ir.Value:
        return op.Gather(self.weight, indices, axis=0)


class DomainAwareLinear(nn.Module):
    """Per-embodiment linear projection matching Cosmos3 ``DomainAwareLinear``."""

    def __init__(self, input_size: int, output_size: int, num_domains: int):
        super().__init__()
        self._input_size = input_size
        self._output_size = output_size
        self.fc = _Embedding(num_domains, output_size * input_size)
        self.bias = _Embedding(num_domains, output_size)

    def forward(self, op: OpBuilder, x: ir.Value, domain_ids: ir.Value) -> ir.Value:
        # x: [N, input_size], domain_ids: [N] int64 -> [N, output_size]
        n = op.Shape(domain_ids, start=0, end=1)
        w = self.fc(op, domain_ids)  # [N, in*out]
        w = op.Reshape(
            w,
            op.Concat(
                n,
                op.Constant(value_ints=[self._input_size, self._output_size]),
                axis=0,
            ),
        )
        b = self.bias(op, domain_ids)  # [N, out]
        proj = op.Squeeze(op.MatMul(op.Unsqueeze(x, [1]), w), [1])
        return op.Add(proj, b)


class _MoTUnderstandingSelfAttn(nn.Module):
    def __init__(self, config: Cosmos3OmniConfig):
        super().__init__()
        self._num_heads = config.num_attention_heads
        self._num_kv_heads = config.num_key_value_heads
        self._head_dim = config.head_dim
        self._qk_norm = config.qk_norm_for_text
        self.to_q = Linear(
            config.hidden_size,
            config.num_attention_heads * config.head_dim,
            bias=config.attention_bias,
        )
        self.to_k = Linear(
            config.hidden_size,
            config.num_key_value_heads * config.head_dim,
            bias=config.attention_bias,
        )
        self.to_v = Linear(
            config.hidden_size,
            config.num_key_value_heads * config.head_dim,
            bias=config.attention_bias,
        )
        self.to_out = Linear(
            config.num_attention_heads * config.head_dim,
            config.hidden_size,
            bias=config.attention_bias,
        )
        if config.qk_norm_for_text:
            self.norm_q = RMSNorm(config.head_dim, eps=config.rms_norm_eps)
            self.norm_k = RMSNorm(config.head_dim, eps=config.rms_norm_eps)
        else:
            self.norm_q = None
            self.norm_k = None
        if config.use_und_k_norm_for_gen and not config.qk_norm_for_text:
            self.k_norm_und_for_gen = RMSNorm(config.head_dim, eps=config.rms_norm_eps)
        else:
            self.k_norm_und_for_gen = None

    def forward(
        self,
        op: OpBuilder,
        h: ir.Value,
        cos_und: ir.Value,
        sin_und: ir.Value,
    ) -> tuple[ir.Value, ir.Value, ir.Value]:
        seq = op.Shape(h, start=0, end=1)
        q = op.Reshape(
            self.to_q(op, h),
            op.Concat(seq, op.Constant(value_ints=[self._num_heads, self._head_dim]), axis=0),
        )
        k = op.Reshape(
            self.to_k(op, h),
            op.Concat(
                seq, op.Constant(value_ints=[self._num_kv_heads, self._head_dim]), axis=0
            ),
        )
        v = op.Reshape(
            self.to_v(op, h),
            op.Concat(
                seq, op.Constant(value_ints=[self._num_kv_heads, self._head_dim]), axis=0
            ),
        )
        if self._qk_norm and self.norm_q is not None and self.norm_k is not None:
            q = self.norm_q(op, q)
            k = self.norm_k(op, k)
        k_for_gen = (
            self.k_norm_und_for_gen(op, k) if self.k_norm_und_for_gen is not None else k
        )
        q = _apply_rotary_half(op, q, cos_und, sin_und, self._head_dim)
        k_und = _apply_rotary_half(op, k, cos_und, sin_und, self._head_dim)
        k_gen = (
            _apply_rotary_half(op, k_for_gen, cos_und, sin_und, self._head_dim)
            if self.k_norm_und_for_gen is not None
            else k_und
        )

        q_4d = op.Unsqueeze(op.Transpose(q, perm=[1, 0, 2]), [0])
        k_und_4d = op.Unsqueeze(op.Transpose(k_und, perm=[1, 0, 2]), [0])
        k_gen_4d = (
            op.Unsqueeze(op.Transpose(k_gen, perm=[1, 0, 2]), [0])
            if self.k_norm_und_for_gen is not None
            else k_und_4d
        )
        v_4d = op.Unsqueeze(op.Transpose(v, perm=[1, 0, 2]), [0])
        attn = op.Attention(
            q_4d,
            k_und_4d,
            v_4d,
            is_causal=1,
            scale=self._head_dim**-0.5,
        )
        attn = op.Transpose(op.Squeeze(attn, [0]), perm=[1, 0, 2])
        attn = op.Reshape(
            attn,
            op.Concat(seq, op.Constant(value_ints=[self._num_heads * self._head_dim]), axis=0),
        )
        return self.to_out(op, attn), k_gen_4d, v_4d


class _MoTUnderstandingLayer(nn.Module):
    """Understanding pathway slice of ``Cosmos3VLTextMoTDecoderLayer``."""

    def __init__(self, config: Cosmos3OmniConfig):
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = _MoTUnderstandingSelfAttn(config)
        self.mlp = _Cosmos3MLP(
            config.hidden_size, config.intermediate_size, hidden_act=config.hidden_act
        )

    def forward(
        self,
        op: OpBuilder,
        und_seq: ir.Value,
        cos_und: ir.Value,
        sin_und: ir.Value,
    ) -> tuple[ir.Value, ir.Value, ir.Value]:
        h = self.input_layernorm(op, und_seq)
        attn_out, k_4d, v_4d = self.self_attn(op, h, cos_und, sin_und)
        und_seq = op.Add(und_seq, attn_out)
        und_seq = op.Add(und_seq, self.mlp(op, self.post_attention_layernorm(op, und_seq)))
        return und_seq, k_4d, v_4d


class _MoTGenerationSelfAttn(nn.Module):
    def __init__(self, config: Cosmos3OmniConfig):
        super().__init__()
        self._num_heads = config.num_attention_heads
        self._num_kv_heads = config.num_key_value_heads
        self._head_dim = config.head_dim
        self.add_q_proj = Linear(
            config.hidden_size,
            config.num_attention_heads * config.head_dim,
            bias=config.attention_bias,
        )
        self.add_k_proj = Linear(
            config.hidden_size,
            config.num_key_value_heads * config.head_dim,
            bias=config.attention_bias,
        )
        self.add_v_proj = Linear(
            config.hidden_size,
            config.num_key_value_heads * config.head_dim,
            bias=config.attention_bias,
        )
        self.to_add_out = Linear(
            config.num_attention_heads * config.head_dim,
            config.hidden_size,
            bias=config.attention_bias,
        )
        self.norm_added_q = RMSNorm(config.head_dim, eps=config.rms_norm_eps)
        self.norm_added_k = RMSNorm(config.head_dim, eps=config.rms_norm_eps)

    def forward(
        self,
        op: OpBuilder,
        h: ir.Value,
        cos_gen: ir.Value,
        sin_gen: ir.Value,
        und_k: ir.Value,
        und_v: ir.Value,
    ) -> ir.Value:
        seq = op.Shape(h, start=0, end=1)
        q = op.Reshape(
            self.add_q_proj(op, h),
            op.Concat(seq, op.Constant(value_ints=[self._num_heads, self._head_dim]), axis=0),
        )
        k = op.Reshape(
            self.add_k_proj(op, h),
            op.Concat(
                seq, op.Constant(value_ints=[self._num_kv_heads, self._head_dim]), axis=0
            ),
        )
        v = op.Reshape(
            self.add_v_proj(op, h),
            op.Concat(
                seq, op.Constant(value_ints=[self._num_kv_heads, self._head_dim]), axis=0
            ),
        )
        q = _apply_rotary_half(op, self.norm_added_q(op, q), cos_gen, sin_gen, self._head_dim)
        k = _apply_rotary_half(op, self.norm_added_k(op, k), cos_gen, sin_gen, self._head_dim)

        q_4d = op.Unsqueeze(op.Transpose(q, perm=[1, 0, 2]), [0])
        k_4d = op.Unsqueeze(op.Transpose(k, perm=[1, 0, 2]), [0])
        v_4d = op.Unsqueeze(op.Transpose(v, perm=[1, 0, 2]), [0])
        all_k = op.Concat(und_k, k_4d, axis=2)
        all_v = op.Concat(und_v, v_4d, axis=2)

        # Full bidirectional cross+self attention (hits Drift Metal FlashAttention fast path!)
        attn = op.Attention(
            q_4d,
            all_k,
            all_v,
            is_causal=0,
            scale=self._head_dim**-0.5,
        )
        attn = op.Transpose(op.Squeeze(attn, [0]), perm=[1, 0, 2])
        attn = op.Reshape(
            attn,
            op.Concat(seq, op.Constant(value_ints=[self._num_heads * self._head_dim]), axis=0),
        )
        return self.to_add_out(op, attn)


class _MoTGenerationLayer(nn.Module):
    """Generation pathway slice of ``Cosmos3VLTextMoTDecoderLayer``."""

    def __init__(self, config: Cosmos3OmniConfig):
        super().__init__()
        self.input_layernorm_moe_gen = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm_moe_gen = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.self_attn = _MoTGenerationSelfAttn(config)
        self.mlp_moe_gen = _Cosmos3MLP(
            config.hidden_size, config.intermediate_size, hidden_act=config.hidden_act
        )

    def forward(
        self,
        op: OpBuilder,
        gen_seq: ir.Value,
        cos_gen: ir.Value,
        sin_gen: ir.Value,
        und_k: ir.Value,
        und_v: ir.Value,
    ) -> ir.Value:
        h = self.input_layernorm_moe_gen(op, gen_seq)
        gen_seq = op.Add(gen_seq, self.self_attn(op, h, cos_gen, sin_gen, und_k, und_v))
        gen_seq = op.Add(
            gen_seq, self.mlp_moe_gen(op, self.post_attention_layernorm_moe_gen(op, gen_seq))
        )
        return gen_seq


class Cosmos3MoTContextPrefillModel(nn.Module):
    """Prompt-once understanding KV prefill for Cosmos3 / MoT diffusion models.

    Because the understanding pathway is strictly causal and never attends to
    generation tokens, running this graph ONCE per prompt (cond + optional
    uncond) eliminates 35x redundant 8B LLM prefills inside the diffusion loop.
    """

    config_class = Cosmos3OmniConfig
    category = "Multimodal"

    def __init__(self, config: Cosmos3OmniConfig):
        super().__init__()
        self.config = config
        self.embed_tokens = _Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [_MoTUnderstandingLayer(config) for _ in range(config.num_hidden_layers)]
        )

    def forward(
        self, op: OpBuilder, input_ids: ir.Value, und_position_ids: ir.Value
    ) -> tuple[ir.Value, ...]:
        und_seq = self.embed_tokens(op, input_ids)
        cos_und, sin_und = _interleaved_mrope_cos_sin(
            op,
            und_position_ids,
            head_dim=self.config.head_dim,
            rope_theta=self.config.rope_theta,
            rope_axes_dim=self.config.rope_axes_dim,
            like=und_seq,
        )
        kv_outputs: list[ir.Value] = []
        for layer in self.layers:
            und_seq, k_4d, v_4d = layer(op, und_seq, cos_und, sin_und)
            kv_outputs.extend([k_4d, v_4d])
        return tuple(kv_outputs)

    def preprocess_weights(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        for key, value in state_dict.items():
            renamed = key.replace(".self_attn.to_out.0.", ".self_attn.to_out.")
            if renamed == "embed_tokens.weight" or (
                renamed.startswith("layers.")
                and "moe_gen" not in renamed
                and ".add_" not in renamed
                and ".to_add_out." not in renamed
                and ".norm_added_" not in renamed
            ):
                out[renamed] = value
        return out


class Cosmos3MoTDenoiserModel(nn.Module):
    """Per-step MoT generation denoiser consuming cached understanding KV.

    Dynamically supports ALL modality combinations in one graph with zero wasted
    compute on absent modalities:
    - Vision only (`num_sound == 0`, `num_action == 0`): T2I, T2V, I2V, V2V
    - Vision + Sound (`num_sound > 0`): synchronized 48 kHz audio + video
    - Vision + Action (`num_action > 0`): Policy, Forward/Inverse Dynamics
    - Vision + Sound + Action: full omnimodal rollout
    """

    config_class = Cosmos3OmniConfig
    category = "Diffusion"

    def __init__(self, config: Cosmos3OmniConfig):
        super().__init__()
        self.config = config
        self.proj_in = Linear(config.patch_latent_dim, config.hidden_size, bias=True)
        self.proj_out = Linear(config.hidden_size, config.patch_latent_dim, bias=True)
        self.time_embedder = TimestepEmbedding(256, config.hidden_size)
        if config.sound_gen:
            self.audio_proj_in = Linear(config.sound_dim, config.hidden_size, bias=True)
            self.audio_proj_out = Linear(config.hidden_size, config.sound_dim, bias=True)
            self.audio_modality_embed = nn.Parameter((config.hidden_size,))
        else:
            self.audio_proj_in = None
            self.audio_proj_out = None
            self.audio_modality_embed = None
        if config.action_gen:
            self.action_proj_in = DomainAwareLinear(
                config.action_dim, config.hidden_size, config.num_embodiment_domains
            )
            self.action_proj_out = DomainAwareLinear(
                config.hidden_size, config.action_dim, config.num_embodiment_domains
            )
            self.action_modality_embed = nn.Parameter((config.hidden_size,))
        else:
            self.action_proj_in = None
            self.action_proj_out = None
            self.action_modality_embed = None
        self.layers = nn.ModuleList(
            [_MoTGenerationLayer(config) for _ in range(config.num_hidden_layers)]
        )
        self.norm_moe_gen = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def _embed_timesteps(
        self, op: OpBuilder, timesteps: ir.Value, noisy_mask: ir.Value, like: ir.Value
    ) -> ir.Value:
        sinus = _sinusoidal_timesteps(
            op, timesteps, num_channels=256, timestep_scale=self.config.timestep_scale
        )
        t_emb = op.CastLike(self.time_embedder(op, op.CastLike(sinus, like)), like)
        return op.Mul(t_emb, op.CastLike(noisy_mask, like))

    def forward(
        self,
        op: OpBuilder,
        vision_patches: ir.Value,
        vision_timesteps: ir.Value,
        vision_noisy_mask: ir.Value,
        gen_position_ids: ir.Value,
        *extra_inputs: ir.Value,
    ) -> tuple[ir.Value, ...]:
        cursor = 0
        sound_tokens = sound_timesteps = sound_noisy_mask = None
        if self.config.sound_gen:
            sound_tokens = extra_inputs[cursor]
            sound_timesteps = extra_inputs[cursor + 1]
            sound_noisy_mask = extra_inputs[cursor + 2]
            cursor += 3
        action_tokens = action_timesteps = action_noisy_mask = action_domain_ids = None
        if self.config.action_gen:
            action_tokens = extra_inputs[cursor]
            action_timesteps = extra_inputs[cursor + 1]
            action_noisy_mask = extra_inputs[cursor + 2]
            action_domain_ids = extra_inputs[cursor + 3]
            cursor += 4
        kv_pairs = extra_inputs[cursor:]

        # 1. Embed active generation modalities and concatenate along sequence axis 0.
        v_tok = self.proj_in(op, vision_patches)
        v_tok = op.Add(
            v_tok, self._embed_timesteps(op, vision_timesteps, vision_noisy_mask, v_tok)
        )
        segments = [v_tok]
        n_v = op.Shape(v_tok, start=0, end=1)

        n_s = op.Constant(value_ints=[0])
        if self.config.sound_gen:
            assert (
                self.audio_proj_in is not None
                and self.audio_modality_embed is not None
                and sound_tokens is not None
                and sound_timesteps is not None
                and sound_noisy_mask is not None
            )
            s_tok = op.Add(self.audio_proj_in(op, sound_tokens), self.audio_modality_embed)
            s_tok = op.Add(
                s_tok, self._embed_timesteps(op, sound_timesteps, sound_noisy_mask, s_tok)
            )
            n_s = op.Shape(s_tok, start=0, end=1)
            segments.append(s_tok)

        if self.config.action_gen:
            assert (
                self.action_proj_in is not None
                and self.action_modality_embed is not None
                and action_tokens is not None
                and action_timesteps is not None
                and action_noisy_mask is not None
                and action_domain_ids is not None
            )
            a_tok = op.Add(
                self.action_proj_in(op, action_tokens, action_domain_ids),
                self.action_modality_embed,
            )
            a_tok = op.Add(
                a_tok, self._embed_timesteps(op, action_timesteps, action_noisy_mask, a_tok)
            )
            segments.append(a_tok)

        gen_seq = segments[0] if len(segments) == 1 else op.Concat(*segments, axis=0)

        # 2. Compute generation 3D mRoPE once and run all MoT generation layers.
        cos_gen, sin_gen = _interleaved_mrope_cos_sin(
            op,
            gen_position_ids,
            head_dim=self.config.head_dim,
            rope_theta=self.config.rope_theta,
            rope_axes_dim=self.config.rope_axes_dim,
            like=gen_seq,
        )
        for idx, layer in enumerate(self.layers):
            und_k = kv_pairs[2 * idx]
            und_v = kv_pairs[2 * idx + 1]
            gen_seq = layer(op, gen_seq, cos_gen, sin_gen, und_k, und_v)

        gen_out = self.norm_moe_gen(op, gen_seq)

        # 3. Slice per-modality segments and project back to latent/action space.
        zero = op.Constant(value_ints=[0])
        v_out = self.proj_out(op, op.Slice(gen_out, zero, n_v, zero))
        outputs: list[ir.Value] = [v_out]

        offset = n_v
        if self.config.sound_gen:
            assert self.audio_proj_out is not None
            end_s = op.Add(offset, n_s)
            s_out = self.audio_proj_out(op, op.Slice(gen_out, offset, end_s, zero))
            outputs.append(s_out)
            offset = end_s

        if self.config.action_gen:
            assert self.action_proj_out is not None and action_domain_ids is not None
            total = op.Shape(gen_out, start=0, end=1)
            a_slice = op.Slice(gen_out, offset, total, zero)
            a_out = self.action_proj_out(op, a_slice, action_domain_ids)
            outputs.append(a_out)

        return tuple(outputs)

    def preprocess_weights(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        gen_prefixes = (
            "proj_in.",
            "proj_out.",
            "time_embedder.",
            "audio_proj_in.",
            "audio_proj_out.",
            "audio_modality_embed",
            "action_proj_in.",
            "action_proj_out.",
            "action_modality_embed",
            "norm_moe_gen.",
        )
        return {
            key: value
            for key, value in state_dict.items()
            if key.startswith(gen_prefixes)
            or (
                key.startswith("layers.")
                and (
                    "moe_gen" in key
                    or ".add_" in key
                    or ".to_add_out." in key
                    or ".norm_added_" in key
                )
            )
        }


class Cosmos3EmbedTokensModel(nn.Module):
    """Zero-copy BF16 token embedding lookup.

    Shares ``embed_tokens.weight`` from ``transformer/*.safetensors`` without
    uploading the 1.24 GB vocab table to GPU.
    """

    config_class = Cosmos3OmniConfig
    category = "Multimodal"

    def __init__(self, config: Cosmos3OmniConfig):
        super().__init__()
        self.config = config
        self.embed_tokens = _Embedding(config.vocab_size, config.hidden_size)

    def forward(self, op: OpBuilder, input_ids: ir.Value) -> ir.Value:
        ids_1d = op.Reshape(input_ids, op.Constant(value_ints=[-1]))
        return self.embed_tokens(op, ids_1d)

    def preprocess_weights(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        return {k: v for k, v in state_dict.items() if k == "embed_tokens.weight"}


class _MoTReasonerSelfAttn(nn.Module):
    """Fixed-capacity FP16 in-place KV causal self-attention.

    Uses exact ``layers.i.self_attn.*`` parameter names.
    """

    def __init__(self, config: Cosmos3OmniConfig):
        super().__init__()
        self._num_heads = config.num_attention_heads
        self._num_kv_heads = config.num_key_value_heads
        self._head_dim = config.head_dim
        self._dtype = config.dtype
        self.to_q = Linear(
            config.hidden_size, self._num_heads * self._head_dim, bias=config.attention_bias
        )
        self.to_k = Linear(
            config.hidden_size, self._num_kv_heads * self._head_dim, bias=config.attention_bias
        )
        self.to_v = Linear(
            config.hidden_size, self._num_kv_heads * self._head_dim, bias=config.attention_bias
        )
        self.to_out = Linear(
            self._num_heads * self._head_dim, config.hidden_size, bias=config.attention_bias
        )
        self.norm_q = (
            RMSNorm(self._head_dim, eps=config.rms_norm_eps)
            if config.qk_norm_for_text
            else None
        )
        self.norm_k = (
            RMSNorm(self._head_dim, eps=config.rms_norm_eps)
            if config.qk_norm_for_text
            else None
        )

    def forward(
        self,
        op: OpBuilder,
        h: ir.Value,
        cos_und: ir.Value,
        sin_und: ir.Value,
        past_k: ir.Value,
        past_v: ir.Value,
        write_indices: ir.Value,
        attn_mask: ir.Value,
    ) -> tuple[ir.Value, ir.Value, ir.Value]:
        q = op.Reshape(
            self.to_q(op, h),
            op.Constant(value_ints=[-1, self._num_heads, self._head_dim]),
        )
        k = op.Reshape(
            self.to_k(op, h),
            op.Constant(value_ints=[-1, self._num_kv_heads, self._head_dim]),
        )
        v = op.Reshape(
            self.to_v(op, h),
            op.Constant(value_ints=[-1, self._num_kv_heads, self._head_dim]),
        )
        if self.norm_q is not None:
            q = self.norm_q(op, q)
        if self.norm_k is not None:
            k = self.norm_k(op, k)
        q = _apply_rotary_half(op, q, cos_und, sin_und, self._head_dim)
        k = _apply_rotary_half(op, k, cos_und, sin_und, self._head_dim)
        q_4d = op.Unsqueeze(op.Transpose(q, perm=[1, 0, 2]), [0])
        k_4d = op.Unsqueeze(op.Transpose(k, perm=[1, 0, 2]), [0])
        v_4d = op.Unsqueeze(op.Transpose(v, perm=[1, 0, 2]), [0])
        k_f16 = op.Cast(k_4d, to=int(ir.DataType.FLOAT16))
        v_f16 = op.Cast(v_4d, to=int(ir.DataType.FLOAT16))
        present_k = op.TensorScatter(past_k, k_f16, write_indices, axis=2)
        present_v = op.TensorScatter(past_v, v_f16, write_indices, axis=2)
        attn = op.Attention(
            q_4d,
            op.Cast(present_k, to=int(self._dtype)),
            op.Cast(present_v, to=int(self._dtype)),
            attn_mask,
            is_causal=0,
            scale=self._head_dim**-0.5,
        )
        attn = op.Transpose(op.Squeeze(attn, [0]), perm=[1, 0, 2])
        attn = op.Reshape(
            attn,
            op.Constant(value_ints=[-1, self._num_heads * self._head_dim]),
        )
        return self.to_out(op, attn), present_k, present_v


class _MoTReasonerLayer(nn.Module):
    """Fixed-capacity in-place KV causal understanding layer for ``/v1/chat/completions``."""

    def __init__(self, config: Cosmos3OmniConfig):
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = _MoTReasonerSelfAttn(config)
        self.mlp = _Cosmos3MLP(
            config.hidden_size, config.intermediate_size, hidden_act=config.hidden_act
        )

    def forward(
        self,
        op: OpBuilder,
        und_seq: ir.Value,
        cos_und: ir.Value,
        sin_und: ir.Value,
        past_k: ir.Value,
        past_v: ir.Value,
        write_indices: ir.Value,
        attn_mask: ir.Value,
    ) -> tuple[ir.Value, ir.Value, ir.Value]:
        h = self.input_layernorm(op, und_seq)
        attn_out, present_k, present_v = self.self_attn(
            op, h, cos_und, sin_und, past_k, past_v, write_indices, attn_mask
        )
        und_seq = op.Add(und_seq, attn_out)
        und_seq = op.Add(und_seq, self.mlp(op, self.post_attention_layernorm(op, und_seq)))
        return und_seq, present_k, present_v


class Cosmos3MoTReasonerModel(nn.Module):
    """Fixed-capacity FP16 in-place KV autoregressive understanding decoder.

    Shares ``transformer/*.safetensors`` weights (``layers.*`` understanding pathway,
    ``norm``, and ``lm_head``) with zero duplicated external data and 100% whole-graph
    Drift Metal compilation (``TensorScatter`` + ``LessOrEqual`` position mask).
    """

    config_class = Cosmos3OmniConfig
    category = "Multimodal"

    def __init__(self, config: Cosmos3OmniConfig, *, kv_cache_capacity: int = 4096):
        super().__init__()
        self.config = config
        self.kv_cache_capacity = kv_cache_capacity
        self.layers = nn.ModuleList(
            [_MoTReasonerLayer(config) for _ in range(config.num_hidden_layers)]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = Linear(config.hidden_size, config.vocab_size, bias=False)

    def forward(
        self,
        op: OpBuilder,
        inputs_embeds: ir.Value,
        position_ids: ir.Value,
        *past_kv: ir.Value,
    ) -> tuple[ir.Value, ...]:
        """Run fixed-capacity in-place KV forward on embeddings and positions.

        Takes ``inputs_embeds [seq, hidden_size]`` and ``position_ids [1, seq]``.
        Uses ONNX opset-24+ ``TensorScatter`` along axis 2 into FP16 ``past_kv``
        with a ``LessOrEqual`` causal slot mask so Drift Metal compiles the entire
        36-layer graph once and updates KV in place with zero copies.
        Returns ``(logits [1, vocab_size], present_kv.0.k, present_kv.0.v, ...)``.
        """
        und_seq = inputs_embeds

        # 1D text mRoPE (identical to 3D mRoPE when T == H == W == position_ids).
        half = self.config.head_dim // 2
        inv_freq_vals = [
            1.0 / (self.config.rope_theta ** (2.0 * i / self.config.head_dim))
            for i in range(half)
        ]
        pos_1d = op.Squeeze(position_ids, [0])
        pos_f32 = op.Cast(pos_1d, to=int(ir.DataType.FLOAT))
        freqs = op.Mul(
            op.Unsqueeze(pos_f32, [1]),
            op.Reshape(
                op.Constant(value_floats=inv_freq_vals), op.Constant(value_ints=[1, half])
            ),
        )
        emb = op.Concat(freqs, freqs, axis=-1)
        cos_und = op.Unsqueeze(op.Cos(emb), [1])
        sin_und = op.Unsqueeze(op.Sin(emb), [1])
        if self.config.dtype != ir.DataType.FLOAT:
            cos_und = op.Cast(cos_und, to=int(self.config.dtype))
            sin_und = op.Cast(sin_und, to=int(self.config.dtype))

        # Fixed-capacity slot mask + TensorScatter write_indices [1] matching
        # ONNX opset 24+ static KV cache and Drift Metal in-place host aliasing.
        slots = op.Constant(value_ints=list(range(self.kv_cache_capacity)))
        pos_4d = op.Unsqueeze(position_ids, [1, 3])  # [1, 1, seq, 1]
        attn_mask = op.LessOrEqual(slots, pos_4d)  # [1, 1, seq, capacity]
        write_indices = op.Reshape(
            op.Slice(
                position_ids,
                op.Constant(value_ints=[0]),
                op.Constant(value_ints=[1]),
                op.Constant(value_ints=[1]),
            ),
            op.Constant(value_ints=[1]),
        )  # [1] starting cache slot

        present_kv: list[ir.Value] = []
        for idx, layer in enumerate(self.layers):
            und_seq, pk, pv = layer(
                op,
                und_seq,
                cos_und,
                sin_und,
                past_kv[2 * idx],
                past_kv[2 * idx + 1],
                write_indices,
                attn_mask,
            )
            present_kv.extend([pk, pv])

        last_hidden = op.Slice(
            und_seq,
            op.Constant(value_ints=[-1]),
            op.Constant(value_ints=[2**62]),
            op.Constant(value_ints=[0]),
        )
        last_normed = self.norm(op, last_hidden)
        logits_last = self.lm_head(op, last_normed)
        return (logits_last, *present_kv)

    def preprocess_weights(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        for key, value in state_dict.items():
            renamed = key.replace(".self_attn.to_out.0.", ".self_attn.to_out.")
            if renamed in ("norm.weight", "lm_head.weight") or (
                renamed.startswith("layers.")
                and "moe_gen" not in renamed
                and ".add_" not in renamed
                and ".to_add_out." not in renamed
                and ".norm_added_" not in renamed
            ):
                out[renamed] = value
        return out


class Cosmos3OmniTransformerModel(nn.Module):
    """Combined MoT wrapper exposing both ``context_prefill`` and ``denoiser`` sub-modules.

    Used by the Diffusers builder so exporting a ``Cosmos3OmniTransformer``
    produces both required graphs in one ``ModelPackage``.
    """

    config_class = Cosmos3OmniConfig
    category = "Diffusion"

    def __init__(self, config: Cosmos3OmniConfig):
        super().__init__()
        self.config = config
        self.context_prefill = Cosmos3MoTContextPrefillModel(config)
        self.denoiser = Cosmos3MoTDenoiserModel(config)

    def preprocess_weights(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        for k, v in self.context_prefill.preprocess_weights(state_dict).items():
            out[f"context_prefill.{k}"] = v
        for k, v in self.denoiser.preprocess_weights(state_dict).items():
            out[f"denoiser.{k}"] = v
        return out


__all__ = [
    "Cosmos3MoTContextPrefillModel",
    "Cosmos3MoTDenoiserModel",
    "Cosmos3OmniConfig",
    "Cosmos3OmniReasonerModel",
    "Cosmos3OmniTransformerModel",
    "DomainAwareLinear",
]
