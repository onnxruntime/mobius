# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Zero-copy full-checkpoint exporter for omnimodal Cosmos3-Omni checkpoints.

Exports all ONNX graphs (``transformer/{reasoner,context_prefill,denoiser}.onnx``,
``vae/{encoder,decoder}.onnx``, ``sound_tokenizer/audio_decoder.onnx``, and tiny
pure-ONNX workflow orchestration helpers under ``workflow_ops/``) plus a
schema ``v1.27`` ``inference_metadata.yaml`` directly inside a Hugging Face /
Diffusers checkpoint directory.

All large model weights are bound via :func:`bind_safetensors_external_data`
directly to their byte offsets inside the original ``.safetensors`` shards —
**zero new external data files** (``.onnx.data`` or copied ``.safetensors``)
are created.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import onnx_ir as ir
import yaml

from mobius._build_context import build_context
from mobius._execution_providers import ep_registry
from mobius._flags import override_flags
from mobius.integrations._safetensors_external import (
    SafetensorsHeaderIndex,
    bind_safetensors_external_data,
    save_zero_copy_onnx,
)
from mobius.models.cosmos3_audio_vae import Cosmos3AudioDecoderModel, Cosmos3AudioVAEConfig
from mobius.models.cosmos3_omni import (
    Cosmos3EmbedTokensModel,
    Cosmos3MoTContextPrefillModel,
    Cosmos3MoTDenoiserModel,
    Cosmos3MoTReasonerModel,
    Cosmos3OmniConfig,
)
from mobius.models.wan_vae import (
    AutoencoderKLWanDecoderModel,
    AutoencoderKLWanEncoderModel,
    WanVAEConfig,
)
from mobius.tasks._base import _make_graph, _make_model
from mobius.tasks._cosmos3_omni import (
    Cosmos3AudioDecoderTask,
    Cosmos3EmbedTokensTask,
    Cosmos3MoTContextPrefillTask,
    Cosmos3MoTDenoiserTask,
    Cosmos3MoTReasonerTask,
    WanVAETask,
)


def _build_prepare_generation_graph(
    *,
    config: Cosmos3OmniConfig,
    vae_config: WanVAEConfig,
    temporal_margin: int = 1,
    base_fps: float = 24.0,
    sound_latent_fps: float = 25.0,
    flow_shift: float = 1.0,
    num_train_timesteps: float = 1000.0,
    modality: str,
) -> ir.Model:
    """Build a tiny pure-ONNX generation initializer (zero external data).

    Given request prompt IDs, seed, steps, dimensions, and modality controls,
    deterministically initializes seeded Gaussian latents (via Box-Muller),
    3D mRoPE position IDs, noisy masks, flow-matching sigmas, and step-0
    timesteps.
    """
    graph, builder = _make_graph(name=f"prepare_generation_{modality}")
    op = builder.op

    prompt_ids = builder.input(
        "prompt_ids", dtype=ir.DataType.INT64, shape=["batch", "sequence"]
    )
    neg_prompt_ids = builder.input(
        "negative_prompt_ids", dtype=ir.DataType.INT64, shape=["batch", "neg_sequence"]
    )
    seed = builder.input("seed", dtype=ir.DataType.INT64, shape=[1])
    steps = builder.input("steps", dtype=ir.DataType.INT64, shape=[1])
    width = builder.input("width", dtype=ir.DataType.INT64, shape=[1])
    height = builder.input("height", dtype=ir.DataType.INT64, shape=[1])
    if modality in ("video", "video_audio"):
        num_frames = builder.input("num_frames", dtype=ir.DataType.INT64, shape=[1])
        fps = builder.input("fps", dtype=ir.DataType.FLOAT, shape=[1])
    else:
        num_frames = op.Constant(value_ints=[1])
        fps = op.Constant(value_floats=[float(base_fps)])
    if modality == "action":
        action_domain_id = builder.input(
            "action_domain_id", dtype=ir.DataType.INT64, shape=[1]
        )
        action_chunk_size = builder.input(
            "action_chunk_size", dtype=ir.DataType.INT64, shape=[1]
        )
    else:
        action_domain_id = op.Constant(value_ints=[0])
        action_chunk_size = op.Constant(value_ints=[0])

    zero_i = op.Constant(value_int=0)
    one_i = op.Constant(value_int=1)
    one_v = op.Constant(value_ints=[1])
    zero_v = op.Constant(value_ints=[0])
    three_one = op.Constant(value_ints=[3, 1])

    # 1. Text token IDs [und_len] and 3D mRoPE positions [3, und_len]
    cond_ids = op.Reshape(prompt_ids, op.Constant(value_ints=[-1]))
    cond_len = op.Shape(cond_ids, start=0, end=1)
    cond_pos_1d = op.Cast(
        op.Range(zero_i, op.Squeeze(cond_len, [0]), one_i), to=int(ir.DataType.FLOAT)
    )
    cond_und_pos = op.Expand(op.Unsqueeze(cond_pos_1d, [0]), three_one)

    uncond_ids = op.Reshape(neg_prompt_ids, op.Constant(value_ints=[-1]))
    uncond_len = op.Shape(uncond_ids, start=0, end=1)
    uncond_pos_1d = op.Cast(
        op.Range(zero_i, op.Squeeze(uncond_len, [0]), one_i), to=int(ir.DataType.FLOAT)
    )
    uncond_und_pos = op.Expand(op.Unsqueeze(uncond_pos_1d, [0]), three_one)

    # 2. Compute latent grid: T_lat = (num_frames - 1) // t_factor + 1,
    #    patch_h = max(1, height // (spatial_factor * patch_size)),
    #    patch_w = max(1, width // (spatial_factor * patch_size)).
    t_factor = 1 << sum(1 for flag in vae_config.temperal_downsample if flag)
    s_factor = (1 << (len(vae_config.dim_mult) - 1)) * vae_config.patch_size
    patch_stride = s_factor * config.latent_patch_size

    if modality == "image":
        latent_t = one_v
    else:
        latent_t = op.Add(
            op.Div(
                op.Max(op.Sub(num_frames, one_v), zero_v),
                op.Constant(value_ints=[t_factor]),
            ),
            one_v,
        )
    patch_h = op.Max(op.Div(height, op.Constant(value_ints=[patch_stride])), one_v)
    patch_w = op.Max(op.Div(width, op.Constant(value_ints=[patch_stride])), one_v)
    patch_hw = op.Mul(patch_h, patch_w)
    num_vision = op.Mul(latent_t, patch_hw)

    if modality == "video_audio":
        # sound_len = max(1, ceil(num_frames / fps * sound_latent_fps))
        dur = op.Div(
            op.Cast(num_frames, to=int(ir.DataType.FLOAT)),
            op.Max(fps, op.Constant(value_floats=[1.0])),
        )
        num_sound = op.Max(
            op.Cast(
                op.Ceil(op.Mul(dur, op.Constant(value_floats=[float(sound_latent_fps)]))),
                to=int(ir.DataType.INT64),
            ),
            one_v,
        )
    else:
        num_sound = zero_v

    if modality == "action":
        num_action = op.Max(action_chunk_size, one_v)
    else:
        num_action = zero_v

    # 3. Deterministic Box-Muller Gaussian noise from `seed` (100% pure ONNX ops).
    # Fold 64-bit seed + salt + linear element index through two independent
    # Murmur3-32 finalizer (`fmix32`) rounds in UINT32. Nonlinear bit-avalanche
    # eliminates the 2D lattice resonance stripes produced by linear congruential
    # generators whenever tensor width/stride shares factors with the modulus.
    def _seeded_randn(count_1d: ir.Value, dim: int, salt_int: int) -> ir.Value:
        total = op.Mul(count_1d, op.Constant(value_ints=[dim]))
        idx_i = op.Range(zero_i, op.Squeeze(total, [0]), one_i)  # [N] int64
        idx_u = op.Cast(idx_i, to=int(ir.DataType.UINT32))
        seed_u64 = op.Cast(op.Squeeze(seed, [0]), to=int(ir.DataType.UINT64))
        seed_lo = op.Cast(seed_u64, to=int(ir.DataType.UINT32))
        seed_hi = op.Cast(
            op.BitShift(
                seed_u64,
                op.Constant(value=ir.tensor(np.array(32, dtype=np.uint64))),
                direction="RIGHT",
            ),
            to=int(ir.DataType.UINT32),
        )
        seed_u32 = op.BitwiseXor(seed_lo, seed_hi)

        def _u32(val: int) -> ir.Value:
            return op.Constant(value=ir.tensor(np.array(val, dtype=np.uint32)))

        def _fmix32(x: ir.Value) -> ir.Value:
            x = op.BitwiseXor(x, op.BitShift(x, _u32(16), direction="RIGHT"))
            x = op.Mul(x, _u32(0x85EBCA6B))
            x = op.BitwiseXor(x, op.BitShift(x, _u32(13), direction="RIGHT"))
            x = op.Mul(x, _u32(0xC2B2AE35))
            x = op.BitwiseXor(x, op.BitShift(x, _u32(16), direction="RIGHT"))
            return x

        base = op.Add(
            op.Mul(idx_u, _u32(0x9E3779B9)),
            op.Add(op.Mul(seed_u32, _u32(0x7FEB352D)), _u32(salt_int & 0xFFFFFFFF)),
        )
        h1 = _fmix32(base)
        h2 = _fmix32(op.Add(base, _u32(0xA5A5A5A5)))
        # Convert upper 24 bits to exact float32 uniforms in (0, 1).
        inv_24 = op.Constant(value_float=1.0 / 16777216.0)
        u1 = op.Clip(
            op.Mul(
                op.Cast(
                    op.BitShift(h1, _u32(8), direction="RIGHT"), to=int(ir.DataType.FLOAT)
                ),
                inv_24,
            ),
            op.Constant(value_float=1e-6),
            op.Constant(value_float=1.0 - 1e-6),
        )
        u2 = op.Mul(
            op.Cast(op.BitShift(h2, _u32(8), direction="RIGHT"), to=int(ir.DataType.FLOAT)),
            inv_24,
        )
        mag = op.Sqrt(op.Mul(op.Constant(value_float=-2.0), op.Log(u1)))
        z = op.Mul(mag, op.Cos(op.Mul(op.Constant(value_float=2.0 * math.pi), u2)))
        return op.Reshape(z, op.Concat(count_1d, op.Constant(value_ints=[dim]), axis=0))

    vision_patches = _seeded_randn(num_vision, config.patch_latent_dim, 314159265)
    vision_noisy_mask = op.Expand(
        op.Constant(value_floats=[1.0]),
        op.Concat(num_vision, one_v, axis=0),
    )

    sound_tokens = _seeded_randn(num_sound, config.sound_dim, 271828183)
    sound_noisy_mask = op.Expand(
        op.Constant(value_floats=[1.0]),
        op.Concat(num_sound, one_v, axis=0),
    )

    action_tokens = _seeded_randn(num_action, config.action_dim, 161803399)
    action_noisy_mask = op.Expand(
        op.Constant(value_floats=[1.0]),
        op.Concat(num_action, one_v, axis=0),
    )
    action_domain_ids = op.Expand(action_domain_id, num_action)

    # 4. 3D mRoPE generation position IDs [3, gen_len] for cond and uncond offsets
    def _build_gen_pos(text_len_1d: ir.Value) -> ir.Value:
        offset = op.Add(
            op.Cast(text_len_1d, to=int(ir.DataType.FLOAT)),
            op.Constant(value_floats=[float(temporal_margin)]),
        )
        t_range = op.Cast(
            op.Range(zero_i, op.Squeeze(latent_t, [0]), one_i), to=int(ir.DataType.FLOAT)
        )
        # Scale temporal coordinates by base_fps / fps when video has > 1 latent frame
        fps_ratio = op.Div(
            op.Constant(value_floats=[float(base_fps)]),
            op.Max(fps, op.Constant(value_floats=[1.0])),
        )
        t_scaled = op.Add(op.Mul(t_range, fps_ratio), offset)
        t_grid = op.Reshape(
            op.Expand(op.Unsqueeze(t_scaled, [1]), op.Concat(latent_t, patch_hw, axis=0)),
            op.Constant(value_ints=[-1]),
        )
        h_range = op.Cast(
            op.Range(zero_i, op.Squeeze(patch_h, [0]), one_i), to=int(ir.DataType.FLOAT)
        )
        h_grid = op.Reshape(
            op.Expand(
                op.Reshape(h_range, op.Concat(one_v, patch_h, one_v, axis=0)),
                op.Concat(latent_t, patch_h, patch_w, axis=0),
            ),
            op.Constant(value_ints=[-1]),
        )
        w_range = op.Cast(
            op.Range(zero_i, op.Squeeze(patch_w, [0]), one_i), to=int(ir.DataType.FLOAT)
        )
        w_grid = op.Reshape(
            op.Expand(
                op.Reshape(w_range, op.Concat(one_v, one_v, patch_w, axis=0)),
                op.Concat(latent_t, patch_h, patch_w, axis=0),
            ),
            op.Constant(value_ints=[-1]),
        )
        vis_pos = op.Concat(
            op.Unsqueeze(t_grid, [0]),
            op.Unsqueeze(h_grid, [0]),
            op.Unsqueeze(w_grid, [0]),
            axis=0,
        )
        parts = [vis_pos]
        if modality == "video_audio":
            st = op.Cast(
                op.Range(zero_i, op.Squeeze(num_sound, [0]), one_i), to=int(ir.DataType.FLOAT)
            )
            st_scaled = op.Add(
                op.Mul(
                    st, op.Constant(value_floats=[float(base_fps) / float(sound_latent_fps)])
                ),
                offset,
            )
            zeros_s = op.Mul(st, op.Constant(value_float=0.0))
            parts.append(
                op.Concat(
                    op.Unsqueeze(st_scaled, [0]),
                    op.Unsqueeze(zeros_s, [0]),
                    op.Unsqueeze(zeros_s, [0]),
                    axis=0,
                )
            )
        if modality == "action":
            at = op.Add(
                op.Cast(
                    op.Range(zero_i, op.Squeeze(num_action, [0]), one_i),
                    to=int(ir.DataType.FLOAT),
                ),
                offset,
            )
            zeros_a = op.Mul(at, op.Constant(value_float=0.0))
            parts.append(
                op.Concat(
                    op.Unsqueeze(at, [0]),
                    op.Unsqueeze(zeros_a, [0]),
                    op.Unsqueeze(zeros_a, [0]),
                    axis=0,
                )
            )
        return parts[0] if len(parts) == 1 else op.Concat(*parts, axis=1)

    cond_gen_pos = _build_gen_pos(cond_len)
    uncond_gen_pos = _build_gen_pos(uncond_len)

    # 5. Flow-matching sigma schedule [steps + 1]: linearly from 1.0 -> 0.0 with flow_shift
    steps_clamped = op.Max(steps, one_v)
    steps_p1 = op.Add(steps_clamped, one_v)
    step_f = op.Cast(
        op.Range(zero_i, op.Squeeze(steps_p1, [0]), one_i), to=int(ir.DataType.FLOAT)
    )
    denom = op.Cast(op.Squeeze(steps_clamped, [0]), to=int(ir.DataType.FLOAT))
    lin_sigmas = op.Sub(op.Constant(value_float=1.0), op.Div(step_f, denom))
    if abs(flow_shift - 1.0) > 1e-6:
        sh = op.Constant(value_float=float(flow_shift))
        sigmas = op.Div(
            op.Mul(sh, lin_sigmas),
            op.Add(
                op.Constant(value_float=1.0),
                op.Mul(op.Sub(sh, op.Constant(value_float=1.0)), lin_sigmas),
            ),
        )
    else:
        sigmas = lin_sigmas

    # Step-0 timesteps = sigmas[0] * num_train_timesteps
    t0 = op.Mul(
        op.Slice(sigmas, zero_v, one_v, zero_v),
        op.Constant(value_floats=[float(num_train_timesteps)]),
    )
    vision_timesteps = op.Expand(t0, num_vision)
    sound_timesteps = op.Expand(t0, num_sound)
    action_timesteps = op.Expand(t0, num_action)
    loop_active = op.Greater(steps_clamped, zero_v)

    for val, name in [
        (cond_ids, "cond_input_ids"),
        (cond_und_pos, "cond_und_position_ids"),
        (uncond_ids, "uncond_input_ids"),
        (uncond_und_pos, "uncond_und_position_ids"),
        (cond_gen_pos, "cond_gen_position_ids"),
        (uncond_gen_pos, "uncond_gen_position_ids"),
        (vision_patches, "vision_patches"),
        (vision_noisy_mask, "vision_noisy_mask"),
        (vision_timesteps, "vision_timesteps"),
        (sound_tokens, "sound_tokens"),
        (sound_noisy_mask, "sound_noisy_mask"),
        (sound_timesteps, "sound_timesteps"),
        (action_tokens, "action_tokens"),
        (action_noisy_mask, "action_noisy_mask"),
        (action_timesteps, "action_timesteps"),
        (action_domain_ids, "action_domain_ids"),
        (sigmas, "sigmas"),
        (latent_t, "latent_t"),
        (patch_h, "patch_h"),
        (patch_w, "patch_w"),
        (loop_active, "loop_active"),
    ]:
        builder.add_output(val, name)

    return _make_model(graph)


def _build_euler_cfg_step_graph(
    *,
    config: Cosmos3OmniConfig,
    num_train_timesteps: float = 1000.0,
) -> ir.Model:
    """Build pure-ONNX CFG + FlowMatch Euler denoising step (zero external data)."""
    graph, builder = _make_graph(name="euler_cfg_step")
    op = builder.op

    vision_patches = builder.input(
        "vision_patches",
        dtype=ir.DataType.FLOAT,
        shape=["num_vision", config.patch_latent_dim],
    )
    cond_v_vision = builder.input(
        "cond_v_vision", dtype=ir.DataType.FLOAT, shape=["num_vision", config.patch_latent_dim]
    )
    uncond_v_vision = builder.input(
        "uncond_v_vision",
        dtype=ir.DataType.FLOAT,
        shape=["num_vision", config.patch_latent_dim],
    )
    sound_tokens = builder.input(
        "sound_tokens", dtype=ir.DataType.FLOAT, shape=["num_sound", config.sound_dim]
    )
    cond_v_sound = (
        builder.input(
            "cond_v_sound", dtype=ir.DataType.FLOAT, shape=["num_sound", config.sound_dim]
        )
        if config.sound_gen
        else None
    )
    uncond_v_sound = (
        builder.input(
            "uncond_v_sound", dtype=ir.DataType.FLOAT, shape=["num_sound", config.sound_dim]
        )
        if config.sound_gen
        else None
    )
    action_tokens = builder.input(
        "action_tokens", dtype=ir.DataType.FLOAT, shape=["num_action", config.action_dim]
    )
    cond_v_action = (
        builder.input(
            "cond_v_action", dtype=ir.DataType.FLOAT, shape=["num_action", config.action_dim]
        )
        if config.action_gen
        else None
    )
    uncond_v_action = (
        builder.input(
            "uncond_v_action", dtype=ir.DataType.FLOAT, shape=["num_action", config.action_dim]
        )
        if config.action_gen
        else None
    )
    guidance_scale = builder.input("guidance_scale", dtype=ir.DataType.FLOAT, shape=[1])
    sigmas = builder.input("sigmas", dtype=ir.DataType.FLOAT, shape=["num_sigmas"])
    step_idx = builder.input("step_idx", dtype=ir.DataType.INT64, shape=[1])
    steps = builder.input("steps", dtype=ir.DataType.INT64, shape=[1])

    one_v = op.Constant(value_ints=[1])
    zero_v = op.Constant(value_ints=[0])
    next_step = op.Add(step_idx, one_v)
    sigma_cur = op.Gather(sigmas, step_idx, axis=0)
    sigma_next = op.Gather(sigmas, next_step, axis=0)
    dt = op.Sub(sigma_next, sigma_cur)

    def _cfg_euler(x: ir.Value, vc: ir.Value, vu: ir.Value) -> ir.Value:
        v = op.Add(vu, op.Mul(guidance_scale, op.Sub(vc, vu)))
        return op.Add(x, op.Mul(dt, v))

    next_vision = _cfg_euler(vision_patches, cond_v_vision, uncond_v_vision)
    next_sound = (
        _cfg_euler(sound_tokens, cond_v_sound, uncond_v_sound)
        if (cond_v_sound is not None and uncond_v_sound is not None)
        else op.Identity(sound_tokens)
    )
    next_action = (
        _cfg_euler(action_tokens, cond_v_action, uncond_v_action)
        if (cond_v_action is not None and uncond_v_action is not None)
        else op.Identity(action_tokens)
    )

    # Next timesteps clamped to last valid sigma index
    t_next = op.Mul(sigma_next, op.Constant(value_floats=[float(num_train_timesteps)]))
    next_vision_t = op.Expand(t_next, op.Shape(vision_patches, start=0, end=1))
    next_sound_t = op.Expand(t_next, op.Shape(sound_tokens, start=0, end=1))
    next_action_t = op.Expand(t_next, op.Shape(action_tokens, start=0, end=1))
    continue_loop = op.Less(next_step, op.Max(steps, one_v))

    for val, name in [
        (next_vision, "next_vision_patches"),
        (next_sound, "next_sound_tokens"),
        (next_action, "next_action_tokens"),
        (next_vision_t, "next_vision_timesteps"),
        (next_sound_t, "next_sound_timesteps"),
        (next_action_t, "next_action_timesteps"),
        (continue_loop, "continue_loop"),
    ]:
        builder.add_output(val, name)

    _ = zero_v
    return _make_model(graph)


def _build_unpatchify_outputs_graph(*, config: Cosmos3OmniConfig) -> ir.Model:
    """Unpatchify vision patches -> `[1, C, T, H, W]`, sound -> `[1, C_s, T_s]`, actions -> `[1, T_a, C_a]`."""
    graph, builder = _make_graph(name="unpatchify_outputs")
    op = builder.op

    vision_patches = builder.input(
        "vision_patches",
        dtype=ir.DataType.FLOAT,
        shape=["num_vision", config.patch_latent_dim],
    )
    sound_tokens = builder.input(
        "sound_tokens", dtype=ir.DataType.FLOAT, shape=["num_sound", config.sound_dim]
    )
    action_tokens = builder.input(
        "action_tokens", dtype=ir.DataType.FLOAT, shape=["num_action", config.action_dim]
    )
    latent_t = builder.input("latent_t", dtype=ir.DataType.INT64, shape=[1])
    patch_h = builder.input("patch_h", dtype=ir.DataType.INT64, shape=[1])
    patch_w = builder.input("patch_w", dtype=ir.DataType.INT64, shape=[1])

    p = config.latent_patch_size
    c = config.latent_channel
    one_v = op.Constant(value_ints=[1])
    p_v = op.Constant(value_ints=[p])
    c_v = op.Constant(value_ints=[c])

    # Cosmos3 packs each patch in [patch_y, patch_x, channel] order:
    # [T*ph*pw, p*p*c] -> [T, ph, pw, p, p, c] -> [c, T, ph, p, pw, p] -> [1, c, T, ph*p, pw*p]
    r6 = op.Reshape(
        vision_patches,
        op.Concat(latent_t, patch_h, patch_w, p_v, p_v, c_v, axis=0),
    )
    t6 = op.Transpose(r6, perm=[5, 0, 1, 3, 2, 4])
    vision_latent = op.Reshape(
        t6,
        op.Concat(one_v, c_v, latent_t, op.Mul(patch_h, p_v), op.Mul(patch_w, p_v), axis=0),
    )
    sound_latent = op.Unsqueeze(op.Transpose(sound_tokens, perm=[1, 0]), [0])
    actions_3d = op.Unsqueeze(action_tokens, [0])

    builder.add_output(vision_latent, "vision_latent")
    builder.add_output(sound_latent, "sound_latent")
    builder.add_output(actions_3d, "actions")
    return _make_model(graph)


def _build_first_frame_graph() -> ir.Model:
    """Extract frame 0 `[1, 3, H, W]` from decoded video `[1, 3, T, H, W]`."""
    graph, builder = _make_graph(name="first_frame")
    op = builder.op
    video = builder.input(
        "video", dtype=ir.DataType.FLOAT, shape=["batch", 3, "frames", "height", "width"]
    )
    image = op.Gather(video, op.Constant(value_int=0), axis=2)
    builder.add_output(image, "image")
    return _make_model(graph)


def _build_init_reasoner_kv_graph(
    *, config: Cosmos3OmniConfig, kv_cache_capacity: int = 4096
) -> ir.Model:
    """Initialize fixed-capacity FP16 KV cache and prefill/decode position IDs.

    Allocates ``[1, kv_heads, capacity, head_dim]`` zeros and builds ``[1, seq]``
    prefill and ``[1, 1]`` decode ``position_ids``.
    """
    graph, builder = _make_graph(name="init_reasoner_kv")
    op = builder.op
    prompt_ids = builder.input(
        "prompt_ids", dtype=ir.DataType.INT64, shape=["batch", "sequence"]
    )
    seq_len = op.Shape(prompt_ids, start=1, end=2)  # [1]
    empty_kv = op.ConstantOfShape(
        op.Constant(
            value_ints=[1, config.num_key_value_heads, kv_cache_capacity, config.head_dim]
        ),
        value=ir.tensor(np.array([0.0], dtype=np.float16)),
    )
    prefill_pos_1d = op.Range(
        op.Constant(value_int=0),
        op.Squeeze(seq_len, [0]),
        op.Constant(value_int=1),
    )
    prefill_position_ids = op.Unsqueeze(prefill_pos_1d, [0])  # [1, seq]
    next_position_ids = op.Unsqueeze(seq_len, [0])  # [1, 1]
    builder.add_output(empty_kv, "empty_kv")
    builder.add_output(prefill_position_ids, "prefill_position_ids")
    builder.add_output(next_position_ids, "next_position_ids")
    return _make_model(graph)


def _build_reasoner_step_next_graph(
    *, eos_token_ids: list[int], kv_cache_capacity: int = 4096
) -> ir.Model:
    """Greedy-sample ``ArgMax(logits)``, advance ``position_ids``, and check stop conditions.

    Checks both EOS and ``next_position_ids < kv_cache_capacity`` so the carried slot
    never writes past the end of the fixed-capacity KV cache.
    """
    graph, builder = _make_graph(name="reasoner_step_next")
    op = builder.op
    logits = builder.input("logits", dtype=ir.DataType.FLOAT, shape=[1, "vocab_size"])
    position_ids = builder.input("position_ids", dtype=ir.DataType.INT64, shape=[1, 1])
    token = op.ArgMax(logits, axis=1, keepdims=1)  # [1, 1]
    next_position_ids = op.Add(position_ids, op.Constant(value_int=1))  # [1, 1]
    tok_1d = op.Reshape(token, op.Constant(value_ints=[1]))
    next_pos_1d = op.Reshape(next_position_ids, op.Constant(value_ints=[1]))
    in_bounds = op.Less(next_pos_1d, op.Constant(value_ints=[kv_cache_capacity]))
    not_eos = op.Not(op.Equal(tok_1d, op.Constant(value_ints=[eos_token_ids[0]])))
    for eid in eos_token_ids[1:]:
        not_eos = op.And(not_eos, op.Not(op.Equal(tok_1d, op.Constant(value_ints=[eid]))))
    continue_loop = op.And(not_eos, in_bounds)
    builder.add_output(token, "token")
    builder.add_output(next_position_ids, "next_position_ids")
    builder.add_output(continue_loop, "continue_loop")
    return _make_model(graph)


def _build_full_checkpoint_metadata(
    *,
    config: Cosmos3OmniConfig,
    tokenizer_relpath: str,
    eos_token_ids: list[int],
    bos_token_id: int | None,
    has_vae_encoder: bool,
    has_audio_decoder: bool,
    default_steps: int = 35,
    default_guidance_scale: float = 6.0,
    kv_cache_capacity: int = 4096,
) -> dict[str, Any]:
    """Build an executable schema ``v1.27`` ``inference_metadata.yaml`` with real denoising loops."""
    n_layers = config.num_hidden_layers

    components: dict[str, Any] = {
        "embed_tokens": {
            "implementation": {"kind": "onnx", "artifact": "transformer/embed_tokens.onnx"}
        },
        "reasoner": {
            "implementation": {"kind": "onnx", "artifact": "transformer/reasoner.onnx"}
        },
        "init_reasoner_kv": {
            "implementation": {
                "kind": "onnx",
                "artifact": "workflow_ops/init_reasoner_kv.onnx",
            }
        },
        "reasoner_step_next": {
            "implementation": {
                "kind": "onnx",
                "artifact": "workflow_ops/reasoner_step_next.onnx",
            }
        },
        "context_prefill": {
            "implementation": {"kind": "onnx", "artifact": "transformer/context_prefill.onnx"}
        },
        "denoiser": {
            "implementation": {"kind": "onnx", "artifact": "transformer/denoiser.onnx"}
        },
        "vae_decoder": {"implementation": {"kind": "onnx", "artifact": "vae/decoder.onnx"}},
        "prepare_image": {
            "implementation": {"kind": "onnx", "artifact": "workflow_ops/prepare_image.onnx"}
        },
        "prepare_video": {
            "implementation": {"kind": "onnx", "artifact": "workflow_ops/prepare_video.onnx"}
        },
        "prepare_video_audio": {
            "implementation": {
                "kind": "onnx",
                "artifact": "workflow_ops/prepare_video_audio.onnx",
            }
        },
        "prepare_action": {
            "implementation": {"kind": "onnx", "artifact": "workflow_ops/prepare_action.onnx"}
        },
        "euler_cfg_step": {
            "implementation": {"kind": "onnx", "artifact": "workflow_ops/euler_cfg_step.onnx"}
        },
        "unpatchify_outputs": {
            "implementation": {
                "kind": "onnx",
                "artifact": "workflow_ops/unpatchify_outputs.onnx",
            }
        },
        "first_frame": {
            "implementation": {"kind": "onnx", "artifact": "workflow_ops/first_frame.onnx"}
        },
    }
    if has_vae_encoder:
        components["vae_encoder"] = {
            "implementation": {"kind": "onnx", "artifact": "vae/encoder.onnx"}
        }
    if has_audio_decoder:
        components["audio_decoder"] = {
            "implementation": {
                "kind": "onnx",
                "artifact": "sound_tokenizer/audio_decoder.onnx",
            }
        }

    prompt_input = {
        "contract": {
            "dtype": "int64",
            "shape": ["batch", "sequence"],
            "batch_layout": {"kind": "request_aligned", "axis": 0},
        },
        "role": {"kind": "runtime", "version": "1.0", "role": "prompt_tokens"},
        "source": {"kind": "request"},
        "required": True,
    }
    neg_prompt_input = {
        "contract": {
            "dtype": "int64",
            "shape": ["batch", "neg_sequence"],
            "batch_layout": {"kind": "request_aligned", "axis": 0},
        },
        "role": {"kind": "runtime", "version": "1.0", "role": "negative_prompt_tokens"},
        "source": {"kind": "request"},
        "required": True,
    }

    def _scalar(dtype: str, role: str, default: Any) -> dict[str, Any]:
        return {
            "contract": {"dtype": dtype, "shape": [1]},
            "role": {"kind": "runtime", "version": "1.0", "role": role},
            "source": {"kind": "request"},
            "required": False,
            "default": default,
        }

    def _opt_bytes(role: str, present_as: str) -> dict[str, Any]:
        return {
            "contract": {"dtype": "uint8", "shape": [f"{role}_bytes"]},
            "role": {"kind": "runtime", "version": "1.0", "role": role},
            "source": {"kind": "request"},
            "required": False,
            "present_as": present_as,
        }

    def _kv_outputs(prefix: str) -> dict[str, str]:
        out: dict[str, str] = {}
        for i in range(n_layers):
            out[f"und_kv.{i}.key"] = f"{prefix}.kv_{i}_k"
            out[f"und_kv.{i}.value"] = f"{prefix}.kv_{i}_v"
        return out

    def _denoiser_inputs(prefix: str, gen_pos: str) -> dict[str, str]:
        inp: dict[str, str] = {
            "vision_patches": "vision_patches",
            "vision_timesteps": "vision_timesteps",
            "vision_noisy_mask": "setup.vision_noisy_mask",
            "gen_position_ids": gen_pos,
        }
        if config.sound_gen:
            inp["sound_tokens"] = "sound_tokens"
            inp["sound_timesteps"] = "sound_timesteps"
            inp["sound_noisy_mask"] = "setup.sound_noisy_mask"
        if config.action_gen:
            inp["action_tokens"] = "action_tokens"
            inp["action_timesteps"] = "action_timesteps"
            inp["action_noisy_mask"] = "setup.action_noisy_mask"
            inp["action_domain_ids"] = "setup.action_domain_ids"
        for i in range(n_layers):
            inp[f"und_kv.{i}.key"] = f"{prefix}.kv_{i}_k"
            inp[f"und_kv.{i}.value"] = f"{prefix}.kv_{i}_v"
        return inp

    def _denoiser_outputs(prefix: str) -> dict[str, str]:
        out = {"vision_velocity": f"{prefix}.v_vision"}
        if config.sound_gen:
            out["sound_velocity"] = f"{prefix}.v_sound"
        if config.action_gen:
            out["action_velocity"] = f"{prefix}.v_action"
        return out

    def _build_gen_workflow(
        *,
        modality: str,
        prepare_comp: str,
        extra_inputs: dict[str, Any],
        outputs: dict[str, Any],
        post_loop_steps: list[dict[str, Any]],
        default_frames: int,
        default_w: int,
        default_h: int,
    ) -> dict[str, Any]:
        wf_inputs: dict[str, Any] = {
            "request.prompt_ids": prompt_input,
            "request.negative_prompt_ids": neg_prompt_input,
            "request.seed": _scalar("int64", "seed", 0),
            "request.steps": _scalar("int64", "max_iterations", default_steps),
            "request.guidance_scale": _scalar(
                "float32", "guidance_scale", default_guidance_scale
            ),
            "request.width": _scalar("int64", "width", default_w),
            "request.height": _scalar("int64", "height", default_h),
        }
        prepare_inputs: dict[str, str] = {
            "prompt_ids": "request.prompt_ids",
            "negative_prompt_ids": "request.negative_prompt_ids",
            "seed": "request.seed",
            "steps": "request.steps",
            "width": "request.width",
            "height": "request.height",
        }
        if modality in ("video", "video_audio"):
            wf_inputs["request.num_frames"] = _scalar("int64", "num_frames", default_frames)
            wf_inputs["request.fps"] = _scalar("float32", "fps", 24.0)
            prepare_inputs["num_frames"] = "request.num_frames"
            prepare_inputs["fps"] = "request.fps"
        if modality == "action":
            wf_inputs["request.action_domain_id"] = _scalar("int64", "action_domain_id", 0)
            wf_inputs["request.action_chunk_size"] = _scalar("int64", "action_chunk_size", 16)
            prepare_inputs["action_domain_id"] = "request.action_domain_id"
            prepare_inputs["action_chunk_size"] = "request.action_chunk_size"
        wf_inputs.update(extra_inputs)
        state = {
            "vision_patches": {
                "contract": {
                    "dtype": "float32",
                    "shape": ["num_vision", config.patch_latent_dim],
                },
                "scope": "invocation",
                "initializer": "setup.vision_patches",
                "recurrence": {"kind": "invariant"},
            },
            "vision_timesteps": {
                "contract": {"dtype": "float32", "shape": ["num_vision"]},
                "scope": "invocation",
                "initializer": "setup.vision_timesteps",
                "recurrence": {"kind": "invariant"},
            },
            "sound_tokens": {
                "contract": {"dtype": "float32", "shape": ["num_sound", config.sound_dim]},
                "scope": "invocation",
                "initializer": "setup.sound_tokens",
                "recurrence": {"kind": "invariant"},
            },
            "sound_timesteps": {
                "contract": {"dtype": "float32", "shape": ["num_sound"]},
                "scope": "invocation",
                "initializer": "setup.sound_timesteps",
                "recurrence": {"kind": "invariant"},
            },
            "action_tokens": {
                "contract": {"dtype": "float32", "shape": ["num_action", config.action_dim]},
                "scope": "invocation",
                "initializer": "setup.action_tokens",
                "recurrence": {"kind": "invariant"},
            },
            "action_timesteps": {
                "contract": {"dtype": "float32", "shape": ["num_action"]},
                "scope": "invocation",
                "initializer": "setup.action_timesteps",
                "recurrence": {"kind": "invariant"},
            },
            "loop_active": {
                "contract": {"dtype": "bool", "shape": [1]},
                "scope": "invocation",
                "initializer": "setup.loop_active",
                "recurrence": {"kind": "invariant"},
            },
        }
        euler_inputs: dict[str, str] = {
            "vision_patches": "vision_patches",
            "cond_v_vision": "cond.v_vision",
            "uncond_v_vision": "uncond.v_vision",
            "sound_tokens": "sound_tokens",
            "action_tokens": "action_tokens",
            "guidance_scale": "request.guidance_scale",
            "sigmas": "setup.sigmas",
            "step_idx": "loop.step",
            "steps": "request.steps",
        }
        if config.sound_gen:
            euler_inputs["cond_v_sound"] = "cond.v_sound"
            euler_inputs["uncond_v_sound"] = "uncond.v_sound"
        if config.action_gen:
            euler_inputs["cond_v_action"] = "cond.v_action"
            euler_inputs["uncond_v_action"] = "uncond.v_action"
        loop_step = {
            "kind": "loop",
            "setup": [
                {
                    "kind": "invoke",
                    "component": prepare_comp,
                    "inputs": prepare_inputs,
                    "outputs": {
                        "cond_input_ids": "setup.cond_input_ids",
                        "cond_und_position_ids": "setup.cond_und_pos",
                        "uncond_input_ids": "setup.uncond_input_ids",
                        "uncond_und_position_ids": "setup.uncond_und_pos",
                        "cond_gen_position_ids": "setup.cond_gen_pos",
                        "uncond_gen_position_ids": "setup.uncond_gen_pos",
                        "vision_patches": "setup.vision_patches",
                        "vision_noisy_mask": "setup.vision_noisy_mask",
                        "vision_timesteps": "setup.vision_timesteps",
                        "sound_tokens": "setup.sound_tokens",
                        "sound_noisy_mask": "setup.sound_noisy_mask",
                        "sound_timesteps": "setup.sound_timesteps",
                        "action_tokens": "setup.action_tokens",
                        "action_noisy_mask": "setup.action_noisy_mask",
                        "action_timesteps": "setup.action_timesteps",
                        "action_domain_ids": "setup.action_domain_ids",
                        "sigmas": "setup.sigmas",
                        "latent_t": "setup.latent_t",
                        "patch_h": "setup.patch_h",
                        "patch_w": "setup.patch_w",
                        "loop_active": "setup.loop_active",
                    },
                },
                {
                    "kind": "invoke",
                    "component": "context_prefill",
                    "inputs": {
                        "input_ids": "setup.cond_input_ids",
                        "und_position_ids": "setup.cond_und_pos",
                    },
                    "outputs": _kv_outputs("cond"),
                },
                {
                    "kind": "invoke",
                    "component": "context_prefill",
                    "inputs": {
                        "input_ids": "setup.uncond_input_ids",
                        "und_position_ids": "setup.uncond_und_pos",
                    },
                    "outputs": _kv_outputs("uncond"),
                },
            ],
            "steps": [
                {
                    "kind": "invoke",
                    "component": "denoiser",
                    "inputs": _denoiser_inputs("cond", "setup.cond_gen_pos"),
                    "outputs": _denoiser_outputs("cond"),
                },
                {
                    "kind": "invoke",
                    "component": "denoiser",
                    "inputs": _denoiser_inputs("uncond", "setup.uncond_gen_pos"),
                    "outputs": _denoiser_outputs("uncond"),
                },
                {
                    "kind": "invoke",
                    "component": "euler_cfg_step",
                    "inputs": euler_inputs,
                    "outputs": {
                        "next_vision_patches": "body.vision_patches",
                        "next_sound_tokens": "body.sound_tokens",
                        "next_action_tokens": "body.action_tokens",
                        "next_vision_timesteps": "body.vision_timesteps",
                        "next_sound_timesteps": "body.sound_timesteps",
                        "next_action_timesteps": "body.action_timesteps",
                        "continue_loop": "body.continue",
                    },
                },
            ],
            "continue_when": "loop_active",
            "max_iterations": "request.steps",
            "iteration": {
                "value": "loop.step",
                "contract": {"dtype": "int64", "shape": [1]},
            },
            "carried": [
                {"cell": "vision_patches", "next": "body.vision_patches"},
                {"cell": "vision_timesteps", "next": "body.vision_timesteps"},
                {"cell": "sound_tokens", "next": "body.sound_tokens"},
                {"cell": "sound_timesteps", "next": "body.sound_timesteps"},
                {"cell": "action_tokens", "next": "body.action_tokens"},
                {"cell": "action_timesteps", "next": "body.action_timesteps"},
                {"cell": "loop_active", "next": "body.continue"},
            ],
        }
        return {
            "manifest": {},
            "publication_mode": "commit_only",
            "components": {},
            "inputs": wf_inputs,
            "outputs": outputs,
            "state": state,
            "steps": [
                loop_step,
                {
                    "kind": "invoke",
                    "component": "unpatchify_outputs",
                    "inputs": {
                        "vision_patches": "vision_patches",
                        "sound_tokens": "sound_tokens",
                        "action_tokens": "action_tokens",
                        "latent_t": "setup.latent_t",
                        "patch_h": "setup.patch_h",
                        "patch_w": "setup.patch_w",
                    },
                    "outputs": {
                        "vision_latent": "decoded.vision_latent",
                        "sound_latent": "decoded.sound_latent",
                        "actions": "decoded.actions",
                    },
                },
                *post_loop_steps,
            ],
        }

    additional_workflows: dict[str, Any] = {
        "generate_image": _build_gen_workflow(
            modality="image",
            prepare_comp="prepare_image",
            extra_inputs={},
            outputs={
                "image": {
                    "contract": {
                        "dtype": "float32",
                        "shape": ["batch", 3, "height", "width"],
                        "batch_layout": {"kind": "request_aligned", "axis": 0},
                    },
                    "role": "image",
                    "family": {"kind": "materialized"},
                    "value_range": "negative_one_to_one",
                    "stage": "pre_adapter",
                }
            },
            post_loop_steps=[
                {
                    "kind": "invoke",
                    "component": "vae_decoder",
                    "inputs": {"latent": "decoded.vision_latent"},
                    "outputs": {"sample": "decoded.video"},
                },
                {
                    "kind": "invoke",
                    "component": "first_frame",
                    "inputs": {"video": "decoded.video"},
                    "outputs": {"image": "decoded.image"},
                },
                {
                    "kind": "emit",
                    "value": "decoded.image",
                    "output": "image",
                    "mode": "replace",
                },
            ],
            default_frames=1,
            default_w=512,
            default_h=512,
        ),
        "generate_video": _build_gen_workflow(
            modality="video",
            prepare_comp="prepare_video",
            extra_inputs={},
            outputs={
                "video": {
                    "contract": {
                        "dtype": "float32",
                        "shape": ["batch", 3, "frames", "height", "width"],
                        "batch_layout": {"kind": "request_aligned", "axis": 0},
                    },
                    "role": "video",
                    "family": {"kind": "materialized"},
                    "value_range": "negative_one_to_one",
                    "stage": "pre_adapter",
                }
            },
            post_loop_steps=[
                {
                    "kind": "invoke",
                    "component": "vae_decoder",
                    "inputs": {"latent": "decoded.vision_latent"},
                    "outputs": {"sample": "decoded.video"},
                },
                {
                    "kind": "emit",
                    "value": "decoded.video",
                    "output": "video",
                    "mode": "replace",
                },
            ],
            default_frames=9,
            default_w=256,
            default_h=160,
        ),
    }

    if has_audio_decoder and config.sound_gen:
        additional_workflows["generate_video_audio"] = _build_gen_workflow(
            modality="video_audio",
            prepare_comp="prepare_video_audio",
            extra_inputs={
                "request.enable_audio": _scalar("bool", "enable_audio", True),
            },
            outputs={
                "video": {
                    "contract": {
                        "dtype": "float32",
                        "shape": ["batch", 3, "frames", "height", "width"],
                        "batch_layout": {"kind": "request_aligned", "axis": 0},
                    },
                    "role": "video",
                    "family": {"kind": "materialized"},
                    "value_range": "negative_one_to_one",
                    "stage": "pre_adapter",
                },
                "audio": {
                    "contract": {
                        "dtype": "float32",
                        "shape": ["batch", 2, "audio_samples"],
                        "batch_layout": {"kind": "request_aligned", "axis": 0},
                    },
                    "role": "audio",
                    "family": {"kind": "materialized"},
                    "stage": "pre_adapter",
                },
            },
            post_loop_steps=[
                {
                    "kind": "invoke",
                    "component": "vae_decoder",
                    "inputs": {"latent": "decoded.vision_latent"},
                    "outputs": {"sample": "decoded.video"},
                },
                {
                    "kind": "invoke",
                    "component": "audio_decoder",
                    "inputs": {"latents": "decoded.sound_latent"},
                    "outputs": {"waveform": "decoded.audio"},
                },
                {
                    "kind": "emit",
                    "value": "decoded.video",
                    "output": "video",
                    "mode": "replace",
                },
                {
                    "kind": "emit",
                    "value": "decoded.audio",
                    "output": "audio",
                    "mode": "replace",
                },
            ],
            default_frames=9,
            default_w=256,
            default_h=160,
        )

    if config.action_gen:
        additional_workflows["generate_action"] = _build_gen_workflow(
            modality="action",
            prepare_comp="prepare_action",
            extra_inputs={},
            outputs={
                "actions": {
                    "contract": {
                        "dtype": "float32",
                        "shape": ["batch", "chunk", config.action_dim],
                        "batch_layout": {"kind": "request_aligned", "axis": 0},
                    },
                    "role": "action",
                    "family": {"kind": "materialized"},
                    "stage": "pre_adapter",
                }
            },
            post_loop_steps=[
                {
                    "kind": "emit",
                    "value": "decoded.actions",
                    "output": "actions",
                    "mode": "replace",
                },
            ],
            default_frames=1,
            default_w=256,
            default_h=160,
        )

    special_tokens: dict[str, Any] = {"eos_token_id": eos_token_ids}
    if bos_token_id is not None:
        special_tokens["bos_token_id"] = bos_token_id

    reasoner_state: dict[str, Any] = {
        "reasoner_token": {
            "contract": {
                "dtype": "int64",
                "shape": [1, 1],
                "batch_layout": {"kind": "request_aligned", "axis": 0},
            },
            "scope": "invocation",
            "initializer": "prefill.token",
            "recurrence": {"kind": "invariant"},
        },
        "reasoner_position_ids": {
            "contract": {"dtype": "int64", "shape": [1, 1]},
            "scope": "invocation",
            "initializer": "init.next_position_ids",
            "recurrence": {"kind": "invariant"},
        },
        "reasoner_active": {
            "contract": {"dtype": "bool", "shape": [1]},
            "scope": "invocation",
            "initializer": "prefill.active",
            "recurrence": {"kind": "invariant"},
        },
    }
    reasoner_prefill_inputs: dict[str, str] = {
        "inputs_embeds": "prefill.embeds",
        "position_ids": "init.prefill_position_ids",
    }
    reasoner_prefill_outputs: dict[str, str] = {
        "logits": "prefill.logits",
    }
    reasoner_decode_inputs: dict[str, str] = {
        "inputs_embeds": "decode.embeds",
        "position_ids": "reasoner_position_ids",
    }
    reasoner_decode_outputs: dict[str, str] = {
        "logits": "decode.logits",
    }
    reasoner_carried: list[dict[str, str]] = [
        {"cell": "reasoner_token", "next": "decode.token"},
        {"cell": "reasoner_position_ids", "next": "decode.next_position_ids"},
        {"cell": "reasoner_active", "next": "decode.active"},
    ]
    for i in range(n_layers):
        for kind in ("key", "value"):
            cell = f"r_kv_{i}_{kind[0]}"
            reasoner_state[cell] = {
                "contract": {
                    "dtype": "float16",
                    "shape": [
                        1,
                        config.num_key_value_heads,
                        kv_cache_capacity,
                        config.head_dim,
                    ],
                },
                "scope": "invocation",
                "initializer": f"prefill.{cell}",
                "recurrence": {"kind": "invariant"},
            }
            reasoner_prefill_inputs[f"past_kv.{i}.{kind}"] = "init.empty_kv"
            reasoner_prefill_outputs[f"present_kv.{i}.{kind}"] = f"prefill.{cell}"
            reasoner_decode_inputs[f"past_kv.{i}.{kind}"] = cell
            reasoner_decode_outputs[f"present_kv.{i}.{kind}"] = f"decode.{cell}"
            reasoner_carried.append({"cell": cell, "next": f"decode.{cell}"})

    return {
        "schema_version": "v1.27",
        "package": {
            "tokenizer": {
                "algorithm": "bpe",
                "vocab_size": config.vocab_size,
                "artifacts": [{"location": tokenizer_relpath}],
                "special_tokens": special_tokens,
            }
        },
        "pipeline": {
            "workflow": {
                "manifest": {},
                "publication_mode": "commit_only",
                "components": components,
                "inputs": {
                    "request.prompt_ids": prompt_input,
                    "request.max_tokens": _scalar("int64", "max_iterations", 256),
                },
                "outputs": {
                    "generation.tokens": {
                        "contract": {
                            "dtype": "int64",
                            "shape": ["batch", "generated_sequence"],
                            "batch_layout": {"kind": "request_aligned", "axis": 0},
                        },
                        "role": "tokens",
                        "family": {"kind": "materialized"},
                        "stage": "pre_adapter",
                    }
                },
                "state": reasoner_state,
                "steps": [
                    {
                        "kind": "loop",
                        "setup": [
                            {
                                "kind": "invoke",
                                "component": "init_reasoner_kv",
                                "inputs": {"prompt_ids": "request.prompt_ids"},
                                "outputs": {
                                    "empty_kv": "init.empty_kv",
                                    "prefill_position_ids": "init.prefill_position_ids",
                                    "next_position_ids": "init.next_position_ids",
                                },
                            },
                            {
                                "kind": "invoke",
                                "component": "embed_tokens",
                                "inputs": {"input_ids": "request.prompt_ids"},
                                "outputs": {"inputs_embeds": "prefill.embeds"},
                            },
                            {
                                "kind": "invoke",
                                "component": "reasoner",
                                "inputs": reasoner_prefill_inputs,
                                "outputs": reasoner_prefill_outputs,
                            },
                            {
                                "kind": "invoke",
                                "component": "reasoner_step_next",
                                "inputs": {
                                    "logits": "prefill.logits",
                                    "position_ids": "init.next_position_ids",
                                },
                                "outputs": {
                                    "token": "prefill.token",
                                    "next_position_ids": "prefill.unused_next_pos",
                                    "continue_loop": "prefill.active",
                                },
                            },
                        ],
                        "steps": [
                            {
                                "kind": "emit",
                                "value": "reasoner_token",
                                "output": "generation.tokens",
                                "mode": "append",
                            },
                            {
                                "kind": "invoke",
                                "component": "embed_tokens",
                                "inputs": {"input_ids": "reasoner_token"},
                                "outputs": {"inputs_embeds": "decode.embeds"},
                            },
                            {
                                "kind": "invoke",
                                "component": "reasoner",
                                "inputs": reasoner_decode_inputs,
                                "outputs": reasoner_decode_outputs,
                            },
                            {
                                "kind": "invoke",
                                "component": "reasoner_step_next",
                                "inputs": {
                                    "logits": "decode.logits",
                                    "position_ids": "reasoner_position_ids",
                                },
                                "outputs": {
                                    "token": "decode.token",
                                    "next_position_ids": "decode.next_position_ids",
                                    "continue_loop": "decode.active",
                                },
                            },
                        ],
                        "continue_when": "reasoner_active",
                        "max_iterations": "request.max_tokens",
                        "carried": reasoner_carried,
                    }
                ],
            },
            "additional_workflows": additional_workflows,
        },
    }


def export_cosmos3_omni_checkpoint(
    checkpoint_dir: str | Path,
    *,
    opset_version: int = 29,
    compute_dtype: ir.DataType = ir.DataType.FLOAT,
    include_vae_encoder: bool = True,
    include_audio_decoder: bool = True,
    default_steps: int = 12,
    default_guidance_scale: float = 6.0,
    kv_cache_capacity: int = 4096,
) -> dict[str, Path]:
    """Export a full ``nvidia/Cosmos3-Nano`` checkpoint in place with zero new data files.

    Every ONNX graph's weight initializers are bound directly to byte offsets
    inside the checkpoint's existing ``.safetensors`` files.
    """
    if compute_dtype != ir.DataType.FLOAT:
        raise ValueError(
            f"export_cosmos3_omni_checkpoint currently requires compute_dtype=FLOAT (got {compute_dtype}); "
            "BF16/FP16 SafeTensors weights remain zero-copy in their native checkpoint dtype and are cast on demand."
        )
    if opset_version not in (24, 29):
        raise ValueError(
            f"export_cosmos3_omni_checkpoint supports opset_version 24 or 29 (got {opset_version})."
        )
    if kv_cache_capacity <= 0:
        raise ValueError(f"kv_cache_capacity must be positive (got {kv_cache_capacity}).")

    root = Path(checkpoint_dir).resolve()
    tf_dir = root / "transformer"
    vae_dir = root / "vae"
    aud_dir = root / "sound_tokenizer"
    sched_cfg_path = root / "scheduler" / "scheduler_config.json"

    with (tf_dir / "config.json").open() as f:
        tf_raw = json.load(f)
    tf_cfg = Cosmos3OmniConfig.from_diffusers(tf_raw)
    tf_cfg.dtype = compute_dtype

    with (vae_dir / "config.json").open() as f:
        vae_raw = json.load(f)
    vae_cfg = WanVAEConfig.from_diffusers(vae_raw)
    vae_cfg.dtype = compute_dtype

    has_audio = include_audio_decoder and (aud_dir / "config.json").is_file()
    aud_cfg: Cosmos3AudioVAEConfig | None = None
    if has_audio:
        with (aud_dir / "config.json").open() as f:
            aud_raw = json.load(f)
        aud_cfg = Cosmos3AudioVAEConfig.from_diffusers(aud_raw)
        aud_cfg.weight_norm = True
        aud_cfg.dtype = compute_dtype

    flow_shift = 1.0
    num_train_timesteps = 1000.0
    if sched_cfg_path.is_file():
        with sched_cfg_path.open() as f:
            sched_raw = json.load(f)
        flow_shift = float(sched_raw.get("flow_shift", 1.0))
        num_train_timesteps = float(sched_raw.get("num_train_timesteps", 1000.0))

    # Index existing .safetensors headers only (zero payload read into RAM).
    tf_index = SafetensorsHeaderIndex.from_directory(tf_dir)
    vae_index = SafetensorsHeaderIndex.from_directory(vae_dir)
    aud_index = SafetensorsHeaderIndex.from_directory(aud_dir) if has_audio else None

    exported: dict[str, Path] = {}
    use_opset29 = opset_version == 29
    std_caps = ep_registry.require("onnx-standard")

    with override_flags(experimental_opset29=use_opset29), build_context(std_caps):
        # 1. Transformer graphs (all three share transformer/*.safetensors zero-copy!)
        def _tf_key_map(name: str) -> str:
            if name in tf_index:
                return name
            # Diffusers to_out.0 compatibility
            alt = name.replace(".self_attn.to_out.", ".self_attn.to_out.0.")
            return alt if alt in tf_index else name

        embed_model = Cosmos3EmbedTokensTask().build(
            Cosmos3EmbedTokensModel(tf_cfg), tf_cfg, dtype=compute_dtype
        )["embed_tokens"]
        bind_safetensors_external_data(
            embed_model,
            tf_index,
            model_dir=tf_dir,
            key_map=_tf_key_map,
            compute_dtype=compute_dtype,
        )
        exported["embed_tokens"] = save_zero_copy_onnx(
            embed_model, tf_dir / "embed_tokens.onnx"
        )

        reasoner_model = Cosmos3MoTReasonerTask().build(
            Cosmos3MoTReasonerModel(tf_cfg, kv_cache_capacity=kv_cache_capacity),
            tf_cfg,
            dtype=compute_dtype,
        )["reasoner"]
        bind_safetensors_external_data(
            reasoner_model,
            tf_index,
            model_dir=tf_dir,
            key_map=_tf_key_map,
            compute_dtype=compute_dtype,
        )
        exported["reasoner"] = save_zero_copy_onnx(reasoner_model, tf_dir / "reasoner.onnx")

        prefill_model = Cosmos3MoTContextPrefillTask().build(
            Cosmos3MoTContextPrefillModel(tf_cfg), tf_cfg, dtype=compute_dtype
        )["context_prefill"]
        bind_safetensors_external_data(
            prefill_model,
            tf_index,
            model_dir=tf_dir,
            key_map=_tf_key_map,
            compute_dtype=compute_dtype,
        )
        exported["context_prefill"] = save_zero_copy_onnx(
            prefill_model, tf_dir / "context_prefill.onnx"
        )

        denoiser_model = Cosmos3MoTDenoiserTask().build(
            Cosmos3MoTDenoiserModel(tf_cfg), tf_cfg, dtype=compute_dtype
        )["denoiser"]
        bind_safetensors_external_data(
            denoiser_model,
            tf_index,
            model_dir=tf_dir,
            key_map=_tf_key_map,
            compute_dtype=compute_dtype,
        )
        exported["denoiser"] = save_zero_copy_onnx(denoiser_model, tf_dir / "denoiser.onnx")

        # 2. Wan 2.2 3D Causal VAE encoder & decoder (zero-copy -> vae/*.safetensors)
        vae_dec_model = WanVAETask().build(
            AutoencoderKLWanDecoderModel(vae_cfg, denormalize_latents=True),
            vae_cfg,
            dtype=compute_dtype,
        )["decoder"]
        bind_safetensors_external_data(
            vae_dec_model, vae_index, model_dir=vae_dir, compute_dtype=compute_dtype
        )
        exported["vae_decoder"] = save_zero_copy_onnx(vae_dec_model, vae_dir / "decoder.onnx")

        if include_vae_encoder:
            vae_enc_model = WanVAETask().build(
                AutoencoderKLWanEncoderModel(vae_cfg, normalize_latents=True),
                vae_cfg,
                dtype=compute_dtype,
            )["encoder"]
            bind_safetensors_external_data(
                vae_enc_model, vae_index, model_dir=vae_dir, compute_dtype=compute_dtype
            )
            exported["vae_encoder"] = save_zero_copy_onnx(
                vae_enc_model, vae_dir / "encoder.onnx"
            )

        # 3. Cosmos3 AVAE 48 kHz Stereo Audio Decoder (zero-copy in-graph weight_norm!)
        if has_audio and aud_cfg is not None and aud_index is not None:
            aud_model = Cosmos3AudioDecoderTask().build(
                Cosmos3AudioDecoderModel(aud_cfg), aud_cfg, dtype=compute_dtype
            )["audio_decoder"]
            bind_safetensors_external_data(
                aud_model, aud_index, model_dir=aud_dir, compute_dtype=compute_dtype
            )
            exported["audio_decoder"] = save_zero_copy_onnx(
                aud_model, aud_dir / "audio_decoder.onnx"
            )

        # 4. Tiny pure-ONNX workflow orchestration ops (no external data!)
        ops_dir = root / "workflow_ops"
        ops_dir.mkdir(parents=True, exist_ok=True)
        temporal_margin = int(tf_raw.get("unified_3d_mrope_temporal_modality_margin", 1))
        base_fps = float(tf_raw.get("base_fps", 24.0))
        sound_latent_fps = float(tf_raw.get("sound_latent_fps", 25.0))

        for mod in ("image", "video", "video_audio", "action"):
            prep = _build_prepare_generation_graph(
                config=tf_cfg,
                vae_config=vae_cfg,
                temporal_margin=temporal_margin,
                base_fps=base_fps,
                sound_latent_fps=sound_latent_fps,
                flow_shift=flow_shift,
                num_train_timesteps=num_train_timesteps,
                modality=mod,
            )
            exported[f"prepare_{mod}"] = save_zero_copy_onnx(
                prep, ops_dir / f"prepare_{mod}.onnx"
            )

        exported["euler_cfg_step"] = save_zero_copy_onnx(
            _build_euler_cfg_step_graph(
                config=tf_cfg, num_train_timesteps=num_train_timesteps
            ),
            ops_dir / "euler_cfg_step.onnx",
        )
        exported["unpatchify_outputs"] = save_zero_copy_onnx(
            _build_unpatchify_outputs_graph(config=tf_cfg),
            ops_dir / "unpatchify_outputs.onnx",
        )
        exported["first_frame"] = save_zero_copy_onnx(
            _build_first_frame_graph(),
            ops_dir / "first_frame.onnx",
        )
        exported["init_reasoner_kv"] = save_zero_copy_onnx(
            _build_init_reasoner_kv_graph(config=tf_cfg, kv_cache_capacity=kv_cache_capacity),
            ops_dir / "init_reasoner_kv.onnx",
        )

    # 5. Discover tokenizer artifact and special token IDs
    tokenizer_rel = (
        "tokenizer.json"
        if (root / "tokenizer.json").is_file()
        else "text_tokenizer/tokenizer.json"
    )
    eos_ids = [151645]
    bos_id = None
    gen_cfg_path = root / "generation_config.json"
    if gen_cfg_path.is_file():
        with gen_cfg_path.open() as f:
            gc = json.load(f)
        raw_eos = gc.get("eos_token_id")
        if isinstance(raw_eos, int):
            eos_ids = [raw_eos]
        elif isinstance(raw_eos, list) and raw_eos:
            eos_ids = [int(x) for x in raw_eos]
        if isinstance(gc.get("bos_token_id"), int):
            bos_id = int(gc["bos_token_id"])

    with override_flags(experimental_opset29=use_opset29), build_context(std_caps):
        exported["reasoner_step_next"] = save_zero_copy_onnx(
            _build_reasoner_step_next_graph(
                eos_token_ids=eos_ids, kv_cache_capacity=kv_cache_capacity
            ),
            ops_dir / "reasoner_step_next.onnx",
        )

    meta = _build_full_checkpoint_metadata(
        config=tf_cfg,
        tokenizer_relpath=tokenizer_rel,
        eos_token_ids=eos_ids,
        bos_token_id=bos_id,
        has_vae_encoder=include_vae_encoder,
        has_audio_decoder=has_audio,
        default_steps=default_steps,
        default_guidance_scale=default_guidance_scale,
        kv_cache_capacity=kv_cache_capacity,
    )
    meta_path = root / "inference_metadata.yaml"
    with meta_path.open("w") as f:
        yaml.safe_dump(meta, f, sort_keys=False)
    exported["inference_metadata"] = meta_path
    return exported
