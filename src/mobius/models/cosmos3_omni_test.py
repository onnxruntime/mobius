# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Unit tests for the Cosmos3-Omni reasoner weight translation."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

# tests/_test_configs.py provides the tiny cosmos3_omni ArchitectureConfig.
_TESTS_DIR = Path(__file__).resolve().parents[3] / "tests"
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))

from _test_configs import VL_CONFIGS, _base_config  # noqa: E402

from mobius.models.cosmos3_omni import Cosmos3OmniReasonerModel  # noqa: E402


def _tiny_reasoner() -> Cosmos3OmniReasonerModel:
    overrides = next(o for mt, o, _ in VL_CONFIGS if mt == "cosmos3_omni")
    return Cosmos3OmniReasonerModel(_base_config(**overrides))


def test_self_attn_renames_collapse_to_hf_names():
    """Native ``to_{q,k,v,out}`` / ``norm_{q,k}`` map to HF Qwen3-VL names."""
    module = _tiny_reasoner()
    sd = {
        "layers.0.self_attn.to_q.weight": torch.zeros(1),
        "layers.0.self_attn.to_k.weight": torch.zeros(1),
        "layers.0.self_attn.to_v.weight": torch.zeros(1),
        "layers.0.self_attn.to_out.weight": torch.zeros(1),
        "layers.0.self_attn.norm_q.weight": torch.zeros(1),
        "layers.0.self_attn.norm_k.weight": torch.zeros(1),
    }
    out = set(module.preprocess_weights(sd))
    # Native diffusers-style names must not survive the translation.
    assert not any("to_out" in k or "to_q" in k or "norm_q" in k for k in out)
    assert any(k.endswith("self_attn.q_proj.weight") for k in out)
    assert any(k.endswith("self_attn.o_proj.weight") for k in out)
    assert any(k.endswith("self_attn.q_norm.weight") for k in out)


def test_diffusers_style_to_out_sequential_maps_to_single_o_proj():
    """A diffusers-style ``to_out.0.weight`` collapses to ``o_proj.weight``.

    diffusers wraps the attention output projection in an ``nn.Sequential``
    ([Linear, Dropout]), producing ``...to_out.0.weight``.  The rename must
    yield the single HF ``o_proj.weight`` — never ``o_proj.0.weight``.
    """
    module = _tiny_reasoner()
    out = set(
        module.preprocess_weights({"layers.0.self_attn.to_out.0.weight": torch.zeros(1)})
    )
    assert any(k.endswith("self_attn.o_proj.weight") for k in out)
    assert not any("o_proj.0" in k or "to_out" in k for k in out)


# ---------------------------------------------------------------------------
# Full Omnimodal Cosmos3-Nano Parity & Opset 29 ONNX-Standard Tests
# ---------------------------------------------------------------------------


def _run_ort(model, feeds: dict) -> list:
    import onnx
    import onnx_ir as ir
    import onnxruntime as ort

    proto = ir.to_proto(model)
    onnx.checker.check_model(proto)
    sess = ort.InferenceSession(proto.SerializeToString(), providers=["CPUExecutionProvider"])
    return sess.run(None, feeds)


def test_cosmos3_mot_split_prefill_and_denoiser_matches_diffusers_all_modalities():
    """Exact PyTorch parity for MoT context_prefill and denoiser across all modalities."""
    import numpy as np
    from diffusers.models.transformers.transformer_cosmos3 import Cosmos3OmniTransformer

    from mobius import build_from_module
    from mobius.integrations._weight_loading import apply_weights
    from mobius.models.cosmos3_omni import (
        Cosmos3MoTContextPrefillModel,
        Cosmos3MoTDenoiserModel,
        Cosmos3OmniConfig,
    )

    torch.manual_seed(7)
    pt_model = Cosmos3OmniTransformer(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        vocab_size=64,
        rope_axes_dim=(2, 1, 1),
        patch_latent_dim=16,
        latent_channel=4,
        latent_patch_size=2,
        sound_gen=True,
        sound_dim=6,
        action_gen=True,
        action_dim=5,
        num_embodiment_domains=4,
        qk_norm_for_text=True,
    ).eval()

    cfg = Cosmos3OmniConfig.from_diffusers(pt_model.config)
    sd = {k: v.detach().float() for k, v in pt_model.state_dict().items()}

    prefill_mod = Cosmos3MoTContextPrefillModel(cfg)
    denoiser_mod = Cosmos3MoTDenoiserModel(cfg)

    prefill_pkg = build_from_module(
        prefill_mod,
        cfg,
        task="cosmos3-mot-context-prefill",
        execution_provider="onnx-standard",
    )
    denoiser_pkg = build_from_module(
        denoiser_mod, cfg, task="cosmos3-mot-denoiser", execution_provider="onnx-standard"
    )
    apply_weights(prefill_pkg["context_prefill"], prefill_mod.preprocess_weights(sd))
    apply_weights(denoiser_pkg["denoiser"], denoiser_mod.preprocess_weights(sd))

    # Build a full Vision + Sound + Action step (plus Vision-only test below!)
    und_len = 5
    input_ids = torch.tensor([1, 4, 7, 12, 3], dtype=torch.long)
    text_indexes = torch.arange(und_len, dtype=torch.long)

    # Vision latent: [1, C=4, T=2, H=2, W=2] -> patch_size=2 -> 2*1*1 = 2 tokens, frame 0 clean, frame 1 noisy
    vision_latent = torch.randn(1, 4, 2, 2, 2)
    vision_shapes = [(2, 1, 1)]
    n_vis = 2
    vis_seq_idx = torch.arange(und_len, und_len + n_vis, dtype=torch.long)
    vis_noisy_frames = [torch.tensor([1], dtype=torch.long)]
    vis_mse_idx = torch.tensor([und_len + 1], dtype=torch.long)
    vis_ts = torch.tensor([500.0], dtype=torch.float32)

    # Sound latent: [C=6, T=3], all 3 noisy
    sound_latent = torch.randn(6, 3)
    sound_shapes = [(3, 1, 1)]
    n_snd = 3
    snd_seq_idx = torch.arange(und_len + n_vis, und_len + n_vis + n_snd, dtype=torch.long)
    snd_noisy_frames = [torch.arange(n_snd, dtype=torch.long)]
    snd_mse_idx = snd_seq_idx.clone()
    snd_ts = torch.full((n_snd,), 500.0, dtype=torch.float32)

    # Action latent: [T=2, D=5], domain_id=2, frame 0 clean, frame 1 noisy
    action_latent = torch.randn(2, 5)
    action_shapes = [(2, 1, 1)]
    n_act = 2
    act_seq_idx = torch.arange(
        und_len + n_vis + n_snd, und_len + n_vis + n_snd + n_act, dtype=torch.long
    )
    act_noisy_frames = [torch.tensor([1], dtype=torch.long)]
    act_mse_idx = torch.tensor([und_len + n_vis + n_snd + 1], dtype=torch.long)
    act_ts = torch.tensor([500.0], dtype=torch.float32)
    act_domain_id = torch.tensor([2], dtype=torch.long)

    seq_len = und_len + n_vis + n_snd + n_act
    pos_ids = (
        torch.arange(seq_len, dtype=torch.float32).unsqueeze(0).expand(3, -1).contiguous()
    )

    with torch.no_grad():
        pt_out = pt_model(
            input_ids=input_ids,
            text_indexes=text_indexes,
            position_ids=pos_ids,
            und_len=und_len,
            sequence_length=seq_len,
            vision_tokens=[vision_latent],
            vision_token_shapes=vision_shapes,
            vision_sequence_indexes=vis_seq_idx,
            vision_mse_loss_indexes=vis_mse_idx,
            vision_timesteps=vis_ts,
            vision_noisy_frame_indexes=vis_noisy_frames,
            sound_tokens=[sound_latent],
            sound_token_shapes=sound_shapes,
            sound_sequence_indexes=snd_seq_idx,
            sound_mse_loss_indexes=snd_mse_idx,
            sound_timesteps=snd_ts,
            sound_noisy_frame_indexes=snd_noisy_frames,
            action_tokens=[action_latent],
            action_token_shapes=action_shapes,
            action_sequence_indexes=act_seq_idx,
            action_mse_loss_indexes=act_mse_idx,
            action_timesteps=act_ts,
            action_noisy_frame_indexes=act_noisy_frames,
            action_domain_ids=[act_domain_id],
        )

    # 1) Run ONNX context_prefill ONCE!
    kv_outs = _run_ort(
        prefill_pkg["context_prefill"],
        {
            "input_ids": input_ids.numpy(),
            "und_position_ids": pos_ids[:, :und_len].numpy(),
        },
    )
    kv_feeds = {}
    for layer_idx in range(cfg.num_hidden_layers):
        kv_feeds[f"und_kv.{layer_idx}.key"] = kv_outs[2 * layer_idx]
        kv_feeds[f"und_kv.{layer_idx}.value"] = kv_outs[2 * layer_idx + 1]

    # 2) Patchify vision & run ONNX denoiser (Vision + Sound + Action)
    vis_patches, _ = pt_model._patchify_and_pack_latents([vision_latent])
    den_outs = _run_ort(
        denoiser_pkg["denoiser"],
        {
            "vision_patches": vis_patches.numpy(),
            "vision_timesteps": np.array([0.0, 500.0], dtype=np.float32),
            "vision_noisy_mask": np.array([[0.0], [1.0]], dtype=np.float32),
            "gen_position_ids": pos_ids[:, und_len:].numpy(),
            "sound_tokens": sound_latent.T.contiguous().numpy(),
            "sound_timesteps": np.full((n_snd,), 500.0, dtype=np.float32),
            "sound_noisy_mask": np.ones((n_snd, 1), dtype=np.float32),
            "action_tokens": action_latent.numpy(),
            "action_timesteps": np.array([0.0, 500.0], dtype=np.float32),
            "action_noisy_mask": np.array([[0.0], [1.0]], dtype=np.float32),
            "action_domain_ids": np.full((n_act,), 2, dtype=np.int64),
            **kv_feeds,
        },
    )
    v_pred, s_pred, a_pred = den_outs

    # Compare noisy frame 1 of vision, all 3 sound frames, and noisy frame 1 of action!
    pt_v_patches, _ = pt_model._patchify_and_pack_latents(pt_out.sample)
    np.testing.assert_allclose(v_pred[1], pt_v_patches[1].numpy(), atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(s_pred.T, pt_out.sound[0].numpy(), atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(a_pred[1], pt_out.action[0][1].numpy(), atol=1e-4, rtol=1e-4)

    # 3) Verify Vision-only mode (empty sound & action tensors) reuses the EXACT same cached KV!
    with torch.no_grad():
        pt_vis_only = pt_model(
            input_ids=input_ids,
            text_indexes=text_indexes,
            position_ids=pos_ids[:, : und_len + n_vis],
            und_len=und_len,
            sequence_length=und_len + n_vis,
            vision_tokens=[vision_latent],
            vision_token_shapes=vision_shapes,
            vision_sequence_indexes=vis_seq_idx,
            vision_mse_loss_indexes=vis_mse_idx,
            vision_timesteps=vis_ts,
            vision_noisy_frame_indexes=vis_noisy_frames,
        )
    den_vis_only = _run_ort(
        denoiser_pkg["denoiser"],
        {
            "vision_patches": vis_patches.numpy(),
            "vision_timesteps": np.array([0.0, 500.0], dtype=np.float32),
            "vision_noisy_mask": np.array([[0.0], [1.0]], dtype=np.float32),
            "gen_position_ids": pos_ids[:, und_len : und_len + n_vis].numpy(),
            "sound_tokens": np.zeros((0, cfg.sound_dim), dtype=np.float32),
            "sound_timesteps": np.zeros((0,), dtype=np.float32),
            "sound_noisy_mask": np.zeros((0, 1), dtype=np.float32),
            "action_tokens": np.zeros((0, cfg.action_dim), dtype=np.float32),
            "action_timesteps": np.zeros((0,), dtype=np.float32),
            "action_noisy_mask": np.zeros((0, 1), dtype=np.float32),
            "action_domain_ids": np.zeros((0,), dtype=np.int64),
            **kv_feeds,
        },
    )
    pt_vo_patches, _ = pt_model._patchify_and_pack_latents(pt_vis_only.sample)
    np.testing.assert_allclose(
        den_vis_only[0][1], pt_vo_patches[1].numpy(), atol=1e-4, rtol=1e-4
    )

    # 4) Verify use_und_k_norm_for_gen=True with qk_norm_for_text=False matches Diffusers!
    torch.manual_seed(29)
    pt_knorm = Cosmos3OmniTransformer(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        vocab_size=64,
        rope_axes_dim=(2, 1, 1),
        patch_latent_dim=16,
        latent_channel=4,
        latent_patch_size=2,
        sound_gen=False,
        action_gen=False,
        qk_norm_for_text=False,
        use_und_k_norm_for_gen=True,
    ).eval()
    cfg_k = Cosmos3OmniConfig.from_diffusers(pt_knorm.config)
    sd_k = {k: v.detach().float() for k, v in pt_knorm.state_dict().items()}
    from mobius.models.cosmos3_omni import Cosmos3OmniTransformerModel

    comb_mod = Cosmos3OmniTransformerModel(cfg_k)
    comb_pkg = build_from_module(
        comb_mod, cfg_k, task="cosmos3-omni-transformer", execution_provider="onnx-standard"
    )
    comb_weights = comb_mod.preprocess_weights(sd_k)
    for sub_model in comb_pkg.values():
        apply_weights(sub_model, comb_weights)
    with torch.no_grad():
        pt_k_out = pt_knorm(
            input_ids=input_ids,
            text_indexes=text_indexes,
            position_ids=pos_ids[:, : und_len + n_vis],
            und_len=und_len,
            sequence_length=und_len + n_vis,
            vision_tokens=[vision_latent],
            vision_token_shapes=vision_shapes,
            vision_sequence_indexes=vis_seq_idx,
            vision_mse_loss_indexes=vis_mse_idx,
            vision_timesteps=vis_ts,
            vision_noisy_frame_indexes=vis_noisy_frames,
        )
    kv_k = _run_ort(
        comb_pkg["context_prefill"],
        {"input_ids": input_ids.numpy(), "und_position_ids": pos_ids[:, :und_len].numpy()},
    )
    (v_k_out,) = _run_ort(
        comb_pkg["denoiser"],
        {
            "vision_patches": vis_patches.numpy(),
            "vision_timesteps": np.array([0.0, 500.0], dtype=np.float32),
            "vision_noisy_mask": np.array([[0.0], [1.0]], dtype=np.float32),
            "gen_position_ids": pos_ids[:, und_len : und_len + n_vis].numpy(),
            "und_kv.0.key": kv_k[0],
            "und_kv.0.value": kv_k[1],
        },
    )
    pt_k_patches, _ = pt_knorm._patchify_and_pack_latents(pt_k_out.sample)
    np.testing.assert_allclose(v_k_out[1], pt_k_patches[1].numpy(), atol=1e-4, rtol=1e-4)


def test_cosmos3_audio_decoder_matches_diffusers_oobleck_avae():
    """Exact PyTorch parity for weight-norm-folded ONNX Oobleck audio decoder."""
    import numpy as np
    from diffusers.models.autoencoders.autoencoder_cosmos3_audio import (
        Cosmos3AVAEAudioTokenizer,
    )

    from mobius import build_from_module
    from mobius.integrations._weight_loading import apply_weights
    from mobius.models.cosmos3_audio_vae import (
        Cosmos3AudioDecoderModel,
        Cosmos3AudioVAEConfig,
    )

    torch.manual_seed(11)
    pt_audio = Cosmos3AVAEAudioTokenizer(
        vocoder_input_dim=8,
        dec_dim=4,
        dec_c_mults=(1, 2),
        dec_strides=(2, 5),
        dec_out_channels=2,
        encoder_enabled=False,
    ).eval()
    cfg = Cosmos3AudioVAEConfig.from_diffusers(pt_audio.config)
    mod = Cosmos3AudioDecoderModel(cfg)
    pkg = build_from_module(
        mod, cfg, task="cosmos3-audio-decoder", execution_provider="onnx-standard"
    )
    sd = {k: v.detach().float() for k, v in pt_audio.state_dict().items()}
    apply_weights(pkg["audio_decoder"], mod.preprocess_weights(sd))

    latents = torch.randn(1, 8, 4)
    with torch.no_grad():
        expected = pt_audio.decode(latents).numpy()
    (actual,) = _run_ort(pkg["audio_decoder"], {"latents": latents.numpy()})
    np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=1e-4)


def test_wan22_vae_decoder_and_encoder_match_diffusers_for_single_frame_and_video():
    """Exact PyTorch parity for Wan 2.2 and Wan 2.1 VAE across T=1, 3, 5, 7 and opset 29."""
    import numpy as np
    import onnx
    import onnx_ir as ir
    from diffusers.models.autoencoders.autoencoder_kl_wan import AutoencoderKLWan

    from mobius import build_from_module
    from mobius._flags import override_flags
    from mobius.integrations._weight_loading import apply_weights
    from mobius.models.wan_vae import (
        AutoencoderKLWanDecoderModel,
        AutoencoderKLWanEncoderModel,
        WanVAEConfig,
    )

    # 1) Wan 2.2 with BOTH temporal downsample/upsample stages enabled (4x temporal compression)
    torch.manual_seed(19)
    pt_vae = AutoencoderKLWan(
        base_dim=4,
        decoder_base_dim=4,
        z_dim=4,
        dim_mult=[1, 2, 2],
        num_res_blocks=1,
        temperal_downsample=[True, True],
        is_residual=True,
        in_channels=12,
        out_channels=12,
        patch_size=2,
        scale_factor_spatial=8,
        scale_factor_temporal=4,
        latents_mean=[0.1, -0.2, 0.3, -0.1],
        latents_std=[0.8, 1.2, 0.9, 1.1],
    ).eval()

    cfg = WanVAEConfig.from_diffusers(pt_vae.config)
    sd = {k: v.detach().float() for k, v in pt_vae.state_dict().items()}

    enc_mod = AutoencoderKLWanEncoderModel(cfg, normalize_latents=False)
    dec_mod = AutoencoderKLWanDecoderModel(cfg, denormalize_latents=False)
    enc_pkg = build_from_module(
        enc_mod, cfg, task="wan-vae", execution_provider="onnx-standard"
    )
    dec_pkg = build_from_module(
        dec_mod, cfg, task="wan-vae", execution_provider="onnx-standard"
    )
    apply_weights(enc_pkg["encoder"], enc_mod.preprocess_weights(sd))
    apply_weights(dec_pkg["decoder"], dec_mod.preprocess_weights(sd))

    # Encoder parity on T=1 (image), T=3 (short), T=5 (exact 4x), and T=7 (partial chunk)
    for num_frames in (1, 3, 5, 7):
        clip = torch.randn(1, 3, num_frames, 16, 16)
        with torch.no_grad():
            pt_lat = pt_vae.encode(clip).latent_dist.mode()
        (onnx_lat,) = _run_ort(enc_pkg["encoder"], {"sample": clip.numpy()})
        np.testing.assert_allclose(onnx_lat, pt_lat.numpy(), atol=1e-4, rtol=1e-4)

    # Decoder parity on latent T=1 (image) and T=2 (5-frame video) + [-1, 1] clamping
    for lat_frames in (1, 2):
        lat = torch.randn(1, 4, lat_frames, 2, 2) * 2.0
        with torch.no_grad():
            pt_rec = pt_vae.decode(lat).sample.clamp(-1.0, 1.0)
        (onnx_rec,) = _run_ort(dec_pkg["decoder"], {"latent": lat.numpy()})
        np.testing.assert_allclose(onnx_rec, pt_rec.numpy(), atol=1e-4, rtol=1e-4)
        assert float(onnx_rec.min()) >= -1.0 - 1e-6 and float(onnx_rec.max()) <= 1.0 + 1e-6

    # Verify full ONNX checker passes for Wan 2.2 encoder & decoder at opset 29!
    with override_flags(experimental_opset29=True):
        enc29 = build_from_module(
            AutoencoderKLWanEncoderModel(cfg, normalize_latents=False),
            cfg,
            task="wan-vae",
            execution_provider="onnx-standard",
        )
        dec29 = build_from_module(
            AutoencoderKLWanDecoderModel(cfg, denormalize_latents=False),
            cfg,
            task="wan-vae",
            execution_provider="onnx-standard",
        )
    apply_weights(enc29["encoder"], enc_mod.preprocess_weights(sd))
    apply_weights(dec29["decoder"], dec_mod.preprocess_weights(sd))
    assert enc29["encoder"].graph.opset_imports[""] == 29
    assert dec29["decoder"].graph.opset_imports[""] == 29
    onnx.checker.check_model(ir.to_proto(enc29["encoder"]))
    onnx.checker.check_model(ir.to_proto(dec29["decoder"]))

    # 2) Wan 2.1 non-residual decoder (is_residual=False, patch_size=1, upsamplers.0 layout)
    torch.manual_seed(23)
    pt_wan21 = AutoencoderKLWan(
        base_dim=4,
        decoder_base_dim=4,
        z_dim=4,
        dim_mult=[1, 2],
        num_res_blocks=1,
        temperal_downsample=[False],
        is_residual=False,
        in_channels=3,
        out_channels=3,
        patch_size=1,
        scale_factor_spatial=2,
        scale_factor_temporal=1,
        latents_mean=[0.0] * 4,
        latents_std=[1.0] * 4,
    ).eval()
    cfg21 = WanVAEConfig.from_diffusers(pt_wan21.config)
    sd21 = {k: v.detach().float() for k, v in pt_wan21.state_dict().items()}
    dec21_mod = AutoencoderKLWanDecoderModel(cfg21, denormalize_latents=False)
    dec21_pkg = build_from_module(
        dec21_mod, cfg21, task="wan-vae", execution_provider="onnx-standard"
    )
    apply_weights(dec21_pkg["decoder"], dec21_mod.preprocess_weights(sd21))
    lat21 = torch.randn(1, 4, 1, 4, 4)
    with torch.no_grad():
        pt21_rec = pt_wan21.decode(lat21).sample.clamp(-1.0, 1.0)
    (onnx21_rec,) = _run_ort(dec21_pkg["decoder"], {"latent": lat21.numpy()})
    np.testing.assert_allclose(onnx21_rec, pt21_rec.numpy(), atol=1e-4, rtol=1e-4)


def test_cosmos3_opset29_export_and_v127_world_model_metadata_schema():
    """Verify opset 29 onnx-standard export and schema v1.27 JSON Schema validation."""
    import json

    from mobius import build_from_module
    from mobius._flags import override_flags
    from mobius.integrations.onnx_genai import (
        WorldModelMetadataSpec,
        build_world_model_workflow_metadata,
    )
    from mobius.models.cosmos3_omni import Cosmos3MoTContextPrefillModel, Cosmos3OmniConfig

    cfg = Cosmos3OmniConfig(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        vocab_size=32,
        rope_axes_dim=(2, 1, 1),
    )
    with override_flags(experimental_opset29=True):
        pkg = build_from_module(
            Cosmos3MoTContextPrefillModel(cfg),
            cfg,
            task="cosmos3-mot-context-prefill",
            execution_provider="onnx-standard",
        )
    model = pkg["context_prefill"]
    assert model.graph.opset_imports[""] == 29

    metadata = build_world_model_workflow_metadata(
        WorldModelMetadataSpec(vocab_size=151936, eos_token_ids=(151645,), bos_token_id=151643)
    )
    assert metadata["schema_version"] == "v1.27"
    assert set(metadata["pipeline"]["additional_workflows"]) == {
        "generate_image",
        "generate_video",
        "generate_video_audio",
        "generate_action",
    }

    # Validate against the synced v1.27 JSON schema.
    schema_path = (
        Path(__file__).resolve().parents[1]
        / "integrations"
        / "onnx_genai"
        / "_schema"
        / "inference_metadata.schema.json"
    )
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    try:
        import jsonschema

        jsonschema.validate(instance=metadata, schema=schema)
    except ImportError:
        # jsonschema is optional; assert core v1.27 schema vocabulary directly.
        roles = schema["$defs"]["RuntimeInputRole"]["enum"]
        for expected_role in (
            "num_frames",
            "fps",
            "enable_audio",
            "action_input",
            "action_domain_id",
            "action_chunk_size",
            "video_media",
        ):
            assert expected_role in roles
        assert "action" in schema["$defs"]["WorkflowOutputRole"]["enum"]


def test_audio_decoder_in_graph_weight_norm_matches_diffusers_zero_copy_safetensors(tmp_path):
    """In-graph weight_norm binds zero-copy to SafeTensors and matches PyTorch."""
    import numpy as np
    import onnx
    import onnx_ir as ir
    import onnxruntime as ort
    from diffusers.models.autoencoders.autoencoder_cosmos3_audio import (
        Cosmos3AVAEAudioTokenizer,
    )
    from safetensors.torch import save_file

    from mobius import build_from_module
    from mobius.integrations._safetensors_external import (
        SafetensorsHeaderIndex,
        bind_safetensors_external_data,
        save_zero_copy_onnx,
    )
    from mobius.models.cosmos3_audio_vae import Cosmos3AudioDecoderModel, Cosmos3AudioVAEConfig

    torch.manual_seed(31)
    pt_audio = Cosmos3AVAEAudioTokenizer(
        vocoder_input_dim=8,
        dec_dim=4,
        dec_c_mults=(1, 2),
        dec_strides=(2, 5),
        dec_out_channels=2,
        encoder_enabled=False,
    ).eval()

    st_path = tmp_path / "diffusion_pytorch_model.safetensors"
    sd = {k: v.detach().float().contiguous() for k, v in pt_audio.state_dict().items()}
    save_file(sd, str(st_path))

    cfg = Cosmos3AudioVAEConfig.from_diffusers(pt_audio.config)
    cfg.weight_norm = True
    mod = Cosmos3AudioDecoderModel(cfg)
    pkg = build_from_module(
        mod, cfg, task="cosmos3-audio-decoder", execution_provider="onnx-standard"
    )
    index = SafetensorsHeaderIndex.from_directory(tmp_path)
    bound = bind_safetensors_external_data(
        pkg["audio_decoder"], index, model_dir=tmp_path, compute_dtype=ir.DataType.FLOAT
    )
    assert len(bound) > 0
    out_onnx = save_zero_copy_onnx(pkg["audio_decoder"], tmp_path / "audio_decoder.onnx")

    # Zero new external data files were created.
    files = sorted(p.name for p in tmp_path.iterdir())
    assert files == ["audio_decoder.onnx", "diffusion_pytorch_model.safetensors"]

    onnx.checker.check_model(str(out_onnx))
    latents = torch.randn(1, 8, 4)
    with torch.no_grad():
        expected = pt_audio.decode(latents).numpy()
    sess = ort.InferenceSession(str(out_onnx), providers=["CPUExecutionProvider"])
    (actual,) = sess.run(None, {"latents": latents.numpy()})
    np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=1e-4)


def test_bind_safetensors_bf16_zero_copy_preserves_original_file_and_runs_in_ort(tmp_path):
    """BF16 SafeTensors weights bind zero-copy with Cast(BF16->F32) and create no .data files."""
    import numpy as np
    import onnx
    import onnx_ir as ir
    import onnxruntime as ort
    from safetensors.torch import save_file

    from mobius import build_from_module
    from mobius.integrations._safetensors_external import (
        SafetensorsHeaderIndex,
        bind_safetensors_external_data,
        save_zero_copy_onnx,
    )
    from mobius.models.cosmos3_omni import Cosmos3MoTContextPrefillModel, Cosmos3OmniConfig

    torch.manual_seed(37)
    cfg = Cosmos3OmniConfig(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        vocab_size=32,
        rope_axes_dim=(2, 1, 1),
    )
    mod = Cosmos3MoTContextPrefillModel(cfg)
    pkg = build_from_module(
        mod, cfg, task="cosmos3-mot-context-prefill", execution_provider="onnx-standard"
    )
    model = pkg["context_prefill"]

    # Create BF16 safetensors matching every unbound weight initializer in the graph.
    st_tensors = {
        name: torch.randn(*[int(d) for d in val.shape], dtype=torch.bfloat16) * 0.1
        for name, val in model.graph.initializers.items()
        if val.const_value is None
    }
    st_path = tmp_path / "diffusion_pytorch_model.safetensors"
    save_file(st_tensors, str(st_path))

    index = SafetensorsHeaderIndex.from_directory(tmp_path)
    bind_safetensors_external_data(
        model, index, model_dir=tmp_path, compute_dtype=ir.DataType.FLOAT
    )
    # Also verify ModelPackage.save() respects mobius.safetensors.original_external_data == "1"
    out_onnx = save_zero_copy_onnx(model, tmp_path / "context_prefill.onnx")
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "context_prefill.onnx",
        "diffusion_pytorch_model.safetensors",
    ]
    onnx.checker.check_model(str(out_onnx))

    sess = ort.InferenceSession(str(out_onnx), providers=["CPUExecutionProvider"])
    ids = np.array([1, 5, 9], dtype=np.int64)
    pos = np.tile(np.arange(3, dtype=np.float32)[None, :], (3, 1))
    k0, v0 = sess.run(None, {"input_ids": ids, "und_position_ids": pos})
    assert k0.shape == (1, 1, 3, 8) and v0.shape == (1, 1, 3, 8)
    assert np.all(np.isfinite(k0)) and np.all(np.isfinite(v0))


def test_cosmos3_reasoner_fixed_capacity_inplace_kv_matches_full_prefill(tmp_path):
    """Fixed-capacity FP16 TensorScatter in-place KV matches full prefill logits."""
    import numpy as np
    import onnx
    import onnx_ir as ir
    import onnxruntime as ort
    from safetensors.torch import save_file

    from mobius._flags import override_flags
    from mobius.integrations._safetensors_external import (
        SafetensorsHeaderIndex,
        bind_safetensors_external_data,
        save_zero_copy_onnx,
    )
    from mobius.models.cosmos3_omni import (
        Cosmos3EmbedTokensModel,
        Cosmos3MoTReasonerModel,
        Cosmos3OmniConfig,
    )
    from mobius.tasks._cosmos3_omni import Cosmos3EmbedTokensTask, Cosmos3MoTReasonerTask

    torch.manual_seed(41)
    cap = 16
    cfg = Cosmos3OmniConfig(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        vocab_size=32,
        rope_axes_dim=(2, 1, 1),
    )
    with override_flags(experimental_opset29=True):
        embed_model = Cosmos3EmbedTokensTask().build(
            Cosmos3EmbedTokensModel(cfg), cfg, dtype=ir.DataType.FLOAT
        )["embed_tokens"]
        reasoner_model = Cosmos3MoTReasonerTask().build(
            Cosmos3MoTReasonerModel(cfg, kv_cache_capacity=cap),
            cfg,
            dtype=ir.DataType.FLOAT,
        )["reasoner"]

    st_tensors: dict[str, torch.Tensor] = {}
    for model in (embed_model, reasoner_model):
        for name, val in model.graph.initializers.items():
            if val.const_value is None and name not in st_tensors:
                st_tensors[name] = (
                    torch.randn(*[int(d) for d in val.shape], dtype=torch.bfloat16) * 0.1
                )
    st_path = tmp_path / "diffusion_pytorch_model.safetensors"
    save_file(st_tensors, str(st_path))

    index = SafetensorsHeaderIndex.from_directory(tmp_path)
    bind_safetensors_external_data(
        embed_model, index, model_dir=tmp_path, compute_dtype=ir.DataType.FLOAT
    )
    bind_safetensors_external_data(
        reasoner_model, index, model_dir=tmp_path, compute_dtype=ir.DataType.FLOAT
    )
    embed_path = save_zero_copy_onnx(embed_model, tmp_path / "embed_tokens.onnx")
    reasoner_path = save_zero_copy_onnx(reasoner_model, tmp_path / "reasoner.onnx")
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "diffusion_pytorch_model.safetensors",
        "embed_tokens.onnx",
        "reasoner.onnx",
    ]
    onnx.checker.check_model(str(embed_path))
    onnx.checker.check_model(str(reasoner_path))
    ops = [n.op_type for n in reasoner_model.graph]
    assert ops.count("TensorScatter") == 2 * cfg.num_hidden_layers
    assert ops.count("ScatterElements") == 0

    embed_sess = ort.InferenceSession(str(embed_path), providers=["CPUExecutionProvider"])
    reasoner_sess = ort.InferenceSession(
        str(reasoner_path), providers=["CPUExecutionProvider"]
    )

    def _empty_kv():
        return {
            f"past_kv.{i}.{k}": np.zeros((1, 1, cap, 8), dtype=np.float16)
            for i in range(cfg.num_hidden_layers)
            for k in ("key", "value")
        }

    # Full 4-token prefill
    full_ids = np.array([[2, 7, 11, 5]], dtype=np.int64)
    (full_emb,) = embed_sess.run(None, {"input_ids": full_ids})
    full_out = reasoner_sess.run(
        None,
        {
            "inputs_embeds": full_emb,
            "position_ids": np.array([[0, 1, 2, 3]], dtype=np.int64),
            **_empty_kv(),
        },
    )
    full_logits = full_out[0]

    # Split: 3-token prefill + 1-token in-place KV decode
    (p_emb,) = embed_sess.run(None, {"input_ids": full_ids[:, :3]})
    p_out = reasoner_sess.run(
        None,
        {
            "inputs_embeds": p_emb,
            "position_ids": np.array([[0, 1, 2]], dtype=np.int64),
            **_empty_kv(),
        },
    )
    kv_state = {}
    for i in range(cfg.num_hidden_layers):
        kv_state[f"past_kv.{i}.key"] = p_out[1 + 2 * i]
        kv_state[f"past_kv.{i}.value"] = p_out[1 + 2 * i + 1]
    (d_emb,) = embed_sess.run(None, {"input_ids": full_ids[:, 3:4]})
    d_out = reasoner_sess.run(
        None,
        {
            "inputs_embeds": d_emb,
            "position_ids": np.array([[3]], dtype=np.int64),
            **kv_state,
        },
    )
    decode_logits = d_out[0]
    np.testing.assert_allclose(decode_logits, full_logits, atol=2e-3, rtol=2e-3)
    assert int(np.argmax(decode_logits)) == int(np.argmax(full_logits))


def test_cosmos3_export_review_regressions(tmp_path):
    """Covers unpatchify layout, INT64 seeds, KV boundary, disabled heads, and SafeTensors bounds."""
    import json
    from pathlib import Path

    import numpy as np
    import pytest

    from mobius._build_context import build_context
    from mobius._execution_providers import ep_registry
    from mobius._flags import override_flags
    from mobius.integrations._safetensors_external import SafetensorsHeaderIndex
    from mobius.integrations.diffusers._cosmos3_export import (
        _build_full_checkpoint_metadata,
        _build_prepare_generation_graph,
        _build_reasoner_step_next_graph,
        _build_unpatchify_outputs_graph,
    )
    from mobius.models.cosmos3_omni import Cosmos3OmniConfig
    from mobius.models.wan_vae import WanVAEConfig

    cfg = Cosmos3OmniConfig(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        vocab_size=32,
        rope_axes_dim=(2, 1, 1),
        latent_channel=2,
        latent_patch_size=2,
        patch_latent_dim=8,
        sound_gen=False,
        action_gen=False,
    )

    # 1. Unpatchify [p, p, C] layout matches Cosmos3 reference, and opset-29 context genuinely emits opset 29.
    with (
        override_flags(experimental_opset29=True),
        build_context(ep_registry.require("onnx-standard")),
    ):
        unpatch29 = _build_unpatchify_outputs_graph(config=cfg)
        assert unpatch29.graph.opset_imports[""] == 29
    unpatch = _build_unpatchify_outputs_graph(config=cfg)
    # One patch [p=2, p=2, C=2] = [0,1, 2,3, 4,5, 6,7] -> channel 0 = [[0,2],[4,6]], channel 1 = [[1,3],[5,7]]
    patches = np.arange(8, dtype=np.float32).reshape(1, 8)
    vis, _, _ = _run_ort(
        unpatch,
        {
            "vision_patches": patches,
            "sound_tokens": np.zeros((0, cfg.sound_dim), dtype=np.float32),
            "action_tokens": np.zeros((0, cfg.action_dim), dtype=np.float32),
            "latent_t": np.array([1], dtype=np.int64),
            "patch_h": np.array([1], dtype=np.int64),
            "patch_w": np.array([1], dtype=np.int64),
        },
    )
    expected = np.array([[[[[0, 2], [4, 6]]], [[[1, 3], [5, 7]]]]], dtype=np.float32)
    np.testing.assert_array_equal(vis, expected)

    # 2. Reasoner KV capacity boundary: slot `capacity - 1` must set continue_loop=False.
    step_next = _build_reasoner_step_next_graph(eos_token_ids=[99], kv_cache_capacity=4)
    logits = np.zeros((1, 32), dtype=np.float32)
    logits[0, 5] = 10.0
    tok, next_pos, cont = _run_ort(
        step_next,
        {"logits": logits, "position_ids": np.array([[3]], dtype=np.int64)},
    )
    assert int(tok[0, 0]) == 5 and int(next_pos[0, 0]) == 4 and bool(cont[0]) is False

    # 3. Large and adjacent INT64 seeds yield distinct non-constant noise.
    prep = _build_prepare_generation_graph(
        config=cfg,
        vae_config=WanVAEConfig(),
        temporal_margin=1,
        base_fps=24.0,
        sound_latent_fps=25.0,
        flow_shift=1.0,
        num_train_timesteps=1000.0,
        modality="image",
    )

    def _vis_for_seed(s: int) -> np.ndarray:
        return _run_ort(
            prep,
            {
                "prompt_ids": np.array([[1, 2, 3]], dtype=np.int64),
                "negative_prompt_ids": np.array([[1]], dtype=np.int64),
                "seed": np.array([s], dtype=np.int64),
                "steps": np.array([2], dtype=np.int64),
                "width": np.array([64], dtype=np.int64),
                "height": np.array([64], dtype=np.int64),
            },
        )[6]

    z_big = _vis_for_seed(1 << 60)
    # 4. Murmur3-32 white-noise check: adjacent patches and power-of-two row strides
    #    must have near-zero autocorrelation (regression guard for LCG stripe resonance).
    z_grid = _run_ort(
        prep,
        {
            "prompt_ids": np.array([[1, 2, 3]], dtype=np.int64),
            "negative_prompt_ids": np.array([[1]], dtype=np.int64),
            "seed": np.array([42], dtype=np.int64),
            "steps": np.array([2], dtype=np.int64),
            "width": np.array([256], dtype=np.int64),
            "height": np.array([256], dtype=np.int64),
        },
    )[6].reshape(8, 8, cfg.patch_latent_dim)
    for lag_name, a, b in [
        ("horiz", z_grid[:, :-1, :].ravel(), z_grid[:, 1:, :].ravel()),
        ("vert", z_grid[:-1, :, :].ravel(), z_grid[1:, :, :].ravel()),
        ("elem", z_grid.ravel()[:-1], z_grid.ravel()[1:]),
    ]:
        corr = float(np.corrcoef(a, b)[0, 1])
        assert abs(corr) < 0.15, (
            f"Murmur3-32 noise {lag_name} autocorrelation too high: {corr}"
        )
    assert np.unique(z_big).size > 16
    assert not np.allclose(_vis_for_seed(123456789), _vis_for_seed(123456790))

    # 4. Disabled sound/action metadata includes `components: {}` and passes v1.27 JSON Schema.
    meta = _build_full_checkpoint_metadata(
        config=cfg,
        tokenizer_relpath="tokenizer.json",
        eos_token_ids=[31],
        bos_token_id=1,
        has_vae_encoder=False,
        has_audio_decoder=False,
    )
    for wf in meta["pipeline"]["additional_workflows"].values():
        assert "components" in wf
    schema_path = (
        Path(__file__).resolve().parents[1]
        / "integrations"
        / "onnx_genai"
        / "_schema"
        / "inference_metadata.schema.json"
    )
    try:
        import jsonschema

        jsonschema.validate(instance=meta, schema=json.loads(schema_path.read_text()))
    except ImportError:
        pass

    # 5. SafeTensors header validation rejects bad spans.
    bad_path = tmp_path / "bad.safetensors"
    bad_hdr = json.dumps(
        {"x": {"dtype": "F32", "shape": [1], "data_offsets": [0, 8]}}
    ).encode()
    bad_path.write_bytes(len(bad_hdr).to_bytes(8, "little") + bad_hdr + b"\x00" * 8)
    with pytest.raises(ValueError, match="does not match"):
        SafetensorsHeaderIndex.from_files([bad_path])
