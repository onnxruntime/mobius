# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Tests for the Mamba-3 SISO causal LM (mamba-ssm ``MambaLMHeadModel`` format)."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from mobius import build_from_module
from mobius._configs import Mamba3Config
from mobius._registry import registry
from mobius._testing.ort_inference import OnnxModelSession
from mobius.components._mamba3_test import reference as scan_reference
from mobius.integrations.transformers._config_resolver import (
    _default_task_for_model,
    _model_type_from_mamba_ssm,
    _try_load_config_json,
)
from mobius.models.mamba3 import Mamba3CausalLMModel
from mobius.tasks import SSM3CausalLMTask

# mamba-ssm's config.json for state-spaces/mamba3-siso-187m, shrunk.
_RAW_CONFIG = {
    "d_model": 64,
    "d_intermediate": 96,
    "n_layer": 2,
    "vocab_size": 250,
    "ssm_cfg": {
        "layer": "Mamba3",
        "d_state": 16,
        "expand": 2,
        "headdim": 16,
        "ngroups": 2,
        "rope_fraction": 0.5,
        "chunk_size": 64,
        "is_mimo": False,
        "is_outproj_norm": False,
    },
    "attn_layer_idx": [],
    "attn_cfg": {},
    "rms_norm": True,
    "residual_in_fp32": True,
    "fused_add_norm": True,
    "pad_vocab_size_multiple": 16,
    "tie_embeddings": True,
}


def _rms(x, w, eps=1e-5):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * w


def reference_logits(sd: dict[str, np.ndarray], config: Mamba3Config, ids: np.ndarray):
    """float64 transcription of mamba-ssm's ``MambaLMHeadModel`` with Mamba3 layers.

    ``sd`` is the checkpoint's state dict (mamba-ssm names and shapes). The
    scan is the float64 transcription of ``mamba3_siso_combined``.
    """
    h, p, n, g = config.num_heads, config.head_dim, config.state_size, config.n_groups
    s = config.num_rope_angles
    d_inner = h * p
    b, t = ids.shape
    x = sd["backbone.embedding.weight"][ids]
    for i in range(config.num_hidden_layers):
        pre = f"backbone.layers.{i}."
        u = _rms(x, sd[pre + "norm.weight"])
        proj = u @ sd[pre + "mixer.in_proj.weight"].T
        z, xv, bb, cc, dd_dt, dd_a, trap, ang = np.split(
            proj, np.cumsum([d_inner, d_inner, g * n, g * n, h, h, h]), axis=-1
        )
        assert ang.shape[-1] == s
        bb = _rms(bb.reshape(b, t, g, n), sd[pre + "mixer.B_norm.weight"])
        cc = _rms(cc.reshape(b, t, g, n), sd[pre + "mixer.C_norm.weight"])
        heavy = np.maximum(dd_a, 0) + 1 / (1 - np.minimum(dd_a, 0))
        a = np.minimum(-heavy, -config.a_floor)
        dt = np.logaddexp(0, dd_dt + sd[pre + "mixer.dt_bias"])
        y, _ = scan_reference(
            q=cc,
            k=bb,
            v=xv.reshape(b, t, h, p),
            adt=(a * dt).transpose(0, 2, 1),
            dt=dt.transpose(0, 2, 1),
            trap=trap.transpose(0, 2, 1),
            q_bias=sd[pre + "mixer.C_bias"][:, 0],
            k_bias=sd[pre + "mixer.B_bias"][:, 0],
            angles=np.broadcast_to(ang[:, :, None], (b, t, h, s)),
            d=sd[pre + "mixer.D"],
            z=z.reshape(b, t, h, p),
        )
        x = x + y.reshape(b, t, d_inner) @ sd[pre + "mixer.out_proj.weight"].T
        if config.intermediate_size:
            u = _rms(x, sd[pre + "norm2.weight"])
            val, gate = np.split(u @ sd[pre + "mlp.fc1.weight"].T, 2, axis=-1)
            x = x + (val * gate / (1 + np.exp(-gate))) @ sd[pre + "mlp.fc2.weight"].T
    x = _rms(x, sd["backbone.norm_f.weight"])
    return x @ sd["lm_head.weight"].T


def _random_checkpoint(config: Mamba3Config, seed: int = 0) -> dict[str, torch.Tensor]:
    """Random weights in the mamba-ssm checkpoint layout, scaled for a stable forward."""
    h, p, n, g = config.num_heads, config.head_dim, config.state_size, config.n_groups
    d, m = config.hidden_size, config.intermediate_size
    in_proj = 2 * h * p + 2 * g * n + 3 * h + config.num_rope_angles
    gen = torch.Generator().manual_seed(seed)

    def rnd(*shape, scale=1.0, offset=0.0):
        return torch.randn(shape, generator=gen, dtype=torch.float64) * scale + offset

    sd = {"backbone.embedding.weight": rnd(config.vocab_size, d)}
    for i in range(config.num_hidden_layers):
        pre = f"backbone.layers.{i}."
        sd |= {
            pre + "norm.weight": rnd(d, scale=0.1, offset=1.0),
            pre + "mixer.in_proj.weight": rnd(in_proj, d, scale=d**-0.5),
            pre + "mixer.dt_bias": rnd(h, scale=0.5, offset=-2.0),
            pre + "mixer.B_bias": rnd(h, 1, n, scale=0.1, offset=1.0),
            pre + "mixer.C_bias": rnd(h, 1, n, scale=0.1, offset=1.0),
            pre + "mixer.B_norm.weight": rnd(n, scale=0.1, offset=1.0),
            pre + "mixer.C_norm.weight": rnd(n, scale=0.1, offset=1.0),
            pre + "mixer.D": rnd(h),
            pre + "mixer.out_proj.weight": rnd(d, h * p, scale=(h * p) ** -0.5),
        }
        if m:
            sd |= {
                pre + "norm2.weight": rnd(d, scale=0.1, offset=1.0),
                pre + "mlp.fc1.weight": rnd(2 * m, d, scale=d**-0.5),
                pre + "mlp.fc2.weight": rnd(d, m, scale=m**-0.5),
            }
    sd["backbone.norm_f.weight"] = rnd(d, scale=0.1, offset=1.0)
    # Tied: the checkpoint stores lm_head.weight too, sharing storage.
    sd["lm_head.weight"] = sd["backbone.embedding.weight"]
    return {k: v.float() for k, v in sd.items()}


def _config(**overrides) -> Mamba3Config:
    options = dict(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=2,
        num_heads=8,
        head_dim=16,
        state_size=16,
        n_groups=2,
        num_rope_angles=4,
        tie_word_embeddings=True,
    )
    options.update(overrides)
    return Mamba3Config(**options)


def _session(config: Mamba3Config, checkpoint: dict[str, torch.Tensor]) -> OnnxModelSession:
    module = Mamba3CausalLMModel(config)
    pkg = build_from_module(module, config, task=SSM3CausalLMTask())
    pkg.apply_weights(module.preprocess_weights(dict(checkpoint)))
    return OnnxModelSession(pkg["model"])


def _zero_states(config: Mamba3Config, batch: int) -> dict[str, np.ndarray]:
    h = config.num_heads
    shapes = {
        "angle_state": (batch, h, config.num_rope_angles),
        "ssm_state": (batch, h, config.state_size, config.head_dim),
        "k_state": (batch, h, config.state_size),
        "v_state": (batch, h, config.head_dim),
    }
    return {
        f"past_states.{i}.{name}": np.zeros(shape, np.float32)
        for i in range(config.num_hidden_layers)
        for name, shape in shapes.items()
    }


def _run(session, ids, states):
    out = session.run({"input_ids": ids, **states})
    present = {
        k.replace("present.", "past_states.", 1): v
        for k, v in out.items()
        if k.startswith("present.")
    }
    return out["logits"], present


class TestMamba3CausalLM:
    @pytest.mark.parametrize("intermediate_size", [96, 0], ids=["mlp", "no_mlp"])
    def test_logits_match_reference(self, intermediate_size):
        config = _config(intermediate_size=intermediate_size)
        checkpoint = _random_checkpoint(config)
        session = _session(config, checkpoint)
        ids = np.random.default_rng(1).integers(0, config.vocab_size, (2, 37))
        logits, _ = _run(session, ids, _zero_states(config, 2))
        sd = {k: v.double().numpy() for k, v in checkpoint.items()}
        expected = reference_logits(sd, config, ids)
        np.testing.assert_allclose(
            logits, expected, rtol=0, atol=1e-4 * np.abs(expected).max()
        )

    def test_prefill_then_decode_matches_one_pass(self):
        config = _config()
        session = _session(config, _random_checkpoint(config, seed=2))
        ids = np.random.default_rng(3).integers(0, config.vocab_size, (2, 20))
        full, _ = _run(session, ids, _zero_states(config, 2))
        logits, states = _run(session, ids[:, :9], _zero_states(config, 2))
        parts = [logits]
        for t in range(9, ids.shape[1]):
            logits, states = _run(session, ids[:, t : t + 1], states)
            parts.append(logits)
        np.testing.assert_allclose(
            np.concatenate(parts, 1), full, rtol=0, atol=1e-4 * np.abs(full).max()
        )

    def test_preprocess_weights_drops_rank_axis_and_tied_head(self):
        config = _config()
        checkpoint = _random_checkpoint(config)
        sd = Mamba3CausalLMModel(config).preprocess_weights(dict(checkpoint))
        assert sd["backbone.layers.0.mixer.B_bias"].shape == (8, 16)
        assert sd["backbone.layers.1.mixer.C_bias"].shape == (8, 16)
        assert "lm_head.weight" not in sd

    def test_registry(self):
        assert registry.get("mamba3") is Mamba3CausalLMModel
        assert _default_task_for_model("mamba3") == "ssm3-text-generation"

    def test_rejects_float16(self):
        with pytest.raises(ValueError, match="float32"):
            import onnx_ir as ir

            _config(dtype=ir.DataType.FLOAT16)


class TestMamba3Config:
    def test_untagged_mamba_ssm_config_resolves(self, tmp_path):
        (tmp_path / "config.json").write_text(json.dumps(_RAW_CONFIG))
        hf_config = _try_load_config_json(str(tmp_path))
        assert hf_config.model_type == "mamba3"
        config = Mamba3Config.from_transformers(hf_config)
        assert (config.num_heads, config.head_dim) == (8, 16)
        assert (config.state_size, config.n_groups) == (16, 2)
        # rope_fraction 0.5 of d_state 16 rotates 8 dimensions: 4 angle pairs.
        assert config.num_rope_angles == 4
        assert config.intermediate_size == 96
        # mamba-ssm pads the vocabulary to a multiple of pad_vocab_size_multiple.
        assert config.vocab_size == 256
        assert config.tie_word_embeddings

    @pytest.mark.parametrize("layer", ["Mamba1", "Mamba2", None])
    def test_other_mamba_ssm_layers_are_not_mamba3(self, layer):
        raw = {**_RAW_CONFIG, "ssm_cfg": {**_RAW_CONFIG["ssm_cfg"], "layer": layer}}
        assert _model_type_from_mamba_ssm(raw) is None

    def test_partial_signature_is_not_mamba3(self):
        raw = {k: v for k, v in _RAW_CONFIG.items() if k != "d_intermediate"}
        assert _model_type_from_mamba_ssm(raw) is None

    @pytest.mark.parametrize(
        "change",
        [
            {"ssm_cfg": {**_RAW_CONFIG["ssm_cfg"], "is_mimo": True}},
            {"ssm_cfg": {**_RAW_CONFIG["ssm_cfg"], "is_outproj_norm": True}},
            {"attn_layer_idx": [1]},
            {"rms_norm": False},
        ],
        ids=["mimo", "outproj_norm", "attention", "layer_norm"],
    )
    def test_unsupported_options_fail(self, tmp_path, change):
        (tmp_path / "config.json").write_text(json.dumps({**_RAW_CONFIG, **change}))
        with pytest.raises(NotImplementedError):
            Mamba3Config.from_transformers(_try_load_config_json(str(tmp_path)))
