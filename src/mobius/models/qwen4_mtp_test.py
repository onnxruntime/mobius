# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch.nn import functional

from mobius import build_from_module
from mobius._testing.ort_inference import OnnxModelSession
from mobius.integrations._weight_loading import apply_weights
from mobius.models.qwen4_exp import Qwen4ExpConfig
from mobius.models.qwen4_exp_test import _reduced_huggingface_text_config
from mobius.models.qwen4_mtp import Qwen4MTPModel
from mobius.tasks._qwen4_mtp import Qwen4MTPTask


@pytest.mark.integration
def test_mtp_conditioning_residual_and_independent_cached_qsa():
    """Replay llama.cpp conditioning around an independently executed upstream layer."""
    from transformers import DynamicCache

    reference_module = pytest.importorskip(
        "transformers.models.qwen4_exp.modeling_qwen4_exp",
        reason="The pinned Qwen4-Exp reference implementation is required.",
    )

    torch.manual_seed(17)
    hf_config = _reduced_huggingface_text_config(
        num_hidden_layers=1, layer_types=["full_attention"], ple_layer_ids=[]
    )
    hf = reference_module.Qwen4ExpForCausalLM(hf_config).eval()
    config = Qwen4ExpConfig.from_transformers(hf_config)
    module = Qwen4MTPModel(config)
    package = build_from_module(
        module, config, Qwen4MTPTask(), execution_provider="onnx-standard"
    )
    weights = {}
    for name, value in hf.state_dict().items():
        if name.startswith("model.layers.0."):
            target = name.replace("model.layers.0.", "layer.", 1)
        elif name.startswith("model.hyper_connection_mixer."):
            target = name.replace("model.hyper_connection_mixer.", "head.", 1)
        else:
            target = name.removeprefix("model.")
        weights[target] = value
    weights["fc.weight"] = torch.randn(16, 32) * 0.1
    weights["pre_fc_norm_embedding.weight"] = torch.randn(16) * 0.1
    weights["pre_fc_norm_hidden.weight"] = torch.randn(32) * 0.1
    apply_weights(package["model"], weights)
    cache = DynamicCache(config=hf_config)

    def reference(ids, seed, mask, full_positions):
        tokens = functional.embedding(ids, weights["embed_tokens.weight"])
        tokens = functional.rms_norm(tokens, (16,), eps=1e-6)
        tokens *= 1 + weights["pre_fc_norm_embedding.weight"]
        hidden = functional.rms_norm(seed.reshape(*seed.shape[:2], 2, 16), (16,), eps=1e-6)
        hidden *= (1 + weights["pre_fc_norm_hidden.weight"]).reshape(2, 16)
        token_streams = tokens.unsqueeze(2).expand(-1, -1, 2, -1)
        conditioned = functional.linear(
            torch.cat([token_streams, hidden], -1), weights["fc.weight"]
        )
        conditioned = conditioned.flatten(-2)
        rope = hf.model.rotary_emb(conditioned, full_positions.unsqueeze(0).expand(3, -1, -1))
        total, length = mask.shape[-1], ids.shape[-1]
        causal = torch.arange(total)[None, :] <= torch.arange(total - length, total)[:, None]
        visible = causal[None, None] & mask[:, None, None, :].bool()
        residual = hf.model.layers[0](conditioned, rope, attention_mask=visible, cache=cache)
        return hf.lm_head(hf.model.hyper_connection_mixer(residual)), residual

    batch = 2
    feeds = {
        "past_position_ids": np.zeros((batch, 0), dtype=np.int64),
        "past_key_values.0.key": np.zeros((batch, 1, 0, 8), dtype=np.float32),
        "past_key_values.0.value": np.zeros((batch, 1, 0, 8), dtype=np.float32),
        "past_key_values.0.index_key": np.zeros((batch, 0, 8), dtype=np.float32),
    }
    rng = np.random.default_rng(42)
    seed = rng.normal(0, 0.2, (batch, 7, 32)).astype(np.float32)
    ids = np.array([[0, 2, 3, 4, 5, 6, 7], [8, 9, 10, 11, 12, 13, 14]], dtype=np.int64)
    mask = np.array([[0, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 1]], dtype=np.int64)
    positions = np.maximum(np.cumsum(mask, axis=-1) - 1, 0)
    session = OnnxModelSession(package["model"])
    try:
        for step in range(3):
            feeds.update(
                input_ids=ids,
                attention_mask=mask,
                position_ids=positions[:, -ids.shape[1] :],
                hidden_states=seed,
            )
            actual = session.run(feeds)
            with torch.no_grad():
                logits, residual = reference(
                    torch.from_numpy(ids),
                    torch.from_numpy(seed),
                    torch.from_numpy(mask),
                    torch.from_numpy(positions),
                )
            valid = mask[:, -ids.shape[1] :].astype(bool)
            # Fully masked padding-query values are not part of the upstream
            # inference contract; all reusable states are still compared below.
            np.testing.assert_allclose(
                actual["logits"][valid], logits.numpy()[valid], rtol=1e-3, atol=1e-3
            )
            np.testing.assert_allclose(
                actual["mtp_seed"][valid], residual.numpy()[valid], rtol=1e-3, atol=1e-3
            )
            layer = cache.layers[0]
            for role, expected in (
                ("key", layer.keys),
                ("value", layer.values),
                ("index_key", layer.indexer_keys),
            ):
                np.testing.assert_allclose(
                    actual[f"present.0.{role}"], expected.numpy(), rtol=1e-3, atol=1e-3
                )
                feeds[f"past_key_values.0.{role}"] = actual[f"present.0.{role}"]
            feeds["past_position_ids"] = actual["present_position_ids"]
            seed = actual["mtp_seed"][:, -1:]
            ids = np.full((batch, 1), 15 + step, dtype=np.int64)
            mask = np.concatenate([mask, np.ones((batch, 1), dtype=np.int64)], axis=-1)
            positions = np.maximum(np.cumsum(mask, axis=-1) - 1, 0)
    finally:
        session.close()
