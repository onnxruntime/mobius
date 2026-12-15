# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""o_proj bias resolution for models whose ``attention_bias`` is q/k/v-only.

GLM, GLM-4, GLM-4-MoE, Helium and Solar-Open build ``o_proj`` with
``bias=False`` even when ``attention_bias=True``; Seed-OSS gates it with a
separate ``attention_out_bias`` flag.  If the exported graph declares an
o_proj bias for these models, no checkpoint tensor fills it and ONNX Runtime
rejects the model at load time.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
import transformers

import mobius
from mobius._configs import ArchitectureConfig
from mobius._testing.ort_inference import OnnxModelSession

_TINY = dict(
    hidden_size=64,
    intermediate_size=128,
    num_attention_heads=4,
    num_key_value_heads=2,
    num_hidden_layers=2,
    vocab_size=256,
    max_position_embeddings=128,
    head_dim=16,
    pad_token_id=0,
)


@pytest.mark.parametrize(
    ("model_type", "extra", "expected_o_bias"),
    [
        ("glm", {"attention_bias": True}, False),
        ("glm4", {"attention_bias": True}, False),
        ("glm4_moe", {"attention_bias": True}, False),
        ("helium", {"attention_bias": True}, False),
        ("solar_open", {"attention_bias": True}, False),
        ("seed_oss", {"attention_bias": True, "attention_out_bias": False}, False),
        ("seed_oss", {"attention_bias": False, "attention_out_bias": True}, True),
        # Llama-style attention_bias still covers o_proj.
        ("llama", {"attention_bias": True}, True),
    ],
)
def test_from_transformers_o_proj_bias(model_type, extra, expected_o_bias):
    hf_config = transformers.AutoConfig.for_model(model_type, **_TINY, **extra)
    config = ArchitectureConfig.from_transformers(hf_config)
    assert config.attn_o_bias is expected_o_bias


@pytest.mark.parametrize(
    ("model_type", "extra"),
    [
        ("glm", {"attention_bias": True}),
        ("glm4", {"attention_bias": True}),
        ("seed_oss", {"attention_bias": True}),
        ("seed_oss", {"attention_bias": True, "attention_out_bias": True}),
    ],
)
def test_checkpoint_with_qkv_bias_exports_and_matches_transformers(
    model_type, extra, tmp_path
):
    torch.manual_seed(0)
    hf_config = transformers.AutoConfig.for_model(model_type, **_TINY, **extra)
    hf_model = transformers.AutoModelForCausalLM.from_config(hf_config).eval()
    with torch.no_grad():
        for name, param in hf_model.named_parameters():
            if param.dim() >= 2:
                param.normal_(0.0, 0.08)
            elif name.endswith("proj.bias"):
                param.normal_(0.0, 0.1)
    hf_model.save_pretrained(tmp_path)

    model = mobius.build(str(tmp_path), dtype="f32")["model"]

    rng = np.random.default_rng(0)
    input_ids = rng.integers(1, _TINY["vocab_size"], size=(1, 8)).astype(np.int64)
    attention_mask = np.ones_like(input_ids)
    position_ids = np.arange(input_ids.shape[1], dtype=np.int64)[None, :]
    feeds = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "position_ids": position_ids,
    }
    for inp in model.graph.inputs:
        if inp.name not in feeds:
            shape = [
                d if isinstance(d, int) else (1 if "batch" in str(d) else 0) for d in inp.shape
            ]
            feeds[inp.name] = np.zeros(shape, dtype=inp.dtype.numpy())

    # Before the fix this raised INVALID_ARGUMENT: 'o_proj.bias' is not a
    # graph input, initializer, or output of a previous node.
    session = OnnxModelSession(model)
    try:
        logits = session.run(feeds)["logits"]
    finally:
        session.close()

    with torch.no_grad():
        hf_logits = hf_model(
            input_ids=torch.from_numpy(input_ids),
            attention_mask=torch.from_numpy(attention_mask),
            position_ids=torch.from_numpy(position_ids),
        ).logits.numpy()
    np.testing.assert_allclose(logits, hf_logits, atol=1e-4, rtol=1e-4)
