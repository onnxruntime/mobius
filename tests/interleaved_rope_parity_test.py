# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Parity tests for model types that use interleaved (adjacent-pair) RoPE.

Cohere, Cohere2, ERNIE 4.5, Helium and Llama 4 rotate adjacent dimension
pairs ``(d0, d1), (d2, d3), ...`` in HuggingFace, but their configs carry no
``rope_interleave`` field.  These tests build a tiny random checkpoint with
transformers, export it through the public :func:`mobius.build` path (so the
config goes through ``ArchitectureConfig.from_transformers``), and compare the
ONNX logits against the PyTorch reference.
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

_INTERLEAVED_MODEL_TYPES = ["cohere", "cohere2", "ernie4_5", "helium"]


@pytest.mark.parametrize(
    "model_type",
    [*_INTERLEAVED_MODEL_TYPES, "ernie4_5_moe", "llama4_text"],
)
def test_from_transformers_detects_interleaved_rope(model_type: str):
    hf_config = transformers.AutoConfig.for_model(model_type, **_TINY)
    config = ArchitectureConfig.from_transformers(hf_config)
    assert config.rope_interleave is True


@pytest.mark.parametrize("model_type", ["llama", "qwen2", "mistral"])
def test_from_transformers_keeps_half_split_rope(model_type: str):
    hf_config = transformers.AutoConfig.for_model(model_type, **_TINY)
    config = ArchitectureConfig.from_transformers(hf_config)
    assert config.rope_interleave is False


def _run_onnx(model, input_ids, attention_mask, position_ids):
    feeds = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "position_ids": position_ids,
    }
    batch = input_ids.shape[0]
    for inp in model.graph.inputs:
        if inp.name in feeds:
            continue
        shape = [
            d if isinstance(d, int) else (batch if "batch" in str(d) else 0) for d in inp.shape
        ]
        feeds[inp.name] = np.zeros(shape, dtype=inp.dtype.numpy())
    session = OnnxModelSession(model)
    try:
        return session.run(feeds)["logits"]
    finally:
        session.close()


@pytest.mark.parametrize("model_type", _INTERLEAVED_MODEL_TYPES)
def test_interleaved_rope_checkpoint_matches_transformers(model_type: str, tmp_path):
    torch.manual_seed(0)
    hf_config = transformers.AutoConfig.for_model(model_type, **_TINY)
    hf_model = transformers.AutoModelForCausalLM.from_config(hf_config).eval()
    # Larger-than-default weights so attention is far from uniform and a
    # wrong rotation layout shows up well above float32 noise.
    with torch.no_grad():
        for param in hf_model.parameters():
            if param.dim() >= 2:
                param.normal_(0.0, 0.08)
    hf_model.save_pretrained(tmp_path)

    pkg = mobius.build(str(tmp_path), dtype="f32")

    rng = np.random.default_rng(0)
    input_ids = rng.integers(1, _TINY["vocab_size"], size=(1, 10)).astype(np.int64)
    attention_mask = np.ones_like(input_ids)
    position_ids = np.arange(input_ids.shape[1], dtype=np.int64)[None, :]

    onnx_logits = _run_onnx(pkg["model"], input_ids, attention_mask, position_ids)
    with torch.no_grad():
        hf_logits = hf_model(
            input_ids=torch.from_numpy(input_ids),
            attention_mask=torch.from_numpy(attention_mask),
            position_ids=torch.from_numpy(position_ids),
        ).logits.numpy()

    np.testing.assert_allclose(onnx_logits, hf_logits, atol=1e-4, rtol=1e-4)
