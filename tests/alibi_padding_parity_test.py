# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Padding-mask parity tests for ALiBi decoders (Bloom, MPT).

The ALiBi path builds its own attention bias instead of the shared
``create_attention_bias`` helper, so it has to fold ``attention_mask`` in
itself.  These tests export tiny random checkpoints through
:func:`mobius.build` and compare a left-padded batch (prefill and cached
decode) against HuggingFace PyTorch.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
import transformers

import mobius
from mobius._testing.ort_inference import OnnxModelSession

_CONFIGS = {
    "bloom": dict(hidden_size=64, n_head=4, n_layer=2, vocab_size=256),
    "mpt": dict(d_model=64, n_heads=4, n_layers=2, vocab_size=256, max_seq_len=128),
}

_PAD = 4
_SEQ = 10
_PREFILL = 7


def _feeds(model, batch, **named):
    feeds = dict(named)
    for inp in model.graph.inputs:
        if inp.name in feeds:
            continue
        shape = [
            d if isinstance(d, int) else (batch if "batch" in str(d) else 0) for d in inp.shape
        ]
        feeds[inp.name] = np.zeros(shape, dtype=inp.dtype.numpy())
    return feeds


@pytest.fixture(params=sorted(_CONFIGS))
def tiny_alibi_model(request, tmp_path):
    torch.manual_seed(0)
    hf_config = transformers.AutoConfig.for_model(request.param, **_CONFIGS[request.param])
    hf_model = transformers.AutoModelForCausalLM.from_config(hf_config).eval()
    with torch.no_grad():
        for param in hf_model.parameters():
            if param.dim() >= 2:
                param.normal_(0.0, 0.08)
    hf_model.save_pretrained(tmp_path)
    pkg = mobius.build(str(tmp_path), dtype="f32")

    rng = np.random.default_rng(0)
    input_ids = rng.integers(1, 256, size=(2, _SEQ)).astype(np.int64)
    attention_mask = np.ones_like(input_ids)
    attention_mask[1, :_PAD] = 0  # left-pad the second row
    position_ids = np.clip(np.cumsum(attention_mask, -1) - 1, 0, None)
    with torch.no_grad():
        hf_logits = hf_model(
            input_ids=torch.from_numpy(input_ids),
            attention_mask=torch.from_numpy(attention_mask),
        ).logits.numpy()
    return pkg["model"], input_ids, attention_mask, position_ids, hf_logits


def test_left_padded_prefill_matches_transformers(tiny_alibi_model):
    model, input_ids, attention_mask, position_ids, hf_logits = tiny_alibi_model
    session = OnnxModelSession(model)
    try:
        logits = session.run(
            _feeds(
                model,
                2,
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
            )
        )["logits"]
    finally:
        session.close()

    valid = attention_mask.astype(bool)
    np.testing.assert_allclose(logits[valid], hf_logits[valid], atol=1e-4, rtol=1e-4)


def test_left_padded_decode_matches_transformers(tiny_alibi_model):
    model, input_ids, attention_mask, position_ids, hf_logits = tiny_alibi_model
    session = OnnxModelSession(model)
    try:
        out = session.run(
            _feeds(
                model,
                2,
                input_ids=input_ids[:, :_PREFILL],
                attention_mask=attention_mask[:, :_PREFILL],
                position_ids=position_ids[:, :_PREFILL],
            )
        )
        for step in range(_PREFILL, _SEQ):
            past = {
                inp.name: out[inp.name.replace("past_key_values", "present")]
                for inp in model.graph.inputs
                if inp.name.startswith("past_key_values")
            }
            out = session.run(
                {
                    "input_ids": input_ids[:, step : step + 1],
                    "attention_mask": attention_mask[:, : step + 1],
                    "position_ids": position_ids[:, step : step + 1],
                    **past,
                }
            )
            np.testing.assert_allclose(
                out["logits"][:, 0], hf_logits[:, step], atol=1e-4, rtol=1e-4
            )
    finally:
        session.close()
