# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Integration test: Mamba-3 SISO 187M against a float64 mamba-ssm transcription.

``state-spaces/mamba3-siso-187m`` loads only with mamba-ssm's CUDA/Triton
kernels, which transformers does not wrap. The reference here is a float64
NumPy transcription of mamba-ssm's ``MambaLMHeadModel`` and of its
``mamba3_siso_combined`` kernel (see ``mobius/models/mamba3_test.py``),
run on the real weights.

Run with::

    pytest tests/mamba3_integration_test.py -m integration -sv
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from huggingface_hub import hf_hub_download

from mobius import build
from mobius._registry import registry
from mobius._testing.ort_inference import OnnxModelSession
from mobius.models.mamba3_test import _run, _zero_states, reference_logits

_MODEL_ID = "state-spaces/mamba3-siso-187m"


@pytest.mark.integration
def test_mamba3_siso_187m_matches_reference():
    revision = registry.get_registration("mamba3").test_revision
    pkg = build(_MODEL_ID, revision=revision, load_weights=True)
    config = pkg.config
    session = OnnxModelSession(pkg["model"])

    checkpoint = torch.load(
        hf_hub_download(_MODEL_ID, "pytorch_model.bin", revision=revision),
        map_location="cpu",
        weights_only=True,
    )
    sd = {k: v.double().numpy() for k, v in checkpoint.items()}

    # Llama-3.1 tokenizer ids; 128000 is <|begin_of_text|>.
    ids = np.concatenate(
        [[128000], np.random.default_rng(0).integers(1000, 120000, 23)]
    ).reshape(1, -1)
    expected = reference_logits(sd, config, ids)

    logits, _ = _run(session, ids, _zero_states(config, 1))
    np.testing.assert_allclose(logits, expected, rtol=0, atol=1e-4 * np.abs(expected).max())
    assert (logits.argmax(-1) == expected.argmax(-1)).all()

    # Prefill part of the prompt, then decode the rest one token at a time.
    logits, states = _run(session, ids[:, :10], _zero_states(config, 1))
    parts = [logits]
    for t in range(10, ids.shape[1]):
        logits, states = _run(session, ids[:, t : t + 1], states)
        parts.append(logits)
    decoded = np.concatenate(parts, 1)
    np.testing.assert_allclose(decoded, expected, rtol=0, atol=1e-4 * np.abs(expected).max())
