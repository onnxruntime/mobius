# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

from __future__ import annotations

import numpy as np
import onnx_ir as ir
import pytest
import torch

from mobius._configs import ArchitectureConfig
from mobius._registry import registry
from mobius.integrations._weight_loading import apply_weights
from mobius.tasks import CausalLMTask

_SEQ_LEN = 48
_SLIDING_WINDOW = 16


def _olmo3_hf_model(rope_scaling: dict | None):
    from transformers import Olmo3Config, Olmo3ForCausalLM

    kwargs = {"rope_scaling": rope_scaling} if rope_scaling is not None else {}
    config = Olmo3Config(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,  # sliding, sliding, sliding, full
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=65536,
        rope_theta=500000.0,
        sliding_window=_SLIDING_WINDOW,
        **kwargs,
    )
    torch.manual_seed(0)
    model = Olmo3ForCausalLM(config).float().eval()
    with torch.no_grad():
        for name, param in model.named_parameters():
            # Sharpen attention so that RoPE and masking errors show in the logits.
            if name.endswith(("q_proj.weight", "k_proj.weight")):
                param.normal_(0.0, 0.3)
    return config, model


def _past_feeds(onnx_model: ir.Model, outputs: dict | None) -> dict[str, np.ndarray]:
    feeds = {}
    for value in onnx_model.graph.inputs:
        if not value.name.startswith("past_key_values"):
            continue
        if outputs is not None:
            feeds[value.name] = outputs[value.name.replace("past_key_values", "present")]
        else:
            shape = [
                d if isinstance(d, int) else (1 if "batch" in str(d) else 0)
                for d in value.shape
            ]
            feeds[value.name] = np.zeros(shape, dtype=np.float32)
    return feeds


@pytest.mark.parametrize(
    "rope_scaling",
    [
        None,
        # Olmo-3-7B-Instruct / Olmo-3-7B-Think: YaRN on full-attention layers only.
        {
            "rope_type": "yarn",
            "factor": 8.0,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
            "original_max_position_embeddings": 8192,
            "attention_factor": 1.2079441541679836,
        },
    ],
    ids=["default_rope", "yarn"],
)
def test_olmo3_sliding_layers_match_huggingface(rope_scaling: dict | None) -> None:
    """OLMo-3 sliding layers use a windowed mask and unscaled RoPE, as in HF."""
    from mobius._testing.ort_inference import OnnxModelSession

    hf_config, hf_model = _olmo3_hf_model(rope_scaling)
    config = ArchitectureConfig.from_transformers(hf_config)
    config.dtype = ir.DataType.FLOAT
    module = registry.get("olmo3")(config)
    package = CausalLMTask().build(module, config)
    weights = module.preprocess_weights(dict(hf_model.state_dict()))
    for onnx_model in package.values():
        apply_weights(onnx_model, weights)
    onnx_model = package["model"]

    input_ids = np.random.default_rng(0).integers(1, 64, size=(1, _SEQ_LEN)).astype(np.int64)
    with torch.no_grad():
        expected = hf_model(
            input_ids=torch.from_numpy(input_ids), use_cache=False
        ).logits.numpy()

    session = OnnxModelSession(onnx_model)
    try:
        # Prefill everything but the last token, then decode it from the KV cache.
        prefill = session.run(
            {
                "input_ids": input_ids[:, :-1],
                "attention_mask": np.ones((1, _SEQ_LEN - 1), dtype=np.int64),
                "position_ids": np.arange(_SEQ_LEN - 1, dtype=np.int64)[None, :],
                **_past_feeds(onnx_model, None),
            }
        )
        np.testing.assert_allclose(prefill["logits"], expected[:, :-1], atol=1e-4, rtol=1e-4)

        decode = session.run(
            {
                "input_ids": input_ids[:, -1:],
                "attention_mask": np.ones((1, _SEQ_LEN), dtype=np.int64),
                "position_ids": np.array([[_SEQ_LEN - 1]], dtype=np.int64),
                **_past_feeds(onnx_model, prefill),
            }
        )
        np.testing.assert_allclose(decode["logits"], expected[:, -1:], atol=1e-4, rtol=1e-4)
    finally:
        session.close()
