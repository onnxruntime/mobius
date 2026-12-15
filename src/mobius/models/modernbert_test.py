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
from mobius.tasks import get_task


@pytest.mark.parametrize("batch_size", [1, 2], ids=["single", "padded_batch"])
def test_modernbert_local_layers_match_huggingface(batch_size: int) -> None:
    """Local layers use local_rope_theta and a +/- local_attention // 2 window, as in HF."""
    from transformers import ModernBertConfig, ModernBertModel

    from mobius._testing.ort_inference import OnnxModelSession

    hf_config = ModernBertConfig(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=3,  # global, local, local
        num_attention_heads=2,
        max_position_embeddings=512,
        pad_token_id=0,
        global_attn_every_n_layers=3,
        local_attention=16,  # attend to |q - kv| <= 8 in local layers
        global_rope_theta=160000.0,  # ModernBERT-base values
        local_rope_theta=10000.0,
    )
    torch.manual_seed(0)
    hf_model = ModernBertModel(hf_config).float().eval()
    with torch.no_grad():
        for name, param in hf_model.named_parameters():
            # Sharpen attention so that RoPE and masking errors show in the output.
            if name.endswith("Wqkv.weight"):
                param.normal_(0.0, 0.3)

    config = ArchitectureConfig.from_transformers(hf_config)
    config.dtype = ir.DataType.FLOAT
    module = registry.get("modernbert")(config)
    package = get_task("feature-extraction").build(module, config)
    weights = module.preprocess_weights(dict(hf_model.state_dict()))
    for onnx_model in package.values():
        apply_weights(onnx_model, weights)
    onnx_model = package["model"]

    seq_len = 40
    input_ids = np.random.default_rng(0).integers(1, 64, size=(batch_size, seq_len))
    attention_mask = np.ones_like(input_ids)
    if batch_size > 1:
        attention_mask[1, 30:] = 0  # right padding in the second sequence
        input_ids[1, 30:] = 0
    with torch.no_grad():
        expected = hf_model(
            input_ids=torch.from_numpy(input_ids),
            attention_mask=torch.from_numpy(attention_mask),
        ).last_hidden_state.numpy()

    feeds = {"input_ids": input_ids, "attention_mask": attention_mask}
    if any(value.name == "token_type_ids" for value in onnx_model.graph.inputs):
        feeds["token_type_ids"] = np.zeros_like(input_ids)
    session = OnnxModelSession(onnx_model)
    try:
        actual = session.run(feeds)["last_hidden_state"]
    finally:
        session.close()

    valid = attention_mask.astype(bool)
    np.testing.assert_allclose(actual[valid], expected[valid], atol=1e-4, rtol=1e-4)
