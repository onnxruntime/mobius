# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

from __future__ import annotations

import json

import numpy as np
import onnx_ir as ir
import pytest
import safetensors.torch
import torch

from mobius import ModelPackage, build
from mobius._testing.ort_inference import OnnxModelSession
from mobius.models.qwen4_exp_test import (
    _initial_states,
    _reduced_huggingface_text_config,
)


@pytest.mark.integration
def test_public_official_identity_streams_safetensors_and_reloads(tmp_path):
    """The public MoE identity takes the same verified decoder math and lazy binding path."""
    reference_module = pytest.importorskip(
        "transformers.models.qwen4_exp.modeling_qwen4_exp",
        reason="The pinned Qwen4-Exp reference implementation is required.",
    )

    torch.manual_seed(0)
    hf_config = _reduced_huggingface_text_config()
    hf = reference_module.Qwen4ExpForCausalLM(hf_config).eval()
    config = hf_config.to_dict()
    config["model_type"] = "qwen4_moe_text"
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    source = {
        f"model.language_model.{name[len('model.') :]}"
        if name.startswith("model.")
        else name: value.contiguous()
        for name, value in hf.state_dict().items()
    }
    for name in list(source):
        if name.endswith(".ngram_embedding.weight"):
            table = source.pop(name)
            for index, shard in enumerate(
                torch.tensor_split(table, hf_config.split_ngram_parts)
            ):
                source[f"{name.removesuffix('.weight')}.shard_{index}.weight"] = (
                    shard.contiguous()
                )
    safetensors.torch.save_file(source, tmp_path / "model.safetensors")
    package = build(str(tmp_path), dtype="f32", execution_provider="onnx-standard")
    assert package.config.model_type == "qwen4_moe_text"
    assert any(
        isinstance(value.const_value, ir.LazyTensor)
        for value in package["model"].graph.initializers.values()
        if ".ngram_embedding.shard_" in value.name
    )
    package.save(tmp_path / "onnx")
    restored = ModelPackage.load(tmp_path / "onnx")
    feeds = _initial_states()
    ids = np.array([[2, 3, 4, 5, 6, 7]], dtype=np.int64)
    feeds.update(
        input_ids=ids,
        attention_mask=np.ones_like(ids),
        position_ids=np.arange(ids.shape[1], dtype=np.int64)[None],
    )
    with torch.no_grad():
        expected = hf(torch.from_numpy(ids), use_cache=False).logits.numpy()
    session = OnnxModelSession(restored["model"])
    try:
        actual = session.run(feeds)
    finally:
        session.close()
    np.testing.assert_allclose(actual["logits"], expected, rtol=1e-3, atol=1e-3)
