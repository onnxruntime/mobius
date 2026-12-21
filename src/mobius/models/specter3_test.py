# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

from __future__ import annotations

import dataclasses

import numpy as np
import onnx_ir as ir
import pytest
import torch
from transformers import Gemma3TextConfig, Gemma3TextModel

from mobius import ModelPackage, build, build_from_module
from mobius._testing.ort_inference import OnnxModelSession
from mobius.models.specter3 import (
    SPECTER3_MODEL_ID,
    SPECTER3_REVISION,
    Specter3Config,
    Specter3SmallModel,
)


def _reference():
    torch.manual_seed(42)
    config = Gemma3TextConfig(
        vocab_size=32,
        hidden_size=24,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=12,
        layer_types=["full_attention"] * 2,
        query_pre_attn_scalar=12,
        pad_token_id=0,
    )
    return Gemma3TextModel(config).eval()


@pytest.mark.parametrize(
    "dtype", [ir.DataType.FLOAT, ir.DataType.FLOAT16, ir.DataType.BFLOAT16]
)
def test_specter3_graph_dtype(dtype):
    config = dataclasses.replace(
        Specter3Config.from_transformers(_reference().config), dtype=dtype
    )
    package = build_from_module(Specter3SmallModel(config), config, task="specter3-embedding")
    graph = package["model"].graph
    assert [value.name for value in graph.inputs] == ["input_ids", "attention_mask"]
    assert graph.outputs[0].name == "sentence_embedding"
    assert graph.outputs[0].dtype == dtype
    assert all(
        value.dtype == dtype
        for value in graph.initializers.values()
        if value.name.endswith(".weight")
    )


def test_specter3_synthetic_padding_parity_and_roundtrip(tmp_path):
    reference = _reference()
    config = dataclasses.replace(
        Specter3Config.from_transformers(reference.config), dtype=ir.DataType.FLOAT
    )
    module = Specter3SmallModel(config)
    package = build_from_module(module, config, task="specter3-embedding")
    package.apply_weights(module.preprocess_weights(reference.state_dict()))
    package.save(tmp_path)
    restored = ModelPackage.load(tmp_path)
    session = OnnxModelSession(restored["model"])
    ids = torch.tensor([[2, 4, 5, 0, 0], [0, 0, 2, 6, 8], [0, 0, 0, 0, 0]])
    mask = (ids != 0).long()
    with torch.no_grad():
        hidden = reference(input_ids=ids, attention_mask=mask).last_hidden_state
        last = (mask * torch.arange(ids.shape[1])).argmax(-1)
        expected = hidden[torch.arange(ids.shape[0]), last] * mask.any(-1, keepdim=True)
        expected = torch.nn.functional.normalize(expected, dim=-1).numpy()
    actual = session.run({"input_ids": ids.numpy(), "attention_mask": mask.numpy()})
    np.testing.assert_allclose(actual["sentence_embedding"], expected, atol=1e-4, rtol=1e-3)


@pytest.mark.parametrize("raw", [False, True])
def test_specter3_rejects_bidirectional_reference_config(raw):
    source = _reference().config
    source.use_bidirectional_attention = True
    with pytest.raises(ValueError, match="use_bidirectional_attention=False"):
        Specter3Config.from_transformers(source.to_dict() if raw else source)


def test_specter3_rejects_sliding_layers():
    config = Specter3Config.from_transformers(_reference().config)
    config.layer_types = ["sliding_attention", "full_attention"]
    with pytest.raises(ValueError, match="causal full-attention"):
        Specter3SmallModel(config)


def test_specter3_raw_and_trusted_config_match():
    source = _reference().config
    trusted = Specter3Config.from_transformers(source)
    raw = Specter3Config.from_transformers(source.to_dict())
    assert raw == trusted
    assert raw.layer_types == ["full_attention"] * 2
    assert raw.attn_qk_norm


def test_specter3_default_revision_and_dispatch(monkeypatch):
    from mobius.integrations.transformers import _builder

    calls = []

    def load_config(model_id, *, revision, trust_remote_code):
        calls.append((model_id, revision))
        return _reference().config, False

    monkeypatch.setattr(_builder, "_load_transformers_config", load_config)
    package = build(SPECTER3_MODEL_ID, load_weights=False)
    assert calls == [(SPECTER3_MODEL_ID, SPECTER3_REVISION)]
    assert package["model"].graph.outputs[0].name == "sentence_embedding"


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"revision": "main"}, "supports revision"),
        ({"task": "feature-extraction"}, "supports task="),
    ],
)
def test_specter3_rejects_unsupported_source_or_task(kwargs, message):
    with pytest.raises(ValueError, match=message):
        build(SPECTER3_MODEL_ID, load_weights=False, **kwargs)
