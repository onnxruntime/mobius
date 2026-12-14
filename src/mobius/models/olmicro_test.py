# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Olmicro NoPE, dtype, hybrid-cache and independently pinned reference tests."""

from __future__ import annotations

import dataclasses
import os
from types import SimpleNamespace

import numpy as np
import onnx_ir as ir
import pytest
import torch

from mobius import ModelPackage, build, build_from_module
from mobius._configs import OlmicroConfig
from mobius._registry import registry
from mobius._testing.ort_inference import OnnxModelSession
from mobius.models.olmicro import OlmicroCausalLMModel

MODEL_ID = "allenai/olmicro-275m-base"
REVISION = "04437a6ce781aa9fbd3063f74d372cf7e1999c06"


def _tiny_config(**overrides):
    fields = dict(
        hidden_size=32,
        intermediate_size=64,
        vocab_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        layer_types=["linear_attention", "full_attention"],
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=4,
        embed_scale=32**0.5,
        pad_token_id=0,
    )
    fields.update(overrides)
    return OlmicroConfig(**fields)


@pytest.mark.parametrize("raw", [True, False])
def test_olmicro_config_preserves_precision_and_nope(raw):
    fields = dict(
        model_type="olmicro",
        hidden_size=640,
        intermediate_size=5120,
        vocab_size=100352,
        num_hidden_layers=10,
        num_attention_heads=8,
        num_key_value_heads=8,
        head_dim=128,
        layer_types=["linear_attention"] * 4
        + ["full_attention"]
        + ["linear_attention"] * 4
        + ["full_attention"],
        embed_scale=640**0.5,
        embedding_norm_eps=1e-6,
        linear_allow_neg_eigval=True,
        linear_num_key_heads=8,
        linear_num_value_heads=8,
        linear_key_head_dim=128,
        linear_value_head_dim=256,
        linear_conv_kernel_dim=4,
        rope_parameters={"rope_theta": None},
    )
    config = OlmicroConfig.from_transformers(fields if raw else SimpleNamespace(**fields))
    assert config.rope is None
    assert config.rope_theta is None
    assert config.embed_scale == fields["embed_scale"]
    assert config.mamba_ssm_dtype == ir.DataType.FLOAT
    assert config.layer_types == fields["layer_types"]
    assert registry.get_config_class("olmicro") is OlmicroConfig


def test_olmicro_direct_config_full_width_qk_norm():
    config = _tiny_config(use_head_qk_norm=False)
    model = build_from_module(
        OlmicroCausalLMModel(config), config, task="hybrid-text-generation"
    )["model"]
    initializers = model.graph.initializers
    assert tuple(initializers["model.layers.1.self_attn.q_norm.weight"].shape) == (32,)
    assert tuple(initializers["model.layers.1.self_attn.k_norm.weight"].shape) == (16,)


@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"layer_types": ["linear_attention", "typo"]}, "layer_types"),
        ({"layer_types": ["full_attention"]}, "layer_types"),
        ({"mamba_ssm_dtype": ir.DataType.BFLOAT16}, "recurrent accumulation"),
    ],
)
def test_olmicro_direct_config_rejects_invalid_architecture(overrides, match):
    with pytest.raises(ValueError, match=match):
        _tiny_config(**overrides)


@pytest.mark.parametrize(
    "dtype", [ir.DataType.FLOAT, ir.DataType.FLOAT16, ir.DataType.BFLOAT16]
)
def test_olmicro_graph_has_no_rope_and_fp32_recurrent_state(dtype):
    config = _tiny_config(dtype=dtype)
    model = build_from_module(
        OlmicroCausalLMModel(config), config, task="hybrid-text-generation"
    )["model"]
    assert not any(node.op_type == "RotaryEmbedding" for node in model.graph)
    inputs = {value.name: value for value in model.graph.inputs}
    assert inputs["past_key_values.0.recurrent_state"].dtype == ir.DataType.FLOAT
    assert inputs["past_key_values.0.conv_state"].dtype == dtype
    assert (
        model.graph.initializers["model.layers.0.linear_attn.in_proj_qkv.weight"].dtype
        == dtype
    )
    projections = [node for node in model.graph if node.op_type == "MatMul"]
    assert projections
    assert all(node.outputs[0].dtype == dtype for node in projections)


def _empty_cache(config, batch):
    feeds = {}
    for i, kind in enumerate(config.layer_types):
        prefix = f"past_key_values.{i}."
        if kind == "linear_attention":
            channels = (
                2 * config.linear_num_key_heads * config.linear_key_head_dim
                + config.linear_num_value_heads * config.linear_value_head_dim
            )
            feeds[prefix + "conv_state"] = np.zeros(
                (batch, channels, config.linear_conv_kernel_dim - 1), dtype=np.float32
            )
            feeds[prefix + "recurrent_state"] = np.zeros(
                (
                    batch,
                    config.linear_num_value_heads,
                    config.linear_key_head_dim,
                    config.linear_value_head_dim,
                ),
                dtype=np.float32,
            )
        else:
            for name in ("key", "value"):
                feeds[prefix + name] = np.zeros(
                    (batch, config.num_key_value_heads, 0, config.head_dim), dtype=np.float32
                )
    return feeds


@pytest.mark.integration
@pytest.mark.parametrize(
    "batch,left_padding,cached_padding",
    [(2, False, False), (2, True, False), (1, True, False), (2, True, True)],
)
def test_olmicro_pinned_synthetic_prefill_chunk_decode_and_reload(
    tmp_path, batch, left_padding, cached_padding
):
    """Compare every logit across prefill, cached chunks and persisted reload."""
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    hf_config_class = get_class_from_dynamic_module(
        "configuration_olmicro.OlmicroConfig", MODEL_ID, revision=REVISION
    )
    hf_model_class = get_class_from_dynamic_module(
        "modeling_olmicro.OlmicroForCausalLM", MODEL_ID, revision=REVISION
    )
    config = _tiny_config()
    hf_fields = dataclasses.asdict(config)
    hf_fields.update(
        attention_bias=False,
        use_head_qk_norm=True,
        use_attention_gate=True,
        linear_a_log_min=0.1,
        linear_a_log_max=1.0,
        linear_dt_min=0.001,
        linear_dt_max=0.1,
        linear_dt_init_floor=0.0001,
    )
    # Do not forward Mobius-only nested dataclasses into the upstream validator.
    upstream_names = {
        "hidden_size",
        "intermediate_size",
        "vocab_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "layer_types",
        "linear_num_key_heads",
        "linear_num_value_heads",
        "linear_key_head_dim",
        "linear_value_head_dim",
        "linear_conv_kernel_dim",
        "embed_scale",
        "embedding_norm_eps",
        "linear_allow_neg_eigval",
        "rms_norm_eps",
        "attention_bias",
        "use_head_qk_norm",
        "use_attention_gate",
        "linear_a_log_min",
        "linear_a_log_max",
        "linear_dt_min",
        "linear_dt_max",
        "linear_dt_init_floor",
        "pad_token_id",
    }
    upstream_config = hf_config_class(**{k: hf_fields[k] for k in upstream_names})
    upstream_config._attn_implementation = "eager"
    torch.manual_seed(7)
    reference = hf_model_class(upstream_config).eval()
    module = OlmicroCausalLMModel(config)
    package = build_from_module(module, config, task="hybrid-text-generation")
    package.apply_weights(module.preprocess_weights(reference.state_dict()))
    package.save(tmp_path / "package")
    restored = ModelPackage.load(tmp_path / "package")
    session = OnnxModelSession(restored["model"])
    cache = _empty_cache(config, batch)
    reference_cache = None
    # Left padding and cached multi-token chunks exercise both state families.
    tokens = np.array([[0, 0, 7, 9, 11, 13, 17], [2, 3, 5, 7, 11, 13, 17]], np.int64)
    if not left_padding:
        tokens[0, :2] = [19, 23]
    tokens = tokens[:batch]
    if cached_padding:
        tokens[0, 4] = 0
    mask = (tokens != 0).astype(np.int64)
    start = 0
    with torch.no_grad():
        for end in (4, 6, 7):
            ids = tokens[:, start:end]
            positions = np.maximum(np.cumsum(mask[:, :end], axis=1) - 1, 0)[:, start:end]
            expected = reference(
                input_ids=torch.from_numpy(ids),
                attention_mask=torch.from_numpy(mask[:, :end]),
                position_ids=torch.from_numpy(positions),
                past_key_values=reference_cache,
                use_cache=True,
            )
            reference_cache = expected.past_key_values
            feeds = dict(
                input_ids=ids, attention_mask=mask[:, :end], position_ids=positions, **cache
            )
            actual = session.run(feeds)
            # Fully masked padding-query rows have provider-specific values.
            # Compare the complete vocabulary at every real query position.
            valid = mask[:, start:end].astype(bool)
            np.testing.assert_allclose(
                actual["logits"][valid], expected.logits.numpy()[valid], atol=1e-3, rtol=1e-3
            )
            cache = {
                name.replace("present.", "past_key_values.", 1): value
                for name, value in actual.items()
                if name.startswith("present.")
            }
            start = end
    session.close()


@pytest.mark.integration
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_olmicro_checkpoint_full_logits_twenty_steps_and_reload(tmp_path, dtype):
    """Run actual checkpoint inference, never replacing BF16 with FP32 emulation."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = os.environ.get("MOBIUS_TEST_DEVICE", "cpu")
    package = build(MODEL_ID, revision=REVISION, trust_remote_code=True, dtype=dtype)
    package.save(tmp_path / "checkpoint")
    del package
    restored = ModelPackage.load(tmp_path / "checkpoint")
    session = OnnxModelSession(restored["model"], device=device)
    reference = (
        AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            revision=REVISION,
            trust_remote_code=True,
            dtype=getattr(torch, dtype),
            attn_implementation="eager",
        )
        .to(device)
        .eval()
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    ids = tokenizer("Here is my poem:", return_tensors="np")["input_ids"].astype(np.int64)
    cache = {}
    # Derive all feeds from persisted graph metadata, not the pre-save config.
    for name in session.input_names:
        if not name.startswith("past_key_values."):
            continue
        shape = session.get_input_shape(name)
        if name.endswith((".key", ".value")):
            shape = [1, shape[1], 0, shape[3]]
        else:
            shape = [dim if isinstance(dim, int) else 1 for dim in shape]
        cache[name] = np.zeros(shape, dtype=session.get_input_dtype(name))
    reference_cache = None
    generated = []
    offset = 0
    try:
        with torch.no_grad():
            for _ in range(20):
                length = ids.shape[1]
                mask = np.ones((1, offset + length), np.int64)
                positions = np.arange(offset, offset + length, dtype=np.int64)[None]
                expected = reference(
                    input_ids=torch.from_numpy(ids).to(device),
                    attention_mask=torch.from_numpy(mask).to(device),
                    position_ids=torch.from_numpy(positions).to(device),
                    past_key_values=reference_cache,
                    use_cache=True,
                )
                reference_cache = expected.past_key_values
                actual = session.run(
                    dict(input_ids=ids, attention_mask=mask, position_ids=positions, **cache)
                )
                actual_logits = actual["logits"].astype(np.float32)
                expected_logits = expected.logits.float().cpu().numpy()
                assert actual_logits.shape == expected_logits.shape
                tolerance = 1e-3 if dtype == "float32" else 1e-2
                np.testing.assert_allclose(
                    actual_logits, expected_logits, atol=tolerance, rtol=tolerance
                )
                token = actual_logits[:, -1].argmax(axis=-1)
                np.testing.assert_array_equal(token, expected_logits[:, -1].argmax(axis=-1))
                generated.append(int(token[0]))
                cache = {
                    name.replace("present.", "past_key_values.", 1): value
                    for name, value in actual.items()
                    if name.startswith("present.")
                }
                offset += length
                ids = token[:, None].astype(np.int64)
        assert len(generated) == 20
    finally:
        session.close()
