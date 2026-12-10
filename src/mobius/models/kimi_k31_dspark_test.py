# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

from __future__ import annotations

import hashlib
import json
import types

import numpy as np
import onnx
import onnx_ir as ir
import pytest
import torch
from onnx.reference import ReferenceEvaluator
from safetensors.torch import save_file
from torch.nn import functional

from mobius import ModelPackage, build, build_from_module
from mobius._flags import override_flags
from mobius.models.kimi_k31_dspark import KimiK31DSparkConfig, KimiK31DSparkModel
from mobius.models.kimi_k31_test import _weights


def _raw_config():
    return {
        "architectures": ["DSparkDraftModel"],
        "markov_head_type": "vanilla",
        "enable_confidence_head": True,
        "confidence_head_with_markov": True,
        "sample_from_anchor": True,
        "full_attention_causal": True,
        "sliding_window_non_causal": False,
        "markov_rank": 8,
        "block_size": 3,
        "aux_hidden_state_layer_ids": [0, 1, 2],
        "mask_token_id": 63,
        "draft_vocab_size": 64,
        "transformer_layer_config": {
            "model_type": "qwen3",
            "hidden_size": 32,
            "intermediate_size": 48,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "num_hidden_layers": 2,
            "vocab_size": 64,
            "rms_norm_eps": 1e-5,
            "hidden_act": "silu",
            "attention_bias": False,
            "sliding_window": 3,
            "use_sliding_window": True,
            "max_position_embeddings": 128,
            "layer_types": ["sliding_attention", "sliding_attention"],
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
        },
    }


def test_dspark_rejects_unqualified_float16() -> None:
    config = KimiK31DSparkConfig.from_transformers(types.SimpleNamespace(**_raw_config()))
    config.dtype = ir.DataType.FLOAT16
    with pytest.raises(ValueError, match="only float32 and bfloat16"):
        KimiK31DSparkModel(config)


def _reference(noise, target, positions, query, mask, weights, dtype):
    def linear(x, root):
        return functional.linear(x, weights[root + ".weight"].to(dtype))

    def norm(x, root):
        normalized = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-5)
        return normalized.to(dtype) * weights[root + ".weight"].to(dtype)

    def rope(x, pos):
        angles = pos.float()[:, :, None] * (1.0 / 10000 ** (torch.arange(0, 8, 2).float() / 8))
        angles = torch.cat((angles, angles), -1)[:, :, None]
        # Qwen3 uses split-half (NeoX), not adjacent-pair rotary layout.
        rotated = torch.cat((-x[..., 4:], x[..., :4]), -1)
        return x * angles.cos().to(dtype) + rotated * angles.sin().to(dtype)

    context = norm(linear(target, "fc"), "hidden_norm")
    keys_pos = torch.cat((positions, query), 1)
    distance = query[:, :, None] - keys_pos[:, None, :]
    valid = torch.cat((mask.bool(), torch.ones_like(query, dtype=torch.bool)), 1)
    allowed = ((distance >= 0) & (distance < 3) & valid[:, None])[:, None]
    hidden, states = noise, []
    for i in range(2):
        root = f"layers.{i}."
        x = norm(hidden, root + "input_layernorm")
        attention = root + "self_attn."
        q = norm(linear(x, attention + "q_proj").view(2, 3, 4, 8), attention + "q_norm")
        k = torch.cat(
            (linear(context, attention + "k_proj"), linear(x, attention + "k_proj")), 1
        ).view(2, -1, 2, 8)
        k = norm(k, attention + "k_norm")
        v = torch.cat(
            (linear(context, attention + "v_proj"), linear(x, attention + "v_proj")), 1
        ).view(2, -1, 2, 8)
        q, k = rope(q, query).transpose(1, 2), rope(k, keys_pos).transpose(1, 2)
        v = v.transpose(1, 2)
        states.extend((k[:, :, : target.shape[1]], v[:, :, : target.shape[1]]))
        output = functional.scaled_dot_product_attention(
            q, k.repeat_interleave(2, 1), v.repeat_interleave(2, 1), attn_mask=allowed
        )
        hidden = hidden + linear(
            output.transpose(1, 2).reshape(2, 3, 32), attention + "o_proj"
        )
        x = norm(hidden, root + "post_attention_layernorm")
        mlp = root + "mlp."
        hidden = hidden + linear(
            functional.silu(linear(x, mlp + "gate_proj")) * linear(x, mlp + "up_proj"),
            mlp + "down_proj",
        )
    return norm(hidden, "norm"), states


@pytest.mark.parametrize("dtype", [ir.DataType.FLOAT, ir.DataType.BFLOAT16])
def test_dspark_windowed_context_state_markov_and_confidence(dtype):
    import dataclasses

    import ml_dtypes

    config = dataclasses.replace(
        KimiK31DSparkConfig.from_transformers(types.SimpleNamespace(**_raw_config())),
        dtype=dtype,
    )
    with override_flags(experimental_opset29=True):
        package = build_from_module(
            KimiK31DSparkModel(config),
            config,
            task="kimi-k31-dspark",
            execution_provider="onnx-standard",
        )
    weights = {}
    for model in package.values():
        weights.update(_weights(model))
        onnx.checker.check_model(ir.serde.serialize_model(model), full_check=True)
    evaluator = ReferenceEvaluator(ir.serde.serialize_model(package["draft"]))
    np_dtype = ml_dtypes.bfloat16 if dtype == ir.DataType.BFLOAT16 else np.float32
    torch_dtype = torch.bfloat16 if dtype == ir.DataType.BFLOAT16 else torch.float32
    rng = np.random.default_rng(42)
    target = rng.normal(0, 0.3, (2, 6, 96)).astype(np_dtype)
    noise = rng.normal(0, 0.3, (2, 3, 32)).astype(np_dtype)
    mask = np.array([[1] * 6, [0, 1, 1, 1, 1, 1]], np.int64)
    context_pos = np.broadcast_to(np.arange(6), (2, 6)).astype(np.int64)
    cached = {
        f"past_key_values.{i}.{kind}": np.empty((2, 2, 0, 8), np_dtype)
        for i in range(2)
        for kind in ("key", "value")
    }
    past_positions = np.empty((2, 0), np.int64)
    for start, end in ((0, 4), (4, 6)):
        query = np.broadcast_to(np.arange(end, end + 3), (2, 3)).astype(np.int64)
        actual = evaluator.run(
            None,
            {
                "noise_embedding": noise,
                "target_hidden": target[:, start:end],
                "context_position_ids": context_pos[:, start:end],
                "query_position_ids": query,
                "past_positions": past_positions,
                "context_attention_mask": mask[:, :end],
                **cached,
            },
        )
        expected, expected_states = _reference(
            torch.from_numpy(noise.astype(np.float32)).to(torch_dtype),
            torch.from_numpy(target[:, :end].astype(np.float32)).to(torch_dtype),
            torch.from_numpy(context_pos[:, :end].copy()),
            torch.from_numpy(query.copy()),
            torch.from_numpy(mask[:, :end].copy()),
            weights,
            torch_dtype,
        )
        tolerance = 0.025 if dtype == ir.DataType.BFLOAT16 else 1e-5
        np.testing.assert_allclose(
            actual[0].astype(np.float32),
            expected.float().numpy(),
            atol=tolerance,
            rtol=tolerance,
        )
        np.testing.assert_array_equal(actual[1], context_pos[:, :end])
        for value, reference in zip(actual[2:], expected_states, strict=True):
            assert value.shape[2] == end  # The proposed slots must never be committed.
            np.testing.assert_allclose(
                value.astype(np.float32),
                reference.float().numpy(),
                atol=tolerance,
                rtol=tolerance,
            )
        cached = {
            value.name.replace("present.", "past_key_values."): data
            for value, data in zip(package["draft"].graph.outputs[2:], actual[2:], strict=True)
        }
        past_positions = actual[1]
    proposal = ReferenceEvaluator(ir.serde.serialize_model(package["draft_proposal"]))
    base = rng.normal(0, 1, (2, 3, 64)).astype(np.float32)
    anchor = np.array([[1], [4]], np.int64)
    tokens, logits, confidence = proposal.run(
        None, {"base_logits": base, "draft_hidden": actual[0], "anchor_tokens": anchor}
    )
    previous, expected_logits, expected_confidence, expected_tokens = (
        torch.from_numpy(anchor),
        [],
        [],
        [],
    )
    features = torch.from_numpy(actual[0].astype(np.float32)).to(torch_dtype)
    for i in range(3):
        latent = functional.embedding(
            previous, weights["markov_head.markov_w1.weight"].to(torch_dtype)
        )
        bias = functional.linear(
            latent, weights["markov_head.markov_w2.weight"].to(torch_dtype)
        )
        step = torch.from_numpy(base[:, i : i + 1]) + bias.float()
        conf = (
            functional.linear(
                torch.cat((features[:, i : i + 1], latent), -1).float(),
                weights["confidence_head.proj.weight"].float(),
                weights["confidence_head.proj.bias"].float(),
            )
            .sigmoid()
            .squeeze(-1)
        )
        previous = step.argmax(-1)
        expected_tokens.append(previous)
        expected_logits.append(step)
        expected_confidence.append(conf)
    np.testing.assert_array_equal(tokens, torch.cat(expected_tokens, 1).numpy())
    np.testing.assert_allclose(
        logits, torch.cat(expected_logits, 1).numpy(), atol=1e-5, rtol=1e-5
    )
    np.testing.assert_allclose(
        confidence, torch.cat(expected_confidence, 1).numpy(), atol=1e-6, rtol=1e-5
    )


def test_public_dspark_original_source_roundtrip(tmp_path):
    raw = _raw_config()
    config = KimiK31DSparkConfig.from_transformers(types.SimpleNamespace(**raw))
    with override_flags(experimental_opset29=True):
        package = build_from_module(
            KimiK31DSparkModel(config),
            config,
            task="kimi-k31-dspark",
            execution_provider="onnx-standard",
        )
    weights = {}
    for model in package.values():
        weights.update({name: value.bfloat16() for name, value in _weights(model).items()})
    (tmp_path / "config.json").write_text(json.dumps(raw))
    source = tmp_path / "model.safetensors"
    save_file(weights, source)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    with override_flags(experimental_opset29=True):
        native = build(str(tmp_path), execution_provider="onnx-standard")
    assert native.config.dtype == ir.DataType.BFLOAT16
    native.save(tmp_path)
    restored = ModelPackage.load(tmp_path)
    assert set(restored) == {"draft", "draft_proposal"}
    manifest = json.loads((tmp_path / "original-safetensors.json").read_text())
    for filename in manifest["models"].values():
        onnx.checker.check_model(str(tmp_path / filename), full_check=True)
    proposal = ReferenceEvaluator(str(tmp_path / manifest["models"]["draft_proposal"]))
    import ml_dtypes

    tokens, logits, confidence = proposal.run(
        None,
        {
            "base_logits": np.zeros((2, 3, 64), np.float32),
            "draft_hidden": np.ones((2, 3, 32), ml_dtypes.bfloat16),
            "anchor_tokens": np.array([[1], [4]], np.int64),
        },
    )
    assert tokens.shape == (2, 3) and np.isfinite(logits).all()
    assert ((confidence >= 0) & (confidence <= 1)).all()
    assert hashlib.sha256(source.read_bytes()).hexdigest() == digest


@pytest.mark.opset29
@pytest.mark.skipif(
    not all(onnx.defs.has(name, 29) for name in ("GroupedMatMul", "LinearAttention")),
    reason="K3.1 target replay requires GroupedMatMul/LinearAttention-29 schemas.",
)
def test_target_capture_head_bridge_and_partial_verification_replay():
    """A rejected suffix cannot be removed by slicing a KDA recurrent state."""
    import ml_dtypes

    from mobius.integrations._weight_loading import apply_weights
    from mobius.models.kimi_k31 import KimiK31CausalLMModel
    from mobius.models.kimi_k31_test import _config

    config = _config(dtype=ir.DataType.BFLOAT16, output_layer_indices=[0, 1, 2])
    with override_flags(experimental_opset29=True):
        package = build_from_module(
            KimiK31CausalLMModel(config),
            config,
            task="kimi-k31-text-generation",
            execution_provider="onnx-standard",
        )
    weights = _weights(package["model"])
    for role in ("embedding", "lm_head"):
        names = [
            name
            for name, value in package[role].graph.initializers.items()
            if value.const_value is None
        ]
        apply_weights(package[role], {name: weights[name] for name in names})
    model = package["model"]
    evaluator = ReferenceEvaluator(ir.serde.serialize_model(model))
    empty = {}
    for value in model.graph.inputs:
        if value.name.startswith("past_key_values."):
            shape = [
                d if isinstance(d, int) else 2 if str(d) == "batch" else 0 for d in value.shape
            ]
            empty[value.name] = np.zeros(
                shape, np.float32 if "recurrent_state" in value.name else ml_dtypes.bfloat16
            )

    def run(ids, mask, cache):
        length = ids.shape[1]
        values = evaluator.run(
            None,
            {
                "input_ids": ids,
                "attention_mask": mask,
                "position_ids": np.broadcast_to(
                    np.arange(mask.shape[1] - length, mask.shape[1]), ids.shape
                ),
                **cache,
            },
        )
        return dict(zip((value.name for value in model.graph.outputs), values, strict=True))

    def state(outputs):
        return {
            name.replace("present.", "past_key_values."): value
            for name, value in outputs.items()
            if name.startswith("present.")
        }

    prompt = np.array([[1, 2, 3], [0, 4, 5]], np.int64)
    mask = np.array([[1, 1, 1], [0, 1, 1]], np.int64)
    initial = run(prompt, mask, empty)
    assert initial["target_hidden"].shape == (2, 3, 96)
    # Last capture is the output-side residual mixture, before the final norm.
    last_capture = torch.from_numpy(initial["target_hidden"][..., -32:].astype(np.float32))
    final = last_capture * torch.rsqrt(
        last_capture.square().mean(-1, keepdim=True) + config.rms_norm_eps
    )
    final = final.bfloat16() * weights["model.norm.weight"]
    head = ReferenceEvaluator(ir.serde.serialize_model(package["lm_head"]))
    bridge_logits = head.run(
        None, {"hidden_states": final.float().numpy().astype(ml_dtypes.bfloat16)}
    )[0]
    np.testing.assert_array_equal(bridge_logits, initial["logits"].astype(np.float32))
    candidate = np.array([[6, 7, 8], [9, 10, 11]], np.int64)
    extended_mask = np.concatenate((mask, np.ones((2, 3), np.int64)), 1)
    snapshot = state(initial)
    verification = run(candidate, extended_mask, snapshot)
    accepted = run(candidate[:, :2], extended_mask[:, :5], snapshot)
    reference = run(np.concatenate((prompt, candidate[:, :2]), 1), extended_mask[:, :5], empty)
    for name, actual in accepted.items():
        expected = (
            reference[name][:, -2:] if name in {"logits", "target_hidden"} else reference[name]
        )
        np.testing.assert_allclose(
            actual.astype(np.float32), expected.astype(np.float32), atol=0.025, rtol=0.025
        )
    assert not np.array_equal(
        verification["present.0.recurrent_state"], accepted["present.0.recurrent_state"]
    )
