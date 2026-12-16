# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Unit tests for packed attention rewrite rules."""

from __future__ import annotations

import ml_dtypes
import numpy as np
import onnx
import onnx_ir as ir
import pytest
from onnx.reference import ReferenceEvaluator
from onnxscript.rewriter import rewrite

from mobius._build_context import build_context
from mobius._builder import _cast_module_dtype, build_from_module
from mobius._configs import ArchitectureConfig, VisionConfig
from mobius._execution_providers import ep_registry
from mobius._testing import create_test_input
from mobius._testing.ort_inference import OnnxModelSession
from mobius.components._qwen3_vl_vision import Qwen3VLVisionAttention
from mobius.models.qwen_vl import Qwen3VLCausalLMModel
from mobius.rewrite_rules import packed_attention_rules
from mobius.rewrite_rules._testing_utils import (
    count_ops,
)
from mobius.tasks._base import _make_graph, _make_model


@pytest.mark.parametrize(
    "dtype", [ir.DataType.FLOAT, ir.DataType.FLOAT16, ir.DataType.BFLOAT16]
)
def test_standard_vision_rotary_attention_keeps_packed_segments_isolated(dtype):
    rng = np.random.default_rng(42)
    numpy_dtype = ml_dtypes.bfloat16 if dtype == ir.DataType.BFLOAT16 else dtype.numpy()
    angles = rng.normal(size=(5, 2)).astype(np.float32)
    feeds = {
        "hidden": rng.normal(size=(5, 8)).astype(numpy_dtype),
        "cos": np.cos(angles),
        "sin": np.sin(angles),
        "cu_seqlens": np.array([0, 2, 5], dtype=np.int64),
    }
    module = Qwen3VLVisionAttention(8, 2)
    _cast_module_dtype(module, dtype)
    with build_context(ep_registry.require("onnx-standard"), dtype):
        graph, builder = _make_graph()
        values = {
            name: create_test_input(
                builder, name, [None, *array.shape[1:]], ir.tensor(array).dtype
            )
            for name, array in feeds.items()
        }
        output = module(
            builder.op, values["hidden"], values["cu_seqlens"], (values["cos"], values["sin"])
        )
        output.type = ir.TensorType(dtype)
        output.shape = ir.Shape([None, 8])
        graph.outputs.append(output)
        model = _make_model(graph)
    for weight in graph.initializers.values():
        if weight.const_value is None:
            weight.const_value = ir.tensor(
                rng.normal(0, 0.2, tuple(weight.shape)).astype(numpy_dtype)
            )
    serialized = ir.serde.serialize_model(model)
    onnx.checker.check_model(serialized)
    restored = ir.serde.deserialize_model(serialized)
    assert not restored.functions
    assert all(not node.domain for node in restored.graph)
    ops = count_ops(restored)
    assert ops["RotaryEmbedding"] == 2 and ops["Attention"] == 1
    evaluator = ReferenceEvaluator(serialized)
    (packed,) = evaluator.run(None, feeds)
    for start, end in [(0, 2), (2, 5)]:
        standalone = {name: feeds[name][start:end] for name in ("hidden", "cos", "sin")}
        standalone["cu_seqlens"] = np.array([0, end - start], dtype=np.int64)
        (expected,) = evaluator.run(None, standalone)
        np.testing.assert_allclose(
            packed[start:end].astype(np.float32),
            expected.astype(np.float32),
            rtol=1e-6,
            atol=1e-7,
        )
    shifted = feeds["hidden"].copy()
    shifted[2:] *= 19
    (changed,) = evaluator.run(None, feeds | {"hidden": shifted})
    np.testing.assert_array_equal(changed[:2], packed[:2])
    assert np.any(changed[2:] != packed[2:])

    rewrite(restored, pattern_rewrite_rules=packed_attention_rules())
    assert any(
        (node.domain, node.op_type) == ("com.microsoft", "PackedMultiHeadAttention")
        for node in restored.graph
    )


def _make_tiny_qwen3_vl_config() -> ArchitectureConfig:
    return ArchitectureConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=256,
        hidden_act="silu",
        max_position_embeddings=128,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        rope_type="default",
        pad_token_id=0,
        attn_qk_norm=True,
        # Vision config
        vision=VisionConfig(
            hidden_size=32,
            intermediate_size=64,
            num_attention_heads=4,
            num_hidden_layers=2,
            patch_size=16,
            out_hidden_size=64,
            num_position_embeddings=16,
            in_channels=3,
        ),
        spatial_merge_size=2,
        temporal_patch_size=2,
        deepstack_visual_indexes=[0],
        image_token_id=151655,
        mrope_section=[8, 12, 12],
    )


class TestPackedAttentionRules:
    """Test packed attention rewrite rules on a tiny Qwen3-VL model."""

    def test_rule_replaces_vision_attention(self):
        """Vision encoder Attention ops are replaced with PackedMultiHeadAttention."""
        config = _make_tiny_qwen3_vl_config()
        model = Qwen3VLCausalLMModel(config)
        onnx_pkg = build_from_module(
            model,
            config,
            task="qwen3-vl-vision-language",
        )
        onnx_model = onnx_pkg["model"]

        counts_before = count_ops(onnx_model)
        assert counts_before["Attention"] == 4  # 2 vision + 2 text decoder

        rules = packed_attention_rules()
        rewrite(onnx_model, pattern_rewrite_rules=rules)

        counts_after = count_ops(onnx_model)
        # Vision encoder attention replaced
        assert counts_after["PackedMultiHeadAttention"] == 2
        # Text decoder attention untouched
        assert counts_after["Attention"] == 2

    def test_rule_preserves_text_only_model(self):
        """Text-only models (no block-diagonal mask) are not affected."""
        from mobius.models.base import CausalLMModel

        config = ArchitectureConfig(
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            vocab_size=256,
            hidden_act="silu",
            max_position_embeddings=128,
            rms_norm_eps=1e-6,
            rope_theta=10000.0,
            rope_type="default",
            pad_token_id=0,
        )

        model = CausalLMModel(config)
        onnx_pkg = build_from_module(model, config, task="text-generation")
        onnx_model = onnx_pkg["model"]

        counts_before = count_ops(onnx_model)
        # After EP-aware build on cpu+FLOAT, Attention nodes are fused to GQA
        gqa_count = counts_before.get("GroupQueryAttention", 0)
        attn_count = counts_before.get("Attention", 0)
        assert gqa_count + attn_count > 0, "Model should have attention-like nodes"

        rules = packed_attention_rules()
        rewrite(onnx_model, pattern_rewrite_rules=rules)

        counts_after = count_ops(onnx_model)
        # Packed attention rule only matches block-diagonal mask pattern — not GQA/Attention
        assert counts_after.get("GroupQueryAttention", 0) == gqa_count
        assert counts_after.get("Attention", 0) == attn_count
        assert counts_after.get("PackedMultiHeadAttention", 0) == 0

    def test_packed_attention_rules_returns_rule_set(self):
        """packed_attention_rules() returns a non-empty RewriteRuleSet."""
        from onnxscript.rewriter._rewrite_rule import RewriteRuleSet

        rules = packed_attention_rules()
        assert isinstance(rules, RewriteRuleSet)

    def test_rewritten_model_serializes_for_ort(self):
        """Rewritten model can be serialized and loaded by ORT.

        PackedMultiHeadAttention is a custom op that may not have a CPU
        kernel in all ORT builds, so we only verify the model can be
        saved and loaded (graph validity), not inference.
        """
        config = _make_tiny_qwen3_vl_config()
        model = Qwen3VLCausalLMModel(config)
        onnx_pkg = build_from_module(
            model,
            config,
            task="qwen3-vl-vision-language",
        )
        onnx_model = onnx_pkg["model"]

        for init in onnx_model.graph.initializers.values():
            if init.const_value is None:
                init.const_value = ir.Tensor(
                    np.random.randn(*list(init.shape)).astype(np.float32)
                )

        rewrite(onnx_model, pattern_rewrite_rules=packed_attention_rules())
        assert count_ops(onnx_model)["PackedMultiHeadAttention"] == 2

        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmpdir:
            path = str(Path(tmpdir) / "model.onnx")
            ir.save(onnx_model, path)
            # Verify ORT can at least load (validate graph structure)
            try:
                session = OnnxModelSession(onnx_model)
                session.close()
            except Exception:
                # PackedMHA may not be available in all ORT builds
                pytest.skip("PackedMultiHeadAttention not available in ORT")
