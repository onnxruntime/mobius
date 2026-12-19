# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Build/weight tests for Qwen3.5-MoE export.

Focuses on the ``com.microsoft::QMoE`` emission path: when the quantization
config matches the native QMoE ABI (blk32 int4 Olive/GPTQ/AWQ),
:meth:`Qwen35MoECausalLMModel.preprocess_weights` keeps the fused expert-major
tensors and repacks them into ``fc1``/``fc2`` QMoE parameters (mirroring
DeepSeek-V3), instead of un-fusing into a per-expert dense fallback. All tiny
random configs -- no checkpoint download. Projection-specific INT3 cases cover
FP16/BF16 dtype propagation through text, VL, and decoder component-plan adapters.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import onnx
import onnx_ir as ir
import pytest
import torch
from onnx_ir import tensor_adapters

from mobius._component_quantization import configure_component_quantization
from mobius._configs import QuantizationConfig, QuantizationOverride, VisionConfig
from mobius._flags import override_flags
from mobius._model_package import ModelPackage
from mobius._testing import make_config
from mobius.components import QuantizedEmbedding, QuantizedLinear
from mobius.components._quantized_linear import TiedQuantizedLMHead
from mobius.models.qwen35 import (
    Qwen35CausalLMModel,
    Qwen35MoECausalLMModel,
    Qwen35MoEVL3ModelCausalLMModel,
    Qwen35VL3ModelCausalLMModel,
)

_E, _H, _INT, _BLK, _BITS = 8, 32, 16, 16, 4
_FC1_OUT = 2 * _INT


def _moe_config(quantization: QuantizationConfig | None) -> object:
    return make_config(
        num_hidden_layers=1,
        hidden_size=_H,
        intermediate_size=64,
        moe_intermediate_size=_INT,
        shared_expert_intermediate_size=_INT,
        num_local_experts=_E,
        num_experts_per_tok=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        layer_types=["full_attention"],
        quantization=quantization,
    )


def _text_config(
    quantization: QuantizationConfig | None,
    *,
    tie_word_embeddings: bool,
    output_final_hidden_state: bool = False,
) -> object:
    return make_config(
        num_hidden_layers=1,
        hidden_size=_H,
        intermediate_size=64,
        moe_intermediate_size=_INT,
        shared_expert_intermediate_size=_INT,
        num_local_experts=_E,
        num_experts_per_tok=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        layer_types=["full_attention"],
        quantization=quantization,
        tie_word_embeddings=tie_word_embeddings,
        output_final_hidden_state=output_final_hidden_state,
    )


def _affine_tied_quantization() -> QuantizationConfig:
    # Keep the head/embedding affine layout and qualify routed experts as INT4 QMoE.
    return QuantizationConfig(
        bits=4,
        group_size=_BLK,
        quant_method="olive",
        quantize_moe=True,
        sym=False,
        quantize_embeddings=True,
        quantize_lm_head=True,
        tie_word_embeddings=True,
    )


def _fill_zero_weights(model: ir.Model) -> None:
    for value in model.graph.initializers.values():
        if value.const_value is not None:
            continue
        shape = [int(dim) for dim in value.shape]
        dtype = np.uint8 if value.dtype == ir.DataType.UINT8 else np.float32
        value.const_value = ir.tensor(np.zeros(shape, dtype=dtype))


class TestQwen35TiedHeadRebinding:
    @pytest.mark.opset29
    @pytest.mark.parametrize(
        "model_class",
        [Qwen35CausalLMModel, Qwen35MoECausalLMModel],
    )
    def test_float_tied_head_rebinds_to_replacement_embedding(self, model_class):
        from mobius._builder import build_from_module

        if model_class is Qwen35MoECausalLMModel and not onnx.defs.has("GroupedMatMul", 29):
            pytest.skip("Floating MoE export requires GroupedMatMul-29 schemas.")
        config = _text_config(None, tie_word_embeddings=True)
        module = model_class(config)

        assert module.lm_head.weight is module.model.embed_tokens.weight

        with override_flags(experimental_opset29=True):
            model = build_from_module(
                module,
                config,
                task=module.default_task,
                execution_provider=(
                    "onnx-standard" if model_class is Qwen35MoECausalLMModel else "default"
                ),
            )["model"]
        assert "model.embed_tokens.weight" in model.graph.initializers
        assert not any(name.startswith("lm_head.") for name in model.graph.initializers)

    @pytest.mark.parametrize(
        "model_class",
        [Qwen35CausalLMModel, Qwen35MoECausalLMModel],
    )
    def test_affine_quantized_tied_head_owns_only_embedding_initializers(self, model_class):
        from mobius._builder import build_from_module

        config = _text_config(_affine_tied_quantization(), tie_word_embeddings=False)
        module = model_class(config)

        assert isinstance(module.model.embed_tokens, QuantizedEmbedding)
        assert isinstance(module.lm_head, TiedQuantizedLMHead)
        assert module.lm_head.qweight is module.model.embed_tokens.qweight
        assert module.lm_head.scales is module.model.embed_tokens.scales
        assert module.lm_head.zero_points is module.model.embed_tokens.zero_points

        model = build_from_module(module, config, task=module.default_task)["model"]
        initializer_names = set(model.graph.initializers)
        assert {
            "model.embed_tokens.qweight",
            "model.embed_tokens.scales",
            "model.embed_tokens.zero_points",
        } <= initializer_names
        assert not any(name.startswith("lm_head.") for name in initializer_names)
        op_types = {node.op_type for node in model.graph}
        assert "GatherBlockQuantized" in op_types
        assert "MatMulNBits" in op_types

    @pytest.mark.parametrize(
        "model_class",
        [Qwen35CausalLMModel, Qwen35MoECausalLMModel],
    )
    def test_quantization_only_float_tie_saves_and_matches_shared_table(
        self, model_class, tmp_path: Path
    ):
        from mobius._builder import build_from_module
        from mobius._testing.ort_inference import OnnxModelSession

        quantization = QuantizationConfig(
            bits=4,
            group_size=_BLK,
            quant_method="olive",
            sym=False,
            tie_word_embeddings=True,
        )
        config = _text_config(
            quantization,
            tie_word_embeddings=False,
            output_final_hidden_state=True,
        )
        module = model_class(config)
        assert module.lm_head.weight is module.model.embed_tokens.weight

        table = torch.linspace(
            -0.25,
            0.5,
            config.vocab_size * _H,
            dtype=torch.float32,
        ).reshape(config.vocab_size, _H)
        processed = module.preprocess_weights({"model.embed_tokens.weight": table})
        assert processed["lm_head.weight"] is processed["model.embed_tokens.weight"]

        package = build_from_module(module, config, task=module.default_task)
        model = package["model"]
        assert "model.embed_tokens.weight" in model.graph.initializers
        assert not any(name.startswith("lm_head.") for name in model.graph.initializers)
        _fill_zero_weights(model)
        model.graph.initializers["model.embed_tokens.weight"].const_value = ir.tensor(
            table.numpy()
        )

        session = OnnxModelSession(model)
        try:
            output = session.run(
                {
                    "input_ids": np.array([[1]], dtype=np.int64),
                    "attention_mask": np.ones((1, 1), dtype=np.int64),
                    "position_ids": np.array([[0]], dtype=np.int64),
                    "past_key_values.0.key": np.zeros((1, 2, 0, 8), dtype=np.float32),
                    "past_key_values.0.value": np.zeros((1, 2, 0, 8), dtype=np.float32),
                }
            )
        finally:
            session.close()

        expected = output["mtp_seed"] @ table.numpy().T
        np.testing.assert_allclose(output["logits"], expected, rtol=1e-5, atol=1e-5)

        output_dir = tmp_path / f"{model_class.__name__}-float"
        package.save(str(output_dir), progress_bar=False, check_weights=True)
        reloaded = ModelPackage.load(str(output_dir))["model"]
        assert "model.embed_tokens.weight" in reloaded.graph.initializers
        assert not any(name.startswith("lm_head.") for name in reloaded.graph.initializers)
        assert all(
            value.const_value is not None for value in reloaded.graph.initializers.values()
        )

    @pytest.mark.parametrize(
        "model_class",
        [Qwen35CausalLMModel, Qwen35MoECausalLMModel],
    )
    @pytest.mark.parametrize("quantized", [False, True])
    def test_untied_head_remains_independent(self, model_class, quantized):
        quantization = None
        if quantized:
            quantization = dataclasses.replace(
                _affine_tied_quantization(),
                tie_word_embeddings=False,
            )
        config = _text_config(quantization, tie_word_embeddings=False)
        module = model_class(config)

        if quantized:
            assert module.lm_head.weight is not module.model.embed_tokens.qweight
        else:
            assert module.lm_head.weight is not module.model.embed_tokens.weight

    @pytest.mark.parametrize(
        "model_class",
        [Qwen35CausalLMModel, Qwen35MoECausalLMModel],
    )
    @pytest.mark.parametrize(
        ("quantize_embeddings", "quantize_lm_head"),
        [(True, False), (False, True)],
    )
    def test_mixed_storage_tied_head_fails_closed(
        self, model_class, quantize_embeddings, quantize_lm_head
    ):
        quantization = dataclasses.replace(
            _affine_tied_quantization(),
            quantize_embeddings=quantize_embeddings,
            quantize_lm_head=quantize_lm_head,
        )
        config = _text_config(quantization, tie_word_embeddings=True)

        with pytest.raises(ValueError, match="must use compatible storage"):
            model_class(config)

    @pytest.mark.parametrize(
        "model_class",
        [Qwen35CausalLMModel, Qwen35MoECausalLMModel],
    )
    def test_tied_quantized_package_saves_and_reloads_with_all_weights(
        self, model_class, tmp_path: Path
    ):
        from mobius._builder import build_from_module

        config = _text_config(_affine_tied_quantization(), tie_word_embeddings=False)
        module = model_class(config)
        package = build_from_module(module, config, task=module.default_task)
        _fill_zero_weights(package["model"])

        assert all(
            value.const_value is not None
            for value in package["model"].graph.initializers.values()
        )
        output_dir = tmp_path / model_class.__name__
        package.save(str(output_dir), progress_bar=False, check_weights=True)
        reloaded = ModelPackage.load(str(output_dir))
        assert set(reloaded["model"].graph.initializers) == set(
            package["model"].graph.initializers
        )
        assert all(
            value.const_value is not None
            for value in reloaded["model"].graph.initializers.values()
        )

    @pytest.mark.parametrize(
        "model_class",
        [Qwen35CausalLMModel, Qwen35MoECausalLMModel],
    )
    def test_tied_quantized_logits_use_the_shared_embedding_table(self, model_class):
        from mobius._builder import build_from_module
        from mobius._testing.ort_inference import OnnxModelSession

        config = _text_config(
            _affine_tied_quantization(),
            tie_word_embeddings=False,
            output_final_hidden_state=True,
        )
        module = model_class(config)
        model = build_from_module(module, config, task=module.default_task)["model"]
        _fill_zero_weights(model)

        vocab_size = config.vocab_size
        codes = (8 + np.arange(vocab_size, dtype=np.uint8) % 7)[:, None]
        packed_codes = np.repeat(codes | (codes << 4), _H * _BITS // 8, axis=1)
        row_scales = 0.03125 + np.arange(vocab_size, dtype=np.float32)[:, None] / 4096.0
        scales = np.repeat(row_scales, _H // _BLK, axis=1)
        zero_points = np.full((vocab_size, 1), 0x88, dtype=np.uint8)
        model.graph.initializers["model.embed_tokens.qweight"].const_value = ir.tensor(
            packed_codes
        )
        model.graph.initializers["model.embed_tokens.scales"].const_value = ir.tensor(scales)
        model.graph.initializers["model.embed_tokens.zero_points"].const_value = ir.tensor(
            zero_points
        )

        session = OnnxModelSession(model)
        try:
            output = session.run(
                {
                    "input_ids": np.array([[1]], dtype=np.int64),
                    "attention_mask": np.ones((1, 1), dtype=np.int64),
                    "position_ids": np.array([[0]], dtype=np.int64),
                    "past_key_values.0.key": np.zeros((1, 2, 0, 8), dtype=np.float32),
                    "past_key_values.0.value": np.zeros((1, 2, 0, 8), dtype=np.float32),
                }
            )
        finally:
            session.close()

        dequantized = (codes.astype(np.float32) - 8.0) * row_scales
        shared_table = np.repeat(dequantized, _H, axis=1)
        expected = output["mtp_seed"] @ shared_table.T
        np.testing.assert_allclose(output["logits"], expected, rtol=1e-5, atol=1e-5)


def _olive_expert_state_dict() -> dict[str, torch.Tensor]:
    """Synthetic HF-style fused Olive-quantized MoE expert tensors.

    Olive's on-disk suffix convention is an *underscore* suffix directly on
    the parameter name (``<pname>_qweight``/``_scales``/``_qzeros``), not a
    dotted one -- see ``olive/common/quant/state_dict.py``. For a fused MoE
    parameter like ``gate_up_proj`` (no nested ``nn.Linear``), this means
    ``experts.gate_up_proj_qweight``, not ``experts.gate_up_proj.qweight``.
    """
    p = "model.language_model.layers.0.mlp."
    return {
        p + "experts.gate_up_proj_qweight": torch.randint(
            0, 256, (_E, _FC1_OUT, _H * _BITS // 8), dtype=torch.uint8
        ),
        p + "experts.gate_up_proj_scales": torch.rand(_E, _FC1_OUT, _H // _BLK),
        p + "experts.gate_up_proj_qzeros": torch.randint(
            0, 256, (_E, _FC1_OUT, 1), dtype=torch.uint8
        ),
        p + "experts.down_proj_qweight": torch.randint(
            0, 256, (_E, _H, _INT * _BITS // 8), dtype=torch.uint8
        ),
        p + "experts.down_proj_scales": torch.rand(_E, _H, _INT // _BLK),
        p + "experts.down_proj_qzeros": torch.randint(0, 256, (_E, _H, 1), dtype=torch.uint8),
        p + "gate.weight": torch.rand(_E, _H),
    }


def _mixed_olive_expert_state_dict() -> dict[str, torch.Tensor]:
    state = _olive_expert_state_dict()
    prefix = "model.language_model.layers.0.mlp.experts."
    state[prefix + "gate_up_proj_qweight"] = state[prefix + "gate_up_proj_qweight"][
        ..., : _H * 2 // 8
    ].contiguous()
    return state


def _mixed_qwen35_quantization(
    pattern: str = "model.language_model.layers.0.mlp.experts.gate_up_proj",
) -> QuantizationConfig:
    return QuantizationConfig(
        bits=4,
        group_size=_BLK,
        quant_method="olive",
        sym=False,
        overrides={pattern: QuantizationOverride(bits=2)},
    )


def _moe_vl_config(
    quantization: QuantizationConfig | None, *, tie_word_embeddings: bool = False
) -> object:
    return make_config(
        num_hidden_layers=1,
        hidden_size=_H,
        intermediate_size=64,
        moe_intermediate_size=_INT,
        shared_expert_intermediate_size=_INT,
        num_local_experts=_E,
        num_experts_per_tok=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        layer_types=["full_attention"],
        quantization=quantization,
        tie_word_embeddings=tie_word_embeddings,
        vision=VisionConfig(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            patch_size=2,
            in_channels=3,
            out_hidden_size=_H,
            num_position_embeddings=4,
        ),
        image_token_id=99,
        temporal_patch_size=1,
    )


def _qwen35_projection_fixture(adapter, fc1, fc2, dtype):
    source = "model.language_model.layers.0.mlp.experts."
    quantization = QuantizationConfig(
        bits=4,
        group_size=32,
        quant_method="olive",
        sym=True,
        overrides={
            source + projection: QuantizationOverride(bits=bits)
            for projection, bits in (("gate_up_proj", fc1), ("down_proj", fc2))
        },
    )
    if adapter == "text":
        config = _moe_config(quantization)
        model_class = Qwen35MoECausalLMModel
        target = "model.layers.0.mlp."
    else:
        config = _moe_vl_config(quantization if adapter == "vl" else None)
        if adapter == "vl_component":
            config = dataclasses.replace(
                config, component_quantization={"decoder": quantization}
            )
        model_class = Qwen35MoEVL3ModelCausalLMModel
        target = "decoder.model.layers.0.mlp."
    config = dataclasses.replace(
        config, dtype=dtype, moe_intermediate_size=32, shared_expert_intermediate_size=32
    )
    state = {}
    torch_dtype = tensor_adapters.to_torch_dtype(dtype)
    for projection, bits, rows in (("gate_up_proj", fc1, 64), ("down_proj", fc2, _H)):
        packed_columns = 32 * bits // 8
        values = torch.arange(_E * rows * packed_columns).reshape(_E, rows, packed_columns)
        state[source + projection + "_qweight"] = (
            values // packed_columns * 7 + values % packed_columns
        ).to(torch.uint8)
        state[source + projection + "_scales"] = (
            torch.arange(_E * rows).reshape(_E, rows, 1) % 7 + 1
        ).to(torch_dtype) / 8
    return model_class(config), state, target


@pytest.mark.parametrize("adapter", ["text", "vl", "vl_component"])
@pytest.mark.parametrize("fc1,fc2", [(2, 3), (3, 2), (3, 3), (3, 4), (4, 3), (3, 8), (8, 3)])
@pytest.mark.parametrize("dtype", [ir.DataType.FLOAT16, ir.DataType.BFLOAT16])
@pytest.mark.parametrize("deferred", [False, True])
def test_qwen35_int3_qmoe_preprocess_binds_projection_payloads(
    adapter, fc1, fc2, dtype, deferred
):
    model, state, target = _qwen35_projection_fixture(adapter, fc1, fc2, dtype)
    transforms = {} if deferred else None
    result = model.preprocess_weights(dict(state), weight_transforms=transforms)
    source = "model.language_model.layers.0.mlp.experts."
    parameters = dict(model.named_parameters())
    for suffix, sidecar in (("experts_weights", "_qweight"), ("scales", "_scales")):
        gate_up = state[source + "gate_up_proj" + sidecar]
        assert torch.all(torch.any(gate_up[:, :32] != gate_up[:, 32:], dim=-1))
        expected = torch.stack(
            [gate_up[:, row] for i in range(32) for row in (i, i + 32)], dim=1
        )
        for fc, tensor in (
            ("fc1", expected),
            ("fc2", state[source + "down_proj" + sidecar]),
        ):
            name = target + fc + "_" + suffix
            if deferred and fc == "fc1":
                assert result[name].data_ptr() == gate_up.data_ptr()
                actual = transforms[name](result[name])
            else:
                actual = result[name]
            assert torch.equal(actual, tensor)
            assert tuple(result[name].shape) == tuple(parameters[name].shape)
            assert result[name].dtype == (
                torch.uint8 if sidecar == "_qweight" else tensor_adapters.to_torch_dtype(dtype)
            )
    assert not any(".mlp.experts." in name for name in result)


@pytest.mark.parametrize("adapter", ["text", "vl", "vl_component"])
def test_qwen35_int3_qmoe_rejects_float32_activations(adapter):
    with pytest.raises(ValueError, match="FP16 or BF16 activations"):
        model, state, _ = _qwen35_projection_fixture(adapter, 3, 4, ir.DataType.FLOAT)
        model.preprocess_weights(state)


@pytest.mark.parametrize("adapter", ["text", "vl", "vl_component"])
@pytest.mark.parametrize("dtype", [ir.DataType.FLOAT16, ir.DataType.BFLOAT16])
def test_qwen35_int3_qmoe_preprocess_rejects_mismatched_scale_dtype(adapter, dtype):
    model, state, _ = _qwen35_projection_fixture(adapter, 3, 4, dtype)
    key = "model.language_model.layers.0.mlp.experts.down_proj_scales"
    state[key] = state[key].float()
    with pytest.raises(ValueError, match="scales must match activation dtype"):
        model.preprocess_weights(state)


@pytest.mark.parametrize("adapter", ["text", "vl", "vl_component"])
def test_qwen35_non_int3_qmoe_preprocess_allows_float32_scales(adapter):
    model, state, target = _qwen35_projection_fixture(adapter, 2, 8, ir.DataType.FLOAT16)
    source = "model.language_model.layers.0.mlp.experts."
    for projection in ("gate_up_proj", "down_proj"):
        state[source + projection + "_scales"] = state[source + projection + "_scales"].float()
    result = model.preprocess_weights(state)
    assert result[target + "fc1_scales"].dtype == torch.float32
    assert result[target + "fc2_scales"].dtype == torch.float32


@pytest.mark.parametrize("adapter", ["text", "vl", "vl_component"])
def test_qwen35_non_int3_qmoe_preprocess_rejects_scale_conversion_overflow(adapter):
    model, state, _ = _qwen35_projection_fixture(adapter, 2, 8, ir.DataType.FLOAT16)
    key = "model.language_model.layers.0.mlp.experts.down_proj_scales"
    state[key] = state[key].float()
    state[key][0, 0, 0] = 65536
    with pytest.raises(ValueError, match="remain finite"):
        model.preprocess_weights(state)


class TestQwen35MoEQMoEExport:
    def test_language_model_source_prefix_resolves_mixed_layout(self):
        model = Qwen35MoECausalLMModel(_moe_config(_mixed_qwen35_quantization()))
        block = model.model.layers[0].mlp

        assert block.experts is None
        assert block.fc1_experts_weights.shape[-1] == _H * 2 // 8
        assert block.fc2_experts_weights.shape[-1] == _INT * 4 // 8

        out = model.preprocess_weights(_mixed_olive_expert_state_dict())
        prefix = "model.layers.0.mlp."
        assert out[prefix + "fc1_experts_weights"].shape[-1] == _H * 2 // 8
        assert out[prefix + "fc2_experts_weights"].shape[-1] == _INT * 4 // 8

    def test_language_model_regex_resolves_mixed_layout_and_sidecars(self):
        quantization = _mixed_qwen35_quantization(
            r"re:model\.language_model\.layers\.\d+\.mlp\.experts\.gate_up_proj"
        )
        model = Qwen35MoECausalLMModel(_moe_config(quantization))

        out = model.preprocess_weights(_mixed_olive_expert_state_dict())
        block = model.model.layers[0].mlp

        assert block._qmoe_quantization is not None
        assert block._qmoe_quantization.fc1.bits == 2
        assert out["model.layers.0.mlp.fc1_experts_weights"].shape[-1] == _H * 2 // 8

    def test_qwen3_only_regex_does_not_match_qwen35_source_alias(self):
        quantization = _mixed_qwen35_quantization(
            r"re:model\.layers\.\d+\.mlp\.experts\.gate_up_proj"
        )

        block = Qwen35MoECausalLMModel(_moe_config(quantization)).model.layers[0].mlp

        assert block._qmoe_quantization is not None
        assert not block._qmoe_quantization.is_mixed_width
        assert block._qmoe_quantization.fc1.bits == 4

    def test_excluded_routed_experts_fail_at_construction(self):
        quantization = dataclasses.replace(
            _mixed_qwen35_quantization(),
            modules_to_not_convert=("experts.gate_up_proj", "experts.down_proj"),
        )

        with pytest.raises(ValueError, match="routed expert exclusions"):
            Qwen35MoECausalLMModel(_moe_config(quantization))

    def test_moe_block_uses_qmoe_when_quantized(self):
        model = _moe_config(
            QuantizationConfig(bits=4, group_size=_BLK, quant_method="olive", sym=False)
        )
        model = Qwen35MoECausalLMModel(model)
        block = model.model.layers[0].mlp
        # Fused QMoE mode: no per-expert MLP ModuleList.
        assert block.experts is None
        assert hasattr(block, "fc1_experts_weights")

    def test_olive_preprocess_packs_qmoe_and_binds(self):
        config = _moe_config(
            QuantizationConfig(bits=4, group_size=_BLK, quant_method="olive", sym=False)
        )
        model = Qwen35MoECausalLMModel(config)
        out = model.preprocess_weights(_olive_expert_state_dict())

        prefix = "model.layers.0.mlp."
        assert out[prefix + "fc1_experts_weights"].shape == (_E, _FC1_OUT, _H * _BITS // 8)
        assert out[prefix + "fc1_scales"].shape == (_E, _FC1_OUT, _H // _BLK)
        assert out[prefix + "fc1_experts_zero_points"].shape == (_E, _FC1_OUT, 1)
        assert out[prefix + "fc2_experts_weights"].shape == (_E, _H, _INT * _BITS // 8)
        assert out[prefix + "fc2_scales"].shape == (_E, _H, _INT // _BLK)
        assert out[prefix + "fc2_experts_zero_points"].shape == (_E, _H, 1)

        # No per-expert dense-fallback storm leaked through.
        assert not any(".mlp.experts." in k for k in out)

        # Packed keys bind to real model parameters (weights actually load).
        param_names = {n for n, _ in model.named_parameters()}
        for suffix in (
            "fc1_experts_weights",
            "fc1_scales",
            "fc1_experts_zero_points",
            "fc2_experts_weights",
            "fc2_scales",
            "fc2_experts_zero_points",
        ):
            assert prefix + suffix in param_names

    def test_unquantized_preprocess_unfuses_dense_fallback(self):
        config = _moe_config(None)
        model = Qwen35MoECausalLMModel(config)
        p = "model.language_model.layers.0.mlp."
        fused = {
            p + "experts.gate_up_proj": torch.rand(_E, _FC1_OUT, _H),
            p + "experts.down_proj": torch.rand(_E, _H, _INT),
        }
        out = model.preprocess_weights(fused)

        # Dense fallback un-fuses into per-expert gate/up/down tensors.
        assert out["model.layers.0.mlp.experts.0.gate_proj.weight"].shape == (_INT, _H)
        assert out["model.layers.0.mlp.experts.0.up_proj.weight"].shape == (_INT, _H)
        assert out[f"model.layers.0.mlp.experts.{_E - 1}.down_proj.weight"].shape == (
            _H,
            _INT,
        )
        assert not any("fc1_experts_weights" in k for k in out)

    def test_unsupported_qmoe_quantization_with_packed_experts_raises(self):
        """Packed quantized expert weights + an unsupported QMoE ABI must raise.

        Regression test: ``group_size=24`` (not a power of two) makes
        ``_supported_qmoe_quantization`` reject the config, so
        ``preprocess_weights`` takes the dense-fallback branch. But that
        branch's fused-tensor unfuser only knows how to split *unquantized*
        float ``experts.gate_up_proj``/``experts.down_proj`` tensors -- there
        is no code path that splits packed ``_qweight``/``_scales``/
        ``_qzeros`` fused-expert tensors into per-expert quantized Linear
        initializers. Previously this silently fell through to
        ``cleaned[key] = value`` and produced a graph whose per-expert
        Linear modules expect keys that were never generated.
        """
        config = _moe_config(
            QuantizationConfig(bits=8, group_size=_BLK, quant_method="olive", sym=False)
        )
        model = Qwen35MoECausalLMModel(config)
        try:
            model.preprocess_weights(_olive_expert_state_dict())
        except ValueError as e:
            assert "QMoE ABI" in str(e)
        else:
            raise AssertionError("expected ValueError for unsupported QMoE + packed experts")


class TestQwen35MoEVL3ModelQMoEExport:
    def test_component_plan_preserves_mixed_expert_overrides(self):
        quantization = _mixed_qwen35_quantization()
        config = dataclasses.replace(
            _moe_vl_config(None),
            component_quantization={"decoder": quantization},
        )
        model = Qwen35MoEVL3ModelCausalLMModel(config)
        block = model.decoder.model.layers[0].mlp

        assert block.experts is None
        assert block.fc1_experts_weights.shape[-1] == _H * 2 // 8
        result = model.preprocess_weights(_mixed_olive_expert_state_dict())
        assert (
            result["decoder.model.layers.0.mlp.fc1_experts_weights"].shape[-1] == _H * 2 // 8
        )

    def test_plan_only_quantization_keeps_graph_and_qmoe_weights_aligned(self):
        quantization = QuantizationConfig(
            bits=4,
            group_size=_BLK,
            quant_method="olive",
            sym=False,
        )
        config = dataclasses.replace(
            _moe_vl_config(None),
            component_quantization={"decoder": quantization},
        )
        model = Qwen35MoEVL3ModelCausalLMModel(config)

        block = model.decoder.model.layers[0].mlp
        assert block.experts is None
        assert hasattr(block, "fc1_experts_weights")

        result = model.preprocess_weights(_olive_expert_state_dict())
        prefix = "decoder.model.layers.0.mlp."
        parameter_names = {name for name, _ in model.named_parameters()}
        for suffix in (
            "fc1_experts_weights",
            "fc1_scales",
            "fc2_experts_weights",
            "fc2_scales",
        ):
            assert prefix + suffix in result
            assert prefix + suffix in parameter_names

    def test_olive_preprocess_packs_qmoe_and_binds(self):
        config = _moe_vl_config(
            QuantizationConfig(bits=4, group_size=_BLK, quant_method="olive", sym=False)
        )
        model = Qwen35MoEVL3ModelCausalLMModel(config)
        out = model.preprocess_weights(_olive_expert_state_dict())

        prefix = "decoder.model.layers.0.mlp."
        assert out[prefix + "fc1_experts_weights"].shape == (
            _E,
            _FC1_OUT,
            _H * _BITS // 8,
        )
        assert out[prefix + "fc1_scales"].shape == (_E, _FC1_OUT, _H // _BLK)
        assert out[prefix + "fc1_experts_zero_points"].shape == (_E, _FC1_OUT, 1)
        assert out[prefix + "fc2_experts_weights"].shape == (
            _E,
            _H,
            _INT * _BITS // 8,
        )
        assert out[prefix + "fc2_scales"].shape == (_E, _H, _INT // _BLK)
        assert out[prefix + "fc2_experts_zero_points"].shape == (_E, _H, 1)
        assert not any(".mlp.experts." in key for key in out)

        param_names = {name for name, _ in model.named_parameters()}
        for suffix in (
            "fc1_experts_weights",
            "fc1_scales",
            "fc1_experts_zero_points",
            "fc2_experts_weights",
            "fc2_scales",
            "fc2_experts_zero_points",
        ):
            assert prefix + suffix in param_names

    def test_unquantized_preprocess_unfuses_dense_fallback(self):
        model = Qwen35MoEVL3ModelCausalLMModel(_moe_vl_config(None))
        prefix = "model.language_model.layers.0.mlp."
        out = model.preprocess_weights(
            {
                prefix + "experts.gate_up_proj": torch.rand(_E, _FC1_OUT, _H),
                prefix + "experts.down_proj": torch.rand(_E, _H, _INT),
            }
        )

        target = "decoder.model.layers.0.mlp."
        assert out[target + "experts.0.gate_proj.weight"].shape == (_INT, _H)
        assert out[target + "experts.0.up_proj.weight"].shape == (_INT, _H)
        assert out[target + f"experts.{_E - 1}.down_proj.weight"].shape == (_H, _INT)
        assert not any("fc1_experts_weights" in key for key in out)

    def test_unsupported_qmoe_quantization_with_packed_experts_raises(self):
        config = _moe_vl_config(
            QuantizationConfig(bits=8, group_size=_BLK, quant_method="olive", sym=False)
        )
        model = Qwen35MoEVL3ModelCausalLMModel(config)

        try:
            model.preprocess_weights(_olive_expert_state_dict())
        except ValueError as error:
            assert "QMoE ABI" in str(error)
        else:
            raise AssertionError("expected ValueError for unsupported QMoE + packed experts")

    def test_gptq_qmoe_export_raises_clear_error(self):
        config = _moe_vl_config(
            QuantizationConfig(bits=4, group_size=_BLK, quant_method="gptq", sym=False)
        )
        model = Qwen35MoEVL3ModelCausalLMModel(config)
        packed_experts = {
            "model.language_model.layers.0.mlp.experts.gate_up_proj.qweight": torch.zeros(
                _E, _H * _BITS // 32, _FC1_OUT, dtype=torch.int32
            )
        }

        try:
            model.preprocess_weights(packed_experts)
        except NotImplementedError as error:
            assert "only supports QMoE export for Olive-quantized checkpoints" in str(error)
            assert "gptq" in str(error)
        else:
            raise AssertionError("expected NotImplementedError for GPTQ VL-MoE export")

    def test_quantized_embeddings_or_lm_head_raise_clear_error(self):
        # The embedding table and the LM head are guarded independently, so
        # each error names only the parameter it rejected.
        for flag, key, expected, owner in (
            (
                "quantize_embeddings",
                "model.language_model.embed_tokens.weight_qweight",
                "Quantized embeddings are not yet supported",
                "decoder.model.embed_tokens",
            ),
            (
                "quantize_lm_head",
                "lm_head.weight_qweight",
                "Quantized LM heads are not yet supported",
                "decoder.lm_head",
            ),
        ):
            config = _moe_vl_config(
                QuantizationConfig(
                    bits=4,
                    group_size=_BLK,
                    quant_method="olive",
                    sym=False,
                    **{flag: True},
                )
            )
            model = Qwen35MoEVL3ModelCausalLMModel(config)
            packed_weight = {
                key: torch.zeros(config.vocab_size, _H * _BITS // 8, dtype=torch.uint8)
            }

            try:
                model.preprocess_weights(packed_weight)
            except NotImplementedError as error:
                assert expected in str(error)
                assert owner in str(error)
            else:
                raise AssertionError(
                    f"expected NotImplementedError when {flag}=True for VL-MoE export"
                )

    def test_quantization_preserves_vision_embedding_and_mtp_routing(self):
        config = _moe_vl_config(
            QuantizationConfig(
                bits=4,
                group_size=_BLK,
                quant_method="olive",
                sym=False,
                tie_word_embeddings=True,
            )
        )
        model = Qwen35MoEVL3ModelCausalLMModel(config)
        vision = torch.rand(32, 16)
        embedding = torch.rand(config.vocab_size, _H)
        state_dict = {
            **_olive_expert_state_dict(),
            "model.visual.blocks.0.mlp.linear_fc1.weight": vision,
            "model.language_model.embed_tokens.weight": embedding,
            "mtp_head.weight": torch.rand(1),
        }

        out = model.preprocess_weights(state_dict)

        assert out["vision_encoder.visual.blocks.0.mlp.up_proj.weight"] is vision
        assert out["decoder.model.embed_tokens.weight"] is embedding
        assert out["embedding.embed_tokens.weight"] is embedding
        assert out["decoder.lm_head.weight"] is embedding
        assert "mtp_head.weight" not in out


class TestQwen35VL3ModelQuantization:
    def test_olive_quantization_renames_and_binds(self):
        config = _moe_vl_config(
            QuantizationConfig(bits=4, group_size=_BLK, quant_method="olive", sym=False)
        )
        model = Qwen35VL3ModelCausalLMModel(config)
        target = "decoder.model.layers.0.self_attn.q_proj.weight"
        expected_shape = tuple(dict(model.named_parameters())[target].shape)
        key = "model.language_model.layers.0.self_attn.q_proj.weight_qweight"
        result = model.preprocess_weights(
            {
                key: torch.zeros(
                    expected_shape[0],
                    expected_shape[1] * expected_shape[2],
                    dtype=torch.uint8,
                )
            }
        )

        assert tuple(result[target].shape) == expected_shape

    def test_quantized_embeddings_or_lm_head_raise(self):
        # Guarded independently, so each error names only what it rejected.
        for flag, expected in (
            ("quantize_embeddings", "Quantized embeddings are not yet supported"),
            ("quantize_lm_head", "Quantized LM heads are not yet supported"),
        ):
            config = _moe_vl_config(
                QuantizationConfig(
                    bits=4,
                    group_size=_BLK,
                    quant_method="olive",
                    sym=False,
                    **{flag: True},
                )
            )
            model = Qwen35VL3ModelCausalLMModel(config)

            try:
                model.preprocess_weights({})
            except NotImplementedError as error:
                assert expected in str(error)
            else:
                raise AssertionError(
                    f"expected NotImplementedError when {flag}=True for dense VL export"
                )

    def test_gptq_and_awq_quantization(self):
        for quant_method in ("gptq", "awq"):
            config = _moe_vl_config(
                QuantizationConfig(
                    bits=4,
                    group_size=_BLK,
                    quant_method=quant_method,
                    sym=False,
                )
            )
            model = Qwen35VL3ModelCausalLMModel(config)
            target = "decoder.model.layers.0.self_attn.q_proj.weight"
            expected_shape = tuple(dict(model.named_parameters())[target].shape)
            k_packed = expected_shape[1] * _BLK * _BITS // 32
            key = "model.language_model.layers.0.self_attn.q_proj.qweight"
            result = model.preprocess_weights(
                {
                    key: torch.zeros(
                        k_packed,
                        expected_shape[0],
                        dtype=torch.int32,
                    )
                }
            )

            assert tuple(result[target].shape) == expected_shape

    def test_packed_embedding_or_lm_head_key_raises_without_config_flag(self):
        for quant_method, key in (
            ("olive", "model.language_model.embed_tokens.weight_qweight"),
            ("gptq", "model.language_model.embed_tokens.qweight"),
            ("awq", "lm_head.qweight"),
        ):
            config = _moe_vl_config(
                QuantizationConfig(
                    bits=4,
                    group_size=_BLK,
                    quant_method=quant_method,
                    sym=False,
                )
            )
            model = Qwen35VL3ModelCausalLMModel(config)

            try:
                model.preprocess_weights({key: torch.zeros(1)})
            except NotImplementedError as error:
                assert "Packed checkpoint key" in str(error)
            else:
                raise AssertionError(
                    f"expected packed {quant_method} embedding/head rejection"
                )

    def test_tied_lm_head_backfills_all_embedding_initializers(self):
        head = torch.randn(128, _H)
        for model_class in (
            Qwen35VL3ModelCausalLMModel,
            Qwen35MoEVL3ModelCausalLMModel,
        ):
            model = model_class(_moe_vl_config(None, tie_word_embeddings=True))
            result = model.preprocess_weights({"lm_head.weight": head})

            assert result["decoder.lm_head.weight"] is head
            assert result["decoder.model.embed_tokens.weight"] is head
            assert result["embedding.embed_tokens.weight"] is head

    def test_tying_partial_state_dict_without_tables_is_a_noop(self):
        for model_class in (
            Qwen35VL3ModelCausalLMModel,
            Qwen35MoEVL3ModelCausalLMModel,
        ):
            model = model_class(_moe_vl_config(None, tie_word_embeddings=True))
            assert model.preprocess_weights({}) == {}

    def test_unquantized_float_routing_is_unchanged(self):
        model = Qwen35VL3ModelCausalLMModel(_moe_vl_config(None))
        decoder_weight = torch.randn(_H, _H)
        vision_weight = torch.randn(32, 16)
        embedding = torch.randn(128, _H)
        result = model.preprocess_weights(
            {
                "model.language_model.layers.0.self_attn.q_proj.weight": decoder_weight,
                "model.visual.blocks.0.mlp.linear_fc1.weight": vision_weight,
                "model.language_model.embed_tokens.weight": embedding,
            }
        )

        assert result["decoder.model.layers.0.self_attn.q_proj.weight"] is decoder_weight
        assert result["vision_encoder.visual.blocks.0.mlp.up_proj.weight"] is vision_weight
        assert result["decoder.model.embed_tokens.weight"] is embedding
        assert result["embedding.embed_tokens.weight"] is embedding


# ---------------------------------------------------------------------------
# Mixed float/quantized decoder: Olive-quantized Qwen3.5/3.6-MoE keeps the
# GatedDeltaNet projections and shared_expert_gate in floating point. Dense
# Qwen3.5 and GPTQ/AWQ MoE checkpoints stay fully quantized.
# ---------------------------------------------------------------------------

# GatedDeltaNet dims chosen so in_proj_qkv is [key_dim * 2 + value_dim, _H]
# = [8 * 2 + 32, 32] = [48, 32] -- the exact shape from the Olive repro.
_LINEAR_ATTN_DIMS = dict(
    linear_num_value_heads=2,
    linear_num_key_heads=1,
    linear_key_head_dim=8,
    linear_value_head_dim=16,
    linear_conv_kernel_dim=4,
)
_QKV_OUT = 48
# Qwen3.5 full attention fuses the output gate into q_proj: 2 * heads * head_dim.
_Q_OUT = 2 * 4 * 8


def _hybrid_moe_config(
    quantization: QuantizationConfig | None, *, vision: bool = False
) -> object:
    """Two-layer Qwen3.5-MoE config: layer 0 linear attention, layer 1 full."""
    factory = _moe_vl_config if vision else _moe_config
    config = factory(quantization)
    config = dataclasses.replace(
        config,
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        **_LINEAR_ATTN_DIMS,
    )
    return config


def _hybrid_dense_config(quantization: QuantizationConfig | None) -> object:
    """Two-layer dense Qwen3.5 config: layer 0 linear attention, layer 1 full."""
    return make_config(
        num_hidden_layers=2,
        hidden_size=_H,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        layer_types=["linear_attention", "full_attention"],
        quantization=quantization,
        **_LINEAR_ATTN_DIMS,
    )


def _quant(method: str) -> QuantizationConfig:
    return QuantizationConfig(bits=4, group_size=_BLK, quant_method=method, sym=False)


def _olive_quant() -> QuantizationConfig:
    return _quant("olive")


def _packed_shape(out_features: int, in_features: int) -> tuple[int, int, int]:
    """MatMulNBits initializer shape for an int4 blk-``_BLK`` linear."""
    return (out_features, in_features // _BLK, _BLK * _BITS // 8)


def _dense_vl_config() -> object:
    """Two-layer dense Qwen3.5-VL config: layer 0 linear attention, layer 1 full."""
    return make_config(
        model_type="qwen3_5",
        num_hidden_layers=2,
        hidden_size=_H,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        layer_types=["linear_attention", "full_attention"],
        vision=VisionConfig(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            patch_size=2,
            in_channels=3,
            out_hidden_size=_H,
            num_position_embeddings=4,
        ),
        image_token_id=99,
        temporal_patch_size=1,
        **_LINEAR_ATTN_DIMS,
    )


@pytest.mark.parametrize("runtime_indices", [False, True])
def test_qwen35_vl_pruned_decoder_matches_full_decoder(runtime_indices):
    from mobius._builder import build_from_module
    from mobius._testing.ort_inference import OnnxModelSession
    from mobius.rewrite_rules._testing_utils import fill_random_weights

    config = _dense_vl_config()
    full = build_from_module(
        Qwen35VL3ModelCausalLMModel(config),
        config,
        task="hybrid-qwen-vl",
        execution_provider="cpu",
    )["decoder"]
    pruned = build_from_module(
        Qwen35VL3ModelCausalLMModel(config),
        config,
        task="hybrid-qwen-vl",
        execution_provider="cpu",
        prune_prefill_prefix=True,
        runtime_last_token_indices=runtime_indices,
    )["decoder"]
    assert ("last_token_indices" in {v.name for v in pruned.graph.inputs}) is runtime_indices
    fill_random_weights(full)
    weights = full.graph.initializers
    for name, value in pruned.graph.initializers.items():
        if value.const_value is None:
            value.const_value = weights[name].const_value

    batch, length = 2, 5
    rng = np.random.default_rng(0)
    feeds = {
        "inputs_embeds": rng.standard_normal((batch, length, _H), dtype=np.float32),
        "attention_mask": np.ones((batch, length), dtype=np.int64),
        "position_ids": np.broadcast_to(np.arange(length), (3, batch, length)).copy(),
    }
    for value in full.graph.inputs:
        if value.name.startswith("past_key_values."):
            # Concrete batch; empty past for symbolic sequence dims.
            shape = [
                dim if isinstance(dim, int) else batch if "batch" in str(dim) else 0
                for dim in value.shape
            ]
            feeds[value.name] = np.zeros(shape, dtype=np.float32)
    rows = np.asarray([1, 3] if runtime_indices else [length - 1] * batch)
    pruned_feeds = dict(feeds)
    if runtime_indices:
        pruned_feeds["last_token_indices"] = rows.astype(np.int32).reshape(batch, 1, 1)

    expected = OnnxModelSession(full, device="cpu", intra_op_num_threads=1).run(feeds)
    actual = OnnxModelSession(pruned, device="cpu", intra_op_num_threads=1).run(pruned_feeds)
    assert actual["logits"].shape == (batch, 1, config.vocab_size)
    np.testing.assert_allclose(
        actual["logits"][:, 0],
        expected["logits"][np.arange(batch), rows],
        rtol=1e-4,
        atol=1e-4,
    )
    assert expected.keys() == actual.keys()
    for name in expected:
        if name != "logits":
            np.testing.assert_allclose(actual[name], expected[name], rtol=1e-4, atol=1e-4)


def test_qwen35_moe_vl_rejects_prefill_pruning():
    from mobius._builder import build_from_module

    config = dataclasses.replace(
        _hybrid_moe_config(None, vision=True), model_type="qwen3_5_moe_vl"
    )
    with pytest.raises(ValueError, match=r"requires dense Qwen3\.5-VL"):
        build_from_module(
            Qwen35MoEVL3ModelCausalLMModel(config),
            config,
            task="hybrid-qwen-vl",
            prune_prefill_prefix=True,
        )


class TestQwen35MixedPrecisionDecoder:
    """Olive-quantized Qwen3.5/3.6-**MoE** leaves some decoder modules float.

    Olive's quantization walk excludes GatedDeltaNet (``linear_attn``, mapped
    for ``qwen3_5_moe``/``qwen3_5_moe_text`` only) and ``shared_expert_gate``,
    while ordinary attention, the shared expert MLP and the routed experts
    stay quantized. The exported MoE graph must match that mixed layout, and
    only for Olive: dense Qwen3.5 and GPTQ/AWQ MoE checkpoints keep a fully
    quantized ``linear_attn``/gate.
    """

    def test_linear_attention_projections_are_float(self):
        model = Qwen35MoECausalLMModel(_hybrid_moe_config(_olive_quant()))
        linear_attn = model.model.layers[0].linear_attn

        assert tuple(linear_attn.in_proj_qkv.weight.shape) == (_QKV_OUT, _H)
        assert linear_attn.in_proj_qkv.weight.dtype != ir.DataType.UINT8
        # Float Linear has no packed sidecar parameters.
        assert not hasattr(linear_attn.in_proj_qkv, "scales")
        for name in ("in_proj_z", "in_proj_b", "in_proj_a", "out_proj"):
            projection = getattr(linear_attn, name)
            assert len(projection.weight.shape) == 2, name
            assert projection.weight.dtype != ir.DataType.UINT8, name
            assert not hasattr(projection, "scales"), name

    def test_dense_olive_linear_attention_stays_quantized(self):
        """Dense Qwen3.5 is absent from Olive's MAMBA table -> still packed."""
        model = Qwen35CausalLMModel(_hybrid_dense_config(_olive_quant()))
        linear_attn = model.model.layers[0].linear_attn

        assert tuple(linear_attn.in_proj_qkv.weight.shape) == _packed_shape(_QKV_OUT, _H)
        assert linear_attn.in_proj_qkv.weight.dtype == ir.DataType.UINT8
        assert linear_attn.in_proj_qkv.scales is not None
        for name in ("in_proj_z", "in_proj_b", "in_proj_a", "out_proj"):
            projection = getattr(linear_attn, name)
            assert projection.weight.dtype == ir.DataType.UINT8, name
        # Ordinary attention in the dense stack is quantized as before.
        assert model.model.layers[1].self_attn.q_proj.weight.dtype == ir.DataType.UINT8

    @pytest.mark.parametrize("method", ["gptq", "awq"])
    def test_non_olive_quantization_preserves_existing_graph(self, method: str):
        """The Olive-specific fix does not change other graph formats."""
        model = Qwen35MoECausalLMModel(_hybrid_moe_config(_quant(method)))

        linear_attn = model.model.layers[0].linear_attn
        assert tuple(linear_attn.in_proj_qkv.weight.shape) == _packed_shape(_QKV_OUT, _H)
        assert linear_attn.in_proj_qkv.weight.dtype == ir.DataType.UINT8

        block = model.model.layers[1].mlp
        assert tuple(block.shared_expert_gate.weight.shape) == _packed_shape(1, _H)
        assert block.shared_expert_gate.weight.dtype == ir.DataType.UINT8
        # Routed experts still take the fused QMoE path.
        assert block.experts is None
        assert tuple(block.fc1_experts_weights.shape) == (_E, _FC1_OUT, _H * _BITS // 8)

    def test_full_attention_and_shared_expert_stay_quantized(self):
        model = Qwen35MoECausalLMModel(_hybrid_moe_config(_olive_quant()))
        layer = model.model.layers[1]

        q_proj = layer.self_attn.q_proj
        assert tuple(q_proj.weight.shape) == _packed_shape(_Q_OUT, _H)
        assert q_proj.weight.dtype == ir.DataType.UINT8
        assert q_proj.scales is not None

        gate_proj = layer.mlp.shared_expert.gate_proj
        assert tuple(gate_proj.weight.shape) == _packed_shape(_INT, _H)
        assert gate_proj.weight.dtype == ir.DataType.UINT8
        assert gate_proj.scales is not None

    def test_shared_expert_gate_is_float_and_router_gate_unchanged(self):
        model = Qwen35MoECausalLMModel(_hybrid_moe_config(_olive_quant()))
        block = model.model.layers[1].mlp

        assert tuple(block.shared_expert_gate.weight.shape) == (1, _H)
        assert block.shared_expert_gate.weight.dtype != ir.DataType.UINT8
        assert not hasattr(block.shared_expert_gate, "scales")

        # Router gate behavior is untouched: still a plain float [E, H] linear.
        assert tuple(block.gate.weight.shape) == (_E, _H)
        assert block.gate.weight.dtype != ir.DataType.UINT8

    def test_routed_experts_remain_fused_qmoe(self):
        model = Qwen35MoECausalLMModel(_hybrid_moe_config(_olive_quant()))
        block = model.model.layers[1].mlp

        assert block.experts is None
        assert tuple(block.fc1_experts_weights.shape) == (_E, _FC1_OUT, _H * _BITS // 8)
        assert tuple(block.fc2_experts_weights.shape) == (_E, _H, _INT * _BITS // 8)

    def test_unquantized_hybrid_layer_is_unaffected(self):
        model = Qwen35MoECausalLMModel(_hybrid_moe_config(None))
        assert tuple(model.model.layers[0].linear_attn.in_proj_qkv.weight.shape) == (
            _QKV_OUT,
            _H,
        )
        assert tuple(model.model.layers[1].mlp.shared_expert_gate.weight.shape) == (1, _H)
        assert tuple(model.model.layers[1].self_attn.q_proj.weight.shape) == (_Q_OUT, _H)

    def test_vl_decoder_shares_the_mixed_layout(self):
        model = Qwen35MoEVL3ModelCausalLMModel(_hybrid_moe_config(_olive_quant(), vision=True))
        layers = model.decoder.model.layers

        assert tuple(layers[0].linear_attn.in_proj_qkv.weight.shape) == (_QKV_OUT, _H)
        assert layers[0].linear_attn.in_proj_qkv.weight.dtype != ir.DataType.UINT8
        assert tuple(layers[1].mlp.shared_expert_gate.weight.shape) == (1, _H)
        assert layers[1].mlp.shared_expert_gate.weight.dtype != ir.DataType.UINT8
        assert layers[1].self_attn.q_proj.weight.dtype == ir.DataType.UINT8

    def test_component_retargeting_preserves_olive_float_subtrees(self):
        quantization = _olive_quant()
        config = dataclasses.replace(
            _hybrid_moe_config(quantization),
            component_quantization={"model": quantization},
        )
        model = Qwen35MoECausalLMModel(config)

        configure_component_quantization(model, config, model.default_task)

        linear_attn = model.model.layers[0].linear_attn
        assert type(linear_attn.in_proj_qkv) is not QuantizedLinear
        assert type(model.model.layers[1].mlp.shared_expert_gate) is not QuantizedLinear
        assert isinstance(model.model.layers[1].self_attn.q_proj, QuantizedLinear)

    def test_vl_decoder_override_uses_same_layout_for_graph_and_weights(self):
        from mobius._component_quantization import normalize_component_quantized_weights

        quantization = QuantizationConfig(
            bits=4,
            group_size=16,
            quant_method="olive",
            overrides={"model.language_model": QuantizationOverride(bits=8, group_size=32)},
        )
        config = dataclasses.replace(
            _moe_vl_config(quantization),
            component_quantization={"decoder": quantization},
        )
        model = Qwen35VL3ModelCausalLMModel(config)
        configure_component_quantization(model, config, model.default_task)
        q_proj = model.decoder.model.layers[0].self_attn.q_proj
        packed = torch.arange(q_proj._n * _H).reshape(q_proj._n, _H).to(torch.uint8)
        result = model.preprocess_weights(
            {
                "model.language_model.layers.0.self_attn.q_proj.weight_qweight": packed,
                "model.language_model.layers.0.self_attn.q_proj.weight_scales": torch.ones(
                    q_proj._n, 1
                ),
            }
        )

        assert isinstance(q_proj, QuantizedLinear)
        assert (q_proj._bits, q_proj._block_size) == (8, 32)
        assert result["decoder.model.layers.0.self_attn.q_proj.weight_qweight"] is packed
        result = normalize_component_quantized_weights(
            result,
            model,
            config,
            ("decoder", "vision_encoder", "embedding"),
            task=model.default_task,
        )
        torch.testing.assert_close(
            result["decoder.model.layers.0.self_attn.q_proj.weight"],
            packed.reshape(tuple(q_proj.weight.shape)),
        )

    def test_moe_vl_decoder_override_sizes_fused_qmoe_parameters(self):
        quantization = QuantizationConfig(
            bits=4,
            group_size=16,
            quant_method="olive",
            overrides={
                r"re:model\.language_model\..*": QuantizationOverride(bits=4, group_size=32)
            },
        )
        config = dataclasses.replace(
            _moe_vl_config(quantization),
            moe_intermediate_size=32,
            component_quantization={"decoder": quantization},
        )

        model = Qwen35MoEVL3ModelCausalLMModel(config)
        block = model.decoder.model.layers[0].mlp

        assert block._qmoe_quantization is not None
        assert block._qmoe_quantization.fc1.group_size == 32
        assert tuple(block.fc1_scales.shape) == (_E, 64, 1)
        assert tuple(block.fc2_scales.shape) == (_E, _H, 1)

    def test_mixed_olive_state_dict_preprocesses_and_binds(self):
        """Post-#2630 Olive checkpoint (float deltanet + gate) binds cleanly."""
        config = _hybrid_moe_config(_olive_quant())
        model = Qwen35MoECausalLMModel(config)

        linear_attn = "model.language_model.layers.0.linear_attn."
        moe = "model.language_model.layers.1.mlp."
        attn = "model.language_model.layers.1.self_attn."
        state_dict: dict[str, torch.Tensor] = {
            # Float (unquantized by Olive) GatedDeltaNet projections.
            linear_attn + "in_proj_qkv.weight": torch.rand(_QKV_OUT, _H),
            linear_attn + "in_proj_z.weight": torch.rand(32, _H),
            linear_attn + "in_proj_b.weight": torch.rand(2, _H),
            linear_attn + "in_proj_a.weight": torch.rand(2, _H),
            linear_attn + "out_proj.weight": torch.rand(_H, 32),
            # Float shared-expert gate.
            moe + "shared_expert_gate.weight": torch.rand(1, _H),
            # Quantized ordinary attention + shared expert.
            attn + "q_proj.weight_qweight": torch.randint(
                0, 256, (_Q_OUT, _H * _BITS // 8), dtype=torch.uint8
            ),
            attn + "q_proj.weight_scales": torch.rand(_Q_OUT, _H // _BLK),
            moe + "shared_expert.gate_proj.weight_qweight": torch.randint(
                0, 256, (_INT, _H * _BITS // 8), dtype=torch.uint8
            ),
            moe + "shared_expert.gate_proj.weight_scales": torch.rand(_INT, _H // _BLK),
        }
        # Fused QMoE experts for layer 1.
        for key, value in _olive_expert_state_dict().items():
            state_dict[key.replace("layers.0.", "layers.1.")] = value

        out = model.preprocess_weights(state_dict)
        params = dict(model.named_parameters())

        # Every produced initializer binds to a parameter of matching shape.
        for key, value in out.items():
            assert key in params, key
            assert tuple(params[key].shape) == tuple(value.shape), key

        assert tuple(out["model.layers.0.linear_attn.in_proj_qkv.weight"].shape) == (
            _QKV_OUT,
            _H,
        )
        assert tuple(out["model.layers.1.mlp.shared_expert_gate.weight"].shape) == (1, _H)
        assert tuple(out["model.layers.1.self_attn.q_proj.weight"].shape) == _packed_shape(
            _Q_OUT, _H
        )
        assert "model.layers.1.mlp.fc1_experts_weights" in out
