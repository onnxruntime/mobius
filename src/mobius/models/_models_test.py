# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Tests for model building — base class and infrastructure unit tests.

Architecture-specific graph construction tests live in tests/build_graph,
which covers every registered model type via ALL_CAUSAL_LM_CONFIGS.  This file
focuses on the base class contracts and build infrastructure that are not
exercised by the parametrized tests there.
"""

from __future__ import annotations

import numpy as np
import onnx_ir as ir
import pytest
import torch

from mobius._build_context import prefill_prefix_pruning
from mobius._builder import build_from_module
from mobius._configs import QuantizationConfig
from mobius._registry import (
    MODEL_MAP,
    ModelRegistry,
    registry,
)
from mobius._testing import create_test_builder, create_test_input, make_config
from mobius._testing.ort_inference import OnnxModelSession
from mobius.components import LayerNorm, Linear, QuantizedLinear, RMSNormBias
from mobius.models.base import CausalLMModel, TextModel, _retain_last_sequence_token
from mobius.models.moe import MoECausalLMModel, Phi3MoECausalLMModel, PhiMoEGGUFCausalLMModel
from mobius.models.qwen35 import Qwen35CausalLMModel
from mobius.rewrite_rules._testing_utils import fill_random_weights
from mobius.tasks import CausalLMTask, HybridCausalLMTask
from mobius.tasks._base import _make_graph


@pytest.mark.parametrize("sequence_length,positions", [(5, [1, 4, 2]), (1, [0, 0])])
def test_runtime_last_token_indices_select_each_batch_row(
    sequence_length, positions, tmp_path
):
    ort = pytest.importorskip("onnxruntime")
    graph, builder = _make_graph()
    hidden = builder.input(
        "hidden_states", dtype=ir.DataType.FLOAT, shape=["batch", "sequence", 4]
    )
    indices = builder.input(
        "last_token_indices", dtype=ir.DataType.INT32, shape=["batch", 1, 1]
    )
    with prefill_prefix_pruning(True, indices):
        selected = _retain_last_sequence_token(builder.op, hidden)
    selected.name = "selected"
    selected.type = ir.TensorType(ir.DataType.FLOAT)
    selected.shape = ir.Shape(["batch", 1, 4])
    graph.outputs.append(selected)
    model = ir.Model(graph, ir_version=10)
    model_path = tmp_path / "last-token-indices.onnx"
    ir.save(model, model_path)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(
        str(model_path),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    values = np.arange(len(positions) * sequence_length * 4, dtype=np.float32).reshape(
        len(positions), sequence_length, 4
    )
    actual = session.run(
        None,
        {
            "hidden_states": values,
            "last_token_indices": np.asarray(positions, dtype=np.int32).reshape(-1, 1, 1),
        },
    )[0]
    np.testing.assert_array_equal(
        actual, values[np.arange(len(positions)), positions][:, None, :]
    )


def _zero_inputs(model: ir.Model, batch: int) -> dict:
    """Zero-filled feeds for every graph input, with empty past sequence axes."""
    feeds = {}
    for value in model.graph.inputs:
        dims = [
            dim if isinstance(dim, int) else (batch if str(dim) == "batch" else 0)
            for dim in value.shape
        ]
        feeds[value.name] = np.zeros(dims, dtype=value.dtype.numpy())
    return feeds


@pytest.mark.parametrize("hybrid", [False, True])
def test_runtime_prefill_pruning_text_generation_parity(hybrid):
    if hybrid:
        config = make_config(
            num_hidden_layers=2,
            hidden_size=32,
            intermediate_size=64,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            layer_types=["linear_attention", "full_attention"],
            linear_num_value_heads=2,
            linear_num_key_heads=1,
            linear_key_head_dim=8,
            linear_value_head_dim=16,
            linear_conv_kernel_dim=4,
        )
        module_cls, task_cls = Qwen35CausalLMModel, HybridCausalLMTask
    else:
        config = make_config()
        module_cls, task_cls = CausalLMModel, CausalLMTask
    full = build_from_module(module_cls(config), config, task=task_cls())["model"]
    pruned = build_from_module(
        module_cls(config), config, task=task_cls(), prune_prefill_prefix="runtime"
    )["model"]
    indices = next(v for v in pruned.graph.inputs if v.name == "last_token_indices")
    assert indices.dtype == ir.DataType.INT32
    assert list(indices.shape)[1:] == [1, 1]
    fill_random_weights(full)
    for name, initializer in pruned.graph.initializers.items():
        if initializer.const_value is None:
            initializer.const_value = full.graph.initializers[name].const_value

    full_session = OnnxModelSession(full, device="cpu", intra_op_num_threads=1)
    pruned_session = OnnxModelSession(pruned, device="cpu", intra_op_num_threads=1)
    batch, sequence_length = 2, 5
    attention_mask = np.asarray([[1, 1, 0, 0, 0], [1, 1, 1, 1, 0]], dtype=np.int64)
    feeds = _zero_inputs(full, batch)
    feeds["input_ids"] = np.random.default_rng(0).integers(
        0, config.vocab_size, (batch, sequence_length), dtype=np.int64
    )
    feeds["attention_mask"] = attention_mask
    feeds["position_ids"] = np.cumsum(attention_mask, axis=1) * attention_mask - attention_mask
    selected = np.asarray([1, 3])
    expected = full_session.run(feeds)["logits"][np.arange(batch), selected][:, None, :]
    actual = pruned_session.run(
        {**feeds, "last_token_indices": selected.astype(np.int32).reshape(batch, 1, 1)}
    )["logits"]
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4)


def test_runtime_prefill_pruning_static_cache_parity():
    config = make_config()
    max_seq_len = 16
    full = build_from_module(
        CausalLMModel(config),
        config,
        task=CausalLMTask(static_cache=True, max_seq_len=max_seq_len),
        execution_provider="cpu",
    )["model"]
    pruned = build_from_module(
        CausalLMModel(config),
        config,
        task=CausalLMTask(static_cache=True, max_seq_len=max_seq_len),
        execution_provider="cpu",
        prune_prefill_prefix="runtime",
    )["model"]
    indices = next(v for v in pruned.graph.inputs if v.name == "last_token_indices")
    assert indices.dtype == ir.DataType.INT32
    assert list(indices.shape)[1:] == [1, 1]
    fill_random_weights(full)
    for name, initializer in pruned.graph.initializers.items():
        if initializer.const_value is None:
            initializer.const_value = full.graph.initializers[name].const_value

    full_session = OnnxModelSession(full, device="cpu", intra_op_num_threads=1)
    pruned_session = OnnxModelSession(pruned, device="cpu", intra_op_num_threads=1)
    batch, sequence_length = 2, 5
    feeds = {}
    for value in full.graph.inputs:
        dims = [
            dim if isinstance(dim, int) else (batch if str(dim) == "batch" else 0)
            for dim in value.shape
        ]
        feeds[value.name] = np.zeros(dims, dtype=value.dtype.numpy())
    feeds["input_ids"] = np.random.default_rng(0).integers(
        0, config.vocab_size, (batch, sequence_length), dtype=np.int64
    )
    feeds["position_ids"] = np.tile(np.arange(sequence_length, dtype=np.int64), (batch, 1))
    feeds["write_indices"] = np.zeros((batch,), dtype=np.int64)
    feeds["nonpad_kv_seqlen"] = np.full((batch,), sequence_length, dtype=np.int64)
    selected = np.asarray([1, 3])
    full_out = full_session.run(feeds)
    actual = pruned_session.run(
        {**feeds, "last_token_indices": selected.astype(np.int32).reshape(batch, 1, 1)}
    )
    assert full_out["logits"].shape == (batch, sequence_length, config.vocab_size)
    assert actual["logits"].shape == (batch, 1, config.vocab_size)
    np.testing.assert_allclose(
        actual["logits"],
        full_out["logits"][np.arange(batch), selected][:, None, :],
        rtol=1e-4,
        atol=1e-4,
    )
    cache_outputs = [v.name for v in full.graph.outputs if v.name != "logits"]
    assert cache_outputs
    for name in cache_outputs:
        np.testing.assert_allclose(actual[name], full_out[name], rtol=1e-4, atol=1e-4)


def test_runtime_prefill_pruning_rejects_model_ignoring_indices():
    class FixedLastTokenCausalLM(CausalLMModel):
        def forward(self, op, input_ids, attention_mask, position_ids, past_key_values=None):
            hidden_states, present = self.model(
                op,
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
            )
            last = op.Gather(hidden_states, op.Constant(value_ints=[-1]), axis=1)
            return self.lm_head(op, last), present

    config = make_config()
    build_from_module(FixedLastTokenCausalLM(config), config, prune_prefill_prefix=True)
    with pytest.raises(
        ValueError,
        match=r"FixedLastTokenCausalLM does not support prune_prefill_prefix='runtime'",
    ):
        build_from_module(
            FixedLastTokenCausalLM(config), config, prune_prefill_prefix="runtime"
        )


def test_prefill_pruning_rejects_paged_cache():
    config = make_config()
    with pytest.raises(
        ValueError, match="prune_prefill_prefix is not supported with paged_cache"
    ):
        build_from_module(
            CausalLMModel(config),
            config,
            task=CausalLMTask(paged_cache=True),
            prune_prefill_prefix=True,
        )


_INT64_MAX = 2**63 - 1


class TestTextModel:
    def test_text_model_params(self):
        config = make_config()
        model = TextModel(config)
        param_names = [n for n, _ in model.named_parameters()]
        assert any("embed_tokens" in n for n in param_names)
        assert any("norm" in n for n in param_names)
        assert any("layers" in n for n in param_names)

    def test_text_model_num_layers(self):
        config = make_config(num_hidden_layers=4)
        model = TextModel(config)
        assert len(model.layers) == 4


class TestCausalLMModel:
    def test_causal_lm_model_has_lm_head(self):
        config = make_config()
        model = CausalLMModel(config)
        param_names = [n for n, _ in model.named_parameters()]
        assert any("lm_head" in n for n in param_names)

    def test_preprocess_weights_tied_embeddings(self):
        config = make_config(tie_word_embeddings=True)
        model = CausalLMModel(config)

        weight = torch.zeros(100, 64)
        sd = {"lm_head.weight": weight}
        sd = model.preprocess_weights(sd)
        assert "model.embed_tokens.weight" in sd
        assert sd["model.embed_tokens.weight"] is weight

    def test_preprocess_weights_no_tied(self):
        config = make_config(tie_word_embeddings=False)
        model = CausalLMModel(config)
        sd = {"lm_head.weight": torch.zeros(100, 64)}
        sd = model.preprocess_weights(sd)
        assert "model.embed_tokens.weight" not in sd

    def test_phimoe_norm_matches_checkpoint_format(self):
        config = make_config(
            num_local_experts=4,
            num_experts_per_tok=2,
            partial_rotary_factor=0.5,
        )
        native = Phi3MoECausalLMModel(config)
        gguf = PhiMoEGGUFCausalLMModel(config)
        assert isinstance(native.model.layers[0].input_layernorm, LayerNorm)
        assert isinstance(gguf.model.layers[0].input_layernorm, RMSNormBias)

    @pytest.mark.parametrize(
        ("quantize_lm_head", "head_type"),
        [(False, Linear), (True, QuantizedLinear)],
    )
    def test_phimoe_gguf_honors_quantized_head_contract(self, quantize_lm_head, head_type):
        config = make_config(
            num_local_experts=4,
            num_experts_per_tok=2,
            partial_rotary_factor=0.5,
            quantization=QuantizationConfig(
                bits=4,
                group_size=32,
                quant_method="gguf",
                sym=True,
                quantize_lm_head=quantize_lm_head,
            ),
        )
        module = PhiMoEGGUFCausalLMModel(config)

        assert isinstance(module.model.layers[0].self_attn.q_proj, QuantizedLinear)
        assert isinstance(module.lm_head, head_type)

        # Isolate the head contract: raw GGUF routed experts have no sparse export.
        builder, op, graph = create_test_builder()
        hidden = create_test_input(builder, "hidden", [1, 2, config.hidden_size])
        graph.outputs.append(module.lm_head(op, hidden))
        assert any(node.op_type == "MatMulNBits" for node in graph) is quantize_lm_head
        assert hasattr(module.lm_head, "scales") is quantize_lm_head


class TestBuildFromModule:
    def test_build_base_model(self):
        config = make_config()
        module = CausalLMModel(config)
        model = build_from_module(module, config)["model"]
        assert isinstance(model, ir.Model)
        assert model.graph.num_nodes() > 0
        assert len(model.graph.inputs) > 0
        assert len(model.graph.outputs) > 0

    def test_build_model_inputs(self):
        config = make_config()
        module = CausalLMModel(config)
        model = build_from_module(module, config)["model"]
        input_names = [v.name for v in model.graph.inputs]
        assert "input_ids" in input_names
        assert "attention_mask" in input_names
        assert "position_ids" in input_names
        assert "past_key_values.0.key" in input_names
        assert "past_key_values.0.value" in input_names

    def test_build_model_outputs(self):
        config = make_config()
        module = CausalLMModel(config)
        model = build_from_module(module, config)["model"]
        output_names = [v.name for v in model.graph.outputs]
        assert "logits" in output_names
        assert "present.0.key" in output_names
        assert "present.0.value" in output_names

    def test_build_model_num_kv_caches(self):
        config = make_config(num_hidden_layers=3)
        module = CausalLMModel(config)
        model = build_from_module(module, config)["model"]
        output_names = [v.name for v in model.graph.outputs]
        for i in range(3):
            assert f"present.{i}.key" in output_names
            assert f"present.{i}.value" in output_names

    def test_build_model_has_initializers(self):
        config = make_config()
        module = CausalLMModel(config)
        model = build_from_module(module, config)["model"]
        init_names = list(model.graph.initializers.keys())
        assert len(init_names) > 0
        assert any("embed_tokens" in n for n in init_names)
        assert any("lm_head" in n for n in init_names)

    def test_build_model_save_load_roundtrip(self, tmp_path):
        config = make_config()
        module = CausalLMModel(config)
        model = build_from_module(module, config)["model"]
        path = str(tmp_path / "test_roundtrip.onnx")
        ir.save(model, path)
        loaded = ir.load(path)
        assert loaded.graph.num_nodes() == model.graph.num_nodes()

    def test_build_with_task_instance(self):
        config = make_config()
        module = CausalLMModel(config)
        model = build_from_module(module, config, task=CausalLMTask())["model"]
        assert isinstance(model, ir.Model)
        assert model.graph.num_nodes() > 0

    def test_build_with_task_string(self):
        config = make_config()
        module = CausalLMModel(config)
        model = build_from_module(module, config, task="text-generation")["model"]
        assert isinstance(model, ir.Model)
        assert model.graph.num_nodes() > 0

    def test_build_with_prune_prefill_prefix_feature(self):
        config = make_config()
        module = CausalLMModel(config)
        model = build_from_module(module, config, prune_prefill_prefix=True)["model"]

        logits = next(v for v in model.graph.outputs if v.name == "logits")
        assert len(logits.shape) == 3
        assert logits.shape[1] == 1
        assert logits.shape[2] == config.vocab_size

    def test_build_with_output_layer_indices(self):
        config = make_config(num_hidden_layers=4, output_layer_indices=[1, 2])
        module = CausalLMModel(config)
        model = build_from_module(module, config)["model"]
        output_names = [v.name for v in model.graph.outputs]
        assert "logits" in output_names
        assert "hidden_states.1" in output_names
        assert "hidden_states.2" in output_names
        assert "hidden_states.0" not in output_names
        assert "hidden_states.3" not in output_names

    def test_build_without_output_layer_indices_unchanged(self):
        # Default (None) must preserve the legacy 2-tuple output set:
        # logits + present.{i}.key/value only, no hidden_states.* outputs.
        config = make_config(num_hidden_layers=2)
        module = CausalLMModel(config)
        model = build_from_module(module, config)["model"]
        output_names = [v.name for v in model.graph.outputs]
        assert not any(n.startswith("hidden_states.") for n in output_names)

    def test_build_output_layer_indices_preserves_order(self):
        # Caller-supplied order is preserved in the graph outputs, so a
        # downstream draft model can zip(indices, outputs) without sorting.
        config = make_config(num_hidden_layers=5, output_layer_indices=[3, 0, 2])
        module = CausalLMModel(config)
        model = build_from_module(module, config)["model"]
        hs_outputs = [
            v.name for v in model.graph.outputs if v.name.startswith("hidden_states.")
        ]
        assert hs_outputs == ["hidden_states.3", "hidden_states.0", "hidden_states.2"]


class TestTextModelOutputHiddenStates:
    def test_textmodel_output_layer_indices_default_none(self):
        config = make_config()
        model = TextModel(config)
        assert model.output_layer_indices is None

    def test_textmodel_output_layer_indices_set(self):
        config = make_config(num_hidden_layers=4, output_layer_indices=[0, 3])
        model = TextModel(config)
        assert model.output_layer_indices == [0, 3]


class TestPrunePrefillPrefix:
    """Tests for the ``prune_prefill_prefix`` option in :class:`CausalLMTask`.

    When ``True``, a ``Gather + Unsqueeze`` is inserted after the LM head
    so logits are produced for only the last sequence position.
    The generic causal task applies the optimization immediately before the LM head.
    """

    def _build(self, prune_prefill_prefix: bool = False) -> ir.Model:
        config = make_config()
        module = CausalLMModel(config)
        task = CausalLMTask(prune_prefill_prefix=prune_prefill_prefix)
        return build_from_module(module, config, task=task)["model"]

    def test_default_emits_no_prefill_prefix_pruning(self):
        """Default graph emits full [B, S, vocab] logits."""
        model = self._build(prune_prefill_prefix=False)

        logits = next(v for v in model.graph.outputs if v.name == "logits")
        # Logits must remain rank-3 [B, S, vocab]
        assert len(logits.shape) == 3, (
            f"Expected rank-3 logits [B, S, V], got rank {len(logits.shape)}: "
            f"shape={list(logits.shape)!r}"
        )
        # The full path: shape[1] is a symbolic dim ("sequence_length"), not 1
        seq_dim = logits.shape[1]
        assert seq_dim != 1, (
            f"Expected dynamic sequence_length in logits dim 1, got {seq_dim!r}"
        )
        # Last dim is the vocabulary size
        config = make_config()
        assert logits.shape[2] == config.vocab_size

    def test_prune_emits_gather_on_logits(self):
        """Pruning selects the final hidden state before the LM-head MatMul."""
        model = self._build(prune_prefill_prefix=True)

        logits = next(v for v in model.graph.outputs if v.name == "logits")
        # Logits must still be rank-3 [B, 1, vocab] (NOT rank-4 [B, 1, 1, V])
        assert len(logits.shape) == 3, (
            f"Expected rank-3 logits [B, 1, V] after pruning, got rank "
            f"{len(logits.shape)}: shape={list(logits.shape)!r}"
        )
        # Pruned: dim 1 must be the literal integer 1
        seq_dim = logits.shape[1]
        assert seq_dim == 1, f"Expected logits dim 1 to be 1 after pruning, got {seq_dim!r}"
        # Last dim is still the vocabulary size
        config = make_config()
        assert logits.shape[2] == config.vocab_size
        lm_head = logits.producer()
        assert lm_head is not None and lm_head.op_type == "MatMul"
        unsqueeze = lm_head.inputs[0].producer()
        assert unsqueeze is not None and unsqueeze.op_type == "Unsqueeze"
        gather = unsqueeze.inputs[0].producer()
        assert gather is not None and gather.op_type == "Gather"

    def test_prune_does_not_change_input_shapes(self):
        """Pruning only affects output.

        input_ids still has dynamic sequence_length
        so the model accepts arbitrary prompts.
        """
        model = self._build(prune_prefill_prefix=True)

        input_ids = next(v for v in model.graph.inputs if v.name == "input_ids")
        # input dim 1 (sequence_length) should still be dynamic, not 1
        assert input_ids.shape[1] != 1

    def test_custom_forward_that_ignores_pruning_fails(self):
        class UnsupportedCausalLM(CausalLMModel):
            def forward(
                self,
                op,
                input_ids,
                attention_mask,
                position_ids,
                past_key_values=None,
            ):
                hidden_states, present = self.model(
                    op,
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_values=past_key_values,
                )
                return self.lm_head(op, hidden_states), present

        config = make_config()
        with pytest.raises(ValueError, match="does not support prune_prefill_prefix"):
            build_from_module(UnsupportedCausalLM(config), config, prune_prefill_prefix=True)

    @staticmethod
    def _quantized_moe_config(**quantization):
        return make_config(
            num_local_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=64,
            dtype=ir.DataType.FLOAT16,
            quantization=QuantizationConfig(bits=4, group_size=32, sym=True, **quantization),
        )

    @pytest.mark.parametrize(
        ("model_class", "quantization"),
        [
            pytest.param(
                MoECausalLMModel, {"quant_method": "olive", "quantize_moe": True}, id="qmoe"
            ),
            pytest.param(
                PhiMoEGGUFCausalLMModel,
                {
                    "quant_method": "olive",
                    "quantize_moe": True,
                    "quantize_lm_head": True,
                },
                id="matmulnbits-head-with-bias",
            ),
        ],
    )
    def test_prune_quantized_moe_infers_logits_shape(
        self, model_class, quantization, monkeypatch
    ):
        """MatMulNBits and QMoE have no ONNX schema; the task infers the logits shape itself."""
        # Skip the optimizer, which runs shape inference too, to check the task's own graph.
        monkeypatch.setattr("mobius._builder.optimize_model", lambda *args, **kwargs: None)
        config = self._quantized_moe_config(**quantization)
        module = model_class(config)
        model = build_from_module(module, config, prune_prefill_prefix=True)["model"]

        logits = next(v for v in model.graph.outputs if v.name == "logits")
        assert len(logits.shape) == 3
        assert logits.shape[1] == 1
        assert logits.shape[2] == config.vocab_size

    @pytest.mark.parametrize(
        ("index", "axis", "axes"),
        [
            pytest.param(None, None, None, id="unpruned"),
            pytest.param(-1, 0, [1], id="gather-axis-0"),
            pytest.param([0, 1], 1, [1], id="gather-two-positions"),
            pytest.param([-1], 1, [1], id="gather-vector-index"),
            pytest.param(-1, 1, [0], id="unsqueeze-axis-0"),
            pytest.param(slice(-2, None), 1, None, id="slice-last-two"),
        ],
    )
    def test_prune_quantized_moe_rejects_other_selections(self, index, axis, axes):
        """The inferred logits shape rejects every selection but the last token."""

        class CustomSelectionMoE(MoECausalLMModel):
            def forward(
                self,
                op,
                input_ids,
                attention_mask,
                position_ids,
                past_key_values=None,
            ):
                hidden_states, present = self.model(
                    op,
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_values=past_key_values,
                )
                if isinstance(index, slice):
                    hidden_states = op.Slice(
                        hidden_states,
                        op.Constant(value_ints=[index.start]),
                        op.Constant(value_ints=[_INT64_MAX]),
                        op.Constant(value_ints=[axis]),
                    )
                elif index is not None:
                    indices = op.Constant(value=ir.tensor(index, dtype=ir.DataType.INT64))
                    hidden_states = op.Unsqueeze(
                        op.Gather(hidden_states, indices, axis=axis),
                        op.Constant(value_ints=axes),
                    )
                return self.lm_head(op, hidden_states), present

        config = self._quantized_moe_config(quant_method="olive", quantize_moe=True)
        with pytest.raises(ValueError, match="does not support prune_prefill_prefix"):
            build_from_module(CustomSelectionMoE(config), config, prune_prefill_prefix=True)

    def test_prune_quantized_moe_rejects_non_bias_add(self):
        """Adding full-sequence logits broadcasts the pruned logits back to every position."""

        class FullSequenceAddMoE(MoECausalLMModel):
            def forward(
                self,
                op,
                input_ids,
                attention_mask,
                position_ids,
                past_key_values=None,
            ):
                hidden_states, present = self.model(
                    op,
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_values=past_key_values,
                )
                last = op.Unsqueeze(
                    op.Gather(
                        hidden_states,
                        op.Constant(value=ir.tensor(-1, dtype=ir.DataType.INT64)),
                        axis=1,
                    ),
                    op.Constant(value_ints=[1]),
                )
                logits = op.Add(self.lm_head(op, last), self.lm_head(op, hidden_states))
                return logits, present

        config = self._quantized_moe_config(quant_method="olive", quantize_moe=True)
        with pytest.raises(ValueError, match="does not support prune_prefill_prefix"):
            build_from_module(FullSequenceAddMoE(config), config, prune_prefill_prefix=True)


class TestDeepStackCaptureOrdering:
    """``output_layer_indices`` must capture the post-DeepStack-injection state.

    Regression for the ordering bug where intermediate hidden states were
    captured *before* the DeepStack ``Add``, so requested layers within the
    DeepStack range missed the injected vision contribution (and diverged from
    HuggingFace ``output_hidden_states`` semantics, where ``hidden_states[k+1]``
    is layer ``k``'s output with DeepStack already added).
    """

    def test_intermediate_capture_reflects_deepstack_injection(self):
        from mobius.tasks._base import _make_graph

        # 3 layers, all captured; DeepStack embeds cover only layers 0 and 1.
        config = make_config(num_hidden_layers=3, output_layer_indices=[0, 1, 2])
        model = TextModel(config)

        _graph, builder = _make_graph()
        op = builder.op
        batch = ir.SymbolicDim("batch")
        seq = ir.SymbolicDim("sequence_len")
        input_ids = builder.input("input_ids", dtype=ir.DataType.INT64, shape=[batch, seq])
        attention_mask = builder.input(
            "attention_mask", dtype=ir.DataType.INT64, shape=[batch, seq]
        )
        position_ids = builder.input(
            "position_ids", dtype=ir.DataType.INT64, shape=[batch, seq]
        )
        deepstack = [
            builder.input(
                f"deepstack_embeds.{i}",
                dtype=config.dtype,
                shape=[batch, seq, config.hidden_size],
            )
            for i in range(2)
        ]

        _hidden, _present, intermediates = model(
            op,
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            deepstack_embeds=deepstack,
        )
        captured = dict(zip([0, 1, 2], intermediates))

        # Layers 0 and 1: the captured value is the output of the DeepStack Add,
        # whose inputs include the corresponding deepstack_embeds tensor.
        for layer_idx in (0, 1):
            producer = captured[layer_idx].producer()
            assert producer is not None and producer.op_type == "Add"
            assert deepstack[layer_idx] in list(producer.inputs)

        # Layer 2 has no DeepStack embed: its captured value is the raw layer
        # output and must not consume any deepstack_embeds tensor.
        prod2 = captured[2].producer()
        assert prod2 is None or all(d not in list(prod2.inputs) for d in deepstack)


class TestModelRegistry:
    def test_registry_not_empty(self):
        assert len(registry) > 0

    def test_registry_has_architectures(self):
        assert len(registry) >= 50

    def test_all_registry_values_are_callable(self):
        for name in registry.architectures():
            cls = registry.get(name)
            assert callable(cls), f"registry['{name}'] is not callable"

    def test_register_custom_architecture(self):
        reg = ModelRegistry()
        reg.register("test_arch", CausalLMModel)
        assert "test_arch" in reg
        assert reg.get("test_arch") is CausalLMModel

    def test_get_unknown_raises(self):
        reg = ModelRegistry()
        with pytest.raises(KeyError, match="Unknown model_type"):
            reg.get("nonexistent")

    def test_model_map_backward_compat(self):
        """MODEL_MAP dict still works for backward compatibility."""
        assert len(MODEL_MAP) >= 50
        assert "llama" in MODEL_MAP
