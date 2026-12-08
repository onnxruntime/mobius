# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

from __future__ import annotations

import hashlib
from pathlib import Path

import gguf
import numpy as np
import onnx
import onnx_ir as ir
import pytest
from onnx_ir.passes.common import InlinePass

from mobius import ModelPackage, build_from_gguf
from mobius._flags import override_flags
from mobius.integrations.gguf._qwen4_exp import (
    _expected_shapes,
    validate_qwen4exp_tensor_contract,
)
from mobius.integrations.gguf._qwen4_exp_test import _metadata
from mobius.integrations.gguf._reader import GGUFModel
from mobius.models.qwen4_exp import _build_layer_multipliers, _find_nth_prime_after

requires_opset29 = pytest.mark.skipif(
    not (
        onnx.defs.has("GroupedMatMul", 29)
        and onnx.defs.has("DequantizePacked", 29)
        and onnx.defs.has("LinearAttention", 29)
        and "v_num_heads" in onnx.defs.get_schema("LinearAttention", 29).attributes
    ),
    reason="Qwen4 packed graphs require current opset-29 grouped/packed/recurrence schemas.",
)


def _modern_metadata(*, mtp: bool = True) -> dict:
    metadata = _metadata()
    sizes = [_find_nth_prime_after(30, i + 1) for i in range(4)]
    metadata.update(
        {
            "general.name": "Reduced Qwen4 MoE layout",
            "general.size_label": "test",
            "qwen4exp.block_count": 3 + int(mtp),
            "qwen4exp.nextn_predict_layers": int(mtp),
            "qwen4exp.context_length": 128,
            "qwen4exp.embedding_length": 256,
            "qwen4exp.vocab_size": 32,
            "qwen4exp.attention.head_count": 2,
            "qwen4exp.attention.head_count_kv": 1,
            "qwen4exp.attention.key_length": 8,
            "qwen4exp.attention.value_length": 8,
            "qwen4exp.rope.dimension_count": 2,
            "qwen4exp.rope.dimension_sections": [1, 0, 0, 0],
            "qwen4exp.full_attention_interval": 3,
            "qwen4exp.ssm.conv_kernel": 2,
            "qwen4exp.ssm.state_size": 8,
            "qwen4exp.ssm.group_count": 2,
            "qwen4exp.ssm.time_step_rank": 4,
            "qwen4exp.ssm.inner_size": 32,
            "qwen4exp.expert_count": 2,
            "qwen4exp.expert_used_count": 1,
            "qwen4exp.expert_feed_forward_length": 256,
            "qwen4exp.expert_shared_feed_forward_length": 32,
            "qwen4exp.hyper_connection.count": 2,
            "qwen4exp.hyper_connection.low_rank": 32,
            "qwen4exp.attention.indexer.head_count": 2,
            "qwen4exp.attention.indexer.key_length": 8,
            "qwen4exp.attention.indexer.top_k": 4,
            "qwen4exp.attention.compress_ratios": [0, 0, 2] + ([2] if mtp else []),
            "qwen4exp.ple.ngram_size": 3,
            "qwen4exp.ple.heads_per_ngram": 2,
            "qwen4exp.ple.conv_kernel": 2,
            "qwen4exp.ple.eos_token_id": 1,
            "qwen4exp.embedding_length_per_layer_input": 64,
            "qwen4exp.ple.layer_multipliers": _build_layer_multipliers(
                32, 3, 0, 1234
            ).tolist(),
            "qwen4exp.ple.head_offsets": np.cumsum([0, *sizes[:-1]]).tolist(),
            "qwen4exp.ple.head_vocab_sizes": sizes,
            "tokenizer.ggml.eos_token_id": 2,
            "tokenizer.ggml.tokens": [
                *[f"token_{i}" for i in range(28)],
                "<|vision_start|>",
                "<|vision_end|>",
                "<|image_pad|>",
                "<|video_pad|>",
            ],
        }
    )
    return metadata


def _modern_shapes(metadata: dict, *, fused: bool) -> dict:
    shapes = _expected_shapes(metadata)
    hidden = metadata["qwen4exp.embedding_length"]
    streams = metadata["qwen4exp.hyper_connection.count"]
    rank = metadata["qwen4exp.hyper_connection.low_rank"]
    shapes["per_layer_token_embd.weight"] = (512, 64)
    for i, ratio in enumerate(metadata["qwen4exp.attention.compress_ratios"]):
        prefix = f"blk.{i}."
        if not fused:
            continue
        for kind in ("attn", "ffn"):
            down = shapes.pop(f"{prefix}hc_{kind}_down.weight")
            shapes.pop(f"{prefix}hc_{kind}_inject.weight")
            shapes[f"{prefix}hc_{kind}_down_inject.weight"] = (rank + streams, down[1])
        if ratio == 0:
            qkv = shapes.pop(f"{prefix}attn_qkv.weight")
            gate = shapes.pop(f"{prefix}attn_gate.weight")
            shapes[f"{prefix}attn_qkv_gate.weight"] = (qkv[0] + gate[0], hidden)
            shapes.pop(f"{prefix}ssm_beta.weight")
            shapes.pop(f"{prefix}ssm_alpha.weight")
            shapes[f"{prefix}ssm_beta_alpha.weight"] = (
                2 * metadata["qwen4exp.ssm.time_step_rank"],
                hidden,
            )
    if metadata["qwen4exp.nextn_predict_layers"]:
        prefix = f"blk.{metadata['qwen4exp.block_count'] - 1}.nextn."
        shapes.update(
            {
                f"{prefix}eh_proj.weight": (hidden, 2 * hidden),
                f"{prefix}enorm.weight": (hidden,),
                f"{prefix}hnorm.weight": (streams * hidden,),
                f"{prefix}hc_head_norm.weight": (streams * hidden,),
                f"{prefix}hc_head_down.weight": (rank, streams * hidden),
                f"{prefix}hc_head_up.weight": (streams * hidden, rank),
            }
        )
    return shapes


def _write_qwen4(
    path: Path,
    *,
    fused: bool = True,
    mixed: bool = False,
    mtp: bool = True,
    split: bool = False,
    shape_overrides: dict[str, tuple[int, ...]] | None = None,
) -> Path:
    metadata = _modern_metadata(mtp=mtp)
    shapes = _modern_shapes(metadata, fused=fused)
    if shape_overrides is not None:
        shapes.update(shape_overrides)
    writer = gguf.GGUFWriter(
        str(path), "qwen4exp", split_max_tensors=len(shapes) - 1 if split else 0
    )
    for key, value in metadata.items():
        if key == "general.architecture":
            continue
        if isinstance(value, str):
            writer.add_string(key, value)
        elif isinstance(value, float):
            writer.add_float32(key, value)
        elif isinstance(value, list):
            if value and isinstance(value[0], str):
                writer.add_array(key, value)
            else:
                writer.add_key_value(
                    key, value, gguf.GGUFValueType.ARRAY, sub_type=gguf.GGUFValueType.INT64
                )
        else:
            writer.add_uint32(key, value)
    rng = np.random.default_rng(42)
    # Keep the combined engram table in the trailing split, just like the public files.
    for name in sorted(shapes, key=lambda x: x == "per_layer_token_embd.weight"):
        shape = shapes[name]
        qtype = None
        if mixed:
            qtype = next(
                (
                    kind
                    for suffix, kind in [
                        ("ffn_gate_exps.weight", "IQ1_S"),
                        ("ffn_up_exps.weight", "IQ4_NL"),
                        ("ffn_down_exps.weight", "Q4_K"),
                        ("per_layer_token_embd.weight", "IQ4_NL"),
                        ("token_embd.weight", "Q5_1"),
                    ]
                    if name.endswith(suffix)
                ),
                None,
            )
        if qtype is not None:
            kind = gguf.GGMLQuantizationType[qtype]
            block, size = gguf.GGML_QUANT_SIZES[kind]
            data = np.zeros((*shape[:-1], shape[-1] // block * size), dtype=np.uint8)
            writer.add_tensor(name, data, raw_dtype=kind)
        else:
            data = rng.normal(0, 0.02, shape).astype(np.float32)
            if "norm" in name:
                data += 1
            if name.endswith(".ssm_a"):
                data = -np.exp(data)
            writer.add_tensor(name, data)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return next(path.parent.glob(f"{path.stem}*00001*.gguf")) if split else path


def _assert_packed_ple_decodes_selected_rows(model):
    payload = model.graph.initializers["gguf.source.per_layer_token_embd.weight"]
    uses = [node for node in model.graph.all_nodes() if payload in node.inputs]
    assert uses and all(node.op_type == "Slice" for node in uses)
    for sliced in uses:
        [(decode, _)] = sliced.outputs[0].uses()
        assert decode.op_type == "DequantizePacked"
        assert tuple(decode.attributes["shape"].as_ints()) == (64,)


@pytest.mark.opset29
@requires_opset29
@pytest.mark.parametrize("fused,mixed,split", [(True, True, True), (False, False, False)])
def test_public_qwen4_gguf_original_bytes_and_mtp_roundtrip(tmp_path, fused, mixed, split):
    source = _write_qwen4(tmp_path / "weights.gguf", fused=fused, mixed=mixed, split=split)
    original = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in tmp_path.glob("*.gguf")
    }
    with override_flags(experimental_opset29=True):
        package = build_from_gguf(source, execution_provider="onnx-standard")
    assert set(package) == {"model"}
    assert package.mtp_head is not None
    mtp_model = package.mtp_head["model"]
    assert package.config.num_hidden_layers == 3
    assert package.config.split_ngram_parts == 1
    assert package.config.eos_token_id == 1  # PLE reset ID, not tokenizer stop ID 2.
    assert any(v.name == "mtp_seed" for v in package["model"].graph.outputs)
    if mixed:
        _assert_packed_ple_decodes_selected_rows(package["model"])
    assert "unmixed-hyper-connection" in mtp_model.metadata_props["mobius.mtp_seed"]
    for model in (package["model"], mtp_model):
        assert all(v.const_value is not None for v in model.graph.initializers.values())
        inlined = model.clone()
        InlinePass()(inlined)
        grouped = [node for node in inlined.graph if node.op_type == "GroupedMatMul"]
        routed = [node for node in grouped if node.inputs[2].producer().op_type == "TopK"]
        assert routed
        for node in routed:
            (split,) = node.outputs[0].consumers()
            (swiglu,) = split.outputs[0].consumers()
            assert package.config.dtype == ir.DataType.FLOAT
            assert (swiglu.domain, swiglu.op_type) == ("", "SwiGLU")
            assert tuple(swiglu.inputs) == tuple(split.outputs)
    effective_mtp_scale = mtp_model.graph.initializers["gguf.source.blk.3.nextn.enorm.weight"]
    norm_scales = []
    for node in mtp_model.graph:
        if node.op_type == "RMSNormalization":
            scale = node.inputs[1]
            cast = scale.producer()
            norm_scales.append(
                cast.inputs[0] if cast is not None and cast.op_type == "Cast" else scale
            )
    assert effective_mtp_scale in norm_scales
    directory = tmp_path
    package.save(directory)
    loaded = ModelPackage.load(directory)
    assert set(loaded) == set(package)
    assert {
        name: hashlib.sha256((directory / name).read_bytes()).hexdigest() for name in original
    } == original
    assert loaded.mtp_head is not None
    assert (
        loaded.mtp_head["model"].metadata_props["mobius.mtp_seed"]
        == (mtp_model.metadata_props["mobius.mtp_seed"])
    )
    for saved in directory.rglob("*.onnx"):
        onnx.checker.check_model(str(saved), full_check=True)


def test_qwen4_hash_mismatch_is_not_silently_substituted(tmp_path):
    from mobius.integrations.gguf._qwen4_moe import validate_qwen4_moe_tensors

    source = GGUFModel(_write_qwen4(tmp_path / "weights.gguf"))
    source.metadata["qwen4exp.ple.head_offsets"][1] += 1
    with pytest.raises(ValueError, match=r"head_offsets.*hash contract"):
        validate_qwen4_moe_tensors(source, source="changed-metadata")


@pytest.mark.parametrize(
    "key,value,message",
    [
        ("tokenizer.ggml.eos_token_id", 32, "tokenizer.ggml.eos_token_id.*vocabulary"),
        ("qwen4exp.ple.eos_token_id", -1, "ple.eos_token_id.*vocabulary"),
        ("qwen4exp.attention.value_length", 16, "matching key_length"),
        ("qwen4exp.attention.recurrent_layers", [False] * 4, "contradicts"),
    ],
)
def test_qwen4_inconsistent_source_semantics_are_rejected(tmp_path, key, value, message):
    from mobius.integrations.gguf._qwen4_moe import validate_qwen4_moe_tensors

    source = GGUFModel(_write_qwen4(tmp_path / "weights.gguf"))
    source.metadata[key] = value
    with pytest.raises(ValueError, match=message):
        validate_qwen4_moe_tensors(source, source="changed-metadata")


def test_qwen4_tensor_contract_rejects_truncated_packed_expert_bank(tmp_path):
    valid = _write_qwen4(tmp_path / "complete.gguf", mixed=True, mtp=False)
    validate_qwen4exp_tensor_contract(GGUFModel(valid), source=str(valid))

    # Valid IQ1_S blocks, but the checkpoint declares two experts, not one.
    truncated = _write_qwen4(
        tmp_path / "truncated.gguf",
        mixed=True,
        mtp=False,
        shape_overrides={"blk.0.ffn_gate_exps.weight": (1, 256, 256)},
    )
    with pytest.raises(ValueError, match=r"shapes\(actual, expected\).*blk\.0\.ffn_gate_exps"):
        validate_qwen4exp_tensor_contract(GGUFModel(truncated), source=str(truncated))


@pytest.mark.opset29
@requires_opset29
@pytest.mark.parametrize(
    "explicit,flag,expected", [(None, True, True), (False, True, False), (True, False, True)]
)
def test_public_qwen4_paired_vision_original_bytes(
    tmp_path, monkeypatch, explicit, flag, expected
):
    from mobius.integrations.gguf import _builder
    from mobius.integrations.gguf._qwen_glm_projector_test import _qwen3vl_sidecar

    checked = []
    assert_capability = _builder._assert_grouped_moe_capability

    def check(module, *, source, allow_dense):
        checked.append((type(module).__name__, allow_dense))
        assert_capability(module, source=source, allow_dense=allow_dense)

    monkeypatch.setattr(_builder, "_assert_grouped_moe_capability", check)
    text = _write_qwen4(tmp_path / "weights.gguf", mixed=True)
    fake = _qwen3vl_sidecar()
    fake.metadata["clip.vision.is_deepstack_layers"] = [False]
    fake.metadata["clip.vision.projection_dim"] = 256
    fake._values = {
        name: value
        for name, value in fake._values.items()
        if not name.startswith("v.deepstack.")
    }
    fake._values["mm.2.weight"] = np.ones((256, 32), dtype=np.float32) * 0.02
    fake._values["mm.2.bias"] = np.zeros(256, dtype=np.float32)
    sidecar_path = tmp_path / "mmproj.gguf"
    writer = gguf.GGUFWriter(str(sidecar_path), "clip")
    for key, value in fake.metadata.items():
        if key == "general.architecture":
            continue
        if isinstance(value, bool):
            writer.add_bool(key, value)
        elif isinstance(value, str):
            writer.add_string(key, value)
        elif isinstance(value, list):
            writer.add_array(key, value)
        elif isinstance(value, float):
            writer.add_float32(key, value)
        else:
            writer.add_uint32(key, value)
    for name, value in fake._values.items():
        writer.add_tensor(name, value.astype(np.float16))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    with override_flags(experimental_opset29=True, allow_dense_moe_experts=flag):
        package = build_from_gguf(
            text,
            mmproj=sidecar_path,
            execution_provider="onnx-standard",
            allow_dense_moe=explicit,
        )
    assert set(checked) == {
        ("Qwen4MTPSeedModel", expected),
        ("Qwen4ExpForConditionalGeneration", expected),
        ("Qwen4MTPModel", expected),
    }
    assert set(package) == {"decoder", "vision_encoder", "embedding"}
    _assert_packed_ple_decodes_selected_rows(package["decoder"])
    assert package.mtp_head is not None
    assert package.config.image_token_id == 30
    assert any(v.name == "mtp_seed" for v in package["decoder"].graph.outputs)
    positions = next(v for v in package["decoder"].graph.inputs if v.name == "position_ids")
    assert positions.shape[0] == 4
    assert "mmproj.gguf" in package.gguf_packed_sources
    assert all(
        v.const_value is not None
        for model in package.values()
        for v in model.graph.initializers.values()
    )
    package.save(tmp_path)
    loaded = ModelPackage.load(tmp_path)
    assert set(loaded) == set(package)
    assert loaded.mtp_head is not None
    assert loaded["embedding"].metadata_props["mobius.unsupported_token_ids"] == '{"video":31}'
    for saved in tmp_path.rglob("*.onnx"):
        onnx.checker.check_model(str(saved), full_check=True)


@pytest.mark.opset29
@requires_opset29
@pytest.mark.integration
def test_fused_gguf_layout_prefill_and_cached_decode_against_upstream(tmp_path):
    import torch

    reference_module = pytest.importorskip(
        "transformers.models.qwen4_exp.modeling_qwen4_exp",
        reason="The pinned Qwen4-Exp reference implementation is required.",
    )

    from mobius._testing.ort_inference import OnnxModelSession
    from mobius.functions._lowering_test_utils import expand_grouped_matmul
    from mobius.functions.linear_attention import linear_attention
    from mobius.integrations.gguf._builder import _normalize_gguf_weights
    from mobius.integrations.gguf._tensor_mapping import map_gguf_to_hf_names
    from mobius.integrations.gguf._tensor_processors import process_tensors
    from mobius.models.qwen4_exp import Qwen4ExpCausalLMModel
    from mobius.models.qwen4_exp_test import _reduced_huggingface_text_config

    path = _write_qwen4(tmp_path / "weights.gguf", mtp=False)
    with override_flags(experimental_opset29=True):
        package = build_from_gguf(path, execution_provider="onnx-standard")
    config = package.config
    source = GGUFModel(path)
    state = {
        map_gguf_to_hf_names(name, "qwen4exp"): torch.from_numpy(
            source.get_tensor(name).copy()
        )
        for name in source.tensor_names
    }
    state = process_tensors(state, config)
    normalized = _normalize_gguf_weights(state, "qwen4exp", config)
    state = Qwen4ExpCausalLMModel(config).preprocess_weights(normalized)
    prefix = "model.layers.1.ple.ple_embedding."
    state[f"{prefix}ngram_embedding.weight"] = state.pop(
        f"{prefix}ngram_embedding.shard_0.weight"
    )
    for target, field in (
        ("layer_multipliers", "layer_multipliers"),
        ("ngram_heads_vocab_sizes", "head_vocab_sizes"),
        ("ngram_heads_offsets", "head_offsets"),
    ):
        state[f"{prefix}{target}"] = torch.tensor(
            source.metadata[f"qwen4exp.ple.{field}"], dtype=torch.int64
        )
    hf = reference_module.Qwen4ExpForCausalLM(
        _reduced_huggingface_text_config(
            hidden_size=256,
            num_hidden_layers=3,
            layer_types=["linear_attention", "linear_attention", "full_attention"],
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            moe_intermediate_size=256,
            shared_expert_intermediate_size=32,
            output_gate_type="sigmoid",
            hc_lowrank=32,
            ple_layer_ids=[2],
            ple_embed_dim=256,
            make_ngram_vocab_size_divisible_by=512,
            split_ngram_parts=1,
            rope_parameters={
                "rope_type": "default",
                "rope_theta": 10_000_000.0,
                "partial_rotary_factor": 0.25,
                "mrope_interleaved": True,
                "mrope_section": [1, 0, 0],
            },
        )
    ).eval()
    hf.load_state_dict(state, strict=True)
    # Expand the standard opset-29 operators only in this tiny execution copy:
    # released ORT lacks their kernels. The saved production graphs retain them.
    model = package["model"].clone()
    recurrence = linear_attention(
        q_num_heads=2,
        kv_num_heads=2,
        v_num_heads=4,
        scale=8**-0.5,
        opset_version=29,
        domain="test.qwen4",
    )
    model.functions[recurrence.identifier()] = recurrence
    model.opset_imports["test.qwen4"] = 1
    for node in model.graph:
        if node.op_type == "LinearAttention":
            node.domain = recurrence.domain
            node.overload = recurrence.overload
            node.attributes.clear()
    InlinePass()(model)
    for node in list(model.graph):
        if (node.domain, node.op_type) != ("", "CausalConvWithState"):
            continue
        # The full-cache wrapper already slices the K-1 history expected by
        # CausalConvWithState. Its separate public state output remains intact.
        x, weight, bias, past = node.inputs
        assert (
            bias is None
            and not node.outputs[1].uses()
            and not node.outputs[1].is_graph_output()
        )
        assert weight is not None and weight.shape is not None
        assert not node.attributes
        joined = ir.Node(
            "", "Concat", [past, x], attributes=[ir.AttrInt64("axis", 2)], num_outputs=1
        )
        conv = ir.Node(
            "",
            "Conv",
            [joined.outputs[0], weight],
            attributes=[ir.AttrInt64("group", int(weight.shape[0]))],
            num_outputs=1,
        )
        ir.convenience.replace_nodes_and_values(
            model.graph,
            insertion_point=node,
            old_nodes=[node],
            new_nodes=[joined, conv],
            old_values=node.outputs[:1],
            new_values=conv.outputs,
        )
    expand_grouped_matmul(model)
    feeds = {"past_position_ids": np.zeros((1, 0), dtype=np.int64)}
    for index in (0, 1):
        feeds[f"past_key_values.{index}.conv_state"] = np.zeros((1, 64, 2), dtype=np.float32)
        feeds[f"past_key_values.{index}.recurrent_state"] = np.zeros(
            (1, 4, 8, 8), dtype=np.float32
        )
    feeds["past_key_values.1.ple_conv_state"] = np.zeros((1, 512, 3), dtype=np.float32)
    feeds["past_key_values.1.ple_context"] = np.ones((1, 2), dtype=np.int64)
    for role, shape in (
        ("key", (1, 1, 0, 8)),
        ("value", (1, 1, 0, 8)),
        ("index_key", (1, 0, 8)),
    ):
        feeds[f"past_key_values.2.{role}"] = np.zeros(shape, dtype=np.float32)
    session = OnnxModelSession(model)
    total = 0
    prefix_ids = []
    try:
        for tokens in ([2, 3, 4, 5, 6, 7, 8], [9], [10, 11]):
            ids = np.array([tokens], dtype=np.int64)
            prefix_ids.extend(tokens)
            total += len(tokens)
            feeds.update(
                input_ids=ids,
                attention_mask=np.ones((1, total), dtype=np.int64),
                position_ids=np.arange(total - len(tokens), total, dtype=np.int64)[None],
            )
            actual = session.run(feeds)
            with torch.no_grad():
                # The pinned reference's cached decode diverges on this fixture
                # even on main. Recompute the prefix independently, while ORT
                # still consumes the exported caches for each decode step.
                expected = (
                    hf(torch.tensor([prefix_ids]), use_cache=False)
                    .logits[:, -len(tokens) :]
                    .numpy()
                )
            np.testing.assert_allclose(actual["logits"], expected, rtol=1e-3, atol=1e-3)
            for name, value in actual.items():
                if name.startswith("present."):
                    feeds[name.replace("present.", "past_key_values.", 1)] = value
            feeds["past_position_ids"] = actual["present_position_ids"]
    finally:
        session.close()
