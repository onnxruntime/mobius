# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Pinned GLM-5.3 inventory, public-import, original-byte and state regressions."""

from __future__ import annotations

import collections
import hashlib
import json
import lzma
import os
from pathlib import Path

import gguf
import numpy as np
import onnx
import onnx_ir as ir
import pytest
import torch
from onnx.reference import ReferenceEvaluator
from onnx.reference.op_run import OpRun

from mobius import ModelPackage, build_from_gguf
from mobius._flags import override_flags
from mobius.integrations.gguf._config_mapping import gguf_to_config
from mobius.integrations.gguf._glm_dsa_mtp import validate_glm_dsa_mtp

_EVIDENCE = Path(__file__).parents[4] / "tests" / "data" / "glm53_gguf_headers.json.xz"

pytestmark = pytest.mark.opset29


def _has_schema29(name: str) -> bool:
    return onnx.defs.has(name, 29) and onnx.defs.get_schema(name, 29).since_version == 29


requires_packed_schema = pytest.mark.skipif(
    not _has_schema29("DequantizePacked"), reason="DequantizePacked-29 is required."
)
requires_grouped_schema = pytest.mark.skipif(
    not _has_schema29("GroupedMatMul"), reason="GroupedMatMul-29 is required."
)


def _inventory():
    return json.loads(lzma.decompress(_EVIDENCE.read_bytes()))


_BLOCKS = json.loads(_EVIDENCE.with_name("glm53_real_blocks.json").read_text())["blocks"]


class Swish(OpRun):
    """Evaluate the fused activation in FP32 before rounding its BF16 output."""

    op_domain = ""

    def _run(self, x, alpha=None):
        value = torch.from_numpy(x.astype(np.float32))
        scale = 1.0 if alpha is None else alpha
        return ((value * torch.sigmoid(scale * value)).numpy().astype(x.dtype),)


@pytest.fixture(scope="module", autouse=True)
def glm_source(tmp_path_factory):
    source = tmp_path_factory.mktemp("glm53_original") / "source.gguf"
    _write_glm(source)
    return source


@pytest.fixture(scope="module", autouse=True)
def glm_without_trunk_bias(tmp_path_factory):
    source = tmp_path_factory.mktemp("glm53_no_trunk_bias") / "source.gguf"
    _write_glm(source, trunk_bias=False)
    return source


@pytest.fixture(scope="module", autouse=True)
def quantized_sources(tmp_path_factory):
    root = tmp_path_factory.mktemp("glm53_quantized")
    variants = {shard["filename"].split("/")[0] for shard in _inventory()["shards"]}
    sources = {}
    for variant in sorted(variants):
        directory = root / variant
        directory.mkdir()
        sources[variant] = directory / "source.gguf"
        _write_glm(sources[variant], variant=variant)
    return sources


@pytest.fixture(scope="module", autouse=True)
def split_sources(tmp_path_factory):
    root = tmp_path_factory.mktemp("glm53_split")
    sources = {}
    for variant in ("BF16", "UD-IQ1_M"):
        directory = root / variant
        directory.mkdir()
        _write_glm(directory / "source.gguf", variant=variant, split=True)
        sources[variant] = sorted(directory.glob("source-*.gguf"))
    return sources


@pytest.fixture(scope="module", autouse=True)
def real_blocks(tmp_path_factory):
    root = tmp_path_factory.mktemp("glm53_real_blocks")
    for codec, record in _BLOCKS.items():
        kind = gguf.GGMLQuantizationType[codec]
        _, size = gguf.GGML_QUANT_SIZES[kind]
        writer = gguf.GGUFWriter(str(root / f"{codec}.gguf"), "glm-dsa")
        raw = np.frombuffer(bytes.fromhex(record["hex"]), np.uint8).reshape(2, size)
        if codec == "F32":
            writer.add_tensor("token_embd.weight", raw.view(np.float32))
        else:
            writer.add_tensor("token_embd.weight", raw, raw_dtype=kind)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
    return root


@pytest.mark.parametrize("codec", _BLOCKS)
@requires_packed_schema
def test_real_codec_bytes_bind_save_reload_and_infer(real_blocks, codec):
    from types import SimpleNamespace

    from mobius.integrations.gguf._packed import bind_packed_weights
    from mobius.integrations.gguf._reader import GGUFModel

    record = _BLOCKS[codec]
    raw = bytes.fromhex(record["hex"])
    assert hashlib.sha256(raw).hexdigest() == record["sha256"]
    block, size = gguf.GGML_QUANT_SIZES[gguf.GGMLQuantizationType[codec]]
    weight = ir.Value(
        name="model.embed_tokens.weight",
        shape=ir.Shape([2, block]),
        type=ir.TensorType(ir.DataType.FLOAT),
    )
    ids = ir.Value(name="ids", shape=ir.Shape([1, 2]), type=ir.TensorType(ir.DataType.INT64))
    out = ir.Value(
        name="out", shape=ir.Shape([1, 2, block]), type=ir.TensorType(ir.DataType.FLOAT)
    )
    model = ir.Model(
        ir.Graph(
            [ids],
            [out],
            nodes=[ir.Node("", "Gather", [weight, ids], outputs=[out])],
            initializers=[weight],
            opset_imports={"": 29},
            name="real_glm_block",
        ),
        ir_version=10,
    )
    source = GGUFModel(real_blocks / f"{codec}.gguf")
    package = ModelPackage({"model": model})
    bind_packed_weights(
        package,
        source,
        SimpleNamespace(preprocess_weights=lambda state: state),
        SimpleNamespace(model_type="glm_moe_dsa"),
    )
    # Serialize only the ONNX graph beside the untouched bounded source fixture.
    output = real_blocks / f"{codec}.onnx"
    ir.save(model, output)
    onnx.checker.check_model(str(output), full_check=True)
    restored = ir.load(output)
    external = next(
        v.const_value
        for v in restored.graph.initializers.values()
        if isinstance(v.const_value, ir.ExternalTensor)
    )
    assert external.numpy().tobytes() == raw
    result = ReferenceEvaluator(str(output)).run(None, {"ids": np.array([[1, 0]], np.int64)})[
        0
    ]
    expected = gguf.quants.dequantize(
        np.frombuffer(raw, np.uint8).reshape(2, size), gguf.GGMLQuantizationType[codec]
    )
    np.testing.assert_allclose(result[0], expected[[1, 0]], rtol=1e-6, atol=1e-6)


class _HeaderModel:
    architecture = "glm-dsa"

    def __init__(self, shards):
        self.metadata = shards[0]["metadata"]
        self.tensors = [tensor for shard in shards for tensor in shard["tensors"]]
        self.tensor_names = [tensor["name"] for tensor in self.tensors]

    def get_metadata(self, key, default=None):
        return self.metadata.get(key, default)

    def tensor_items_raw(self):
        for tensor in self.tensors:
            yield (
                tensor["name"],
                None,
                gguf.GGMLQuantizationType[tensor["codec"]],
                tensor["shape"],
            )


def test_pinned_official_architecture_not_an_unverified_alias():
    evidence = _inventory()
    before = evidence["official_configs"]["GLM-5.2"]["config"]
    after = evidence["official_configs"]["GLM-5.3"]["config"]
    assert {
        key for key in before.keys() | after.keys() if before.get(key) != after.get(key)
    } == {"transformers_version", "quantization_config"}
    assert before.get("quantization_config") is None
    assert after["quantization_config"]["quant_method"] == "fp8"
    variants = collections.defaultdict(list)
    for shard in evidence["shards"]:
        variants[shard["filename"].split("/")[0]].append(shard)
    assert {name: len(shards) for name, shards in variants.items()} == {
        "BF16": 33,
        "Q8_0": 17,
        "UD-IQ1_M": 6,
        "UD-IQ1_S": 6,
        "UD-IQ2_M": 6,
        "UD-IQ3_XXS": 7,
        "UD-IQ4_XS": 9,
        "UD-Q2_K_XL": 7,
        "UD-Q3_K_XL": 9,
        "UD-Q4_K_XL": 11,
        "UD-Q5_K_XL": 13,
        "UD-Q6_K_XL": 16,
    }
    layouts = []
    for shards in variants.values():
        model = _HeaderModel(shards)
        assert len(model.tensor_names) == len(set(model.tensor_names)) == 1809
        assert [s["metadata"]["split.no"] for s in shards] == list(range(len(shards)))
        assert all(s["metadata"]["split.count"] == len(shards) for s in shards)
        config = gguf_to_config(model)
        validate_glm_dsa_mtp(model)
        from mobius.integrations.gguf._remaining_dense import _validate_glm_dsa

        _validate_glm_dsa(model)
        assert config.num_hidden_layers == after["num_hidden_layers"] == 78
        assert config.indexer_types == after["indexer_types"]
        for field in (
            "hidden_size",
            "vocab_size",
            "num_attention_heads",
            "q_lora_rank",
            "kv_lora_rank",
            "qk_nope_head_dim",
            "qk_rope_head_dim",
            "v_head_dim",
            "index_head_dim",
            "index_n_heads",
            "index_topk",
            "n_shared_experts",
            "routed_scaling_factor",
        ):
            assert getattr(config, field) == after[field]
        layouts.append({t["name"]: t["shape"] for s in shards for t in s["tensors"]})
    assert all(layout == layouts[0] for layout in layouts)


@pytest.mark.parametrize(
    "defect",
    ["bool-count", "unknown-metadata", "missing-head", "partial-indexer", "bad-shape"],
)
def test_glm53_tensor_and_semantic_contracts_reject_malformed_artifacts(defect):
    from mobius.integrations.gguf._remaining_dense import _validate_glm_dsa

    source = _HeaderModel(
        [shard for shard in _inventory()["shards"] if shard["filename"].startswith("BF16/")]
    )
    if defect == "bool-count":
        source.metadata["glm-dsa.nextn_predict_layers"] = True
    elif defect == "unknown-metadata":
        source.metadata["glm-dsa.nextn_unknown_behavior"] = 1
    elif defect == "missing-head":
        source.tensor_names.remove("blk.78.nextn.hnorm.weight")
    elif defect == "partial-indexer":
        source.tensor_names.remove("blk.3.indexer.k_norm.bias")
        source.tensors = [
            tensor for tensor in source.tensors if tensor["name"] in source.tensor_names
        ]
    else:
        tensor = next(t for t in source.tensors if t["name"] == "blk.78.nextn.eh_proj.weight")
        tensor["shape"][-1] += 1
    with pytest.raises(ValueError):
        _validate_glm_dsa(source)


def _write_glm(
    path: Path, *, variant: str | None = None, trunk_bias: bool = True, split: bool = False
):
    """Reduce dimensions while retaining dense/shared-index/routed/NextN families."""
    writer = gguf.GGUFWriter(
        str(path), "glm-dsa", split_max_tensors=20 if split else 0, small_first_shard=split
    )
    if split:
        writer.add_name("glm53-split-integrity")
    values = {
        "context_length": 32,
        "embedding_length": 32,
        "feed_forward_length": 64,
        "block_count": 3,
        "vocab_size": 48,
        "attention.head_count": 2,
        "attention.head_count_kv": 1,
        "attention.q_lora_rank": 16,
        "attention.kv_lora_rank": 16,
        "attention.key_length": 24,
        "attention.value_length": 16,
        "attention.key_length_mla": 16,
        "attention.value_length_mla": 8,
        "rope.dimension_count": 8,
        "expert_count": 4,
        "expert_used_count": 2,
        "expert_feed_forward_length": 16,
        "expert_shared_count": 1,
        "expert_group_count": 1,
        "expert_group_used_count": 1,
        "expert_gating_func": 2,
        "leading_dense_block_count": 1,
        "nextn_predict_layers": 1,
        "attention.indexer.head_count": 2,
        "attention.indexer.key_length": 16,
        "attention.indexer.top_k": 2,
    }
    if variant is not None:
        for name in (
            "embedding_length",
            "feed_forward_length",
            "attention.q_lora_rank",
            "attention.kv_lora_rank",
            "attention.key_length",
            "attention.value_length",
            "attention.key_length_mla",
            "attention.value_length_mla",
            "rope.dimension_count",
            "expert_feed_forward_length",
            "attention.indexer.key_length",
        ):
            values[name] *= 16
    for name, value in values.items():
        writer.add_uint32("glm-dsa." + name, value)
    writer.add_float32("glm-dsa.rope.freq_base", 8_000_000.0)
    writer.add_float32("glm-dsa.attention.layer_norm_rms_epsilon", 1e-5)
    writer.add_float32("glm-dsa.expert_weights_scale", 2.5)
    writer.add_bool("glm-dsa.expert_weights_norm", True)
    writer.add_array("glm-dsa.attention.indexer.types", [True, False])
    shapes = {
        "token_embd.weight": (48, 32),
        "output.weight": (48, 32),
        "output_norm.weight": (32,),
    }
    for layer in range(3):
        tensors = {
            "attn_k_b.weight": (2, 16, 8),
            "attn_v_b.weight": (2, 8, 16),
            "attn_kv_a_mqa.weight": (24, 32),
            "attn_kv_a_norm.weight": (16,),
            "attn_q_a.weight": (16, 32),
            "attn_q_a_norm.weight": (16,),
            "attn_q_b.weight": (32, 16),
            "attn_output.weight": (32, 16),
            "attn_norm.weight": (32,),
            "ffn_norm.weight": (32,),
        }
        if layer != 1:
            tensors.update(
                {
                    "indexer.attn_k.weight": (16, 32),
                    "indexer.attn_q_b.weight": (32, 16),
                    "indexer.proj.weight": (2, 32),
                    "indexer.k_norm.weight": (16,),
                    "indexer.k_norm.bias": (16,),
                }
            )
        if layer == 0:
            tensors.update(
                {
                    "ffn_gate.weight": (64, 32),
                    "ffn_up.weight": (64, 32),
                    "ffn_down.weight": (32, 64),
                }
            )
        else:
            tensors.update(
                {
                    "exp_probs_b.bias": (4,),
                    "ffn_gate_inp.weight": (4, 32),
                    "ffn_gate_exps.weight": (4, 16, 32),
                    "ffn_up_exps.weight": (4, 16, 32),
                    "ffn_down_exps.weight": (4, 32, 16),
                    "ffn_gate_shexp.weight": (16, 32),
                    "ffn_up_shexp.weight": (16, 32),
                    "ffn_down_shexp.weight": (32, 16),
                }
            )
        if layer == 2:
            tensors.update(
                {
                    "nextn.eh_proj.weight": (32, 64),
                    "nextn.enorm.weight": (32,),
                    "nextn.hnorm.weight": (32,),
                    "nextn.shared_head_norm.weight": (32,),
                }
            )
        shapes.update({f"blk.{layer}.{name}": shape for name, shape in tensors.items()})
    rng = np.random.default_rng(42)
    codecs = {
        tensor["name"]: tensor["codec"]
        for shard in _inventory()["shards"]
        if variant is not None and shard["filename"].startswith(variant + "/")
        for tensor in shard["tensors"]
    }
    for name, shape in shapes.items():
        if not trunk_bias and name == "blk.1.exp_probs_b.bias":
            continue
        if variant is not None:
            if len(shape) == 3:
                shape = (shape[0], shape[1] * 16, shape[2] * 16)
            elif len(shape) == 2:
                fixed_rows = name in ("token_embd.weight", "output.weight") or name.endswith(
                    ("ffn_gate_inp.weight", "indexer.proj.weight")
                )
                shape = (shape[0] if fixed_rows else shape[0] * 16, shape[1] * 16)
            elif not name.endswith("exp_probs_b.bias"):
                shape = (shape[0] * 16,)
        value = rng.normal(0, 0.1, shape).astype(np.float32)
        if name.endswith("norm.weight"):
            value += 1
        # Match each published variant's mixed storage, including routed expert banks.
        original_name = name.replace("blk.1.", "blk.3.").replace("blk.2.", "blk.78.")
        kind = gguf.GGMLQuantizationType[codecs.get(original_name, "F32")]
        if kind == gguf.GGMLQuantizationType.F32:
            writer.add_tensor(name, value)
        else:
            block, size = gguf.GGML_QUANT_SIZES[kind]
            assert shape[-1] % block == 0, (name, kind, shape)
            original = np.frombuffer(bytes.fromhex(_BLOCKS[kind.name]["hex"]), np.uint8)
            raw_shape = (*shape[:-1], shape[-1] // block * size)
            raw = np.resize(original, raw_shape)
            writer.add_tensor(name, raw, raw_dtype=kind)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    paths = sorted(path.parent.glob(path.stem + "-*.gguf")) if split else [path]
    for source in paths:
        with source.open("rb+") as stream:
            os.fsync(stream.fileno())


@pytest.mark.parametrize(
    "variant",
    [
        "BF16",
        "Q8_0",
        "UD-IQ1_M",
        "UD-IQ1_S",
        "UD-IQ2_M",
        "UD-IQ3_XXS",
        "UD-IQ4_XS",
        "UD-Q2_K_XL",
        "UD-Q3_K_XL",
        "UD-Q4_K_XL",
        "UD-Q5_K_XL",
        "UD-Q6_K_XL",
    ],
)
@requires_packed_schema
@requires_grouped_schema
def test_public_mixed_codec_variant_preserves_external_expert_banks(
    quantized_sources, variant
):
    source = quantized_sources[variant]
    original = hashlib.sha256(source.read_bytes()).hexdigest()
    with override_flags(experimental_opset29=True):
        package = build_from_gguf(source, execution_provider="onnx-standard")
        package.save(str(source.parent))
    assert package.config.dtype == ir.DataType.BFLOAT16
    restored = ModelPackage.load(str(source.parent))
    assert restored.mtp_head is not None
    for component in (restored, restored.mtp_head):
        model = component["model"]
        assert sum(node.op_type == "GroupedMatMul" for node in model.graph) == 3
        tensors = [value.const_value for value in model.graph.initializers.values()]
        assert any(isinstance(tensor, ir.ExternalTensor) for tensor in tensors)
    for entry in json.loads((source.parent / "gguf-packed.json").read_text())["models"]:
        onnx.checker.check_model(str(source.parent / entry["file"]), full_check=True)
    if variant in ("Q8_0", "UD-IQ1_M"):
        manifest = json.loads((source.parent / "gguf-packed.json").read_text())
        evaluator = ReferenceEvaluator(str(source.parent / manifest["models"][0]["file"]))
        feeds = {
            "input_ids": np.array([[2, 3]], np.int64),
            "attention_mask": np.ones((1, 2), np.int64),
            "position_ids": np.array([[0, 1]], np.int64),
        }
        for layer, key_dim in ((0, 768), (1, 512)):
            feeds[f"past_key_values.{layer}.key"] = np.zeros(
                (1, 1, 0, key_dim), ir.DataType.BFLOAT16.numpy()
            )
            feeds[f"past_key_values.{layer}.value"] = np.zeros(
                (1, 1, 0, 256), ir.DataType.BFLOAT16.numpy()
            )
        values = evaluator.run(None, feeds)
        assert all(np.isfinite(value).all() for value in values)
    assert hashlib.sha256(source.read_bytes()).hexdigest() == original
    assert not list(source.parent.glob("*.data"))


@pytest.mark.parametrize("variant", ["BF16", "UD-IQ1_M"])
@requires_packed_schema
@requires_grouped_schema
def test_complete_split_preserves_metadata_primary_and_rejects_mutation(
    split_sources, variant
):
    from mobius.integrations.gguf._reader import GGUFModel

    shards = split_sources[variant]
    assert len(shards) > 2
    assert GGUFModel(shards[0]).num_tensors == 0
    original = {
        shard.name: {
            "size": shard.stat().st_size,
            "sha256": hashlib.sha256(shard.read_bytes()).hexdigest(),
        }
        for shard in shards
    }
    with override_flags(experimental_opset29=True):
        package = build_from_gguf(shards[-1], execution_provider="onnx-standard")
    assert package.mtp_head is not None
    for component in (package, package.mtp_head):
        assert {
            name: {key: value for key, value in record.items() if key != "path"}
            for name, record in component.gguf_packed_sources.items()
        } == original
    directory = shards[0].parent
    package.save(str(directory))
    restored = ModelPackage.load(str(directory))
    assert restored.mtp_head is not None
    restored.save(str(directory))
    manifest_path = directory / "gguf-packed.json"
    manifest = json.loads(manifest_path.read_text())
    assert manifest["sources"] == original
    for entry in manifest["models"]:
        onnx.checker.check_model(str(directory / entry["file"]), full_check=True)
    for shard in shards:
        assert hashlib.sha256(shard.read_bytes()).hexdigest() == original[shard.name]["sha256"]
    assert not list(directory.glob("*.data"))

    primary = shards[0]
    offset = primary.read_bytes().index(b"glm53-split-integrity")
    saved_manifest = manifest_path.read_bytes()
    try:
        with primary.open("rb+") as stream:
            stream.seek(offset)
            stream.write(b"G")
            stream.flush()
            os.fsync(stream.fileno())
        assert primary.stat().st_size == original[primary.name]["size"]
        with pytest.raises(ValueError, match="bytes changed"):
            restored.save(str(directory))
        with pytest.raises(ValueError, match="bytes changed"):
            ModelPackage.load(str(directory))
        assert manifest_path.read_bytes() == saved_manifest
    finally:
        with primary.open("rb+") as stream:
            stream.seek(offset)
            stream.write(b"g")
            stream.flush()
            os.fsync(stream.fileno())
    assert hashlib.sha256(primary.read_bytes()).hexdigest() == original[primary.name]["sha256"]


@pytest.mark.parametrize("dtype,trunk_bias", [("f32", True), (None, True), (None, False)])
@requires_packed_schema
@requires_grouped_schema
def test_public_glm53_import_original_bytes_and_independent_mtp(
    glm_source, glm_without_trunk_bias, dtype, trunk_bias
):
    source = glm_source if trunk_bias else glm_without_trunk_bias
    tmp_path = source.parent
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    with override_flags(experimental_opset29=True):
        package = build_from_gguf(source, execution_provider="onnx-standard", dtype=dtype)
        package.save(str(tmp_path))
    assert hashlib.sha256(source.read_bytes()).hexdigest() == digest
    restored = ModelPackage.load(str(tmp_path))
    assert restored.mtp_head is not None
    assert sum(n.op_type == "GatherND" for n in restored["model"].graph) == 4
    assert sum(n.op_type == "GroupedMatMul" for n in restored["model"].graph) == 3
    assert sum(n.op_type == "GroupedMatMul" for n in restored.mtp_head["model"].graph) == 3
    assert not any(n.op_type == "IndexShare" for n in restored["model"].graph)
    manifest = json.loads((tmp_path / "gguf-packed.json").read_text())
    for model in manifest["models"]:
        onnx.checker.check_model(str(tmp_path / model["file"]), full_check=True)
    expected_dtype = ir.DataType.FLOAT if dtype == "f32" else ir.DataType.BFLOAT16
    assert package.config.dtype == expected_dtype
    assert package.mtp_head.config.dtype == expected_dtype
    assert package.mtp_head.config.use_expert_bias is True
    assert package.config.use_expert_bias is trunk_bias
    assert restored.mtp_head["model"].graph.inputs[0].dtype == expected_dtype
    for model in (restored["model"], restored.mtp_head["model"]):
        router_projections = [
            node
            for node in model.graph
            if node.op_type == "MatMul" and "/gate/" in (node.name or "")
        ]
        assert router_projections
        assert all(node.inputs[0].dtype == ir.DataType.FLOAT for node in router_projections)
        assert all(node.inputs[1].dtype == ir.DataType.FLOAT for node in router_projections)
        for value in [*model.graph.inputs, *model.graph.outputs]:
            if value.name.startswith(("past_key_values.", "present.")):
                assert value.dtype == expected_dtype
    attention = [
        node for node in restored.mtp_head["model"].graph if node.op_type == "Attention"
    ]
    assert len(attention) == 1
    assert attention[0].attributes["softmax_precision"].as_int() == int(ir.DataType.FLOAT)
    _assert_upstream_prefill_decode(tmp_path, source, manifest, bf16=dtype is None)


def test_glm_default_and_explicit_source_dtype_precedence(glm_source):
    from transformers import LlamaConfig
    from transformers.models.glm_moe_dsa.configuration_glm_moe_dsa import GlmMoeDsaConfig

    from mobius._configs import ArchitectureConfig
    from mobius.integrations.gguf._reader import GGUFModel

    assert gguf_to_config(GGUFModel(glm_source)).dtype == ir.DataType.BFLOAT16
    for dtype, expected in (
        (None, ir.DataType.BFLOAT16),
        ("float32", ir.DataType.FLOAT),
        ("float16", ir.DataType.FLOAT16),
        ("bfloat16", ir.DataType.BFLOAT16),
    ):
        config = GlmMoeDsaConfig(dtype=dtype)
        assert ArchitectureConfig.from_transformers(config).dtype == expected
    assert (
        ArchitectureConfig.from_transformers(LlamaConfig(dtype=None)).dtype
        == ir.DataType.FLOAT
    )


@pytest.mark.parametrize("use_dsa", [True, False])
@requires_grouped_schema
def test_bf16_public_model_module_path(glm_source, tmp_path, use_dsa):
    import dataclasses

    from mobius._builder import build_from_module
    from mobius.integrations._weight_loading import apply_weights
    from mobius.integrations.gguf._reader import GGUFModel
    from mobius.models.glm_moe_dsa import GlmMoeDsaCausalLMModel
    from mobius.tasks._glm_moe_dsa import GlmMoeDsaTask

    config = dataclasses.replace(gguf_to_config(GGUFModel(glm_source)), use_dsa=use_dsa)
    with override_flags(experimental_opset29=True):
        package = build_from_module(
            GlmMoeDsaCausalLMModel(config),
            config,
            GlmMoeDsaTask(),
            execution_provider="onnx-standard",
        )
    model = package["model"]
    rng = np.random.default_rng(42)
    weights = {
        name: torch.from_numpy(rng.normal(0, 0.1, tuple(value.shape)).astype(np.float32))
        for name, value in model.graph.initializers.items()
        if value.const_value is None
    }
    apply_weights(model, weights)
    path = tmp_path / "bf16_module.onnx"
    ir.save(model, path)
    onnx.checker.check_model(str(path), full_check=True)
    feeds = {
        "input_ids": np.array([[2, 4]], np.int64),
        "attention_mask": np.ones((1, 2), np.int64),
        "position_ids": np.array([[0, 1]], np.int64),
    }
    for layer, key_dim in ((0, 48), (1, 32)):
        feeds[f"past_key_values.{layer}.key"] = np.zeros(
            (1, 1, 0, key_dim) if use_dsa else (1, 2, 0, 16), ir.DataType.BFLOAT16.numpy()
        )
        feeds[f"past_key_values.{layer}.value"] = np.zeros(
            (1, 1, 0, 16) if use_dsa else (1, 2, 0, 8), ir.DataType.BFLOAT16.numpy()
        )
    actual = ReferenceEvaluator(str(path), new_ops=[Swish]).run(None, feeds)
    assert all(value.dtype == ir.DataType.BFLOAT16.numpy() for value in actual)
    assert all(np.isfinite(value).all() for value in actual)


def test_glm_bf16_expert_contributions_round_in_expert_id_order(tmp_path):
    from mobius._testing import make_config
    from mobius.models.glm_moe_dsa import GlmMoELayer
    from mobius.tasks._base import _make_graph, _make_model

    layer = GlmMoELayer(make_config(num_local_experts=4, num_experts_per_tok=3))
    graph, builder = _make_graph("glm_rounding")
    projected = builder.input("projected", dtype=ir.DataType.BFLOAT16, shape=[2, 3, 8])
    routing = builder.input("routing", dtype=ir.DataType.FLOAT, shape=[2, 3, 1])
    indices = builder.input("indices", dtype=ir.DataType.INT64, shape=[2, 3])
    output = layer._combine_experts(
        builder.op, projected, routing, indices, builder.op.Gather(projected, 0, axis=1)
    )
    output.type = ir.TensorType(ir.DataType.BFLOAT16)
    output.shape = ir.Shape([2, 8])
    builder.add_output(output, "output")
    model = _make_model(graph)
    model.graph.opset_imports[""] = 29
    path = tmp_path / "rounding.onnx"
    ir.save(model, path)
    onnx.checker.check_model(str(path), full_check=True)
    values = (
        np.random.default_rng(42)
        .normal(0, 100, (2, 3, 8))
        .astype(ir.DataType.BFLOAT16.numpy())
    )
    weights = np.array([[[0.53123], [0.32871], [0.14006]]] * 2, np.float32)
    ids = np.array([[2, 0, 1], [1, 3, 0]], np.int64)
    weighted = (torch.from_numpy(values.astype(np.float32)) * torch.from_numpy(weights)).to(
        torch.bfloat16
    )
    expected = torch.zeros((2, 8), dtype=torch.bfloat16)
    for slot in range(3):
        for row in range(2):
            expected[row] += weighted[row, np.argsort(ids[row])[slot]]
    actual = ReferenceEvaluator(str(path)).run(
        None, {"projected": values, "routing": weights, "indices": ids}
    )[0]
    np.testing.assert_array_equal(actual.astype(np.float32), expected.float().numpy())
    assert not torch.equal(
        (torch.from_numpy(values.astype(np.float32)) * torch.from_numpy(weights))
        .sum(1)
        .to(torch.bfloat16),
        expected,
    )


def _assert_upstream_prefill_decode(directory, source, manifest, *, bf16=False):
    from transformers.models.glm_moe_dsa.configuration_glm_moe_dsa import GlmMoeDsaConfig
    from transformers.models.glm_moe_dsa.modeling_glm_moe_dsa import GlmMoeDsaForCausalLM

    reference_config = GlmMoeDsaConfig(
        vocab_size=48,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        q_lora_rank=16,
        kv_lora_rank=16,
        qk_nope_head_dim=8,
        qk_rope_head_dim=8,
        v_head_dim=8,
        n_routed_experts=4,
        num_experts_per_tok=2,
        n_shared_experts=1,
        moe_intermediate_size=16,
        first_k_dense_replace=1,
        n_group=1,
        topk_group=1,
        index_n_heads=2,
        index_head_dim=16,
        index_topk=2,
        indexer_types=["full", "shared"],
        indexer_rope_interleave=True,
        rope_interleave=True,
        max_position_embeddings=32,
        rope_parameters={"rope_type": "default", "rope_theta": 8_000_000.0},
        routed_scaling_factor=2.5,
        rms_norm_eps=1e-5,
    )
    reference_config._attn_implementation = "eager"
    reference = GlmMoeDsaForCausalLM(reference_config).eval()
    reader = gguf.GGUFReader(source)
    raw = {tensor.name: torch.from_numpy(tensor.data.copy()) for tensor in reader.tensors}
    weights = {
        "model.embed_tokens.weight": raw["token_embd.weight"],
        "model.norm.weight": raw["output_norm.weight"],
        "lm_head.weight": raw["output.weight"],
    }
    stems = {
        "attn_q_a": "self_attn.q_a_proj",
        "attn_q_a_norm": "self_attn.q_a_layernorm",
        "attn_q_b": "self_attn.q_b_proj",
        "attn_kv_a_mqa": "self_attn.kv_a_proj_with_mqa",
        "attn_kv_a_norm": "self_attn.kv_a_layernorm",
        "attn_output": "self_attn.o_proj",
        "attn_norm": "input_layernorm",
        "ffn_norm": "post_attention_layernorm",
        "indexer.attn_k": "self_attn.indexer.wk",
        "indexer.attn_q_b": "self_attn.indexer.wq_b",
        "indexer.proj": "self_attn.indexer.weights_proj",
        "indexer.k_norm": "self_attn.indexer.k_norm",
        "ffn_gate": "mlp.gate_proj",
        "ffn_up": "mlp.up_proj",
        "ffn_down": "mlp.down_proj",
        "ffn_gate_inp": "mlp.gate",
        "ffn_gate_shexp": "mlp.shared_experts.gate_proj",
        "ffn_up_shexp": "mlp.shared_experts.up_proj",
        "ffn_down_shexp": "mlp.shared_experts.down_proj",
    }
    for layer in range(2):
        prefix = f"blk.{layer}."
        target = f"model.layers.{layer}."
        for stem, destination in stems.items():
            for suffix in (".weight", ".bias"):
                if prefix + stem + suffix in raw:
                    weights[target + destination + suffix] = raw[prefix + stem + suffix]
        weights[target + "self_attn.kv_b_proj.weight"] = torch.cat(
            (raw[prefix + "attn_k_b.weight"].transpose(1, 2), raw[prefix + "attn_v_b.weight"]),
            dim=1,
        ).reshape(32, 16)
        if layer == 1:
            weights[target + "mlp.experts.gate_up_proj"] = torch.cat(
                (raw[prefix + "ffn_gate_exps.weight"], raw[prefix + "ffn_up_exps.weight"]),
                dim=1,
            )
            weights[target + "mlp.experts.down_proj"] = raw[prefix + "ffn_down_exps.weight"]
            weights[target + "mlp.gate.e_score_correction_bias"] = raw.get(
                prefix + "exp_probs_b.bias", torch.zeros(4)
            )
    reference.load_state_dict(weights, strict=True)
    if bf16:
        router_state = {
            name: value.clone()
            for name, value in reference.model.layers[1].mlp.gate.state_dict().items()
        }
        reference.to(torch.bfloat16)
        reference.model.layers[1].mlp.gate.float()
        reference.model.layers[1].mlp.gate.load_state_dict(router_state)
        for name, value in reference.model.layers[1].mlp.gate.state_dict().items():
            torch.testing.assert_close(value, router_state[name], rtol=0, atol=0)
    evaluator = ReferenceEvaluator(
        str(directory / manifest["models"][0]["file"]), new_ops=[Swish]
    )
    head = ReferenceEvaluator(str(directory / manifest["models"][1]["file"]), new_ops=[Swish])
    array_dtype = ir.DataType.BFLOAT16.numpy() if bf16 else np.float32
    head_cache = {
        f"past_key_values.0.{kind}": np.zeros((2, 2, 0, dim), array_dtype)
        for kind, dim in (("key", 16), ("value", 8))
    }
    cache = {
        f"past_key_values.{layer}.{kind}": np.zeros((2, 1, 0, dim), array_dtype)
        for layer, key_dim in ((0, 48), (1, 32))
        for kind, dim in (("key", key_dim), ("value", 16))
    }
    past = None
    mask = np.array([[0, 1, 1], [1, 1, 1]], dtype=np.int64)
    for ids in (
        np.array([[0, 4, 8], [2, 6, 9]], np.int64),
        np.array([[7], [3]], np.int64),
        np.array([[11], [12]], np.int64),
    ):
        if past is not None:
            mask = np.concatenate((mask, np.ones((2, 1), np.int64)), axis=1)
        positions = np.maximum(np.cumsum(mask, axis=1) - 1, 0)[:, -ids.shape[1] :]
        with torch.no_grad():
            expected = reference(
                input_ids=torch.from_numpy(ids),
                attention_mask=torch.from_numpy(mask),
                position_ids=torch.from_numpy(positions),
                past_key_values=past,
                use_cache=True,
                output_hidden_states=True,
            )
        past = expected.past_key_values
        actual = dict(
            zip(
                evaluator.output_names,
                evaluator.run(
                    None,
                    {
                        "input_ids": ids,
                        "attention_mask": mask,
                        "position_ids": positions,
                        **cache,
                    },
                ),
                strict=True,
            )
        )
        assert all(
            value.dtype == array_dtype
            for name, value in actual.items()
            if name.startswith("present.")
        )
        # A completely padded query has no semantic output; all valid queries must match.
        valid = mask[:, -ids.shape[1] :].astype(bool)
        np.testing.assert_allclose(
            actual["logits"][valid].astype(np.float32),
            expected.logits.float().numpy()[valid],
            rtol=1e-2 if bf16 else 1e-4,
            atol=1e-2 if bf16 else 1e-4,
        )
        np.testing.assert_allclose(
            actual["mtp_seed"][valid].astype(np.float32),
            expected.hidden_states[-1].float().numpy()[valid],
            rtol=1e-2 if bf16 else 1e-4,
            atol=1e-2 if bf16 else 1e-4,
        )
        embedding = raw["token_embd.weight"][torch.from_numpy(ids)].numpy().astype(array_dtype)
        head_feeds = {
            "inputs_embeds": embedding,
            "hidden_states": actual["mtp_seed"],
            "attention_mask": mask,
            "position_ids": positions,
            **head_cache,
        }
        head_actual = dict(zip(head.output_names, head.run(None, head_feeds), strict=True))
        assert all(value.dtype == array_dtype for value in head_actual.values())
        head_expected = _torch_glm_mtp(raw, head_feeds, bf16=bf16)
        for name, value in head_expected.items():
            np.testing.assert_allclose(
                head_actual[name].astype(np.float32),
                value,
                rtol=1e-2 if bf16 else 1e-4,
                atol=1e-2 if bf16 else 1e-4,
                err_msg=name,
            )
        head_cache = {
            f"past_key_values.0.{kind}": head_actual[f"present.0.{kind}"]
            for kind in ("key", "value")
        }
        cache = {
            f"past_key_values.{layer}.{kind}": actual[f"present.{layer}.{kind}"]
            for layer in range(2)
            for kind in ("key", "value")
        }
    # Continue drafting from the head's own post-norm state and the shared target LM head.
    for _ in range(2):
        ids = np.argmax(
            head_actual["mtp_hidden"].astype(np.float32)
            @ raw["output.weight"].numpy().astype(array_dtype).astype(np.float32).T,
            -1,
        )
        mask = np.concatenate((mask, np.ones((2, 1), np.int64)), axis=1)
        feeds = {
            "inputs_embeds": raw["token_embd.weight"][torch.from_numpy(ids)]
            .numpy()
            .astype(array_dtype),
            "hidden_states": head_actual["mtp_hidden"],
            "attention_mask": mask,
            "position_ids": (np.cumsum(mask, axis=1) - 1)[:, -1:],
            **head_cache,
        }
        head_actual = dict(zip(head.output_names, head.run(None, feeds), strict=True))
        for name, value in _torch_glm_mtp(raw, feeds, bf16=bf16).items():
            np.testing.assert_allclose(
                head_actual[name].astype(np.float32),
                value,
                rtol=1e-2 if bf16 else 1e-4,
                atol=1e-2 if bf16 else 1e-4,
                err_msg=name,
            )
        head_cache = {
            f"past_key_values.0.{kind}": head_actual[f"present.0.{kind}"]
            for kind in ("key", "value")
        }


def _torch_glm_mtp(raw, feeds, *, bf16=False):
    """Independent literal transcription of pinned llama.cpp graph_mtp math."""
    from torch.nn import functional as f

    w = {
        name.removeprefix("blk.2."): value
        for name, value in raw.items()
        if name.startswith("blk.2.")
    }
    dtype = torch.bfloat16 if bf16 else torch.float32
    w = {
        name: value if name in ("ffn_gate_inp.weight", "exp_probs_b.bias") else value.to(dtype)
        for name, value in w.items()
    }
    x = {
        name: torch.from_numpy(value.astype(np.float32)).to(dtype)
        if value.dtype == ir.DataType.BFLOAT16.numpy()
        else torch.from_numpy(value)
        for name, value in feeds.items()
    }

    def norm(value, name):
        normalized = value.float() * torch.rsqrt(
            value.float().square().mean(-1, keepdim=True) + 1e-5
        )
        return normalized.to(value.dtype) * w[name + ".weight"]

    def linear(value, name):
        return f.linear(value, w[name + ".weight"])

    def rope(value):
        angles = x["position_ids"].float()[..., None] * (
            8_000_000.0 ** (-torch.arange(0, 8, 2).float() / 8)
        )
        cos = angles.cos()[:, :, None, :].to(dtype)
        sin = angles.sin()[:, :, None, :].to(dtype)
        even, odd = value[..., 0::2], value[..., 1::2]
        return torch.stack((even * cos - odd * sin, odd * cos + even * sin), -1).flatten(-2)

    hidden = linear(
        torch.cat(
            (
                norm(x["inputs_embeds"], "nextn.enorm"),
                norm(x["hidden_states"], "nextn.hnorm"),
            ),
            -1,
        ),
        "nextn.eh_proj",
    )
    residual = hidden
    attn = norm(hidden, "attn_norm")
    query = linear(norm(linear(attn, "attn_q_a"), "attn_q_a_norm"), "attn_q_b")
    query = query.reshape(*attn.shape[:2], 2, 16)
    query = torch.cat((query[..., :8], rope(query[..., 8:])), -1).transpose(1, 2)
    latent, key_rope = linear(attn, "attn_kv_a_mqa").split((16, 8), -1)
    latent = norm(latent, "attn_kv_a_norm")
    key_nope = torch.einsum("bsl,hlk->bshk", latent, w["attn_k_b.weight"])
    key_rope = rope(key_rope.unsqueeze(2)).expand(-1, -1, 2, -1)
    key = torch.cat((key_nope, key_rope), -1).transpose(1, 2)
    value = torch.einsum("bsl,hvl->bshv", latent, w["attn_v_b.weight"]).transpose(1, 2)
    key = torch.cat((x["past_key_values.0.key"], key), 2)
    value = torch.cat((x["past_key_values.0.value"], value), 2)
    query_length, key_length = query.shape[2], key.shape[2]
    allowed = torch.arange(key_length)[None, :] <= (
        torch.arange(query_length)[:, None] + key_length - query_length
    )
    allowed = allowed[None, None] & x["attention_mask"][:, None, None].bool()
    scores = (query @ key.transpose(-1, -2)) * (16**-0.5)
    scores = scores.float().masked_fill(~allowed, torch.finfo(dtype).min)
    context = (scores.softmax(-1).to(dtype) @ value).transpose(1, 2).flatten(2)
    hidden = residual + linear(context, "attn_output")
    residual, hidden = hidden, norm(hidden, "ffn_norm")
    probabilities = linear(hidden.float(), "ffn_gate_inp").sigmoid()
    ids = (probabilities + w["exp_probs_b.bias"]).topk(2, -1).indices
    route = probabilities.gather(-1, ids)
    route = route / route.sum(-1, keepdim=True).clamp_min(6.103515625e-5) * 2.5
    experts = torch.zeros_like(hidden)
    for expert in range(4):
        gate = f.silu(f.linear(hidden, w["ffn_gate_exps.weight"][expert]))
        up = f.linear(hidden, w["ffn_up_exps.weight"][expert])
        output = f.linear(gate * up, w["ffn_down_exps.weight"][expert])
        experts += (output.float() * (route * (ids == expert)).sum(-1, keepdim=True)).to(dtype)
    shared = linear(
        f.silu(linear(hidden, "ffn_gate_shexp")) * linear(hidden, "ffn_up_shexp"),
        "ffn_down_shexp",
    )
    output = norm(residual + (experts + shared), "nextn.shared_head_norm")
    return {
        "mtp_hidden": output.float().numpy(),
        "present.0.key": key.float().numpy(),
        "present.0.value": value.float().numpy(),
    }
