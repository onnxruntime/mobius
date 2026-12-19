# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Public MiniMax original-byte import, MSA cache and independent HF parity."""

from __future__ import annotations

import hashlib
import json
import lzma
import os
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnx
import onnx_ir as ir
import pytest
import torch

pytestmark = [
    pytest.mark.opset29,
    pytest.mark.skipif(
        not onnx.defs.has("DequantizePacked", 29) or not onnx.defs.has("GroupedMatMul", 29),
        reason="MiniMax original-byte execution requires opset-29 schemas.",
    ),
]


def _fixture(
    path: Path,
    *,
    quantized=False,
    sparse=(True, True),
    omit=None,
    width=64,
    native_block=None,
    codec=None,
    expert_scales=False,
    metadata_first=False,
):
    from gguf import GGMLQuantizationType, GGUFWriter
    from gguf.quants import dequantize, quantize

    writer = GGUFWriter(
        str(path),
        "minimax-m3",
        split_max_tensors=32 if metadata_first else 0,
        small_first_shard=metadata_first,
    )
    values = {
        "block_count": 2,
        "context_length": 64,
        "embedding_length": width,
        "feed_forward_length": width,
        "attention.head_count": 4,
        "attention.head_count_kv": 2,
        "attention.key_length": 8,
        "attention.value_length": 8,
        "rope.dimension_count": 4,
        "expert_count": 5,
        "expert_used_count": 4,
        "expert_feed_forward_length": width,
        "expert_shared_count": 1,
        "expert_gating_func": 2,
        "attention.indexer.head_count": 2,
        "attention.indexer.key_length": 8,
        "attention.indexer.block_size": 2,
        "attention.indexer.top_k": 2,
        "attention.indexer.local_blocks": 1,
        "leading_dense_block_count": 1,
        "vocab_size": 64,
    }
    for key, value in values.items():
        writer.add_uint32("minimax-m3." + key, value)
    writer.add_float32("minimax-m3.rope.freq_base", 10000.0)
    writer.add_float32("minimax-m3.attention.layer_norm_rms_epsilon", 1e-6)
    writer.add_float32("minimax-m3.expert_weights_scale", 2.0)
    writer.add_bool("minimax-m3.expert_weights_norm", True)
    rng = np.random.default_rng(42)
    tensors = {}

    def add(name, shape):
        x = rng.normal(0.0, 0.1, shape).astype(np.float32)
        if "norm.weight" in name:
            x += 1
        if (
            quantized
            and x.ndim > 1
            and ".indexer." not in name
            and "gate_inp" not in name
            and (native_block is None or "_exps.weight" in name)
        ):
            kind = GGMLQuantizationType[codec] if codec else GGMLQuantizationType.Q4_0
            if native_block is None:
                raw = quantize(x, kind)
            else:
                from gguf import GGML_QUANT_SIZES

                elements, size = GGML_QUANT_SIZES[kind]
                raw = np.tile(
                    np.frombuffer(native_block, dtype=np.uint8), x.size // elements
                ).reshape(*shape[:-1], shape[-1] // elements * size)
            x = dequantize(raw, kind)
            if name != omit:
                writer.add_tensor(name, raw, raw_dtype=kind)
        elif name != omit:
            writer.add_tensor(name, x)
        tensors[name] = x

    add("token_embd.weight", (64, width))
    add("output.weight", (64, width))
    add("output_norm.weight", (width,))
    for i in range(2):
        p = f"blk.{i}."
        for norm in ("attn_norm", "ffn_norm"):
            add(p + norm + ".weight", (width,))
        for proj, shape in (
            ("q", (32, width)),
            ("k", (16, width)),
            ("v", (16, width)),
            ("output", (width, 32)),
        ):
            add(p + "attn_" + proj + ".weight", shape)
        for proj in ("q", "k"):
            add(p + "attn_" + proj + "_norm.weight", (8,))
        if sparse[i]:
            for proj, out_width in (("q", 16), ("k", 8)):
                add(p + "indexer." + proj + "_proj.weight", (out_width, width))
                add(p + "indexer." + proj + "_norm.weight", (8,))
        for proj in ("gate", "up", "down"):
            if i == 0:
                add(
                    p + "ffn_" + proj + ".weight",
                    (values["embedding_length"], values["embedding_length"]),
                )
            else:
                add(
                    p + "ffn_" + proj + "_exps.weight",
                    (5, values["embedding_length"], values["embedding_length"]),
                )
                add(
                    p + "ffn_" + proj + "_shexp.weight",
                    (values["embedding_length"], values["embedding_length"]),
                )
                if expert_scales:
                    name = p + "ffn_" + proj + "_exps.scale"
                    tensors[name] = np.array([0.75, 1.25, 2.0, 0.9, 1.1], dtype=np.float32)
                    writer.add_tensor(name, tensors[name])
        if i:
            add(p + "ffn_gate_inp.weight", (5, values["embedding_length"]))
            add(p + "exp_probs_b.bias", (5,))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    paths = sorted(path.parent.glob(path.stem + "-*.gguf")) if metadata_first else [path]
    for source_path in paths:
        with source_path.open("rb+") as stream:
            os.fsync(stream.fileno())
    return tensors


def _build(path, monkeypatch, **kwargs):
    from mobius import build_from_gguf
    from mobius._flags import flags

    monkeypatch.setattr(flags, "experimental_opset29", True)
    kwargs.setdefault("dtype", "f32")
    return build_from_gguf(path, execution_provider="onnx-standard", **kwargs)


def _reference(tensors, sparse=(True, True)):
    pytest.importorskip(
        "transformers.models.minimax_m3_vl.modeling_minimax_m3_vl",
        reason="Independent MiniMax-M3 reference requires recent Transformers.",
    )
    from transformers.models.minimax_m3_vl.configuration_minimax_m3_vl import (
        MiniMaxM3VLTextConfig,
    )
    from transformers.models.minimax_m3_vl.modeling_minimax_m3_vl import (
        MiniMaxM3VLForCausalLM,
    )

    width = tensors["token_embd.weight"].shape[1]
    c = MiniMaxM3VLTextConfig(
        hidden_size=width,
        vocab_size=64,
        intermediate_size=width,
        dense_intermediate_size=width,
        shared_intermediate_size=width,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_local_experts=5,
        num_experts_per_tok=4,
        rotary_dim=4,
        bos_token_id=1,
        eos_token_id=2,
        index_n_heads=2,
        index_head_dim=8,
        index_block_size=2,
        index_topk_blocks=2,
        index_local_blocks=1,
        layer_types=["minimax_m3_sparse" if s else "full_attention" for s in sparse],
        mlp_layer_types=["dense", "sparse"],
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.5,
        },
    )
    c._attn_implementation = "eager"
    model = MiniMaxM3VLForCausalLM(c).eval()
    from mobius.integrations.gguf._tensor_mapping import map_gguf_to_hf_names

    state = {}
    for name, array in tensors.items():
        target = map_gguf_to_hf_names(name, "minimax-m3")
        if name.endswith(".scale"):
            continue
        x = torch.from_numpy(array.copy())
        scale = tensors.get(name.removesuffix(".weight") + ".scale")
        if scale is not None:
            x = x * torch.from_numpy(scale[:, None, None])
        if "norm.weight" in name:
            x = x - 1
        if target.endswith(".mlp.correction_bias"):
            target = target.replace(
                ".mlp.correction_bias", ".mlp.gate.e_score_correction_bias"
            )
        target = target.replace(".shared_expert.", ".shared_experts.")
        state[target] = x
    for i in range(2):
        p = f"model.layers.{i}.mlp."
        if i == 0:
            state[p + "gate_up_proj.weight"] = torch.cat(
                [state.pop(p + "gate_proj.weight"), state.pop(p + "up_proj.weight")], dim=0
            )
        else:
            state[p + "experts.gate_up_proj"] = torch.cat(
                [state.pop(p + "gate_exps.weight"), state.pop(p + "up_exps.weight")], dim=1
            )
            state[p + "experts.down_proj"] = state.pop(p + "down_exps.weight")
            state[p + "shared_experts.gate_up_proj.weight"] = torch.cat(
                [
                    state.pop(p + "shared_experts.gate_proj.weight"),
                    state.pop(p + "shared_experts.up_proj.weight"),
                ],
                dim=0,
            )
    model.load_state_dict(state, strict=True)
    return model


@pytest.mark.parametrize("quantized", [False, True])
@pytest.mark.parametrize("sparse", [(True, True), (False, True)])
@pytest.mark.parametrize("dtype", [None, "bf16", "f32"])
def test_original_byte_prefill_and_cache(sources, monkeypatch, quantized, sparse, dtype):
    import onnx
    from onnx.reference import ReferenceEvaluator

    path, tensors = sources[(quantized, sparse)]
    tmp_path = path.parent
    reference = _reference(tensors, sparse)
    is_bf16 = dtype != "f32"
    if is_bf16:
        # GGUF stores effective norms and routing correction in FP32, even when
        # projection/activation/cache compute is BF16. Retain those source values.
        precise = {
            name: value.detach().clone()
            for name, value in reference.named_parameters()
            if "norm.weight" in name
        }
        precise.update(
            {
                name: value.detach().clone()
                for name, value in reference.named_buffers()
                if "e_score_correction_bias" in name
            }
        )
        reference = reference.to(torch.bfloat16)
        for name, value in precise.items():
            parent, _, attribute = name.rpartition(".")
            current = reference.get_submodule(parent)
            if attribute in current._parameters:
                setattr(current, attribute, torch.nn.Parameter(value))
            else:
                setattr(current, attribute, value)
    np_dtype = ir.DataType.BFLOAT16.numpy() if is_bf16 else np.float32
    tolerance = 0.01 if is_bf16 else 2e-5
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if dtype is None:
        from mobius import build_from_gguf
        from mobius._flags import flags

        monkeypatch.setattr(flags, "experimental_opset29", True)
        pkg = build_from_gguf(path, execution_provider="onnx-standard")
    else:
        pkg = _build(path, monkeypatch, dtype=dtype)
    model = pkg["model"]
    expected_dtype = ir.DataType.BFLOAT16 if is_bf16 else ir.DataType.FLOAT
    assert pkg.config.dtype == expected_dtype
    assert all(value.dtype == expected_dtype for value in model.graph.inputs[3:])
    assert all(value.dtype == expected_dtype for value in model.graph.outputs)
    assert sum(n.op_type == "GroupedMatMul" for n in model.graph) == 3
    assert not any(n.domain in ("com.microsoft", "pkg.nxrt") for n in model.graph)
    pkg.save(tmp_path)
    from mobius import ModelPackage

    restored = ModelPackage.load(tmp_path)
    assert all(value.dtype == expected_dtype for value in restored["model"].graph.outputs)
    assert restored["model"].metadata_props["mobius.gguf.original_external_data"] == "1"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    external = [
        v
        for v in restored["model"].graph.initializers.values()
        if isinstance(v.const_value, ir.ExternalTensor)
    ]
    assert external
    filename = json.loads((tmp_path / "gguf-packed.json").read_text())["models"][0]["file"]
    serialized = onnx.load(str(tmp_path / filename))
    onnx.checker.check_model(serialized)
    evaluator = ReferenceEvaluator(serialized)
    state = {}
    for i, is_sparse in enumerate(sparse):
        state[f"past_key_values.{i}.key"] = np.empty((1, 2, 0, 8), np_dtype)
        state[f"past_key_values.{i}.value"] = np.empty((1, 2, 0, 8), np_dtype)
        if is_sparse:
            state[f"past_key_values.{i}.index_key"] = np.empty((1, 1, 0, 8), np_dtype)
    past = None
    offset = 0
    for tokens in ([1, 2, 3, 4, 5, 6, 7], [8], [9, 10]):
        ids = np.array([tokens], np.int64)
        positions = np.arange(offset, offset + len(tokens), dtype=np.int64)[None]
        mask = np.ones((1, offset + len(tokens)), np.int64)
        outputs = evaluator.run(
            None,
            {"input_ids": ids, "position_ids": positions, "attention_mask": mask, **state},
        )
        results = dict(zip(evaluator.output_names, outputs))
        assert all(value.dtype == np.dtype(np_dtype) for value in results.values())
        with torch.no_grad():
            expected = reference(
                input_ids=torch.from_numpy(ids),
                position_ids=torch.from_numpy(positions),
                attention_mask=torch.from_numpy(mask),
                past_key_values=past,
                use_cache=True,
            )
        np.testing.assert_allclose(
            results["logits"].astype(np.float32),
            expected.logits.float().numpy(),
            atol=tolerance,
            rtol=tolerance,
        )
        past = expected.past_key_values
        for i, layer in enumerate(past.layers):
            for name, value in (("key", layer.keys), ("value", layer.values)):
                np.testing.assert_allclose(
                    results[f"present.{i}.{name}"].astype(np.float32),
                    value.float().numpy(),
                    atol=tolerance,
                    rtol=tolerance,
                )
            if sparse[i]:
                # Newer Transformers stores the same unpooled index keys as a
                # named compressed-state stream without the singleton head axis.
                index_keys = (
                    layer.compressed_states["indexer"].unsqueeze(1)
                    if hasattr(layer, "compressed_states")
                    else layer.idx_keys
                )
                np.testing.assert_allclose(
                    results[f"present.{i}.index_key"].astype(np.float32),
                    index_keys.float().numpy(),
                    atol=tolerance,
                    rtol=tolerance,
                )
        state = {
            name.replace("present.", "past_key_values."): value
            for name, value in results.items()
            if name.startswith("present.")
        }
        offset += len(tokens)


@pytest.mark.parametrize("quantized", [False, True])
def test_batch_padding_rollback_and_reorder(sources, monkeypatch, quantized):
    import onnx
    from onnx.reference import ReferenceEvaluator

    path, tensors = sources[(quantized, (True, True))]
    reference = _reference(tensors)
    package = _build(path, monkeypatch)
    destination = path.parent
    package.save(destination)
    filename = json.loads((destination / "gguf-packed.json").read_text())["models"][0]["file"]
    evaluator = ReferenceEvaluator(onnx.load(str(destination / filename)))

    def run(ids, state=None, mask=None):
        batch, sequence = ids.shape
        if state is None:
            state = {
                f"past_key_values.{i}.{name}": np.empty((batch, heads, 0, 8), np.float32)
                for i in range(2)
                for name, heads in (("key", 2), ("value", 2), ("index_key", 1))
            }
        offset = next(iter(state.values())).shape[2]
        feeds = {
            "input_ids": ids,
            "position_ids": np.broadcast_to(np.arange(offset, offset + sequence), ids.shape),
            "attention_mask": np.ones((batch, offset + sequence), np.int64)
            if mask is None
            else mask,
            **state,
        }
        result = dict(zip(evaluator.output_names, evaluator.run(None, feeds)))
        return result["logits"], {
            key.replace("present.", "past_key_values."): value
            for key, value in result.items()
            if key.startswith("present.")
        }

    ids = np.array([[1, 2, 3, 4, 5, 6, 7], [11, 12, 13, 14, 15, 16, 17]], np.int64)
    mask = np.array([[1, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 0, 0]], np.int64)
    actual, _ = run(ids, mask=mask)
    with torch.no_grad():
        expected = reference(
            input_ids=torch.from_numpy(ids), attention_mask=torch.from_numpy(mask)
        ).logits.numpy()
    np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-5)
    unpadded, _ = run(ids[1:2, :5])
    np.testing.assert_allclose(actual[1:2, :5], unpadded, rtol=2e-5, atol=2e-5)

    _, state = run(ids)
    # Roll back into a partial sparse block, then branch with different tokens.
    prefix = 3
    cropped = {key: value[:, :, :prefix, :] for key, value in state.items()}
    branch = np.array([[21, 22], [31, 32]], np.int64)
    actual, actual_state = run(branch, cropped)
    expected, expected_state = run(np.concatenate([ids[:, :prefix], branch], axis=1))
    np.testing.assert_allclose(actual, expected[:, -2:], rtol=2e-5, atol=2e-5)
    for key in actual_state:
        np.testing.assert_allclose(
            actual_state[key], expected_state[key], rtol=2e-5, atol=2e-5
        )

    order = [1, 0, 1]  # Includes duplication, not merely a permutation.
    reordered = {key: value[order] for key, value in state.items()}
    branch = np.array([[20], [30], [40]], np.int64)
    actual, actual_state = run(branch, reordered)
    expected, expected_state = run(np.concatenate([ids[order], branch], axis=1))
    np.testing.assert_allclose(actual, expected[:, -1:], rtol=2e-5, atol=2e-5)
    for key in actual_state:
        np.testing.assert_allclose(
            actual_state[key], expected_state[key], rtol=2e-5, atol=2e-5
        )


@pytest.fixture(scope="module")
def sources(tmp_path_factory):
    root = tmp_path_factory.mktemp("minimax_m3")
    result = {}
    split_root = root / "metadata-first"
    split_root.mkdir()
    tensors = _fixture(split_root / "minimax.gguf", quantized=True, metadata_first=True)
    result["metadata_first"] = sorted(split_root.glob("*.gguf")), tensors
    for sparse in ((True, True), (False, True)):
        for quantized in (False, True):
            folder = root / f"{sparse[0]}-{quantized}"
            folder.mkdir()
            path = folder / "minimax.gguf"
            tensors = _fixture(path, quantized=quantized, sparse=sparse)
            result[(quantized, sparse)] = path, tensors
    return result


def test_metadata_first_split_roundtrip(sources, monkeypatch):
    from mobius import ModelPackage
    from mobius.integrations.gguf._reader import GGUFModel

    paths, tensors = sources["metadata_first"]
    reference = _reference(tensors)
    assert len(paths) > 1
    assert GGUFModel(paths[0]).num_tensors == 0
    hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    package = _build(paths[0], monkeypatch)
    assert set(package.gguf_packed_sources) == set(hashes)
    for model in package.values():
        encoded = json.loads(model.metadata_props["mobius.gguf.sources"])
        assert {name: record["sha256"] for name, record in encoded.items()} == hashes
    package.save(paths[0].parent)
    manifest = json.loads((paths[0].parent / "gguf-packed.json").read_text())
    assert {name: record["sha256"] for name, record in manifest["sources"].items()} == hashes
    restored = ModelPackage.load(paths[0].parent)
    assert set(restored.gguf_packed_sources) == set(hashes)
    restored.save(paths[0].parent)
    assert {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths
    } == hashes
    import onnx
    from onnx.reference import ReferenceEvaluator

    filename = manifest["models"][0]["file"]
    serialized = onnx.load(str(paths[0].parent / filename))
    onnx.checker.check_model(serialized)
    evaluator = ReferenceEvaluator(serialized)
    feeds = {
        "input_ids": np.array([[1, 2, 3]], np.int64),
        "position_ids": np.arange(3, dtype=np.int64)[None],
        "attention_mask": np.ones((1, 3), np.int64),
    }
    for layer in range(2):
        for name, heads in (("key", 2), ("value", 2), ("index_key", 1)):
            feeds[f"past_key_values.{layer}.{name}"] = np.empty((1, heads, 0, 8), np.float32)
    logits = evaluator.run(["logits"], feeds)[0]
    with torch.no_grad():
        expected = reference(
            input_ids=torch.from_numpy(feeds["input_ids"]),
            position_ids=torch.from_numpy(feeds["position_ids"]),
            attention_mask=torch.from_numpy(feeds["attention_mask"]),
        ).logits.numpy()
    np.testing.assert_allclose(logits, expected, rtol=2e-5, atol=2e-5)
    first = paths[0]
    original = first.read_bytes()
    try:
        # Metadata is part of the immutable source even without external weight ranges.
        first.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
        with pytest.raises(ValueError, match="bytes changed"):
            ModelPackage.load(first.parent)
    finally:
        first.write_bytes(original)


def test_partial_indexer_is_not_silently_dense(tmp_path, monkeypatch):
    path = tmp_path / "bad.gguf"
    _fixture(path, omit="blk.0.indexer.q_norm.weight")
    with pytest.raises(ValueError, match="partial sparse indexer"):
        _build(path, monkeypatch)


@lru_cache
def _inventory():
    path = (
        Path(__file__).resolve().parents[4]
        / "tests"
        / "data"
        / "gguf_minimax_m3_headers.json.xz"
    )
    return json.loads(lzma.decompress(path.read_bytes()))


@pytest.mark.parametrize(
    "variant",
    [
        "UD-IQ1_M",
        "UD-IQ2_XXS",
        "UD-IQ3_S",
        "UD-IQ3_XXS",
        "UD-Q2_K_XL",
        "UD-Q3_K_XL",
        "UD-Q4_K_XL",
        "UD-Q8_K_XL",
    ],
)
def test_public_variants_retain_all_60_indexers(variant, monkeypatch):
    from mobius._configs import ArchitectureConfig
    from mobius.integrations.gguf._minimax_m3 import minimax_m3_postprocess

    records = [h for h in _inventory()["headers"] if h["path"].startswith(variant + "/")]
    tensors = {t["name"]: t for record in records for t in record["tensors"]}
    metadata = records[0]["metadata"]
    assert len(records) == metadata["split.count"]
    assert sorted(h["metadata"]["split.no"] for h in records) == list(range(len(records)))
    assert len(tensors) == metadata["split.tensors.count"]
    source = SimpleNamespace(
        tensor_names=list(tensors),
        get_tensor_shape=lambda name: tuple(reversed(tensors[name]["ggml_shape"])),
    )
    config = minimax_m3_postprocess(
        ArchitectureConfig(hidden_size=6144, vocab_size=200064), metadata, source
    )
    assert config.msa_layers == (True,) * 60
    assert config.dense_layers == 3
    assert config.msa_block_size == 128
    assert config.msa_topk == 16
    assert records[0]["tensor_count"] == 0  # The first split owns only metadata/tokenizer.
    if variant == "UD-IQ1_M":
        from mobius._flags import flags
        from mobius.models.gguf_minimax_m3 import MiniMaxM3GGUFCausalLMModel
        from mobius.tasks._minimax_m3_gguf import MiniMaxM3GGUFTask

        monkeypatch.setattr(flags, "experimental_opset29", True)
        graph = (
            MiniMaxM3GGUFTask()
            .build(MiniMaxM3GGUFCausalLMModel(config), config)["model"]
            .graph
        )
        assert sum(value.name.endswith(".index_key") for value in graph.inputs) == 60
        assert sum(value.name.endswith(".index_key") for value in graph.outputs) == 60
        assert sum(node.op_type == "GroupedMatMul" for node in graph) == 57 * 3
        assert not any(node.op_type == "Attention" for node in graph)
    if variant == "UD-Q8_K_XL":
        assert len(config.expert_scale_names) == 171
    elif variant == "UD-IQ3_S":
        assert len(config.expert_scale_names) == 3
    contradictory = dict(metadata, **{"minimax-m3.attention.indexer.types": [0] * 60})
    with pytest.raises(ValueError, match="contradicts physical"):
        minimax_m3_postprocess(
            ArchitectureConfig(hidden_size=6144, vocab_size=200064), contradictory, source
        )


def _native_samples():
    return {
        sample["codec"]: sample
        for header in _inventory()["headers"]
        for sample in header["real_blocks"]
        if sample["codec"] != "F32"
    }


@pytest.fixture(scope="module")
def native_sources(tmp_path_factory):
    root = tmp_path_factory.mktemp("minimax_native")
    result = {}
    for codec, sample in sorted(_native_samples().items()):
        block = bytes.fromhex(sample["hex"])
        assert len(block) == sample["length"]
        assert hashlib.sha256(block).hexdigest() == sample["sha256"]
        folder = root / codec
        folder.mkdir()
        path = folder / "native.gguf"
        tensors = _fixture(
            path,
            quantized=True,
            width=256,
            native_block=block,
            codec=codec,
            expert_scales=codec == "NVFP4",
        )
        result[codec] = path, tensors
    return result


@pytest.mark.parametrize("codec", sorted(_native_samples()))
def test_real_native_codec_blocks_roundtrip_and_inference(codec, native_sources, monkeypatch):
    import onnx
    from onnx.reference import ReferenceEvaluator

    from mobius import ModelPackage

    path, tensors = native_sources[codec]
    reference = _reference(tensors)
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    package = _build(path, monkeypatch)
    package.save(path.parent)
    package = ModelPackage.load(path.parent)
    assert package["model"].metadata_props["mobius.gguf.original_external_data"] == "1"
    assert package.gguf_packed_sources[path.name]["sha256"] == before
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before
    filename = json.loads((path.parent / "gguf-packed.json").read_text())["models"][0]["file"]
    model = onnx.load(str(path.parent / filename))
    onnx.checker.check_model(model)
    evaluator = ReferenceEvaluator(model)
    feeds = {
        "input_ids": np.array([[1, 2, 3, 4, 5]], np.int64),
        "position_ids": np.arange(5, dtype=np.int64)[None],
        "attention_mask": np.ones((1, 5), np.int64),
    }
    for layer in range(2):
        for name, heads in (("key", 2), ("value", 2), ("index_key", 1)):
            feeds[f"past_key_values.{layer}.{name}"] = np.empty((1, heads, 0, 8), np.float32)
    actual = evaluator.run(["logits"], feeds)[0]
    with torch.no_grad():
        expected = reference(
            input_ids=torch.from_numpy(feeds["input_ids"]),
            position_ids=torch.from_numpy(feeds["position_ids"]),
            attention_mask=torch.from_numpy(feeds["attention_mask"]),
        ).logits.numpy()
    np.testing.assert_allclose(actual, expected, rtol=3e-4, atol=3e-4)
