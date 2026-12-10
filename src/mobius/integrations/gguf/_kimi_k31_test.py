# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Public, byte-preserving K3.1 text import with the observed mixed GGUF layouts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import onnx_ir as ir
import pytest
from onnx.reference import ReferenceEvaluator

from mobius import ModelPackage, build_from_gguf
from mobius._flags import override_flags
from mobius._moe_policy import SparseMoEExportError
from mobius.integrations.gguf._kimi_k3_test import (
    TestKimiK3GGUFBuild as _K3Fixture,
)
from mobius.integrations.gguf._kimi_k3_test import (
    _kimi_k3_reference,
    _write_kimi_k3_gguf,
)
from mobius.integrations.gguf._reader import GGUFModel

pytestmark = [
    pytest.mark.opset29,
    pytest.mark.skipif(
        not all(
            onnx.defs.has(name, 29)
            for name in ("GroupedMatMul", "DequantizePacked", "LinearAttention")
        ),
        reason="K3.1 packed regressions require the experimental opset-29 schemas.",
    ),
]

# First IQ1_S expert block at byte 6,925,728 of KarLexAI's KLX-IQ1_M shard 1,
# revision 0f362b9a0f7072f21571972189142a9ad219811b. Copied verbatim, not quantized.
_REAL_IQ1_BLOCK = bytes.fromhex(
    "801abb08cc03f3af1768c176ea60a9e7a2b297f1f4ea12a0720d5f8c950707312d"
    "88cc68435a9c6bc161127127d38f683cd9671aaa0b97e1997691b192158546"
)[:50]


def _write_k31(
    path: Path,
    *,
    codecs: tuple[str, str, str] | None = None,
    omit: str | None = None,
    index_types: list[int] | None = None,
    index_dim: int = 8,
) -> None:
    from gguf import (
        GGML_QUANT_SIZES,
        GGMLQuantizationType,
        GGUFReader,
        GGUFValueType,
        GGUFWriter,
    )

    base = path.parent.parent / f"{path.parent.name}-base.gguf"
    _write_kimi_k3_gguf(base)
    reader = GGUFReader(base)
    writer = GGUFWriter(str(path), "kimi-k31")
    for key, field in reader.fields.items():
        if key.startswith("GGUF.") or key == "general.architecture":
            continue
        key = key.replace("kimi-k3.", "kimi-k31.")
        value = field.contents()
        if codecs and key.endswith(("expert_feed_forward_length", "expert_latent_length")):
            value = 256
        writer.add_key_value(
            key,
            value,
            field.types[0],
            sub_type=field.types[-1] if field.types[0] == GGUFValueType.ARRAY else None,
        )
    writer.add_uint32("kimi-k31.attention.indexer.head_count", 2)
    writer.add_uint32("kimi-k31.attention.indexer.key_length", index_dim)
    writer.add_uint32("kimi-k31.attention.indexer.top_k", 2)
    if index_types is not None:
        writer.add_array("kimi-k31.attention.indexer.types", index_types)
    rng = np.random.default_rng(2026)
    for tensor in reader.tensors:
        if tensor.name == omit:
            continue
        data = np.array(tensor.data)
        name = tensor.name
        if "ssm_conv1d_" in name:
            data = data.reshape(64, 1, 4)
        if codecs:
            shapes = {
                "blk.1.ffn_gate_exps.weight": (2, 256, 256),
                "blk.1.ffn_up_exps.weight": (2, 256, 256),
                "blk.1.ffn_down_exps.weight": (2, 256, 256),
                "blk.1.ffn_routed_down.weight": (256, 64),
                "blk.1.ffn_routed_up.weight": (64, 256),
                "blk.1.ffn_routed_norm.weight": (256,),
                "blk.1.ffn_gate_shexp.weight": (512, 64),
                "blk.1.ffn_up_shexp.weight": (512, 64),
                "blk.1.ffn_down_shexp.weight": (64, 512),
            }
            if name in shapes:
                data = rng.normal(0, 0.02, shapes[name]).astype(np.float32)
            for role, codec_name in zip(("gate", "up", "down"), codecs, strict=True):
                if name != f"blk.1.ffn_{role}_exps.weight":
                    continue
                qtype = GGMLQuantizationType[codec_name]
                block, byte_count = GGML_QUANT_SIZES[qtype]
                raw = rng.integers(0, 256, (2, 256, 256 // block, byte_count), dtype=np.uint8)
                scale = np.asarray([0.01], np.float16).view(np.uint8)
                if codec_name in {"Q6_K", "Q2_K"}:
                    raw[..., -2:] = scale
                    if codec_name == "Q2_K":
                        raw[..., -4:-2] = scale
                elif codec_name == "Q8_0":
                    raw[..., :2] = scale
                else:
                    raw[..., :2] = scale
                    if codec_name == "Q5_K":
                        raw[..., 2:4] = scale
                if codec_name == "IQ1_S":
                    raw[0, 0, 0] = np.frombuffer(_REAL_IQ1_BLOCK, dtype=np.uint8)
                writer.add_tensor(name, raw.reshape(2, 256, -1), raw_dtype=qtype)
                break
            else:
                writer.add_tensor(name, data)
            continue
        writer.add_tensor(name, data)
    for name, shape in {
        "indexer.attn_q_b.weight": (2 * index_dim, 32),
        "indexer.attn_k.weight": (index_dim, 64),
        "indexer.k_norm.weight": (index_dim,),
        "indexer.k_norm.bias": (index_dim,),
        "indexer.proj.weight": (2, 64),
    }.items():
        name = "blk.1." + name
        if name != omit:
            values = rng.normal(0, 0.02, shape).astype(np.float32)
            if name.endswith("k_norm.weight"):
                values += 1
            writer.add_tensor(name, values)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


_VARIANTS = {
    "KLX-IQ1_S": ("IQ1_S", "IQ2_XXS", "Q6_K"),
    "KLX-IQ1_M": ("IQ2_S", "IQ2_XS", "Q5_K"),
    "KLX-IQ2_XXS": ("IQ1_S", "Q2_K", "Q8_0"),
}


@pytest.fixture(scope="module")
def packed_sources(tmp_path_factory):
    root = tmp_path_factory.mktemp("kimi-k31-packed")
    sources = {}
    for variant, codecs in _VARIANTS.items():
        directory = root / variant
        directory.mkdir()
        source = directory / "source.gguf"
        _write_k31(source, codecs=codecs)
        sources[variant] = source
    return sources


@pytest.mark.parametrize("variant", _VARIANTS)
@pytest.mark.parametrize("dtype", ["f32", None], ids=["explicit-f32", "default-bf16"])
def test_public_mixed_packed_import_and_save_load_preserve_original_bytes(
    packed_sources, variant, dtype
) -> None:
    source = packed_sources[variant]
    codecs = _VARIANTS[variant]
    tmp_path = source.parent
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    reader = GGUFModel(source)
    tensors = {name: reader.get_tensor(name).copy() for name in reader.tensor_names}
    tokens = np.asarray([[1, 2]], np.int64)
    # Two tokens fit the index top-k: dense MLA is an independent attention oracle.
    expected_logits, expected_state = _kimi_k3_reference(
        tensors, tokens, low_rank_norm_eps=1e-5, qk_norm_eps=1e-5
    )
    with override_flags(experimental_opset29=True):
        package = build_from_gguf(source, dtype=dtype, execution_provider="onnx-standard")
    assert package.config.dtype == (
        ir.DataType.FLOAT if dtype == "f32" else ir.DataType.BFLOAT16
    )
    model = package["model"]
    assert model.graph.opset_imports[""] == 29
    assert sum(node.op_type == "GroupedMatMul" for node in model.graph) == 3
    assert any(value.name == "present.1.index_key" for value in model.graph.outputs)
    assert package.config.model_type == "kimi_k31"
    formats = {
        node.attributes["format"].as_string()
        for node in model.graph
        if node.op_type == "DequantizePacked"
    }
    assert {f"gguf:{codec.lower()}" for codec in codecs} <= formats
    assert any(
        isinstance(value.const_value, ir.ExternalTensor)
        for value in model.graph.initializers.values()
    )
    destination = tmp_path
    package.save(destination, progress_bar=False)
    restored = ModelPackage.load(str(destination))
    restored.save(destination, progress_bar=False)
    manifest = json.loads((destination / "gguf-packed.json").read_text())
    saved = destination / manifest["models"][0]["file"]
    onnx.checker.check_model(str(saved), full_check=True)
    onnx.shape_inference.infer_shapes_path(
        str(saved), str(tmp_path.parent / f"{variant}-inferred.onnx")
    )
    feeds = _K3Fixture._inputs(tokens)
    del feeds["past_key_values.1.key"], feeds["past_key_values.1.value"]
    feeds["past_key_values.1.latent"] = np.zeros((1, 0, 48), np.float32)
    feeds["past_key_values.1.index_key"] = np.zeros((1, 0, 8), np.float32)
    if dtype is None:
        import ml_dtypes

        for name, value in feeds.items():
            if name.startswith("past_key_values.") and "recurrent_state" not in name:
                feeds[name] = value.astype(ml_dtypes.bfloat16)
    evaluator = ReferenceEvaluator(str(saved))
    actual_logits, actual_state = evaluator.run(["logits", "present.0.recurrent_state"], feeds)
    # Keep the original F32 oracle gate; BF16 is compared at its compute precision.
    rtol, atol = (2e-4, 2e-4) if dtype == "f32" else (0.02, 0.005)
    np.testing.assert_allclose(
        actual_logits.astype(np.float32), expected_logits, rtol=rtol, atol=atol
    )
    np.testing.assert_allclose(actual_state, expected_state, rtol=rtol, atol=atol)

    def run(ids, previous=None):
        state = (
            {}
            if previous is None
            else {
                name.replace("present.", "past_key_values.", 1): value
                for name, value in previous.items()
                if name != "logits"
            }
        )
        inputs = dict(feeds, **state)
        past = inputs["past_key_values.1.latent"].shape[1]
        inputs.update(
            input_ids=ids,
            attention_mask=np.ones((1, past + ids.shape[1]), np.int64),
            position_ids=np.arange(past, past + ids.shape[1], dtype=np.int64)[None],
        )
        return dict(zip(evaluator.output_names, evaluator.run(None, inputs), strict=True))

    previous = None
    prefix = []
    for chunk in ([1, 2], [3], [4, 5, 6]):
        prefix.extend(chunk)
        actual = run(np.asarray([chunk], np.int64), previous)
        expected = run(np.asarray([prefix], np.int64))
        for name, value in actual.items():
            target = expected[name][:, -len(chunk) :] if name == "logits" else expected[name]
            tolerance = 2e-4 if dtype == "f32" else 0.02
            np.testing.assert_allclose(
                value.astype(np.float32),
                target.astype(np.float32),
                rtol=tolerance,
                atol=tolerance,
                err_msg=name,
            )
        previous = actual
    assert hashlib.sha256(source.read_bytes()).hexdigest() == digest
    assert hashlib.sha256((destination / source.name).read_bytes()).hexdigest() == digest
    assert (
        package["model"].metadata_props["mobius.gguf.external_initializers"]
        == restored["model"].metadata_props["mobius.gguf.external_initializers"]
    )


def test_gguf_capture_bridges_keep_original_packed_target_weights(packed_sources):
    source = packed_sources["KLX-IQ1_S"]
    with override_flags(experimental_opset29=True):
        package = build_from_gguf(
            source, output_layer_indices=[0, 1], execution_provider="onnx-standard"
        )
    assert set(package) == {"model", "embedding", "lm_head"}
    for role in ("embedding", "lm_head"):
        assert not any("_exps." in name for name in package[role].graph.initializers)
    for model in package.values():
        assert all(
            value.const_value is not None for value in model.graph.initializers.values()
        )
    package.save(source.parent, progress_bar=False)
    manifest = json.loads((source.parent / "gguf-packed.json").read_text())
    for model in manifest["models"]:
        onnx.checker.check_model(str(source.parent / model["file"]), full_check=True)


@pytest.mark.parametrize(
    "change, message",
    [
        ({"omit": "blk.1.indexer.k_norm.bias"}, "tensor closure"),
        ({"index_types": [1, 0]}, "own indexer"),
        ({"index_dim": 0}, "indexer geometry"),
    ],
)
def test_incomplete_or_unsupported_dsa_contract_fails_closed(
    tmp_path, change, message
) -> None:
    source = tmp_path / "source.gguf"
    _write_k31(source, **change)
    with override_flags(experimental_opset29=True), pytest.raises(ValueError, match=message):
        build_from_gguf(source, execution_provider="onnx-standard")


@pytest.mark.parametrize(
    "enabled, options, error, message",
    [
        (False, {}, SparseMoEExportError, "no native packed QMoE binding"),
        (True, {"execution_provider": "default"}, ValueError, "original-byte opset-29"),
        (
            True,
            {"keep_quantized": False},
            SparseMoEExportError,
            "no native packed QMoE binding",
        ),
        (True, {"static_cache": True}, ValueError, "does not support static cache"),
        (True, {"task": "text-generation"}, ValueError, "dedicated"),
    ],
)
def test_public_import_never_falls_back_to_repacking_or_generic_state(
    packed_sources, enabled, options, error, message
) -> None:
    kwargs = {"execution_provider": "onnx-standard", **options}
    with (
        override_flags(experimental_opset29=enabled),
        pytest.raises(error, match=message),
    ):
        build_from_gguf(packed_sources["KLX-IQ1_S"], **kwargs)
