# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Reduced final-Hy4 reference parity, native closure, and byte preservation."""

from __future__ import annotations

import hashlib
import json
import os
import time

import numpy as np
import onnx
import onnx_ir as ir
import pytest
import torch

from mobius import ModelPackage
from mobius.integrations.gguf._hy_v4_vision import (
    build_hy4_vision_from_source,
    hy4_vision_config,
    hy4_vision_weight_name,
)
from mobius.integrations.gguf._reader import GGUFModel
from mobius.models.hy_v4_vision import Hy4VisionModel

pytestmark = pytest.mark.opset29

# Immutable publisher HTTP ranges, each independently returned as HTTP 206 from
# AngelSlim/Hy4-GGUF@3ab6319e385d482075b5e9eb6e4bc1c3ffede8ec.
# These are reduced source slices, NOT full-checkpoint parity evidence.
_PUBLIC_SLICES = (
    (
        "v.blk.0.attn_k.weight",
        547393792,
        "BF16",
        (
            "c83c3bba81bb88bcf03c45bb82bd1f3d5ebcfbbabf3cff3a86bb0a3c8ebcf6bc97bb"
            "23ba90bbf03cedbaf6bce9bbd3bb353cf23c97bbad3c4b3d773a353bbebb"
        ),
        "945fbf36341e402e70a5193d4155cbdc6936abf65f50b225724ad07cc1604e5b",
    ),
    (
        "v.blk.0.ln1.weight",
        769179904,
        "F32",
        (
            "0000003e0000c4bd0000533e00009d3e0000f23e0000d43f0000663e0000bb3d"
            "00003f3e0000523e0000f4bd000012bd0000e03d00009bbd0000963d0000eb3e"
        ),
        "35fab15ed50cb5bd16e3938a9d212d784426c2e1c49281bc7e202f85e4a76178",
    ),
    (
        "v.position_embd.weight",
        2272960768,
        "F32",
        (
            "0000debc0000313f00005a3e000037be000014be00001e3e0000b6bf0000793e"
            "0000be3e00007a3c0000c8be000008bd000008be0000093e0000a5bf0000e4bb"
        ),
        "e2c6cc2267fafc15f1934567e1ddff28a931e331110067b5a4de96a72878d972",
    ),
)


@pytest.fixture(autouse=True)
def _opset():
    from mobius._flags import override_flags

    with override_flags(experimental_opset29=True):
        yield


def _reference():
    from mobius.integrations.gguf._hy_v4_test import _require_reference_revision

    _require_reference_revision()
    from transformers.models.hy_v4_vl.configuration_hy_v4_vl import HYV4VLVisionConfig
    from transformers.models.hy_v4_vl.modeling_hy_v4_vl import HYV4VLVisionModel

    torch.manual_seed(471)
    config = HYV4VLVisionConfig(
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        patch_size=2,
        max_image_size=8,
        out_hidden_size=12,
        spatial_merge_size=2,
    )
    config._attn_implementation = "eager"
    model = HYV4VLVisionModel(config).eval()
    # Nontrivial positional grid and adapter norm expose CLS/interpolation errors.
    with torch.no_grad():
        for name, value in model.named_parameters():
            if "norm" in name or "rms" in name:
                value.uniform_(0.7, 1.3)
            else:
                value.normal_(0, 0.12)
        # Preserve these contiguous real values while reducing geometry. The K
        # slice fills four 8-wide rows, LN the first 8 channels, position two
        # 8-wide rows; remaining values are seeded synthetic, as is the adapter.
        targets = (
            model.layers[0].self_attn.k_proj.weight.flatten(),
            model.layers[0].layer_norm1.weight,
            model.embeddings.position_embedding.weight[1:].flatten(),
        )
        for (_, _, dtype, raw, digest), target in zip(_PUBLIC_SLICES, targets, strict=True):
            data = bytes.fromhex(raw)
            assert hashlib.sha256(data).hexdigest() == digest
            if dtype == "BF16":
                values = (
                    torch.from_numpy(np.frombuffer(data, np.uint16).copy())
                    .view(torch.bfloat16)
                    .float()
                )
            else:
                values = torch.from_numpy(np.frombuffer(data, np.float32).copy())
            count = min(target.numel(), values.numel())
            target[:count].copy_(values[:count])
    return model


def _native(reference):
    result = {}
    for name, value in reference.state_dict().items():
        target = name
        if target == "embeddings.position_embedding.weight":
            result["v.position_embd.weight"] = value[1:]
            continue
        target = target.replace("embeddings.patch_embedding", "v.patch_embd")
        target = target.replace("patch_merger.before_rms", "mm.pre_norm")
        target = target.replace("patch_merger.proj_conv", "mm.0")
        target = target.replace("patch_merger.proj_out", "mm.2")
        target = target.replace("patch_merger.image_newline", "v.image_newline")
        target = target.replace("layers.", "v.blk.")
        for old, new in (
            ("layer_norm1", "ln1"),
            ("layer_norm2", "ln2"),
            ("self_attn.q_proj", "attn_q"),
            ("self_attn.k_proj", "attn_k"),
            ("self_attn.v_proj", "attn_v"),
            ("self_attn.o_proj", "attn_out"),
            ("mlp.fc1", "ffn_up"),
            ("mlp.fc2", "ffn_down"),
        ):
            target = target.replace(old, new)
        result[target] = value
    return result


def _write(path, reference, *, mixed=False):
    import gguf

    c = reference.config
    writer = gguf.GGUFWriter(str(path), "clip")
    writer.add_string("clip.projector_type", "hy_v4_vl")
    writer.add_bool("clip.has_vision_encoder", True)
    writer.add_bool("clip.use_gelu", True)
    for name, value in {
        "embedding_length": c.hidden_size,
        "feed_forward_length": c.intermediate_size,
        "block_count": c.num_hidden_layers,
        "attention.head_count": c.num_attention_heads,
        "patch_size": c.patch_size,
        "image_size": c.max_image_size,
        "spatial_merge_size": c.spatial_merge_size,
        "projection_dim": c.out_hidden_size,
    }.items():
        writer.add_uint32("clip.vision." + name, value)
    writer.add_float32("clip.vision.attention.layer_norm_epsilon", c.rms_norm_eps)
    for name, value in _native(reference).items():
        if mixed and name.startswith("v.blk.") and value.ndim == 2:
            rounded = value.to(torch.bfloat16)
            # Match the publisher: six linear weights/layer BF16, everything else F32.
            with torch.no_grad():
                value.copy_(rounded.float())
            writer.add_tensor(
                name,
                rounded.view(torch.uint16).numpy(),
                raw_dtype=gguf.GGMLQuantizationType.BF16,
            )
        else:
            writer.add_tensor(name, value.numpy())
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def _stable_source(path):
    source = GGUFModel(path)
    _ = source.metadata
    if os.name == "nt":
        deadline, stable = time.monotonic() + 20, time.monotonic()
        while time.monotonic() - stable < 3:
            time.sleep(0.1)
            if not source.source_matches_path():
                source, stable = GGUFModel(path), time.monotonic()
                _ = source.metadata
            assert time.monotonic() < deadline, "Fixture NTFS ChangeTime did not settle"
    return source


@pytest.mark.parametrize("mixed", [False, True])
def test_final_vision_reference_and_original_byte_roundtrip(tmp_path, mixed):
    from onnx.reference import ReferenceEvaluator

    reference = _reference()
    path = tmp_path / "mmproj.gguf"
    _write(path, reference, mixed=mixed)
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    source = _stable_source(path)
    if mixed:
        with path.open("rb") as stream:
            for name, _, _, raw, _ in _PUBLIC_SLICES:
                # The LN fixture reduces 16 source channels to 8.
                length = 32 if ".ln1." in name else 64
                stream.seek(source.tensor_storage_range(name)[0])
                assert stream.read(length) == bytes.fromhex(raw)[:length]
    package = build_hy4_vision_from_source(
        source,
        dtype="f32",
        source_path=path,
        source_filename=path.name,
    )
    package.save(tmp_path)
    restored = ModelPackage.load(tmp_path)
    manifest = json.loads((tmp_path / "gguf-packed.json").read_text())
    assert (tmp_path / manifest["models"][0]["file"]).exists()
    model_path = tmp_path / "restored-vision.onnx"
    ir.save(restored["vision_encoder"], model_path)
    onnx.checker.check_model(str(model_path), full_check=True)
    evaluator = ReferenceEvaluator(str(model_path))
    rng = np.random.default_rng(42)
    # Non-square, multiple media, video frames, and interpolation above/below
    # the learned grid edge, all using the same dynamically shaped graph.
    for grids in ([[1, 2, 4]], [[2, 4, 6], [1, 6, 2]], [[1, 4, 4]]):
        grid = np.array(grids, dtype=np.int64)
        pixels = rng.normal(size=(int(np.prod(grid, axis=1).sum()), 12)).astype(np.float32)
        with torch.no_grad():
            expected = reference(torch.from_numpy(pixels), torch.from_numpy(grid))
        outputs = evaluator.run(None, {"pixel_values": pixels, "grid_thw": grid})
        for actual, wanted in zip(
            outputs,
            (expected.last_hidden_state.numpy(), expected.pooler_output.numpy()),
            strict=True,
        ):
            np.testing.assert_allclose(actual, wanted, atol=2e-6, rtol=2e-5)
        # Changing a later frame/media cannot affect preceding frame states.
        changed = pixels.copy()
        first_frame = grids[0][1] * grids[0][2]
        changed[first_frame:] += 17
        isolated = evaluator.run(None, {"pixel_values": changed, "grid_thw": grid})
        np.testing.assert_array_equal(
            outputs[0][:, :first_frame], isolated[0][:, :first_frame]
        )
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before
    assert "vision_encoder" in restored
    assert restored["vision_encoder"].metadata_props["mobius.hy4.vision_output_width"] == "12"
    # Every checkpoint tensor remains an ExternalTensor at its original range.
    external = [
        value.const_value
        for value in restored["vision_encoder"].graph.initializers.values()
        if isinstance(value.const_value, ir.ExternalTensor)
    ]
    assert len(external) == len(source.tensor_names)
    actual_ranges = {(value.offset, value.length) for value in external}
    expected_ranges = {source.tensor_storage_range(name)[:2] for name in source.tensor_names}
    assert actual_ranges == expected_ranges


@pytest.mark.parametrize("defect", ["missing", "extra", "shape", "codec", "projector"])
def test_native_closure_rejected_before_binding(tmp_path, defect):
    from types import SimpleNamespace

    reference = _reference()
    path = tmp_path / "mmproj.gguf"
    _write(path, reference)
    real = _stable_source(path)
    shapes = {name: real.get_tensor_shape(name) for name in real.tensor_names}
    md = dict(real.metadata)
    if defect == "missing":
        shapes.pop(next(iter(shapes)))
    elif defect == "extra":
        shapes["unused"] = (8,)
    elif defect == "shape":
        shapes[next(iter(shapes))] = (1,)
    elif defect == "projector":
        md["clip.projector_type"] = "hy_v3"
    source = SimpleNamespace(
        architecture="clip",
        metadata=md,
        is_little_endian=True,
        tensor_names=tuple(shapes),
        get_tensor_shape=shapes.__getitem__,
        tensor_storage_range=lambda name: (0, 4, "Q8_0" if defect == "codec" else "F32"),
    )
    with pytest.raises(ValueError, match=r"closure|dtype|Not a final"):
        build_hy4_vision_from_source(source, source_path=path, source_filename=path.name)


def test_bf16_graph_keeps_fp32_norms_and_position(tmp_path):
    reference = _reference()
    path = tmp_path / "mmproj.gguf"
    _write(path, reference, mixed=True)
    source = _stable_source(path)
    package = build_hy4_vision_from_source(
        source,
        dtype="bf16",
        source_path=path,
        source_filename=path.name,
    )
    model = package["vision_encoder"]
    assert all(value.dtype == ir.DataType.BFLOAT16 for value in model.graph.outputs)
    assert model.graph.inputs[0].dtype == ir.DataType.FLOAT
    assert any(
        node.op_type == "LayerNormalization" and node.inputs[0].dtype == ir.DataType.FLOAT
        for node in model.graph
    )
    expected = Hy4VisionModel(hy4_vision_config(source))
    assert len(list(expected.named_parameters())) == len(source.tensor_names)
    assert hy4_vision_weight_name("mm.0.weight", "clip") == "proj_conv.weight"


@pytest.mark.parametrize("kind", ["image", "video"])
def test_official_processor_flat_chw_row_major_contract(kind):
    from mobius.integrations.gguf._hy_v4_test import _require_reference_revision

    _require_reference_revision()
    pytest.importorskip("torchvision")
    from transformers.models.hy_v4_vl.image_processing_hy_v4_vl import HYV4VLImageProcessor
    from transformers.models.hy_v4_vl.video_processing_hy_v4_vl import HYV4VLVideoProcessor

    # Exact official processor_config.json settings at
    # tencent/Hy4@d5189e504c89ca3bcf58a2d1b58e5a9f2ecdbe3d, except disabling
    # resize here to isolate normalization and patch ordering without PIL drift.
    processor_class = HYV4VLImageProcessor if kind == "image" else HYV4VLVideoProcessor
    processor = processor_class(
        image_mean=[0.5] * 3,
        image_std=[0.5] * 3,
        patch_size=16,
        merge_size=2,
        temporal_patch_size=1,
        **({"min_pixels": 4096, "max_pixels": 4194304} if kind == "image" else {}),
    )
    pixels = (torch.arange(3 * 64 * 96).reshape(3, 64, 96) % 251).to(torch.uint8)
    samples = [pixels, pixels.flip(-1)]
    if kind == "image":
        batch = processor(images=samples, do_resize=False, return_tensors="pt")
        actual = batch.pixel_values
        torch.testing.assert_close(batch.image_grid_thw, torch.tensor([[1, 4, 6], [1, 4, 6]]))
    else:
        batch = processor(
            videos=[torch.stack(samples), pixels[None]],
            do_resize=False,
            do_sample_frames=False,
            return_tensors="pt",
        )
        actual = batch.pixel_values_videos
        samples.append(pixels)
        torch.testing.assert_close(batch.video_grid_thw, torch.tensor([[2, 4, 6], [1, 4, 6]]))
    assert actual.dtype == torch.float32
    pixels = torch.stack(samples)
    expected = ((pixels.float() / 255 - 0.5) / 0.5).reshape(-1, 3, 4, 16, 6, 16)
    expected = expected.permute(0, 2, 4, 1, 3, 5).reshape(-1, 768)
    torch.testing.assert_close(actual, expected, atol=2e-7, rtol=2e-6)


def test_bf16_reduced_reference_execution(tmp_path):
    import ml_dtypes
    from onnx.reference import ReferenceEvaluator
    from onnx.reference.op_run import OpRun

    class MatMul(OpRun):
        def _run(self, a, b):
            # NumPy BF16 matmul silently promotes to FLOAT. Use explicit Torch
            # kernels only in this test oracle, rounding each ONNX op to BF16.
            if a.dtype == ml_dtypes.bfloat16:
                left = torch.from_numpy(a.astype(np.float32)).to(torch.bfloat16)
                right = torch.from_numpy(b.astype(np.float32)).to(torch.bfloat16)
                return ((left @ right).float().numpy().astype(ml_dtypes.bfloat16),)
            return (a @ b,)

    class Gelu(OpRun):
        def _run(self, x, approximate=None):
            tensor = torch.from_numpy(x.astype(np.float32)).to(torch.bfloat16)
            return (
                torch.nn.functional.gelu(tensor, approximate=approximate or "none")
                .float()
                .numpy()
                .astype(ml_dtypes.bfloat16),
            )

    reference = _reference().to(torch.bfloat16)
    # FP32 position interpolation and LayerNorm affine/accumulation contract.
    reference.embeddings.position_embedding.float()
    for layer in reference.layers:
        layer.layer_norm1.float()
        layer.layer_norm2.float()
    path = tmp_path / "mmproj.gguf"
    # Write checkpoint values as F32 except the publisher's BF16 linear banks.
    # Keeping those original types is independent from graph compute dtype.
    native = _native(reference)
    reference.float()
    with torch.no_grad():
        for name, value in _native(reference).items():
            value.copy_(native[name].float())
    _write(path, reference, mixed=True)
    package = build_hy4_vision_from_source(
        _stable_source(path),
        dtype="bf16",
        source_path=path,
        source_filename=path.name,
    )
    package.save(tmp_path)
    manifest = json.loads((tmp_path / "gguf-packed.json").read_text())
    model_path = tmp_path / manifest["models"][0]["file"]
    onnx.checker.check_model(str(model_path), full_check=True)
    evaluator = ReferenceEvaluator(str(model_path), new_ops=[MatMul, Gelu])
    reference.to(torch.bfloat16)
    reference.embeddings.position_embedding.float()
    for layer in reference.layers:
        layer.layer_norm1.float()
        layer.layer_norm2.float()
    rng = np.random.default_rng(59)
    grid = np.array([[2, 2, 4], [1, 4, 2]], dtype=np.int64)
    pixels = rng.normal(size=(24, 12)).astype(np.float32)
    with torch.no_grad():
        expected = reference(torch.from_numpy(pixels), torch.from_numpy(grid))
    actual = evaluator.run(None, {"pixel_values": pixels, "grid_thw": grid})
    for result, wanted in zip(
        actual,
        (expected.last_hidden_state, expected.pooler_output),
        strict=True,
    ):
        assert result.dtype == ml_dtypes.bfloat16
        np.testing.assert_allclose(
            result.astype(np.float32),
            wanted.float().numpy(),
            atol=1e-2,
            rtol=1e-2,
        )


def test_public_vision_without_draft_keeps_both_original_sources(tmp_path):
    from onnx.reference import ReferenceEvaluator

    from mobius import build_from_gguf
    from mobius.integrations.gguf._hy_v4_test import _bf16_reference_ops
    from mobius.integrations.gguf._hy_v4_test import _reference as text_reference
    from mobius.integrations.gguf._hy_v4_test import _write as write_text

    text = text_reference()
    text_path = tmp_path / "text.gguf"
    write_text(text_path, text)
    _stable_source(text_path)
    vision = _reference()
    vision.config.out_hidden_size = text.config.hidden_size
    vision = type(vision)(vision.config).eval()
    companion = tmp_path / "vision.gguf"
    _write(companion, vision)
    _stable_source(companion)
    package = build_from_gguf(
        text_path, mmproj=companion, image_token_id=40, execution_provider="onnx-standard"
    )
    package.save(tmp_path)
    restored = ModelPackage.load(str(tmp_path))
    assert set(restored) == {"model", "vision_encoder", "embedding"}
    assert len(restored.gguf_packed_sources) == 2
    manifest = json.loads((tmp_path / "gguf-packed.json").read_text())
    path = tmp_path / next(
        item["file"] for item in manifest["models"] if item["component"] == "embedding"
    )
    runner = ReferenceEvaluator(str(path), new_ops=_bf16_reference_ops())
    import ml_dtypes

    empty = np.zeros((1, 0, text.config.hidden_size), dtype=ml_dtypes.bfloat16)
    result = runner.run(
        None,
        {"input_ids": np.array([[1], [2]]), "image_features": empty, "video_features": empty},
    )[0]
    np.testing.assert_array_equal(
        result.astype(np.float32),
        text.model.embed_tokens.weight.detach()
        .float()
        .numpy()[[1, 2]][:, None]
        .astype(ml_dtypes.bfloat16)
        .astype(np.float32),
    )
