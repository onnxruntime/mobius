# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
from unittest import mock

import numpy as np
import onnx
import onnx_ir as ir
import pytest
from onnx.reference import ReferenceEvaluator
from safetensors.numpy import save_file

from mobius import ModelPackage
from mobius._flags import override_flags
from mobius.integrations._original_safetensors import attach_original_safetensors
from mobius.tasks._base import _make_graph, _make_model

# Original first MXFP4 w1 block and E8M0 scale of official K3.1 layer 1/expert 0,
# revision 80aff651e9b2d2f5b9f70f92a0a7a77054418e16, shard 2,
# absolute offsets 1,268,562,960 and 1,274,067,984 respectively.
_BLOCK = bytes.fromhex("16b8be1285ab9ba1bc081ba1c5899988")


def _package(root, dtype=ir.DataType.FLOAT, *, source_name="source.safetensors"):
    source = root / source_name
    save_file(
        {
            "packed": np.frombuffer(_BLOCK, np.uint8).reshape(1, 16),
            "scale": np.asarray([[121]], np.uint8),
        },
        source,
    )
    with source.open("rb") as stream:
        size = struct.unpack("<Q", stream.read(8))[0]
        header = json.loads(stream.read(size))
    with override_flags(experimental_opset29=True):
        graph, builder = _make_graph()
        values = []
        for key, logical_dtype, shape in (
            ("packed", ir.DataType.FLOAT4E2M1, [1, 32]),
            ("scale", ir.DataType.FLOAT8E8M0, [1, 1]),
        ):
            start, end = header[key]["data_offsets"]
            tensor = ir.ExternalTensor(
                source.name,
                8 + size + start,
                end - start,
                logical_dtype,
                shape=ir.Shape(shape),
                name=key,
                base_dir=root,
            )
            value = ir.Value(
                name=key,
                type=ir.TensorType(logical_dtype),
                shape=ir.Shape(shape),
                const_value=tensor,
            )
            graph.initializers[key] = value
            values.append(value)
        builder.add_output(
            builder.op.DequantizeLinear(*values, axis=1, block_size=32, output_dtype=dtype),
            "decoded",
        )
        package = ModelPackage({"model": _make_model(graph)})
    attach_original_safetensors(package, [source])
    return package, source


@pytest.mark.parametrize("dtype", [ir.DataType.FLOAT, ir.DataType.BFLOAT16])
def test_real_mxfp4_nibbles_scales_and_roundtrip(tmp_path, dtype):
    package, source = _package(tmp_path, dtype)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    package.save(tmp_path)
    restored = ModelPackage.load(tmp_path)
    model = restored["model"]
    manifest = json.loads((tmp_path / "original-safetensors.json").read_text())
    model_path = tmp_path / manifest["models"]["model"]
    onnx.checker.check_model(str(model_path), full_check=True)
    onnx.shape_inference.infer_shapes(ir.serde.serialize_model(model), strict_mode=True)
    actual = ReferenceEvaluator(str(model_path)).run(None, {})[0]
    packed = np.frombuffer(_BLOCK, np.uint8)
    codes = np.stack((packed & 15, packed >> 4), axis=-1).reshape(1, 32)
    magnitude = np.asarray([0, 0.5, 1, 1.5, 2, 3, 4, 6], np.float32)
    expected = magnitude[codes & 7] * np.where(codes & 8, -1, 1) * 2.0 ** (121 - 127)
    np.testing.assert_array_equal(actual.astype(np.float32), expected.astype(np.float32))
    assert hashlib.sha256(source.read_bytes()).hexdigest() == digest
    for name in ("packed", "scale"):
        tensor = model.graph.initializers[name].const_value
        assert isinstance(tensor, ir.ExternalTensor)
        assert tensor.location == source.name
    restored.save(tmp_path)


@pytest.mark.parametrize("mutation", ["changed", "truncated", "binding", "graph", "missing"])
def test_changed_sources_or_bindings_fail_closed(tmp_path, mutation):
    package, source = _package(tmp_path)
    package.save(tmp_path)
    for value in package["model"].graph.initializers.values():
        if isinstance(value.const_value, ir.ExternalTensor):
            value.const_value.release()
    if mutation == "changed":
        with source.open("r+b") as stream:
            stream.seek(-1, os.SEEK_END)
            stream.write(b"\x78")
    elif mutation == "truncated":
        with source.open("r+b") as stream:
            stream.truncate(source.stat().st_size - 1)
    elif mutation == "binding":
        value = package["model"].graph.initializers["packed"]
        tensor = value.const_value
        value.const_value = ir.ExternalTensor(
            tensor.location,
            tensor.offset + 1,
            tensor.length,
            tensor.dtype,
            shape=tensor.shape,
            name=tensor.name,
            base_dir=tensor.base_dir,
        )
        with pytest.raises(ValueError, match="bindings changed"):
            package.save(tmp_path)
        return
    elif mutation == "missing":
        source.unlink()
    else:
        manifest = json.loads((tmp_path / "original-safetensors.json").read_text())
        graph = tmp_path / manifest["models"]["model"]
        graph.write_bytes(graph.read_bytes() + b"\x00")
    with pytest.raises(ValueError, match=r"changed|missing"):
        ModelPackage.load(tmp_path)


def test_relocation_and_interrupted_publication_preserve_committed_generation(tmp_path):
    package, _ = _package(tmp_path)
    package.save(tmp_path)
    manifest = (tmp_path / "original-safetensors.json").read_bytes()
    with pytest.raises(ValueError, match="beside"):
        package.save(tmp_path / "other")
    original_replace = os.replace

    def interrupt(source, destination):
        if str(destination).endswith("original-safetensors.json"):
            raise OSError("publication interrupted")
        original_replace(source, destination)

    with (
        mock.patch(
            "mobius.integrations._original_safetensors.os.replace", side_effect=interrupt
        ),
        pytest.raises(OSError, match="interrupted"),
    ):
        package.save(tmp_path)
    assert (tmp_path / "original-safetensors.json").read_bytes() == manifest
    assert set(ModelPackage.load(tmp_path)) == {"model"}


def test_complete_package_relocation_resolves_original_relative_ranges(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    package, _ = _package(source)
    package.save(source)
    destination = tmp_path / "relocated"
    shutil.copytree(source, destination)
    restored = ModelPackage.load(destination)
    restored.save(destination)
    manifest = json.loads((destination / "original-safetensors.json").read_text())
    actual = ReferenceEvaluator(str(destination / manifest["models"]["model"])).run(None, {})[
        0
    ]
    assert actual.shape == (1, 32)


@pytest.mark.parametrize(
    "name",
    [
        "original-safetensors.json",
        ".original-safetensors.lock",
        "ORIGINAL-SAFETENSORS.JSON",
        ".ORIGINAL-SAFETENSORS.LOCK",
    ],
)
def test_reserved_source_names_are_rejected_without_writes(tmp_path, name):
    with pytest.raises(ValueError, match="Reserved"):
        _package(tmp_path, source_name=name)
    original = (tmp_path / name).read_bytes()
    assert {path.name for path in tmp_path.iterdir()} == {name}
    assert (tmp_path / name).read_bytes() == original


def test_unloaded_initializer_rejected_before_publication(tmp_path):
    package, source = _package(tmp_path)
    original = source.read_bytes()
    package["model"].graph.initializers["unloaded"] = ir.Value(
        name="unloaded", type=ir.TensorType(ir.DataType.FLOAT), shape=ir.Shape([1])
    )
    with pytest.raises(ValueError, match="unloaded"):
        package.save(tmp_path)
    assert source.read_bytes() == original
    assert {path.name for path in tmp_path.iterdir()} == {source.name}


def test_restored_sealed_sources_protect_parent_mtp_save(tmp_path):
    from mobius._model_package_test import _make_simple_model

    sidecar = tmp_path / ".mobius-mtp"
    sidecar.mkdir()
    package, source = _package(sidecar, source_name="model.safetensors")
    package.save(sidecar)
    restored = ModelPackage.load(sidecar)
    before = {path.name: path.read_bytes() for path in sidecar.iterdir() if path.is_file()}
    parent = ModelPackage({"model": _make_simple_model("target")})
    parent.mtp_head = restored
    with pytest.raises(ValueError, match="source checkpoint directory"):
        parent.save(tmp_path, external_data="safetensors")
    assert source.read_bytes() == before[source.name]
    assert {
        path.name: path.read_bytes() for path in sidecar.iterdir() if path.is_file()
    } == before
    assert not (tmp_path / "model.onnx").exists()


def test_restored_partial_report_can_save_beside_sealed_sources(tmp_path):
    from mobius._export_report import ComponentExportDisposition, ComponentExportReport

    package, source = _package(tmp_path)
    original = source.read_bytes()
    package.export_report = ComponentExportReport(
        export_status="partial",
        runtime_validation_status="unvalidated",
        end_to_end_runnable=False,
        components=(
            ComponentExportDisposition(
                name="vision",
                route="native",
                requested=True,
                discovered=True,
                support="deferred",
                output="omitted",
                runtime_validation_status="unvalidated",
                blocker_category="runtime",
                reason="Not runtime qualified",
                impact="No vision runtime claim",
                remediation="Qualify independently",
            ),
        ),
    )
    package.save(tmp_path)
    restored = ModelPackage.load(tmp_path)
    assert restored.export_report == package.export_report
    restored.save(tmp_path)
    assert ModelPackage.load(tmp_path).export_report == package.export_report
    assert source.read_bytes() == original
