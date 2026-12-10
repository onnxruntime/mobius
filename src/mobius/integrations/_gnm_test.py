# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

from __future__ import annotations

import hashlib

import numpy as np
import onnx_ir as ir
import pytest

from mobius import ModelPackage, build, build_from_module
from mobius.integrations._gnm import gnm_archive_path, read_gnm_config
from mobius.models.gnm import GNM_REVISION, GNMConfig, GNMHeadModel
from mobius.tasks import MeshGenerationTask


@pytest.fixture
def gnm_archive(tmp_path):
    config = GNMConfig(num_vertices=7, identity_dim=2, expression_dim=3)
    package = build_from_module(GNMHeadModel(config), config, MeshGenerationTask())
    arrays = {
        name: np.ones(tuple(value.shape), dtype=np.float32)
        for name, value in package["model"].graph.initializers.items()
        if value.const_value is None
    }
    arrays["joint_parent_indices"] = np.array([-1, 0, 1, 1], dtype=np.int32)
    arrays["version"] = np.array("3.0")
    arrays["variant"] = np.array("head")
    path = tmp_path / "gnm_head.npz"
    np.savez(path, **arrays)
    return path


def test_gnm_public_build_accepts_task_object(gnm_archive):
    package = build(str(gnm_archive), task=MeshGenerationTask())
    assert package["model"].graph.outputs[0].name == "vertices"
    assert all(
        value.const_value is not None for value in package["model"].graph.initializers.values()
    )


def test_gnm_bf16_native_weights_and_package_roundtrip(gnm_archive, tmp_path):
    import onnx
    import torch

    with np.load(gnm_archive, allow_pickle=False) as archive:
        arrays = dict(archive)
    original = np.linspace(-0.2, 0.3, 42, dtype=np.float32).reshape(2, 7, 3)
    arrays["vertex_identity_basis"] = original
    np.savez(gnm_archive, **arrays)
    package = build(str(gnm_archive), dtype="bf16", task=MeshGenerationTask())
    directory = tmp_path / "package"
    package.save(directory, max_workers=1)
    restored = ModelPackage.load(directory)
    restored.save(tmp_path / "restored", max_workers=1)
    onnx.checker.check_model(str(tmp_path / "restored" / "model.onnx"), full_check=True)
    graph = restored["model"].graph
    assert all(v.dtype == ir.DataType.BFLOAT16 for v in [*graph.inputs, *graph.outputs])
    assert not any(node.op_type == "Einsum" for node in graph)
    assert any(node.op_type == "MatMul" for node in graph)
    for node in graph:
        for value in node.outputs:
            if value.dtype is not None and value.dtype.is_floating_point():
                assert value.dtype == ir.DataType.BFLOAT16
    assert {
        value.dtype for value in graph.initializers.values() if value.dtype.is_floating_point()
    } == {ir.DataType.BFLOAT16}
    loaded = graph.initializers["vertex_identity_basis"].const_value.numpy()
    np.testing.assert_array_equal(
        loaded.astype(np.float32), torch.from_numpy(original).bfloat16().float().numpy()
    )
    assert not np.array_equal(loaded.astype(np.float32), original)


@pytest.mark.parametrize(
    "dtype,expected", [("f32", ir.DataType.FLOAT), ("bf16", ir.DataType.BFLOAT16)]
)
def test_gnm_cli_bypasses_mutable_pipeline_discovery(
    gnm_archive, tmp_path, monkeypatch, dtype, expected
):
    from mobius.__main__ import main

    calls = []

    def download(model_id, filename, *, revision):
        calls.append((model_id, filename, revision))
        return str(gnm_archive)

    def discover(*args, **kwargs):
        pytest.fail("Native GNM must not probe a mutable Diffusers pipeline index")

    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
    monkeypatch.setattr(
        "mobius.integrations._gnm.GNM_SHA256",
        hashlib.sha256(gnm_archive.read_bytes()).hexdigest(),
    )
    monkeypatch.setattr(
        "mobius.integrations.diffusers._builder._load_diffusers_pipeline_index", discover
    )
    directory = tmp_path / "cli-output"
    main(
        [
            "build",
            "--model",
            "google/gnm-v3",
            "--dtype",
            dtype,
            "--output",
            str(directory),
            "--max-workers",
            "1",
        ]
    )
    assert calls == [("google/gnm-v3", "v3_0/gnm_head.npz", GNM_REVISION)]
    restored = ModelPackage.load(directory)
    assert all(v.dtype == expected for v in restored["model"].graph.inputs)


def test_gnm_native_revision_and_checksum_are_enforced(gnm_archive, monkeypatch):
    calls = []

    def download(model_id, filename, *, revision):
        calls.append((model_id, filename, revision))
        return str(gnm_archive)

    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
    monkeypatch.setattr(
        "mobius.integrations._gnm.GNM_SHA256",
        hashlib.sha256(gnm_archive.read_bytes()).hexdigest(),
    )
    assert gnm_archive_path("google/gnm-v3") == gnm_archive
    assert calls == [("google/gnm-v3", "v3_0/gnm_head.npz", GNM_REVISION)]
    with pytest.raises(ValueError, match="immutable release SHA"):
        gnm_archive_path("google/gnm-v3", "main")
    assert len(calls) == 1
    monkeypatch.setattr("mobius.integrations._gnm.GNM_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="SHA-256 differs"):
        gnm_archive_path("google/gnm-v3")


def test_gnm_native_config_reports_missing_arrays():
    with pytest.raises(ValueError, match="lacks required arrays"):
        read_gnm_config({})


@pytest.mark.parametrize(
    "kwargs",
    [
        {"dtype": "f16"},
        {"text_only": True},
        {"task": "text-generation"},
        {"fp8_kv_cache": True},
    ],
)
def test_gnm_public_build_rejects_unsupported_options_before_download(monkeypatch, kwargs):
    def download(*args, **kwargs):
        pytest.fail("Unsupported GNM options must fail before network I/O")

    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
    with pytest.raises(
        ValueError, match=r"supports float32 and bfloat16|unsupported build options"
    ):
        build("google/gnm-v3", **kwargs)
