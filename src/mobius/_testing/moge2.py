# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Pinned independent MoGe-2 continuous-output golden generation and replay."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path

import numpy as np

from mobius.integrations._moge2 import (
    MOGE2_MODEL_ID,
    MOGE2_OUTPUTS,
    MOGE2_REFERENCE_REVISION,
    MOGE2_REVISION,
    postprocess_moge2,
)

_TESTDATA = Path(__file__).resolve().parents[3] / "testdata"
_UTILS3D_REVISION = "62f09d58509485564e24d5d9f6aac9ee9ebc0c37"
_REFERENCE_SOURCES = {
    "moge": {
        "revision": MOGE2_REFERENCE_REVISION,
        "url": f"https://github.com/microsoft/MoGe/archive/{MOGE2_REFERENCE_REVISION}.zip",
    },
    "utils3d_moge": {
        "revision": _UTILS3D_REVISION,
        "url": f"https://github.com/EasternJournalist/utils3d-moge/archive/{_UTILS3D_REVISION}.zip",
    },
}


def _reference_sources() -> dict[str, dict[str, str]]:
    for name, source in _REFERENCE_SOURCES.items():
        provenance = json.loads(
            importlib.metadata.distribution(name).read_text("direct_url.json") or "{}"
        )
        if provenance.get("url") != source["url"]:
            raise RuntimeError(
                f"MoGe-2 reference package {name} has origin {provenance.get('url')!r}; "
                f"install the pinned source archive {source['url']} from docs/moge2.md."
            )
    return _REFERENCE_SOURCES


def _images(case) -> np.ndarray:
    from PIL import Image

    return np.stack(
        [
            np.asarray(
                Image.open(_TESTDATA / name).convert("RGB").resize((224, 224)),
                dtype=np.float32,
            ).transpose(2, 0, 1)
            / np.float32(255)
            for name in case.images
        ]
    )


def generate_moge2_golden(case, json_path: Path, device: str) -> None:
    """Run unmodified, independently installed upstream code, never Mobius."""
    sources = _reference_sources()
    import torch
    from moge.model.v2 import MoGeModel

    if (case.model_id, case.revision) != (MOGE2_MODEL_ID, MOGE2_REVISION):
        raise ValueError("MoGe-2 reference generation requires the pinned checkpoint.")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA reference requested, but torch.cuda.is_available() is false.")
    model = MoGeModel.from_pretrained(case.model_id, revision=case.revision).to(device).eval()
    pixels = _images(case)
    tensor = torch.from_numpy(pixels).to(device)
    arrays = {"pixel_values": pixels}
    with torch.inference_mode():
        raw = model(tensor, num_tokens=1200)
        semantic = model.infer(tensor, num_tokens=1200, use_fp16=False)
        known_fov = model.infer(tensor, num_tokens=1200, use_fp16=False, fov_x=60)
    for prefix, outputs in (("raw", raw), ("semantic", semantic), ("fov60", known_fov)):
        arrays.update(
            {f"{prefix}_{name}": value.cpu().numpy() for name, value in outputs.items()}
        )
    if not all(arrays["semantic_mask"][row].any() for row in range(len(pixels))):
        raise AssertionError("Each MoGe-2 fixture image must have valid geometry pixels.")
    json_path.parent.mkdir(parents=True, exist_ok=True)
    array_path = json_path.with_suffix(".npz")
    np.savez_compressed(array_path, **arrays)
    metadata = {
        "format": "moge2-continuous-v1",
        "model_id": case.model_id,
        "revision": case.revision,
        "reference_revision": MOGE2_REFERENCE_REVISION,
        "reference_sources": sources,
        "reference_device": device,
        "reference_versions": {
            name: importlib.metadata.version(name)
            for name in ("torch", "torchvision", "numpy", "scipy", "moge", "utils3d_moge")
        },
        "weights_dtype": "float32",
        "weights_license": "CC-BY-NC-SA-4.0",
        "images": case.images,
        "image_sha256": [
            hashlib.sha256((_TESTDATA / name).read_bytes()).hexdigest() for name in case.images
        ],
        "num_tokens": 1200,
        "arrays_sha256": hashlib.sha256(array_path.read_bytes()).hexdigest(),
        "arrays": {
            name: {"shape": list(value.shape), "dtype": str(value.dtype)}
            for name, value in arrays.items()
        },
    }
    json_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def run_moge2_golden(case, json_path: Path, tmp_path: Path, *, semantic: bool) -> None:
    """Compare every raw element or the complete reconstructed task outputs."""
    import onnxruntime as ort

    from mobius import ModelPackage, build

    metadata = json.loads(json_path.read_text(encoding="utf-8"))
    assert metadata["model_id"] == case.model_id == MOGE2_MODEL_ID
    assert metadata["revision"] == case.revision == MOGE2_REVISION
    assert metadata["reference_revision"] == MOGE2_REFERENCE_REVISION
    assert metadata["reference_sources"] == _REFERENCE_SOURCES
    assert metadata["image_sha256"] == [
        hashlib.sha256((_TESTDATA / name).read_bytes()).hexdigest() for name in case.images
    ]
    array_path = json_path.with_suffix(".npz")
    assert hashlib.sha256(array_path.read_bytes()).hexdigest() == metadata["arrays_sha256"]
    device = os.environ.get("MOBIUS_TEST_DEVICE", "cpu").strip().lower()
    provider = os.environ.get("MOBIUS_TEST_EP", "") or (
        "CUDAExecutionProvider" if device.startswith("cuda") else "CPUExecutionProvider"
    )
    build_ep = os.environ.get("MOBIUS_TEST_BUILD_EP", "default").strip().lower()
    if build_ep == "cuda" and device != "cuda":
        raise ValueError(
            "MOBIUS_TEST_BUILD_EP=cuda requires MOBIUS_TEST_DEVICE=cuda; "
            "select a CUDA runtime as well or build a portable default graph."
        )
    if provider not in ort.get_available_providers():
        raise RuntimeError(
            f"MoGe-2 requires the requested {provider}, but available providers are "
            f"{ort.get_available_providers()}; install the matching runtime on a GPU host."
        )
    package = build(
        case.model_id,
        revision=case.revision,
        dtype="f32",
        execution_provider=build_ep,
    )
    directory = tmp_path / "moge2"
    package.save(str(directory))
    restored = ModelPackage.load(str(directory))
    assert restored["model"].metadata_props["mobius.source_revision"] == case.revision
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(
        str(directory / "model.onnx"), sess_options=options, providers=[provider]
    )
    assert session.get_providers()[0] == provider
    with np.load(array_path, allow_pickle=False) as expected:
        pixels = _images(case)
        np.testing.assert_array_equal(pixels, expected["pixel_values"])
        values = session.run(list(MOGE2_OUTPUTS), {"pixel_values": pixels})
        actual = dict(zip(MOGE2_OUTPUTS, values, strict=True))
        if not semantic:
            for name, value in actual.items():
                np.testing.assert_allclose(
                    value, expected[f"raw_{name}"], rtol=2e-4, atol=2e-4, strict=True
                )
            return
        for prefix, fov in (("semantic", None), ("fov60", 60)):
            result = postprocess_moge2(actual, fov_x=fov)
            for name, value in result.items():
                target = expected[f"{prefix}_{name}"]
                assert value.shape == target.shape
                if name == "mask":
                    np.testing.assert_array_equal(value, target)
                else:
                    np.testing.assert_allclose(value, target, rtol=5e-4, atol=5e-4)
            valid = result["mask"]
            assert all(valid[row].any() for row in range(len(pixels)))
            assert (result["depth"][valid] > 0).all()
            np.testing.assert_allclose(
                np.linalg.norm(result["normal"][valid], axis=-1), 1, atol=1e-5
            )
