# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

from __future__ import annotations

import numpy as np
import pytest

from mobius.integrations._moge2 import postprocess_moge2


def _plane_outputs(batch=2, height=65, width=97):
    x, y = np.meshgrid(
        (np.arange(width, dtype=np.float32) + 0.5) / width,
        (np.arange(height, dtype=np.float32) + 0.5) / height,
    )
    z = 2 + 0.2 * x + 0.3 * y
    points = np.stack(((x - 0.5) * z, (y - 0.5) * z * height / width, z - 0.4), axis=-1)
    normal = np.zeros_like(points)
    normal[..., 2] = 1
    return {
        "points": np.repeat(points[None], batch, axis=0),
        "normal": np.repeat(normal[None], batch, axis=0),
        "mask": np.ones((batch, height, width), dtype=np.float32),
        "metric_scale": np.arange(1, batch + 1, dtype=np.float32),
    }


@pytest.mark.parametrize("fov_x", [None, 2 * np.degrees(np.arctan(0.5))])
def test_camera_recovery_and_metric_scale(fov_x):
    raw = _plane_outputs()
    original = raw["points"].copy()
    result = postprocess_moge2(raw, fov_x=fov_x)
    np.testing.assert_array_equal(raw["points"], original)
    np.testing.assert_allclose(result["intrinsics"][:, 0, 0], 1, atol=1e-5)
    np.testing.assert_allclose(result["intrinsics"][:, 1, 1], 97 / 65, atol=1e-5)
    assert result["mask"].all()
    np.testing.assert_allclose(result["depth"][1], result["depth"][0] * 2)


def test_invalid_pixels_and_empty_mask_contract():
    raw = _plane_outputs()
    raw["mask"][0] = 0
    result = postprocess_moge2(raw)
    assert not result["mask"][0].any()
    assert np.isinf(result["depth"][0]).all()
    assert np.isinf(result["points"][0]).all()
    assert not result["normal"][0].any()
    unmasked = postprocess_moge2(raw, apply_mask=False)
    assert np.isfinite(unmasked["points"]).all()
    np.testing.assert_array_equal(unmasked["normal"], raw["normal"])


def test_unprojected_points_preserve_predicted_xy_and_apply_metric_scale():
    raw = _plane_outputs()
    result = postprocess_moge2(raw, force_projection=False)
    np.testing.assert_allclose(
        result["points"][..., :2],
        raw["points"][..., :2] * raw["metric_scale"][:, None, None, None],
    )
    np.testing.assert_array_equal(result["points"][..., 2], result["depth"])


@pytest.mark.parametrize("valid_samples", [0, 1])
@pytest.mark.parametrize("fov_x", [None, 60])
def test_sparse_mask_camera_fallback(valid_samples, fov_x):
    raw = _plane_outputs()
    raw["mask"][:] = 0
    raw["mask"][:, 0, 0] = valid_samples
    result = postprocess_moge2(raw, fov_x=fov_x, apply_mask=False)
    focal_x = (
        np.sqrt(1 + (97 / 65) ** 2) / (2 * 97 / 65)
        if fov_x is None
        else 1 / (2 * np.tan(np.radians(fov_x / 2)))
    )
    np.testing.assert_allclose(result["intrinsics"][:, 0, 0], focal_x)
    np.testing.assert_allclose(result["intrinsics"][:, 1, 1], focal_x * 97 / 65)
    np.testing.assert_array_equal(
        result["depth"], raw["points"][..., 2] * raw["metric_scale"][:, None, None]
    )
    np.testing.assert_allclose(
        result["points"][:, 0, 0, 0], (0.5 / 97 - 0.5) / focal_x * result["depth"][:, 0, 0]
    )


@pytest.mark.parametrize("fov", [0, 180, np.nan])
def test_reject_invalid_fov(fov):
    with pytest.raises(ValueError, match="between 0 and 180"):
        postprocess_moge2(_plane_outputs(), fov_x=fov)


def test_reject_inconsistent_raw_outputs():
    raw = _plane_outputs()
    raw["normal"] = raw["normal"][0]
    with pytest.raises(ValueError, match="shapes do not agree"):
        postprocess_moge2(raw)
    with pytest.raises(ValueError, match="missing outputs"):
        postprocess_moge2({})


def test_reject_nonfinite_raw_outputs():
    raw = _plane_outputs()
    raw["points"][0, 0, 0, 2] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        postprocess_moge2(raw)


@pytest.mark.parametrize(
    "kwargs,error",
    [
        ({"dtype": "bf16"}, "float32 tensors"),
        ({"dtype": "f16"}, "float32 tensors"),
        ({"task": "text-generation"}, "does not support"),
        ({"text_only": True}, "does not support"),
    ],
)
def test_public_build_rejects_unsupported_options_before_download(monkeypatch, kwargs, error):
    import huggingface_hub

    from mobius import build
    from mobius.integrations._moge2 import MOGE2_MODEL_ID

    def unexpected_download(*args, **kwargs):
        pytest.fail("Unsupported options must fail before checkpoint download.")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", unexpected_download)
    with pytest.raises(ValueError, match=error):
        build(MOGE2_MODEL_ID, **kwargs)
