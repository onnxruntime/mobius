# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Native MoGe-2 checkpoint loading and camera-space geometry reconstruction.

The ONNX graph predicts affine points, normals, validity probabilities and metric
scale. Camera recovery is the same host-side least-squares problem used by
``moge.model.v2.MoGeModel.infer``; it is not part of the neural network.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping

import numpy as np
import onnx_ir as ir

from mobius._model_package import ModelPackage

logger = logging.getLogger(__name__)

MOGE2_MODEL_ID = "microsoft/moge-2-vits-normal"
MOGE2_REVISION = "3e105a1bb4e1b8e432f7533703854b9397fd8905"
MOGE2_REFERENCE_REVISION = "7ff472ddecc2f05fa2efc5396337b3e0de5f7247"
MOGE2_OUTPUTS = ("points", "normal", "mask", "metric_scale")


def build_moge2(
    model_id: str,
    *,
    revision: str | None,
    dtype: str | ir.DataType | None,
    execution_provider: str,
    load_weights: bool,
) -> ModelPackage:
    """Build the pinned native checkpoint without importing upstream model code."""
    import torch
    from huggingface_hub import hf_hub_download

    from mobius._builder import build_from_module, resolve_dtype
    from mobius.models.moge2 import MoGe2Config, MoGe2Model
    from mobius.tasks._moge2 import MoGe2Task

    resolved_dtype = resolve_dtype(dtype) or ir.DataType.FLOAT
    if resolved_dtype != ir.DataType.FLOAT:
        raise ValueError(
            "MoGe-2 currently supports dtype='f32' only; the original checkpoint "
            "contains float32 tensors. Use --dtype f32."
        )
    revision = revision or MOGE2_REVISION
    logger.warning(
        "MoGe-2 weights use CC-BY-NC-SA-4.0, not the source-code MIT license. "
        "Review the pinned model card's attribution, non-commercial, share-alike "
        "and upstream dataset restrictions before using or distributing an export."
    )
    # Native MoGe stores its architecture inside model.pt, not config.json.
    path = hf_hub_download(model_id, filename="model.pt", revision=revision)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or not {"model", "model_config"} <= checkpoint.keys():
        raise ValueError(
            f"MoGe-2 checkpoint {model_id}@{revision} has no model/model_config mapping; "
            f"use {MOGE2_MODEL_ID}@{MOGE2_REVISION}."
        )
    state_dict = checkpoint["model"]
    if not isinstance(state_dict, dict) or any(
        not isinstance(value, torch.Tensor) or value.dtype != torch.float32
        for value in state_dict.values()
    ):
        raise ValueError(
            f"MoGe-2 checkpoint {model_id}@{revision} is not a float32 tensor mapping; "
            "use the original pinned float32 model.pt, not a converted checkpoint."
        )
    config = MoGe2Config.from_native(checkpoint["model_config"])
    module = MoGe2Model(config)
    package = build_from_module(
        module, config, task=MoGe2Task(), execution_provider=execution_provider
    )
    if load_weights:
        package.apply_weights(module.preprocess_weights(state_dict))
    for model in package.values():
        model.metadata_props.update(
            {
                "mobius.source_model": model_id,
                "mobius.source_revision": revision,
                "mobius.weights_license": "CC-BY-NC-SA-4.0",
                "mobius.moge2.postprocessing": "camera-recovery-v1",
            }
        )
    return package


def postprocess_moge2(
    outputs: Mapping[str, np.ndarray],
    *,
    fov_x: float | None = None,
    force_projection: bool = True,
    apply_mask: bool = True,
) -> dict[str, np.ndarray]:
    """Recover metric geometry from batched ONNX outputs.

    Inputs are the graph's four named outputs. The result contains camera-space
    ``points`` (B,H,W,3), ``depth``/``mask`` (B,H,W), normalized ``intrinsics``
    (B,3,3), and unit ``normal`` (B,H,W,3). As in upstream inference, invalid
    points/depth become infinity and invalid normals become zero when masked.
    ``fov_x``, when supplied, is a horizontal field of view in degrees.
    """
    try:
        from scipy.optimize import least_squares
    except ModuleNotFoundError as error:
        raise ModuleNotFoundError(
            "MoGe-2 geometry recovery requires SciPy; install mobius-onnx[moge] "
            "in the environment running postprocess_moge2."
        ) from error

    missing = set(MOGE2_OUTPUTS) - outputs.keys()
    if missing:
        raise ValueError(
            f"MoGe-2 geometry reconstruction is missing outputs {sorted(missing)}; "
            "pass all four named outputs from the exported model."
        )
    points = np.array(outputs["points"], dtype=np.float32, copy=True)
    normal = np.array(outputs["normal"], dtype=np.float32, copy=True)
    probability = np.asarray(outputs["mask"])
    scale = np.asarray(outputs["metric_scale"], dtype=np.float32)
    if points.ndim != 4 or points.shape[-1] != 3:
        raise ValueError(
            f"MoGe-2 points must have shape (batch,height,width,3), got {points.shape}; "
            "retain the batch dimension when running the ONNX graph."
        )
    batch, height, width, _ = points.shape
    if (
        min(batch, height, width) <= 0
        or normal.shape != points.shape
        or probability.shape != points.shape[:-1]
        or scale.shape != (batch,)
    ):
        raise ValueError(
            "MoGe-2 geometry output shapes do not agree: "
            f"points={points.shape}, normal={normal.shape}, mask={probability.shape}, "
            f"metric_scale={scale.shape}. Use outputs from the same inference call."
        )
    if not all(np.isfinite(value).all() for value in (points, normal, probability, scale)):
        raise ValueError(
            "MoGe-2 raw outputs contain non-finite values; check input pixels, "
            "checkpoint binding and inference dtype before reconstructing geometry."
        )
    if fov_x is not None and not 0 < fov_x < 180:
        raise ValueError("MoGe-2 fov_x must be between 0 and 180 degrees.")

    mask = probability > 0.5
    aspect = width / height
    diagonal = math.sqrt(1 + aspect * aspect)
    span_x, span_y = aspect / diagonal, 1 / diagonal
    u = np.linspace(
        -span_x * (width - 1) / width,
        span_x * (width - 1) / width,
        width,
        dtype=np.float32,
    )
    v = np.linspace(
        -span_y * (height - 1) / height,
        span_y * (height - 1) / height,
        height,
        dtype=np.float32,
    )
    uv = np.stack(np.meshgrid(u, v), axis=-1)
    # Match torch's nearest-neighbour sampling, not cv2's masked/linear resize.
    rows = np.arange(64) * height // 64
    cols = np.arange(64) * width // 64
    sampled_uv = uv[rows[:, None], cols]
    intrinsics = np.zeros((batch, 3, 3), dtype=np.float32)
    intrinsics[:, 0, 2] = intrinsics[:, 1, 2] = 0.5
    intrinsics[:, 2, 2] = 1
    shifts = np.zeros(batch, dtype=np.float32)
    for index in range(batch):
        sampled_mask = mask[index][rows[:, None], cols]
        xyz = points[index][rows[:, None], cols][sampled_mask]
        target = sampled_uv[sampled_mask]
        focal = None if fov_x is None else span_x / math.tan(math.radians(fov_x) / 2)
        if len(target) < 2:
            # Upstream's explicit no-valid-points geometry contract.
            focal = 1.0 if focal is None else focal
            shift = np.float32(0)
        else:

            def residual(shift, xyz=xyz, target=target, focal=focal):
                projected = xyz[:, :2] / (xyz[:, 2:] + shift)
                fitted_focal = (
                    np.sum(projected * target) / np.sum(np.square(projected))
                    if focal is None
                    else focal
                )
                return (fitted_focal * projected - target).ravel()

            solution = least_squares(residual, x0=0, ftol=1e-3, method="lm")
            if not solution.success:
                raise RuntimeError(
                    f"MoGe-2 camera recovery failed for batch row {index}: "
                    f"{solution.message}. Check image validity or supply a known fov_x."
                )
            shift = np.float32(solution.x.item())
            if focal is None:
                projected = xyz[:, :2] / (xyz[:, 2:] + shift)
                focal = np.sum(projected * target) / np.sum(np.square(projected))
        intrinsics[index, 0, 0] = focal * diagonal / (2 * aspect)
        intrinsics[index, 1, 1] = focal * diagonal / 2
        shifts[index] = shift
    points[..., 2] += shifts[:, None, None]
    mask &= points[..., 2] > 0
    depth = points[..., 2].copy()
    if force_projection:
        x, y = np.meshgrid(
            (np.arange(width, dtype=np.float32) + 0.5) / width,
            (np.arange(height, dtype=np.float32) + 0.5) / height,
        )
        points[..., 0] = (x - 0.5) / intrinsics[:, None, None, 0, 0] * depth
        points[..., 1] = (y - 0.5) / intrinsics[:, None, None, 1, 1] * depth
    points *= scale[:, None, None, None]
    depth *= scale[:, None, None]
    if apply_mask:
        points = np.where(mask[..., None], points, np.float32(np.inf))
        depth = np.where(mask, depth, np.float32(np.inf))
        normal = np.where(mask[..., None], normal, np.float32(0))
    return {
        "points": points,
        "depth": depth,
        "intrinsics": intrinsics,
        "mask": mask,
        "normal": normal,
    }
