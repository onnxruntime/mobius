# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Standalone final Hy4 vision processor-patch to projected-token contract."""

from __future__ import annotations

import onnx_ir as ir

from mobius._model_package import ModelPackage
from mobius.tasks._base import ModelTask, _make_graph, _make_model


class Hy4VisionTask(ModelTask):
    """Dynamic packed images/video frames; positive, merge-divisible H/W grids."""

    def build(self, module, config):
        graph, builder = _make_graph("hy_v4_vision")
        pixels = builder.input(
            "pixel_values",
            dtype=ir.DataType.FLOAT,
            shape=["patches", config.num_channels * config.patch_size**2],
        )
        grid = builder.input("grid_thw", dtype=ir.DataType.INT64, shape=["media", 3])
        states, features = module(builder.op, pixels, grid)
        for name, value, width, length in (
            ("last_hidden_state", states, config.hidden_size, "patches"),
            ("image_features", features, config.out_hidden_size, "visual_tokens"),
        ):
            value.type = ir.TensorType(config.dtype)
            value.shape = ir.Shape([1, length, width])
            builder.add_output(value, name)
        model = _make_model(graph)
        model.metadata_props.update(
            {
                "mobius.hy4.vision_contract": "flat-CHW-patches;grid_thw;frame-local;row-newline",
                "mobius.hy4.vision_grid": "positive THW;H,W divisible by spatial_merge_size;nonempty",
                "mobius.runtime_support": "reduced-reference;full-checkpoint-unvalidated;dense-attention",
                "mobius.hy4.vision_output_width": str(config.out_hidden_size),
                "mobius.hy4.vision_spatial_merge_size": str(config.spatial_merge_size),
                "mobius.hy4.vision_position_grid_edge": str(
                    config.image_size // config.patch_size
                ),
                "mobius.hy4.vision_position_interpolation": "fp32-bilinear;align_corners=false;scale=(size+0.1)/edge;identity-size-axis-copy",
            }
        )
        return ModelPackage({"vision_encoder": model}, config=config)
