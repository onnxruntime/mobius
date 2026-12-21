# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Raw MoGe-2 geometry prediction task."""

from __future__ import annotations

from typing import ClassVar

import onnx_ir as ir
from onnxscript import nn

from mobius._configs import BaseModelConfig
from mobius._model_package import ModelPackage
from mobius.models.moge2 import MoGe2Config
from mobius.tasks._base import ModelTask, _make_graph, _make_model


class MoGe2Task(ModelTask):
    """Map float32 RGB (B, 3, H, W) in [0, 1] to raw geometry.

    Outputs are points and normals (B, H, W, 3), mask probabilities (B, H, W),
    and metric scale (B,). Camera postprocessing is separate.
    """

    model_roles: ClassVar[dict[str, str]] = {"model": "encoder"}

    def build(self, module: nn.Module, config: BaseModelConfig) -> ModelPackage:
        if not isinstance(config, MoGe2Config):
            raise TypeError("MoGe2Task requires MoGe2Config")
        config.validate()
        batch = ir.SymbolicDim("batch")
        h, w = config.image_height, config.image_width
        graph, builder = _make_graph()
        pixels = builder.input("pixel_values", dtype=ir.DataType.FLOAT, shape=[batch, 3, h, w])
        outputs = module(builder.op, pixels)
        for output, name, shape in zip(
            outputs,
            ("points", "normal", "mask", "metric_scale"),
            ([batch, h, w, 3], [batch, h, w, 3], [batch, h, w], [batch]),
        ):
            output.dtype = ir.DataType.FLOAT
            output.shape = ir.Shape(shape)
            builder.add_output(output, name)
        return ModelPackage({"model": _make_model(graph)}, config=config)
