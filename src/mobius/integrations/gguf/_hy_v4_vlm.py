# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Compose final Hy4 vision, flat media-token insertion, and 3-axis decoder."""

from __future__ import annotations

from pathlib import Path

import onnx_ir as ir
from onnxscript import nn

from mobius._builder import build_from_module
from mobius._model_package import ModelPackage
from mobius.integrations.gguf._hy_v4 import build_hy4_from_source
from mobius.integrations.gguf._hy_v4_vision import build_hy4_vision_from_source
from mobius.integrations.gguf._packed import bind_packed_weights
from mobius.tasks._base import ModelTask, _make_graph, _make_model


class _Embedding(nn.Module):
    def __init__(self, config, image_token_id):
        super().__init__()
        self.token_embd = nn.Parameter([config.vocab_size, config.hidden_size])
        self.image_token_id = image_token_id

    def forward(self, op, ids, images, videos):
        hidden = op.Gather(self.token_embd, ids)
        for token, features in ((self.image_token_id, images), (120124, videos)):
            indices = op.Transpose(op.NonZero(op.Equal(ids, token)), perm=[1, 0])
            features = op.Reshape(
                features,
                op.Concat(
                    op.Shape(indices, start=0, end=1), op.Shape(hidden, start=2, end=3), axis=0
                ),
                allowzero=1,
            )
            hidden = op.ScatterND(hidden, indices, features)
        return hidden


class _EmbeddingTask(ModelTask):
    def build(self, module, config):
        graph, builder = _make_graph("hy4_multimodal_embedding")
        ids = builder.input("input_ids", dtype=ir.DataType.INT64, shape=["batch", "sequence"])
        features = [
            builder.input(
                f"{kind}_features",
                dtype=config.dtype,
                shape=[1, f"{kind}_tokens", config.hidden_size],
            )
            for kind in ("image", "video")
        ]
        builder.add_output(module(builder.op, ids, *features), "inputs_embeds")
        return ModelPackage({"embedding": _make_model(graph)}, config=config)


def build_hy4_vlm(
    source,
    source_path,
    source_filename,
    mmproj,
    *,
    dtype,
    execution_provider,
    image_token_id=None,
    dfly2=None,
    target_config=None,
):
    from mobius.integrations.gguf._builder import _resolve_mmproj_companion_path
    from mobius.integrations.gguf._shard_set import open_gguf_model

    companion = Path(_resolve_mmproj_companion_path(mmproj))
    vision_source = open_gguf_model(companion)
    package = build_hy4_from_source(
        source,
        source_path=source_path,
        source_filename=source_filename,
        dtype=dtype,
        execution_provider=execution_provider,
        multimodal=True,
        dfly2=dfly2,
        target_config=target_config,
        defer_dfly2=True,
    )
    vision = build_hy4_vision_from_source(
        vision_source,
        source_path=companion,
        source_filename=companion.name,
        dtype=dtype,
        execution_provider=execution_provider,
    )
    if vision.config.out_hidden_size != package.config.hidden_size:
        raise ValueError("Hy4 mmproj output width does not match the paired decoder")
    image_token_id = 120120 if image_token_id is None else image_token_id
    if (
        type(image_token_id) is not int
        or not 0 <= image_token_id < package.config.vocab_size
        or image_token_id == 120124
    ):
        raise ValueError("Hy4 image token must belong to the vocabulary and differ from video")
    module = _Embedding(package.config, image_token_id)
    embedding = build_from_module(
        module, package.config, task=_EmbeddingTask(), execution_provider=execution_provider
    )
    bind_packed_weights(
        embedding,
        source,
        module,
        package.config,
        name_mapper=lambda name, architecture: (
            "token_embd" if name == "token_embd.weight" else None
        ),
        preprocess=lambda state: state,
    )
    package.update(vision)
    package.update(embedding)
    for location, record in vision.gguf_packed_sources.items():
        if (
            location in package.gguf_packed_sources
            and package.gguf_packed_sources[location] != record
        ):
            raise ValueError(f"Hy4 source filename collision: {location}")
        package.gguf_packed_sources[location] = record
    package.register_lazy_source_artifacts(
        files=[record["path"] for record in package.gguf_packed_sources.values()],
        directories=[
            Path(record["path"]).parent for record in package.gguf_packed_sources.values()
        ],
    )
    package["embedding"].metadata_props["mobius.hy4.media_tokens"] = (
        f"image={image_token_id};video=120124;flat-batch-major;separate-streams;"
        "caller-splits-packed-vision-output-including-newlines"
    )
    if dfly2 is not None:
        from mobius.integrations.gguf._hy_v4_dfly2 import attach_hy4_dfly2

        attach_hy4_dfly2(package, source, dfly2, target_config, execution_provider)
    return package
