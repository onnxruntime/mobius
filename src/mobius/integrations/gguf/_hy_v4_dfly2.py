# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Bind final Hy4's original DFly2 safetensors shard without materializing weights."""

from __future__ import annotations

import dataclasses
import itertools
import json
import math
import os
import struct
from collections.abc import Mapping
from pathlib import Path

import onnx_ir as ir

from mobius._builder import build_from_module
from mobius._model_package import ModelPackage
from mobius.integrations.gguf._packed import bind_packed_weights
from mobius.integrations.gguf._reader import (
    _descriptor_identity,
    _open_regular_descriptor,
    _path_matches_source_identity,
)
from mobius.models.hy_v4_dfly2 import Hy4DFly2Config, Hy4DFly2Model
from mobius.tasks._hy_v4_dfly2 import Hy4DFly2Task

_PREFIX = "model.dfly_layers."


def _source_name(name):
    return _PREFIX + name.removeprefix("layers.")


def _config(target, config):
    if not isinstance(target, Mapping):
        path = Path(target)
        target = json.loads((path / "config.json" if path.is_dir() else path).read_text())
    supported = {
        "dfly_enable_ihc": False,
        "dfly_mtp_fusion": "slot0",
        "dfly_enable_hidden_correction": True,
        "dfly_mlp_type": "dense",
        "dfly_attn_causal": True,
        "dfly_context_local_window": None,
    }
    for key, value in supported.items():
        if key not in target or target[key] != value:
            raise ValueError(f"Final Hy4 DFly2 requires {key}={value!r}")
    layers = target.get("dfly_target_kv_layers")
    if (
        not isinstance(layers, list)
        or not layers
        or any(type(i) is not int or not 0 <= i < config.num_hidden_layers for i in layers)
        or len(layers) != len(set(layers))
        or layers != target.get("dfly_target_index_layer")
        or len(layers) != target.get("dfly_num_hidden_layers")
        or target.get("dfly_target_index_topk") != config.index_topk
    ):
        raise ValueError("Hy4 DFly2 target KV/index layer maps or index budget disagree")
    block, mask = target.get("dfly_block_size"), target.get("dfly_mask_token_id")
    if (
        type(block) is not int
        or block < 2
        or type(mask) is not int
        or not 0 <= mask < config.vocab_size
    ):
        raise ValueError("Hy4 DFly2 needs a valid draft block size and mask token")
    return Hy4DFly2Config(
        **{
            **dataclasses.asdict(config),
            "target_kv_layers": layers,
            "draft_block_size": block,
            "mask_token_id": mask,
            "hc_mult": 1,
        }
    )


def _bind_original_draft(package, module, path):
    with _open_regular_descriptor(path) as descriptor:
        identity = _descriptor_identity(descriptor)
        with os.fdopen(os.dup(descriptor), "rb") as stream:
            prefix = stream.read(8)
            if len(prefix) != 8:
                raise ValueError("Hy4 DFly2 original shard has a truncated header prefix")
            length = struct.unpack("<Q", prefix)[0]
            if not 0 < length <= min(100_000_000, identity[2] - 8):
                raise ValueError("Hy4 DFly2 original shard has an invalid header length")
            header = json.loads(stream.read(length))
        if _descriptor_identity(descriptor) != identity:
            raise ValueError("Hy4 DFly2 original shard changed while reading its header")
    base = 8 + length
    expected = {
        name: tuple(parameter.shape)
        for name, parameter in module.named_parameters()
        if parameter.const_value is None and name not in {"embed_tokens", "lm_head"}
    }
    actual = {}
    for name, entry in header.items():
        if name.startswith(_PREFIX):
            suffix = name.removeprefix(_PREFIX)
            target = "layers." + suffix if suffix.split(".")[0].isdigit() else suffix
            actual[target] = tuple(entry["shape"])
    if actual != expected:
        raise ValueError(
            "Hy4 DFly2 original shard tensor names/shapes do not close exactly: "
            f"missing={sorted(expected.keys() - actual.keys())}, "
            f"extra={sorted(actual.keys() - expected.keys())}, "
            f"shapes={[(k, actual[k], expected[k]) for k in actual.keys() & expected.keys() if actual[k] != expected[k]]}"
        )
    types = {
        "F32": ir.DataType.FLOAT,
        "BF16": ir.DataType.BFLOAT16,
        "F16": ir.DataType.FLOAT16,
    }
    spans = {}
    for name in expected:
        entry = header[_source_name(name)]
        dtype, shape = entry["dtype"], entry["shape"]
        start, end = entry["data_offsets"]
        if (
            dtype not in types
            or any(type(d) is not int or d < 0 for d in shape)
            or type(start) is not int
            or type(end) is not int
            or not 0 <= start < end <= identity[2] - base
            or end - start != math.prod(shape) * types[dtype].itemsize
        ):
            raise ValueError(f"Unsupported original Hy4 DFly2 tensor storage for {name}")
        spans[name] = (types[dtype], shape, base + start, base + end)
    ordered = sorted((start, end) for _, _, start, end in spans.values())
    if any(right[0] < left[1] for left, right in itertools.pairwise(ordered)):
        raise ValueError("Hy4 DFly2 original shard tensor byte ranges overlap")
    for model in package.values():
        for name, initializer in list(model.graph.initializers.items()):
            if name not in expected:
                continue
            dtype, shape, start, end = spans[name]
            external = ir.ExternalTensor(
                path.name,
                start,
                end - start,
                dtype,
                shape=ir.Shape(shape),
                name=f"original.dfly2.{name}",
                base_dir=path.parent,
            )
            raw = ir.Value(
                name=external.name,
                const_value=external,
                shape=external.shape,
                type=ir.TensorType(external.dtype),
            )
            del model.graph.initializers[name]
            model.graph.initializers[raw.name] = raw
            replacement = raw
            if initializer.dtype != raw.dtype:
                replacement = ir.Value(
                    name=name,
                    shape=initializer.shape,
                    type=initializer.type,
                )
                model.graph.insert_before(
                    model.graph[0],
                    ir.Node(
                        "",
                        "Cast",
                        [raw],
                        {"to": ir.AttrInt64("to", int(initializer.dtype))},
                        outputs=[replacement],
                    ),
                )
            initializer.replace_all_uses_with(replacement, replace_graph_outputs=True)
    if not _path_matches_source_identity(path, identity, follow_symlinks=False):
        raise ValueError("Hy4 DFly2 original shard changed while binding its ranges")
    return identity


def attach_hy4_dfly2(package, source, shard, target_config, execution_provider):
    """Attach draft/correction components; every source must remain beside the package."""
    config = _config(target_config, package.config)
    module = Hy4DFly2Model(config)
    draft = build_from_module(
        module, config, task=Hy4DFly2Task(), execution_provider=execution_provider
    )
    path = Path(shard).resolve()
    identity = _bind_original_draft(draft, module, path)
    for name, model in draft.items():
        single = ModelPackage({name: model}, config=config)
        bind_packed_weights(
            single,
            source,
            module,
            config,
            name_mapper=lambda name, architecture: {
                "token_embd.weight": "embed_tokens",
                "output.weight": "lm_head",
            }.get(name),
            preprocess=lambda state: state,
        )
        model.metadata_props.update(
            {
                "mobius.hy4.dfly2.target_layers": json.dumps(config.target_kv_layers),
                "mobius.hy4.dfly2.block_size": str(config.draft_block_size),
                "mobius.hy4.dfly2.mask_token_id": str(config.mask_token_id),
            }
        )
    package.update(draft)
    from mobius.integrations._original_safetensors import attach_original_safetensors

    sources = [Path(record["path"]) for record in package.gguf_packed_sources.values()]
    attach_original_safetensors(package, [*sources, path])
    if not _path_matches_source_identity(path, identity, follow_symlinks=False):
        raise ValueError("Hy4 DFly2 original shard changed before source sealing")
    return package
