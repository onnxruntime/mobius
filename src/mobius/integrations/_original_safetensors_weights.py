# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Bounded original-safetensors indexing and byte-preserving dense binding."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import onnx_ir as ir
from safetensors import safe_open

from mobius.integrations._original_safetensors import attach_original_safetensors
from mobius.tasks._base import _make_graph


def read_safetensors_headers(paths):
    headers = {}
    for path in map(Path, paths):
        with path.open("rb") as stream:
            prefix = stream.read(8)
            if len(prefix) != 8:
                raise ValueError(f"Truncated safetensors header: {path.name}")
            length = struct.unpack("<Q", prefix)[0]
            if length > 16 * 1024 * 1024:
                raise ValueError(f"Unbounded safetensors header: {path.name}")
            header = json.loads(stream.read(length))
        # Validate layout, overlap, holes, dtypes and physical lengths without
        # reading tensor payloads or materializing a dense checkpoint.
        with safe_open(path, framework="np") as source:
            names = set(source.keys())
        if names != set(header) - {"__metadata__"}:
            raise ValueError(f"Inconsistent safetensors header: {path.name}")
        for name in names:
            if name in headers:
                raise ValueError(f"Duplicate safetensors tensor: {name}")
            headers[name] = path, header[name], length + 8
    return headers


def bind_original_dense_safetensors(package, paths):
    """Bind exact named dense slices, casting only in ONNX when required."""
    paths = list(map(Path, paths))
    headers = read_safetensors_headers(paths)
    dtypes = {
        "BF16": ir.DataType.BFLOAT16,
        "F16": ir.DataType.FLOAT16,
        "F32": ir.DataType.FLOAT,
    }
    used = set()
    for model in package.values():
        graph = model.graph
        prefix, builder = _make_graph()
        builder.push_module("original_weight_views", "OriginalSafetensors")
        for name, value in list(graph.initializers.items()):
            if value.const_value is not None:
                continue
            if name not in headers:
                raise ValueError(f"Missing original safetensors weight: {name}")
            path, metadata, base = headers[name]
            dtype = dtypes.get(metadata["dtype"])
            if dtype is None or value.shape is None or list(value.shape) != metadata["shape"]:
                raise ValueError(f"Invalid original dense safetensors weight: {name}")
            start, end = metadata["data_offsets"]
            original_name = "original_safetensors/" + name
            tensor = ir.ExternalTensor(
                path.name,
                base + start,
                end - start,
                dtype,
                shape=ir.Shape(metadata["shape"]),
                name=original_name,
                base_dir=path.parent,
            )
            original = ir.Value(
                name=original_name,
                type=ir.TensorType(dtype),
                shape=ir.Shape(metadata["shape"]),
                const_value=tensor,
            )
            graph.initializers[original_name] = original
            replacement = (
                builder.op.Cast(original, to=value.dtype) if value.dtype != dtype else original
            )
            value.replace_all_uses_with(replacement)
            del graph.initializers[name]
            used.add(name)
        nodes = list(prefix)
        if nodes:
            prefix.remove(nodes, safe=False)
            graph.insert_before(next(iter(graph)), nodes)
    if used != set(headers):
        raise ValueError(f"Unbound original dense tensors: {sorted(set(headers) - used)[:5]}")
    attach_original_safetensors(package, list(map(Path, paths)))
