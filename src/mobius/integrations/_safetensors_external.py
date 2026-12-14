# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Zero-copy SafeTensors external-data binding for ONNX IR models.

Allows Mobius to export ONNX graphs whose initializers point directly to the
exact byte offsets inside an existing Hugging Face / Diffusers ``.safetensors``
checkpoint without copying weights or creating any new ``.onnx.data`` or
``.safetensors`` files.
"""

from __future__ import annotations

import dataclasses
import itertools
import json
import math
import os
import struct
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import onnx_ir as ir

SAFETENSORS_ORIGINAL_EXTERNAL_DATA_KEY = "mobius.safetensors.original_external_data"

_SAFETENSORS_DTYPE_TO_IR: dict[str, ir.DataType] = {
    "F32": ir.DataType.FLOAT,
    "F16": ir.DataType.FLOAT16,
    "BF16": ir.DataType.BFLOAT16,
    "F64": ir.DataType.DOUBLE,
    "I64": ir.DataType.INT64,
    "I32": ir.DataType.INT32,
    "I16": ir.DataType.INT16,
    "I8": ir.DataType.INT8,
    "U8": ir.DataType.UINT8,
    "U16": ir.DataType.UINT16,
    "U32": ir.DataType.UINT32,
    "U64": ir.DataType.UINT64,
    "BOOL": ir.DataType.BOOL,
    "F8_E4M3": ir.DataType.FLOAT8E4M3FN,
    "F8_E5M2": ir.DataType.FLOAT8E5M2,
}


@dataclasses.dataclass(frozen=True)
class SafetensorsTensorEntry:
    """Exact file path, ONNX dtype, shape, and byte range of one SafeTensors tensor."""

    name: str
    source_path: Path
    dtype: ir.DataType
    shape: tuple[int, ...]
    offset: int
    length: int


class SafetensorsHeaderIndex:
    """Header-only index over one or more ``.safetensors`` files.

    Reads only the JSON header prefix of each file so multi-tens-of-GB
    checkpoints index in milliseconds with negligible RAM.
    """

    def __init__(self, entries: dict[str, SafetensorsTensorEntry]) -> None:
        self._entries = entries

    @classmethod
    def from_files(cls, files: Iterable[str | Path]) -> SafetensorsHeaderIndex:
        def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
            result: dict[str, Any] = {}
            for key, val in pairs:
                if key in result:
                    raise ValueError(f"Duplicate JSON key {key!r} in SafeTensors header.")
                result[key] = val
            return result

        entries: dict[str, SafetensorsTensorEntry] = {}
        for raw_path in files:
            path = Path(raw_path).resolve()
            if not path.is_file():
                raise FileNotFoundError(
                    f"SafeTensors file not found at '{path}'; download or supply the checkpoint first."
                )
            file_size = path.stat().st_size
            with path.open("rb") as f:
                prefix = f.read(8)
                if len(prefix) != 8:
                    raise ValueError(f"SafeTensors file '{path}' is truncated (< 8 bytes).")
                (header_len,) = struct.unpack("<Q", prefix)
                if header_len > file_size - 8:
                    raise ValueError(
                        f"SafeTensors file '{path}' declares header length {header_len} exceeding available {file_size - 8} bytes."
                    )
                header_bytes = f.read(header_len)
                if len(header_bytes) != header_len:
                    raise ValueError(
                        f"SafeTensors file '{path}' header truncated: expected {header_len} bytes, got {len(header_bytes)}."
                    )
            header = json.loads(
                header_bytes.decode("utf-8"), object_pairs_hook=_no_duplicate_keys
            )
            if not isinstance(header, dict):
                raise TypeError(f"SafeTensors header in '{path}' must be a JSON object.")
            payload_offset = 8 + header_len
            payload_size = file_size - payload_offset
            file_spans: list[tuple[int, int, str]] = []
            for tensor_name, meta in header.items():
                if tensor_name == "__metadata__":
                    continue
                if not isinstance(meta, dict):
                    raise TypeError(
                        f"Invalid SafeTensors metadata for {tensor_name!r} in '{path}'."
                    )
                st_dtype = meta.get("dtype")
                ir_dtype = _SAFETENSORS_DTYPE_TO_IR.get(st_dtype)
                if ir_dtype is None:
                    raise ValueError(
                        f"Unsupported SafeTensors dtype {st_dtype!r} for tensor {tensor_name!r} in '{path}'."
                    )
                raw_shape = meta.get("shape")
                if not isinstance(raw_shape, list) or not all(
                    isinstance(d, int) and not isinstance(d, bool) and d >= 0
                    for d in raw_shape
                ):
                    raise ValueError(
                        f"SafeTensors tensor {tensor_name!r} in '{path}' has invalid shape {raw_shape!r}."
                    )
                shape = tuple(raw_shape)
                offsets = meta.get("data_offsets")
                if (
                    not isinstance(offsets, list)
                    or len(offsets) != 2
                    or not all(isinstance(v, int) and not isinstance(v, bool) for v in offsets)
                ):
                    raise ValueError(
                        f"SafeTensors tensor {tensor_name!r} in '{path}' has invalid data_offsets {offsets!r}."
                    )
                start, stop = offsets
                if start < 0 or stop < start or stop > payload_size:
                    raise ValueError(
                        f"SafeTensors tensor {tensor_name!r} in '{path}' has out-of-range byte span "
                        f"[{start}, {stop}) for payload size {payload_size}."
                    )
                length = stop - start
                expected_bytes = math.prod(shape) * ir_dtype.itemsize
                if length != expected_bytes:
                    raise ValueError(
                        f"SafeTensors tensor {tensor_name!r} in '{path}' span length {length} does not match "
                        f"dtype {ir_dtype.name} shape {shape} ({expected_bytes} bytes)."
                    )
                if tensor_name in entries:
                    raise ValueError(
                        f"Duplicate SafeTensors tensor key {tensor_name!r} across '{entries[tensor_name].source_path}' and '{path}'."
                    )
                file_spans.append((start, stop, tensor_name))
                entries[tensor_name] = SafetensorsTensorEntry(
                    name=tensor_name,
                    source_path=path,
                    dtype=ir_dtype,
                    shape=shape,
                    offset=payload_offset + start,
                    length=length,
                )
            file_spans.sort()
            for (prev_start, prev_stop, prev_name), (
                cur_start,
                _cur_stop,
                cur_name,
            ) in itertools.pairwise(file_spans):
                if cur_start < prev_stop:
                    raise ValueError(
                        f"Overlapping SafeTensors spans in '{path}': {prev_name!r} [{prev_start}, {prev_stop}) "
                        f"overlaps {cur_name!r} starting at {cur_start}."
                    )
        return cls(entries)

    @classmethod
    def from_directory(cls, directory: str | Path) -> SafetensorsHeaderIndex:
        root = Path(directory).resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"SafeTensors directory not found: '{root}'.")
        files = sorted(
            p for p in root.iterdir() if p.is_file() and p.name.endswith(".safetensors")
        )
        if not files:
            raise FileNotFoundError(
                f"No .safetensors files found in '{root}'; check the component checkpoint path."
            )
        return cls.from_files(files)

    def __contains__(self, key: object) -> bool:
        return key in self._entries

    def __len__(self) -> int:
        return len(self._entries)

    def get(self, key: str) -> SafetensorsTensorEntry | None:
        return self._entries.get(key)

    def keys(self) -> Iterable[str]:
        return self._entries.keys()


def _collect_live_value_names(graph: ir.Graph) -> set[str]:
    """Collect every value name visible across *graph* and any nested subgraphs."""
    names: set[str] = set()
    for val in graph.inputs:
        if val.name:
            names.add(val.name)
    for val in graph.outputs:
        if val.name:
            names.add(val.name)
    for name in graph.initializers:
        if name:
            names.add(name)
    for node in graph:
        for val in node.inputs:
            if val is not None and val.name:
                names.add(val.name)
        for val in node.outputs:
            if val is not None and val.name:
                names.add(val.name)
        for attr in node.attributes.values():
            if attr.type == ir.AttributeType.GRAPH and attr.value is not None:
                names.update(_collect_live_value_names(attr.value))
            elif attr.type == ir.AttributeType.GRAPHS and attr.value is not None:
                for sub in attr.value:
                    names.update(_collect_live_value_names(sub))
    return names


def _fresh_name(used: set[str], preferred: str) -> str:
    candidate = preferred
    suffix = 0
    while candidate in used:
        suffix += 1
        candidate = f"{preferred}_{suffix}"
    used.add(candidate)
    return candidate


def _replace_value_uses(
    graph: ir.Graph,
    old_value: ir.Value,
    new_value: ir.Value,
    *,
    skip_node: ir.Node,
) -> None:
    """Rewire every consumer of *old_value* (including subgraph captures) to *new_value*."""
    for node in graph:
        if node is skip_node:
            continue
        for idx, inp in enumerate(node.inputs):
            if inp is old_value:
                node.replace_input_with(idx, new_value)
        for attr in node.attributes.values():
            if attr.type == ir.AttributeType.GRAPH and attr.value is not None:
                _replace_value_uses(attr.value, old_value, new_value, skip_node=skip_node)
            elif attr.type == ir.AttributeType.GRAPHS and attr.value is not None:
                for sub in attr.value:
                    _replace_value_uses(sub, old_value, new_value, skip_node=skip_node)
    for idx, out in enumerate(graph.outputs):
        if out is old_value:
            graph.outputs[idx] = new_value


def bind_safetensors_external_data(
    model: ir.Model,
    index: SafetensorsHeaderIndex,
    *,
    model_dir: str | Path,
    key_map: Callable[[str], str | None] | None = None,
    compute_dtype: ir.DataType | None = None,
    strict: bool = True,
) -> dict[str, str]:
    """Bind ONNX graph initializers directly to original ``.safetensors`` byte spans.

    When a source tensor's dtype differs from *compute_dtype* (for example,
    ``BFLOAT16`` checkpoint weights bound into a ``FLOAT`` compute graph), the
    initializer stays zero-copy in its native SafeTensors dtype and a lightweight
    ``Cast`` node is prepended so no weights are copied or rewritten on disk.

    Returns a mapping ``{initializer_name: relative_safetensors_location}``.
    """
    base_dir = Path(model_dir).resolve()
    bound: dict[str, str] = {}
    missing: list[str] = []
    cast_nodes: list[ir.Node] = []
    used_names = _collect_live_value_names(model.graph)

    for init_name, init_val in list(model.graph.initializers.items()):
        # Preserve already-populated small inline constants (e.g. Unsqueeze/Slice INT64 axes).
        if init_val.const_value is not None:
            continue
        source_key = key_map(init_name) if key_map is not None else init_name
        if source_key is None:
            missing.append(init_name)
            continue
        entry = index.get(source_key)
        if entry is None:
            missing.append(f"{init_name} (looked up {source_key!r})")
            continue

        expected_shape = (
            tuple(int(d) for d in init_val.shape) if init_val.shape is not None else None
        )
        if expected_shape is not None and expected_shape != entry.shape:
            raise ValueError(
                f"SafeTensors shape mismatch for initializer {init_name!r} (key {source_key!r}): "
                f"graph expects {expected_shape}, SafeTensors has {entry.shape}."
            )

        rel_path = os.path.relpath(entry.source_path, base_dir).replace(os.sep, "/")
        if rel_path.startswith(".."):
            raise ValueError(
                f"SafeTensors file '{entry.source_path}' is outside model directory '{base_dir}' "
                f"(relative path {rel_path!r}); save the .onnx file in the checkpoint directory "
                "or a parent directory so ONNX external_data paths never traverse above model_dir."
            )

        ext = ir.ExternalTensor(
            location=rel_path,
            offset=entry.offset,
            length=entry.length,
            shape=ir.Shape(entry.shape),
            dtype=entry.dtype,
            name=init_name,
            base_dir=str(base_dir),
        )
        target_dtype = (
            compute_dtype
            if (compute_dtype is not None and entry.dtype.is_floating_point())
            else init_val.dtype
        )
        init_val.type = ir.TensorType(entry.dtype)
        init_val.shape = ir.Shape(entry.shape)
        init_val.const_value = ext

        if target_dtype is not None and entry.dtype != target_dtype:
            consumers = [
                node for node in model.graph if any(inp is init_val for inp in node.inputs)
            ]
            # Fast path for embedding tables: keep Gather in native BF16/FP16 and cast
            # only the gathered output rows instead of widening the full vocab table.
            if consumers and all(
                node.op_type == "Gather"
                and len(node.inputs) >= 1
                and node.inputs[0] is init_val
                for node in consumers
            ):
                for gnode in consumers:
                    g_out = gnode.outputs[0]
                    orig_name = g_out.name or ""
                    orig_shape = g_out.shape
                    is_graph_out = any(out is g_out for out in model.graph.outputs)
                    g_out.type = ir.TensorType(entry.dtype)
                    if is_graph_out:
                        g_out.name = _fresh_name(
                            used_names, f"{orig_name}__raw_{entry.dtype.name.lower()}"
                        )
                        cast_name = orig_name
                    else:
                        cast_name = _fresh_name(
                            used_names, f"{orig_name}__cast_{target_dtype.name.lower()}"
                        )
                    cast_out = ir.Value(
                        name=cast_name,
                        type=ir.TensorType(target_dtype),
                        shape=orig_shape,
                    )
                    cast_node = ir.Node(
                        domain="",
                        op_type="Cast",
                        inputs=[g_out],
                        outputs=[cast_out],
                        attributes={"to": ir.AttrInt64("to", int(target_dtype))},
                        name=f"Cast_{orig_name}",
                    )
                    _replace_value_uses(model.graph, g_out, cast_out, skip_node=cast_node)
                    model.graph.insert_after(gnode, cast_node)
            else:
                cast_out = ir.Value(
                    name=_fresh_name(
                        used_names, f"{init_name}__cast_{target_dtype.name.lower()}"
                    ),
                    type=ir.TensorType(target_dtype),
                    shape=ir.Shape(entry.shape),
                )
                cast_node = ir.Node(
                    domain="",
                    op_type="Cast",
                    inputs=[init_val],
                    outputs=[cast_out],
                    attributes={"to": ir.AttrInt64("to", int(target_dtype))},
                    name=f"Cast_{init_name}",
                )
                _replace_value_uses(model.graph, init_val, cast_out, skip_node=cast_node)
                # Insert Cast immediately before its first consumer so EP fusion passes
                # (e.g. Cast -> Transpose -> MatMul => HalfMatMul) stay in one partition.
                if consumers:
                    model.graph.insert_before(consumers[0], cast_node)
                else:
                    cast_nodes.append(cast_node)

        bound[init_name] = rel_path

    if missing and strict:
        preview = ", ".join(missing[:10])
        suffix = f" (+{len(missing) - 10} more)" if len(missing) > 10 else ""
        raise KeyError(
            f"Unbound initializers missing from SafeTensors index ({len(missing)}): {preview}{suffix}"
        )

    if cast_nodes:
        model.graph.insert_before(next(iter(model.graph)), cast_nodes)

    model.metadata_props[SAFETENSORS_ORIGINAL_EXTERNAL_DATA_KEY] = "1"
    return bound


def promote_constants_to_initializers(model: ir.Model) -> int:
    """Promote ``Constant`` nodes into graph initializers.

    Whole-graph EPs (e.g. Drift Metal) see immutable shape/axis/table parameters
    directly without fracturing partitions around CPU ``Constant`` nodes.
    """
    import numpy as np

    promoted = 0
    to_remove: list[ir.Node] = []
    graph_out_ids = {id(v) for v in model.graph.outputs}
    used_names = _collect_live_value_names(model.graph)
    for node in list(model.graph):
        if node.domain != "" or node.op_type != "Constant" or len(node.outputs) != 1:
            continue
        out = node.outputs[0]
        if id(out) in graph_out_ids:
            continue
        tensor: ir.TensorProtocol | None = None
        if "value" in node.attributes:
            tensor = node.attributes["value"].value
        elif "value_int" in node.attributes:
            tensor = ir.tensor(np.array(node.attributes["value_int"].value, dtype=np.int64))
        elif "value_ints" in node.attributes:
            tensor = ir.tensor(np.array(node.attributes["value_ints"].value, dtype=np.int64))
        elif "value_float" in node.attributes:
            tensor = ir.tensor(
                np.array(node.attributes["value_float"].value, dtype=np.float32)
            )
        elif "value_floats" in node.attributes:
            tensor = ir.tensor(
                np.array(node.attributes["value_floats"].value, dtype=np.float32)
            )
        if tensor is None:
            continue
        # Only reuse `out.name` if it isn't already taken by an initializer/input/other value.
        preferred = (
            out.name
            if out.name and out.name not in model.graph.initializers
            else f"const_init_{promoted}"
        )
        if out.name and preferred == out.name:
            # `out.name` is already in `used_names` for `out` itself; ensure no other live value collides.
            used_names.add(preferred)
            name = preferred
        else:
            name = _fresh_name(used_names, preferred)
        init_val = ir.Value(
            name=name,
            type=ir.TensorType(tensor.dtype),
            shape=ir.Shape(tensor.shape),
            const_value=tensor,
        )
        model.graph.initializers[name] = init_val
        _replace_value_uses(model.graph, out, init_val, skip_node=node)
        to_remove.append(node)
        promoted += 1
    for node in to_remove:
        model.graph.remove(node)
    return promoted


def save_zero_copy_onnx(model: ir.Model, output_path: str | Path) -> Path:
    """Serialize *model* to *output_path* without creating any new external data files.

    Preserves every ``ir.ExternalTensor`` offset and length verbatim, validating
    (and rebasing when inside *output_path*'s directory) that every referenced
    external file exists from the final output directory.
    """
    promote_constants_to_initializers(model)
    path = Path(output_path).resolve()
    dest_dir = path.parent
    dest_dir.mkdir(parents=True, exist_ok=True)
    for init_name, init_val in model.graph.initializers.items():
        ext = init_val.const_value
        if not isinstance(ext, ir.ExternalTensor):
            continue
        src_base = Path(ext.base_dir).resolve() if ext.base_dir else dest_dir
        resolved_src = (src_base / ext.location).resolve()
        if not resolved_src.is_file():
            raise FileNotFoundError(
                f"Zero-copy save of '{path}' failed: external data for initializer {init_name!r} "
                f"('{resolved_src}') does not exist."
            )
        new_rel = os.path.relpath(resolved_src, dest_dir).replace(os.sep, "/")
        if new_rel.startswith(".."):
            raise ValueError(
                f"Cannot zero-copy save '{path}': external data '{resolved_src}' for initializer "
                f"{init_name!r} lies outside destination directory '{dest_dir}' (relative path {new_rel!r})."
            )
        if new_rel != ext.location or str(dest_dir) != str(src_base):
            init_val.const_value = ir.ExternalTensor(
                location=new_rel,
                offset=ext.offset,
                length=ext.length,
                shape=ext.shape,
                dtype=ext.dtype,
                name=ext.name,
                base_dir=str(dest_dir),
            )
    ir.save(model, str(path))
    return path
