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
import json
import os
import struct
from collections.abc import Callable, Iterable
from pathlib import Path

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
                header_bytes = f.read(header_len)
                if len(header_bytes) != header_len:
                    raise ValueError(
                        f"SafeTensors file '{path}' header truncated: expected {header_len} bytes, got {len(header_bytes)}."
                    )
            header = json.loads(header_bytes.decode("utf-8"))
            payload_offset = 8 + header_len
            for tensor_name, meta in header.items():
                if tensor_name == "__metadata__":
                    continue
                st_dtype = meta["dtype"]
                ir_dtype = _SAFETENSORS_DTYPE_TO_IR.get(st_dtype)
                if ir_dtype is None:
                    raise ValueError(
                        f"Unsupported SafeTensors dtype {st_dtype!r} for tensor {tensor_name!r} in '{path}'."
                    )
                start, stop = meta["data_offsets"]
                abs_offset = payload_offset + int(start)
                length = int(stop) - int(start)
                if length < 0 or abs_offset + length > file_size:
                    raise ValueError(
                        f"SafeTensors tensor {tensor_name!r} in '{path}' has invalid byte span "
                        f"[{abs_offset}, {abs_offset + length}) for file size {file_size}."
                    )
                if tensor_name in entries:
                    raise ValueError(
                        f"Duplicate SafeTensors tensor key {tensor_name!r} across '{entries[tensor_name].source_path}' and '{path}'."
                    )
                entries[tensor_name] = SafetensorsTensorEntry(
                    name=tensor_name,
                    source_path=path,
                    dtype=ir_dtype,
                    shape=tuple(int(d) for d in meta["shape"]),
                    offset=abs_offset,
                    length=length,
                )
        return cls(entries)

    @classmethod
    def from_directory(cls, directory: str | Path) -> SafetensorsHeaderIndex:
        root = Path(directory).resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"SafeTensors directory not found: '{root}'.")
        files = sorted(p for p in root.iterdir() if p.is_file() and p.name.endswith(".safetensors"))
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


def _replace_value_uses(
    graph: ir.Graph,
    old_value: ir.Value,
    new_value: ir.Value,
    *,
    skip_node: ir.Node,
) -> None:
    """Rewire every consumer of *old_value* (except *skip_node*) to *new_value*."""
    for node in graph:
        if node is skip_node:
            continue
        for idx, inp in enumerate(node.inputs):
            if inp is old_value:
                node.replace_input_with(idx, new_value)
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

        expected_shape = tuple(int(d) for d in init_val.shape) if init_val.shape is not None else None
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
            if (
                consumers
                and all(
                    node.op_type == "Gather" and len(node.inputs) >= 1 and node.inputs[0] is init_val
                    for node in consumers
                )
            ):
                for gnode in consumers:
                    g_out = gnode.outputs[0]
                    orig_name = g_out.name or ""
                    orig_shape = g_out.shape
                    is_graph_out = any(out is g_out for out in model.graph.outputs)
                    g_out.type = ir.TensorType(entry.dtype)
                    if is_graph_out:
                        g_out.name = f"{orig_name}__raw_{entry.dtype.name.lower()}"
                        cast_name = orig_name
                    else:
                        cast_name = f"{orig_name}__cast_{target_dtype.name.lower()}"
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
                    name=f"{init_name}__cast_{target_dtype.name.lower()}",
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
    """Promote ``Constant`` nodes into graph initializers so whole-graph EPs
    (e.g. Drift Metal) see immutable shape/axis/table parameters directly and do
    not fracture partitions around CPU ``Constant`` nodes."""
    import numpy as np

    promoted = 0
    to_remove: list[ir.Node] = []
    graph_out_ids = {id(v) for v in model.graph.outputs}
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
            tensor = ir.tensor(np.array(node.attributes["value_float"].value, dtype=np.float32))
        elif "value_floats" in node.attributes:
            tensor = ir.tensor(np.array(node.attributes["value_floats"].value, dtype=np.float32))
        if tensor is None:
            continue
        name = out.name or f"const_init_{promoted}"
        if name in model.graph.initializers:
            name = f"{name}__init_{promoted}"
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

    Preserves every ``ir.ExternalTensor`` location, offset, and length verbatim.
    """
    promote_constants_to_initializers(model)
    path = Path(output_path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    ir.save(model, str(path))
    return path
