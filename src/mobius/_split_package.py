# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""State ABI and shared ONNX external data for split causal decoders."""

from __future__ import annotations

import hashlib
import logging
import re
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO

import onnx
import onnx_ir as ir
from onnxscript import nn

logger = logging.getLogger(__name__)

WEIGHTS_FILENAME = "model.onnx.data"
_CHUNK_BYTES = 1 << 20
_INLINE_THRESHOLD = 256


def split_paths(decoder: str) -> dict[str, str]:
    """Return canonical package-relative paths for the decoder pair."""
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", decoder) or decoder.endswith("."):
        raise ValueError(f"Invalid split decoder component name: {decoder!r}.")
    return {
        name: f"{decoder}/{name}.onnx" for name in (f"{decoder}_prefill", f"{decoder}_decode")
    }


def validate_split_abi(prefill: ir.Model, decode: ir.Model) -> None:
    """Reject mismatched state slots and nonstandard split graph interfaces."""
    common = {"input_ids", "position_ids", "attention_mask"}
    phase_slots: dict[str, dict[str, ir.Value]] = {}
    logits_signature = None
    for model, phase in ((prefill, "prefill"), (decode, "decode")):
        inputs = {value.name: value for value in model.graph.inputs}
        outputs = {value.name: value for value in model.graph.outputs}
        slots = {
            name.removeprefix("present."): value
            for name, value in outputs.items()
            if name is not None and name.startswith("present.")
        }
        expected_inputs = common | (
            {f"past_key_values.{slot}" for slot in slots} if phase == "decode" else set()
        )
        if inputs.keys() != expected_inputs or outputs.keys() != {
            "logits",
            *(f"present.{slot}" for slot in slots),
        }:
            raise ValueError(
                f"Unexpected {phase} inputs or outputs for split decoder: "
                f"inputs={list(inputs)}, outputs={list(outputs)}."
            )
        if not slots or set(slots) != {
            f"{index}.{kind}" for index in range(len(slots) // 2) for kind in ("key", "value")
        }:
            raise ValueError(f"Invalid {phase} KV slots for split decoder.")
        ids = inputs["input_ids"]
        positions = inputs["position_ids"]
        mask = inputs["attention_mask"]
        logits = outputs["logits"]
        if (
            any(
                v.dtype != ir.DataType.INT64 or v.shape is None or len(v.shape) != 2
                for v in (ids, positions, mask)
            )
            or ids.shape is None
            or ids.shape != positions.shape
            or mask.shape is None
            or mask.shape[0] != ids.shape[0]
            or (phase == "prefill" and ids.shape != mask.shape)
            or (phase == "decode" and ids.shape[1] != 1)
            or logits.shape is None
            or len(logits.shape) != 3
            or logits.shape[1] != 1
            or logits.shape[0] != ids.shape[0]
            or logits.dtype is None
        ):
            raise ValueError(f"Invalid {phase} token, mask or logits shape for split decoder.")
        signature = (logits.dtype, logits.shape[0], logits.shape[2])
        if logits_signature is not None and signature != logits_signature:
            raise ValueError("Split decoder logits have incompatible layouts.")
        logits_signature = signature
        if phase == "prefill" and any(
            v.shape is None or len(v.shape) != 4 or v.shape[2] != ids.shape[1]
            for v in slots.values()
        ):
            raise ValueError("Split prefill KV cache must cover the full physical prompt.")
        past = (
            {slot: inputs[f"past_key_values.{slot}"] for slot in slots}
            if phase == "decode"
            else {}
        )
        phase_slots[phase] = slots
        if past:
            phase_slots["past"] = past

    prompt_slots, next_slots, past_slots = (
        phase_slots["prefill"],
        phase_slots["decode"],
        phase_slots["past"],
    )
    if not (prompt_slots.keys() == next_slots.keys() == past_slots.keys()):
        raise ValueError("Split decoder prefill and decode KV slot names differ.")
    for slot in prompt_slots:
        slot_signature: tuple[ir.DataType, int | ir.SymbolicDim, int, int] | None = None
        for value in (prompt_slots[slot], past_slots[slot], next_slots[slot]):
            shape = value.shape
            if (
                shape is None
                or len(shape) != 4
                or not isinstance(shape[1], int)
                or not isinstance(shape[3], int)
                or min(shape[1], shape[3]) <= 0
                or isinstance(shape[2], int)
                or value.dtype is None
            ):
                raise ValueError(f"Split decoder KV slot {slot!r} is not ordinary dynamic KV.")
            current = (value.dtype, shape[0], shape[1], shape[3])
            if slot_signature is not None and slot_signature != current:
                raise ValueError(f"Split decoder KV slot {slot!r} has incompatible layouts.")
            slot_signature = current


class _HashingWriter:
    """File-like sink that hashes a tensor as it is written."""

    def __init__(self, stream: BinaryIO) -> None:
        self.stream = stream
        self.digest = hashlib.sha256()

    def write(self, data: bytes) -> int:
        self.digest.update(data)
        return self.stream.write(data)


def _equal_ranges(stream: BinaryIO, first: int, second: int, length: int) -> bool:
    for start in range(0, length, _CHUNK_BYTES):
        size = min(_CHUNK_BYTES, length - start)
        stream.seek(first + start)
        a = stream.read(size)
        stream.seek(second + start)
        if a != stream.read(size):
            return False
    return True


def _initializers(model: ir.Model) -> Iterator[ir.Value]:
    for graph in model.graphs():
        yield from graph.initializers.values()


def _reject_external_attributes(model: ir.Model) -> None:
    nodes = ir.traversal.RecursiveGraphIterator(model.graph)
    functions = (
        node
        for function in model.functions.values()
        for node in ir.traversal.RecursiveGraphIterator(function.graph)
    )
    for group in (nodes, functions):
        for node in group:
            for attr in node.attributes.values():
                if attr.is_ref():
                    continue
                tensors: tuple[ir.TensorProtocol, ...]
                if attr.type == ir.AttributeType.TENSOR:
                    tensors = (attr.as_tensor(),)
                elif attr.type == ir.AttributeType.TENSORS:
                    tensors = attr.as_tensors()
                else:
                    continue
                if any(isinstance(tensor, ir.ExternalTensor) for tensor in tensors):
                    raise ValueError("Split decoders cannot use external tensor attributes.")


@contextmanager
def externalize_split_weights(
    models: tuple[ir.Model, ir.Model], directory: Path
) -> Generator[dict[str, int], None, None]:
    """Assign shared ranges temporarily, keeping the caller's IR unchanged."""
    path = directory / WEIGHTS_FILENAME
    candidates: dict[tuple[ir.DataType, tuple[int, ...], int, bytes], list[int]] = {}
    identities: dict[int, int] = {}
    used: list[dict[int, int]] = [{}, {}]
    changed: dict[ir.Value, tuple[ir.TensorProtocol, ir.ExternalTensor]] = {}
    try:
        with path.open("x+b") as stream:
            end = 0
            for model, ranges in zip(models, used, strict=True):
                for value in _initializers(model):
                    tensor = value.const_value
                    if tensor is None:
                        raise ValueError(f"Missing split decoder initializer {value.name!r}.")
                    if (
                        tensor.dtype == ir.DataType.STRING
                        or tensor.nbytes == 0
                        or (
                            tensor.nbytes < _INLINE_THRESHOLD
                            and not isinstance(value, nn.Parameter)
                            and not isinstance(tensor, (ir.ExternalTensor, ir.LazyTensor))
                        )
                    ):
                        continue
                    tensor_shape = tuple(dim for dim in tensor.shape if isinstance(dim, int))
                    if len(tensor_shape) != len(tensor.shape):
                        raise ValueError(f"Non-concrete shape for initializer {value.name!r}.")
                    length = tensor.nbytes
                    offset = identities.get(id(tensor))
                    if offset is None:
                        stream.seek(end)
                        writer = _HashingWriter(stream)
                        if isinstance(tensor, ir.ExternalTensor):
                            tensor.tofile(writer)
                        else:
                            writer.write(tensor.tobytes())
                        if stream.tell() != end + length:
                            raise ValueError(
                                f"Invalid encoded byte length for split initializer {value.name!r}."
                            )
                        key = (
                            tensor.dtype,
                            tensor_shape,
                            length,
                            writer.digest.digest(),
                        )
                        offsets = candidates.setdefault(key, [])
                        for candidate in offsets:
                            if _equal_ranges(stream, candidate, end, length):
                                offset = candidate
                                stream.truncate(end)
                                break
                        else:
                            offset = end
                            offsets.append(offset)
                            end += length
                        identities[id(tensor)] = offset
                    ranges[offset] = length
                    assert value.name is not None
                    external = ir.ExternalTensor(
                        WEIGHTS_FILENAME,
                        offset,
                        length,
                        tensor.dtype,
                        shape=ir.Shape(tensor_shape),
                        name=value.name,
                        doc_string=tensor.doc_string,
                        metadata_props=dict(tensor.metadata_props),
                        base_dir=directory,
                    )
                    changed[value] = tensor, external
        prefill, decode = used
        stats = {
            "unique": end,
            "shared": sum(prefill[offset] for offset in prefill.keys() & decode.keys()),
            "prefill_only": sum(prefill[offset] for offset in prefill.keys() - decode.keys()),
            "decode_only": sum(decode[offset] for offset in decode.keys() - prefill.keys()),
        }
        logger.info(
            "Split external weights: %d unique bytes, %d shared bytes, "
            "%d prefill-only bytes, %d decode-only bytes",
            stats["unique"],
            stats["shared"],
            stats["prefill_only"],
            stats["decode_only"],
        )
        for value, (_, external) in changed.items():
            value.const_value = external
        yield stats
    finally:
        for value, (tensor, _) in changed.items():
            value.const_value = tensor


def load_split_graphs(
    root: Path, decoder: str, *, check_graphs: bool = False
) -> dict[str, ir.Model]:
    """Read graph metadata and verify exactly covered, compatible weight ranges."""
    paths = {name: root / path for name, path in split_paths(decoder).items()}
    weight_file = root / decoder / WEIGHTS_FILENAME
    for path in (*paths.values(), weight_file):
        if (
            path.parent.is_symlink()
            or path.is_symlink()
            or not path.is_file()
            or path.resolve().parent.parent != root.resolve()
            or path.stat().st_nlink != 1
        ):
            raise ValueError(f"Missing or invalid split package file: {path}.")
    file_size = weight_file.stat().st_size
    ranges: dict[int, tuple[int, ir.DataType, ir.Shape]] = {}
    models = {name: ir.load(path) for name, path in paths.items()}
    for model in models.values():
        _reject_external_attributes(model)
        for value in _initializers(model):
            tensor = value.const_value
            if not isinstance(tensor, ir.ExternalTensor):
                continue
            offset, length = tensor.offset, tensor.length
            if (
                tensor.location != WEIGHTS_FILENAME
                or offset is None
                or length is None
                or offset < 0
                or length <= 0
                or length != tensor.nbytes
                or offset + length > file_size
            ):
                raise ValueError(f"Invalid split external data range for {value.name!r}.")
            layout = (length, tensor.dtype, tensor.shape)
            if ranges.setdefault(offset, layout) != layout:
                raise ValueError(
                    f"Incompatible shared split external data at offset {offset}."
                )
    end = 0
    for offset, (length, _, _) in sorted(ranges.items()):
        if offset != end:
            raise ValueError(f"Split external data has a gap or overlap at offset {offset}.")
        end += length
    if end != file_size:
        raise ValueError("Split external data contains unreferenced bytes.")
    validate_split_abi(*models.values())
    if check_graphs:
        for path in paths.values():
            onnx.checker.check_model(str(path))
    return models
