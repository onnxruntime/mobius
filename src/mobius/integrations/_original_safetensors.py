# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Integrity-sealed ONNX packages referencing unchanged original safetensors."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict

import onnx_ir as ir

if TYPE_CHECKING:
    from mobius._model_package import ModelPackage

_MANIFEST = "original-safetensors.json"
_SOURCES = "mobius.original_safetensors.sources"
_BINDINGS = "mobius.original_safetensors.bindings"
_FORMAT = "mobius.original-safetensors.v1"


class _Source(TypedDict):
    size: int
    sha256: str


class _Binding(TypedDict):
    location: str
    offset: int
    length: int
    dtype: int
    shape: list[int]


def _name(value: object) -> str:
    if (
        not isinstance(value, str)
        or not value
        or value in {".", ".."}
        or any(c in value for c in "/\\:")
    ):
        raise ValueError(f"Unsafe original-safetensors filename: {value!r}")
    return value


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    before = path.stat()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
        after.st_size,
        after.st_mtime_ns,
        after.st_ctime_ns,
    ):
        raise ValueError(f"Original safetensors changed while hashing: {path}")
    return digest.hexdigest()


def _source_name(value: object) -> str:
    name = _name(value)
    if name.casefold() in {_MANIFEST, ".original-safetensors.lock"}:
        raise ValueError(f"Reserved original-safetensors source filename: {name}")
    return name


def _bindings(model: ir.Model) -> dict[str, _Binding]:
    result: dict[str, _Binding] = {}
    for index, graph in enumerate(model.graphs()):
        for name, value in graph.initializers.items():
            tensor = value.const_value
            if not isinstance(tensor, ir.ExternalTensor):
                continue
            location = _source_name(str(tensor.location))
            shape = []
            for dimension in tensor.shape:
                if not isinstance(dimension, int) or dimension < 0:
                    raise ValueError(f"Original initializer requires concrete shape: {name}")
                shape.append(dimension)
            expected = math.ceil(math.prod(shape) * tensor.dtype.bitwidth / 8)
            if tensor.offset is None or tensor.offset < 0 or tensor.length != expected:
                raise ValueError(f"Invalid original-safetensors byte range: {name}")
            result[f"{index}:{name}"] = {
                "location": location,
                "offset": tensor.offset,
                "length": expected,
                "dtype": int(tensor.dtype),
                "shape": shape,
            }
    return result


def attach_original_safetensors(package: ModelPackage, paths: list[Path]) -> None:
    """Seal exact source files and external initializer ranges without copying."""
    roots = {path.absolute().parent for path in paths}
    if len(roots) != 1 or len({path.name for path in paths}) != len(paths):
        raise ValueError("Original safetensors must have unique names in one directory")
    sources: dict[str, _Source] = {}
    for path in paths:
        if not path.is_file():
            raise ValueError(f"Missing original safetensors: {path}")
        sources[_source_name(path.name)] = {
            "size": path.stat().st_size,
            "sha256": _digest(path),
        }
    for model in package.values():
        bindings = _bindings(model)
        for binding in bindings.values():
            source = sources.get(binding["location"])
            if source is None or binding["offset"] + binding["length"] > source["size"]:
                raise ValueError("Original safetensors binding is outside its source")
        model.metadata_props[_SOURCES] = json.dumps(sources, sort_keys=True)
        model.metadata_props[_BINDINGS] = json.dumps(bindings, sort_keys=True)
    package.original_safetensors_directory = str(next(iter(roots)))
    package.register_lazy_source_artifacts(files=paths, directories=list(roots))


def is_original_safetensors(package: ModelPackage) -> bool:
    return any(_SOURCES in model.metadata_props for model in package.values())


def _validate(package: ModelPackage, root: Path) -> dict[str, _Source]:
    sources: dict[str, _Source] | None = None
    for model in package.values():
        records = json.loads(model.metadata_props[_SOURCES])
        if not isinstance(records, dict):
            raise TypeError("Original safetensors source records must be an object")
        bindings = json.loads(model.metadata_props[_BINDINGS])
        if _bindings(model) != bindings:
            raise ValueError("Original safetensors initializer bindings changed")
        if sources is not None and records != sources:
            raise ValueError("Components disagree about original safetensors sources")
        sources = records
        if model.metadata_props.get("mobius.gguf.original_external_data") == "1":
            from mobius.integrations.gguf._packed import _validate_source_initializers

            _validate_source_initializers(model)
    if not sources:
        raise ValueError("Original safetensors source records are missing")
    for name, record in sources.items():
        path = root / _source_name(name)
        if (
            not isinstance(record, dict)
            or set(record) != {"size", "sha256"}
            or type(record["size"]) is not int
            or record["size"] < 0
            or not isinstance(record["sha256"], str)
            or re.fullmatch(r"[a-f0-9]{64}", record["sha256"]) is None
            or not path.is_file()
            or path.stat().st_size != record["size"]
            or _digest(path) != record["sha256"]
        ):
            raise ValueError(f"Original safetensors changed or missing: {name}")
    for model in package.values():
        for binding in _bindings(model).values():
            source = sources.get(binding["location"])
            if source is None or binding["offset"] + binding["length"] > source["size"]:
                raise ValueError("Original safetensors initializer is outside its source")
    return sources


def save_original_safetensors(
    package: ModelPackage,
    directory: str | Path,
    *,
    external_data: str,
    max_shard_size_bytes: int | None,
) -> None:
    """Commit graphs first and the manifest last; never rewrite source bytes."""
    root = Path(directory).absolute()
    if external_data != "onnx" or max_shard_size_bytes is not None:
        raise ValueError("Original safetensors cannot be converted or resharded")
    if package.mtp_head is not None or package.policy_components or package.adapter_artifacts:
        raise ValueError("Original-safetensors save requires explicit flat components")
    if package.original_safetensors_directory is None or root != Path(
        package.original_safetensors_directory
    ):
        raise ValueError("Save beside the original safetensors; source copying is disabled")
    lock = root / ".original-safetensors.lock"
    descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    try:
        sources = _validate(package, root)
        generation = uuid.uuid4().hex
        entries = {
            name: f"original-{generation}-{index}.onnx" for index, name in enumerate(package)
        }
        with tempfile.TemporaryDirectory(dir=root, prefix=".original-safetensors-") as staging:
            stage = Path(staging)
            for name, filename in entries.items():
                ir.save(package[name], stage / filename)
            manifest = {
                "format": _FORMAT,
                "sources": sources,
                "models": entries,
                "graphs": {name: _digest(stage / file) for name, file in entries.items()},
                "reports": {
                    "quantization": (
                        None
                        if package.gguf_quantization_report is None
                        else package.gguf_quantization_report.to_dict()
                    ),
                    "export": (
                        None
                        if package.export_report is None
                        else package.export_report.to_dict()
                    ),
                    "weight_loading": package.weight_loading_report,
                },
            }
            (stage / _MANIFEST).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            for filename in entries.values():
                os.replace(stage / filename, root / filename)
            os.replace(stage / _MANIFEST, root / _MANIFEST)
    finally:
        os.close(descriptor)
        lock.unlink()


def load_original_safetensors(
    directory: str | Path, package_class: type[ModelPackage]
) -> ModelPackage:
    """Load only the committed generation, validating source and graph identity."""
    root = Path(directory).absolute()
    if (root / ".original-safetensors.lock").exists():
        raise ValueError("Original-safetensors package publication is in progress")
    path = root / _MANIFEST
    if path.is_symlink() or not path.is_file():
        raise ValueError("Original-safetensors manifest must be a regular file")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("format") != _FORMAT or not manifest.get("models"):
        raise ValueError("Invalid original-safetensors manifest")
    models = {}
    for component, filename in manifest["models"].items():
        model_path = root / _name(filename)
        if (
            model_path.is_symlink()
            or not model_path.is_file()
            or _digest(model_path) != manifest["graphs"][component]
        ):
            raise ValueError("Original-safetensors graph is missing or changed")
        models[component] = ir.load(model_path)
    package = package_class(models)
    if _validate(package, root) != manifest["sources"]:
        raise ValueError("Original-safetensors manifest and graph source identities differ")
    package.original_safetensors_directory = str(root)
    package.register_lazy_source_artifacts(
        files=[root / _source_name(name) for name in manifest["sources"]],
        directories=[root],
    )
    reports = manifest.get("reports", {})
    if reports.get("quantization") is not None:
        from mobius.integrations.gguf._quantization_report import GGUFQuantizationReport

        package.gguf_quantization_report = GGUFQuantizationReport.from_dict(
            reports["quantization"]
        )
    if reports.get("export") is not None:
        from mobius._export_report import ComponentExportReport

        package.export_report = ComponentExportReport.from_dict(reports["export"])
    package.weight_loading_report = reports.get("weight_loading")
    return package
