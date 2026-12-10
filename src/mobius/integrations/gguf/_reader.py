# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""GGUF file reading and metadata/tensor extraction.

Wraps the ``gguf`` package's :class:`GGUFReader` to provide a clean
interface for reading GGUF model files. The main class is
:class:`GGUFModel`, which parses a ``.gguf`` file into structured
metadata and provides lazy tensor access with dequantization.

Example::

    from mobius.integrations.gguf._reader import GGUFModel

    model = GGUFModel("path/to/model.gguf")
    print(model.architecture)   # 'llama'
    print(model.metadata)       # {'llama.embedding_length': 4096, ...}

    for name, array in model.tensor_items():
        print(name, array.shape, array.dtype)
"""

from __future__ import annotations

__all__ = ["GGUFModel"]

import hashlib
import logging
import mmap
import os
import stat
import threading
from array import array
from collections.abc import Callable, Generator, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, cast

import numpy as np

from mobius.integrations.gguf._header import _gguf_architecture_from_header

logger = logging.getLogger(__name__)


def _descriptor_change_time(descriptor: int, source_stat: os.stat_result) -> int:
    if os.name != "nt":
        return source_stat.st_ctime_ns

    import ctypes
    import msvcrt

    class _FileBasicInfo(ctypes.Structure):
        _fields_ = [
            ("creation_time", ctypes.c_int64),
            ("last_access_time", ctypes.c_int64),
            ("last_write_time", ctypes.c_int64),
            ("change_time", ctypes.c_int64),
            ("file_attributes", ctypes.c_uint32),
        ]

    basic_info = _FileBasicInfo()
    get_file_information = ctypes.windll.kernel32.GetFileInformationByHandleEx
    get_file_information.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_uint32,
    ]
    get_file_information.restype = ctypes.c_int
    handle = msvcrt.get_osfhandle(descriptor)
    if not get_file_information(
        handle,
        0,  # FileBasicInfo
        ctypes.byref(basic_info),
        ctypes.sizeof(basic_info),
    ):
        raise ctypes.WinError()
    return basic_info.change_time


def _descriptor_identity(descriptor: int) -> tuple[int, int, int, int, int]:
    source_stat = os.fstat(descriptor)
    return (
        source_stat.st_dev,
        source_stat.st_ino,
        source_stat.st_size,
        source_stat.st_mtime_ns,
        _descriptor_change_time(descriptor, source_stat),
    )


def _path_matches_source_identity(
    path: Path,
    expected_identity: tuple[int, int, int, int, int],
    *,
    follow_symlinks: bool,
) -> bool:
    try:
        with _open_regular_descriptor(path, follow_symlinks=follow_symlinks) as descriptor:
            return _descriptor_identity(descriptor) == expected_identity
    except OSError:
        return False


@contextmanager
def _open_regular_descriptor(
    path: Path, *, follow_symlinks: bool = False
) -> Generator[int, None, None]:
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NONBLOCK", 0)
    if not follow_symlinks:
        flags |= getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
    except FileNotFoundError:
        raise FileNotFoundError(f"GGUF file not found: {path}") from None
    try:
        yield descriptor
    finally:
        os.close(descriptor)


def _parse_field_value(field) -> Any:
    """Extract a Python value from a :class:`gguf.ReaderField`.

    Handles scalars (int, float, bool), strings, and arrays.
    Mirrors the logic in ``transformers.integrations.ggml._gguf_parse_value``.
    """
    from gguf import GGUFValueType

    types = field.types
    if not types:
        return None

    first_type = types[0]

    # Array: first type is ARRAY, element type is types[1]
    if first_type == GGUFValueType.ARRAY:
        element_type = types[1] if len(types) > 1 else None
        return _parse_array(field.data, field.parts, element_type)

    # Scalar / string
    return _parse_scalar(field.parts, first_type)


def _parse_scalar(parts: list, value_type) -> Any:
    """Parse a single scalar value from field parts."""
    from gguf import GGUFValueType

    # parts[-1] holds the value data as a numpy array
    value_data = parts[-1]

    if value_type in (
        GGUFValueType.UINT8,
        GGUFValueType.INT8,
        GGUFValueType.UINT16,
        GGUFValueType.INT16,
        GGUFValueType.UINT32,
        GGUFValueType.INT32,
        GGUFValueType.UINT64,
        GGUFValueType.INT64,
    ):
        return int(value_data[0])
    if value_type in (GGUFValueType.FLOAT32, GGUFValueType.FLOAT64):
        return float(value_data[0])
    if value_type == GGUFValueType.BOOL:
        return bool(value_data[0])
    if value_type == GGUFValueType.STRING:
        return array("B", list(value_data)).tobytes().decode()

    return value_data


def _parse_array(data: list[int], parts: list, element_type) -> list[Any]:
    """Parse an array field into a Python list."""
    from gguf import GGUFValueType

    if element_type == GGUFValueType.STRING:
        # String arrays: `data` holds the value-part indices (skipping the field
        # key name and length-prefix parts), exactly like the numeric path below.
        # Iterating parts directly would wrongly include the field key name as the
        # first element, shifting every string by one.
        result = []
        for idx in data:
            part = parts[idx]
            result.append(array("B", list(part)).tobytes().decode("utf-8"))
        return result

    # Numeric arrays: data indices point into the parts list
    if element_type in (
        GGUFValueType.UINT8,
        GGUFValueType.INT8,
        GGUFValueType.UINT16,
        GGUFValueType.INT16,
        GGUFValueType.UINT32,
        GGUFValueType.INT32,
        GGUFValueType.UINT64,
        GGUFValueType.INT64,
    ):
        return [int(parts[idx][0]) for idx in data]
    if element_type in (GGUFValueType.FLOAT32, GGUFValueType.FLOAT64):
        return [float(parts[idx][0]) for idx in data]
    if element_type == GGUFValueType.BOOL:
        return [bool(parts[idx][0]) for idx in data]

    return [parts[idx] for idx in data]


class GGUFModel:
    """Parsed GGUF file with metadata and tensor access.

    This class reads a ``.gguf`` file and provides:

    - :attr:`architecture` — the model architecture name (e.g. ``'llama'``)
    - :attr:`metadata` — all GGUF key-value metadata as a Python dict
    - :meth:`tensor_items` — iterate over ``(name, numpy_array)`` pairs
    - :meth:`get_tensor` — get a single dequantized tensor by name

    Tensors are dequantized lazily via ``gguf.dequantize()``. For
    unquantized types (F32, F16), the raw data is returned directly.
    BF16 tensors go through ``dequantize()`` and are returned as
    float32 (numpy has no native bfloat16 dtype).

    Args:
        path: Path to the ``.gguf`` file.
    """

    def __init__(self, path: str | Path, *, follow_symlinks: bool = True) -> None:
        try:
            from gguf import GGUFReader
        except ImportError as e:
            raise ImportError(
                "The 'gguf' package is required for GGUF support. "
                "Install it with: pip install gguf"
            ) from e

        self._path = Path(path)
        self._follow_source_symlinks = follow_symlinks
        with _open_regular_descriptor(
            self._path, follow_symlinks=follow_symlinks
        ) as descriptor:
            source_stat = os.fstat(descriptor)
            if not stat.S_ISREG(source_stat.st_mode):
                raise FileNotFoundError(f"GGUF file not found: {self._path}")
            source_identity = _descriptor_identity(descriptor)
            if source_stat.st_size < 24:
                raise ValueError(
                    f"{str(self._path)!r} does not begin with a valid GGUF header."
                )
            with os.fdopen(os.dup(descriptor), "rb") as stream:
                with mmap.mmap(stream.fileno(), length=0, access=mmap.ACCESS_READ) as mapped:
                    _gguf_architecture_from_header(
                        mapped,
                        source=str(self._path),
                        require_architecture=False,
                    )
                stream.seek(0)
                self._reader = GGUFReader(cast(Any, stream))
                stream.seek(0)
                header = stream.read(8)
            if _descriptor_identity(descriptor) != source_identity:
                raise ValueError("GGUF source changed while the reader was opening it")
            with _open_regular_descriptor(
                self._path,
                follow_symlinks=follow_symlinks,
            ) as path_descriptor:
                if _descriptor_identity(path_descriptor) != source_identity:
                    raise ValueError(
                        "GGUF source path changed while the reader was opening it"
                    )
            if len(header) != 8 or header[:4] != b"GGUF":
                raise ValueError(f"Invalid GGUF header in {self._path}")
            little_version = int.from_bytes(header[4:], byteorder="little")
            format_version = (
                little_version
                if little_version <= 0xFFFF
                else int.from_bytes(header[4:], byteorder="big")
            )
            # Build tensor name → index map for O(1) lookup
            tensor_index = {t.name: i for i, t in enumerate(self._reader.tensors)}
            source_descriptor = os.dup(descriptor)
        self._source_descriptor: int | None = source_descriptor
        self._source_lock = threading.Lock()
        self._source_identity = source_identity
        self._format_version = format_version
        self._metadata: dict[str, Any] | None = None
        self._tensor_index: dict[str, int] = tensor_index

    @property
    def format_version(self) -> int:
        """GGUF container version parsed from the file header."""
        return self._format_version

    def source_matches_path(self, path: str | Path | None = None) -> bool:
        """Return whether the path still names the exact file opened by this reader."""
        try:
            descriptor = self._source_descriptor
            if descriptor is None or _descriptor_identity(descriptor) != self._source_identity:
                return False
            logical_path = self._path if path is None else Path(path)
            with _open_regular_descriptor(
                logical_path,
                follow_symlinks=self._follow_source_symlinks,
            ) as path_descriptor:
                return _descriptor_identity(path_descriptor) == self._source_identity
        except OSError:
            return False

    @property
    def source_identity(self) -> tuple[int, int, int, int, int]:
        """Filesystem identity captured while this reader was opened."""
        return self._source_identity

    @contextmanager
    def open_source_descriptor(self) -> Generator[int, None, None]:
        """Yield a serialized descriptor duplicate pinned to this reader."""
        with self._source_lock:
            descriptor = self._source_descriptor
            if descriptor is None:
                raise ValueError("GGUF source is already closed")
            duplicate = os.dup(descriptor)
            try:
                yield duplicate
            finally:
                os.close(duplicate)

    @property
    def source_size(self) -> int:
        """Size of the unchanged descriptor backing this reader."""
        descriptor = self._source_descriptor
        if descriptor is None or _descriptor_identity(descriptor) != self._source_identity:
            raise ValueError("GGUF source changed after its reader was opened")
        return os.fstat(descriptor).st_size

    def source_sha256(self, *, chunk_size: int = 1 << 20) -> str:
        """Hash the unchanged descriptor backing this reader."""
        with self.open_source_descriptor() as descriptor:
            if _descriptor_identity(descriptor) != self._source_identity:
                raise ValueError("GGUF source changed after its reader was opened")
            os.lseek(descriptor, 0, os.SEEK_SET)
            digest = hashlib.sha256()
            while chunk := os.read(descriptor, chunk_size):
                digest.update(chunk)
            if _descriptor_identity(descriptor) != self._source_identity:
                raise ValueError("GGUF source changed while its checksum was computed")
            return digest.hexdigest()

    def read_source_range(self, offset: int, length: int) -> bytes:
        """Read one exact byte range from the unchanged pinned source."""
        if offset < 0 or length < 0:
            raise ValueError("GGUF source range offset and length must be non-negative")
        with self.open_source_descriptor() as descriptor:
            if _descriptor_identity(descriptor) != self._source_identity:
                raise ValueError("GGUF source changed after its reader was opened")
            os.lseek(descriptor, offset, os.SEEK_SET)
            chunks: list[bytes] = []
            remaining = length
            while remaining:
                chunk = os.read(descriptor, min(remaining, 1 << 20))
                if not chunk:
                    break
                chunks.append(chunk)
                remaining -= len(chunk)
            if _descriptor_identity(descriptor) != self._source_identity:
                raise ValueError("GGUF source changed while a tensor range was read")
            return b"".join(chunks)

    def close(self) -> None:
        """Release the retained source descriptor."""
        lock = getattr(self, "_source_lock", None)
        if lock is None:
            descriptor = getattr(self, "_source_descriptor", None)
            if descriptor is not None:
                os.close(descriptor)
                self._source_descriptor = None
            return
        with lock:
            descriptor = self._source_descriptor
            if descriptor is not None:
                os.close(descriptor)
                self._source_descriptor = None

    def __del__(self) -> None:
        self.close()

    @property
    def architecture(self) -> str:
        """Model architecture name (e.g. ``'llama'``, ``'qwen2'``)."""
        field = self._reader.get_field("general.architecture")
        if field is None:
            raise ValueError("GGUF file missing 'general.architecture' metadata key")
        return _parse_field_value(field)

    @property
    def metadata(self) -> dict[str, Any]:
        """All GGUF metadata key-value pairs as a Python dict.

        Keys are the full GGUF key strings (e.g.
        ``'llama.embedding_length'``). Values are parsed into
        native Python types (int, float, str, bool, list).
        """
        if self._metadata is None:
            self._metadata = {}
            for key, field in self._reader.fields.items():
                try:
                    self._metadata[key] = _parse_field_value(field)
                except Exception as error:
                    if key.startswith("tokenizer."):
                        raise ValueError(
                            f"Failed to parse GGUF tokenizer metadata field {key!r}"
                        ) from error
                    logger.debug("Failed to parse GGUF field '%s'", key)
        return self._metadata

    def get_metadata(self, key: str, default: Any = None) -> Any:
        """Get a single metadata value by key.

        Args:
            key: The full GGUF metadata key
                (e.g. ``'llama.embedding_length'``).
            default: Value to return if the key is not found.

        Returns:
            The parsed metadata value, or *default* if not found.
        """
        field = self._reader.get_field(key)
        if field is None:
            return default
        try:
            return _parse_field_value(field)
        except Exception:
            logger.debug("Failed to parse GGUF field '%s'", key)
            return default

    @property
    def tensor_names(self) -> list[str]:
        """List of all tensor names in the GGUF file."""
        return list(self._tensor_index.keys())

    @property
    def num_tensors(self) -> int:
        """Number of tensors in the GGUF file."""
        return len(self._tensor_index)

    def reader_tensors(self):
        """Underlying ``gguf.ReaderTensor`` records (``name``/``shape``/``tensor_type``).

        Exposed so callers that previously reached into the private
        ``_reader.tensors`` list keep working across a single file *and* a
        multi-shard :class:`~mobius.integrations.gguf._shard_set.GgufShardSet`,
        which yields the records of every shard in order.
        """
        return list(self._reader.tensors)

    def _tensor_source(self, name: str) -> tuple[Callable[[int, int], bytes], int, Any]:
        """Return the pinned range reader, data-section offset, and tensor record."""
        if name not in self._tensor_index:
            raise KeyError(f"Tensor '{name}' not found in GGUF file.")
        return (
            self.read_source_range,
            int(self._reader.data_offset),
            self._reader.get_tensor(self._tensor_index[name]),
        )

    @property
    def is_little_endian(self) -> bool:
        """Whether raw tensor payloads use ONNX-compatible little-endian bytes."""
        return getattr(self._reader.endianess, "name", None) == "LITTLE"

    def _dequantize_tensor(self, tensor) -> np.ndarray:
        """Dequantize a single :class:`ReaderTensor` to a numpy array.

        For unquantized types (F32, F16), returns the raw data reshaped
        to numpy row-major order. For all other types (quantized and
        BF16), delegates to ``gguf.dequantize()`` which returns float32.

        Args:
            tensor: A ``gguf.ReaderTensor`` from the underlying reader.

        Returns:
            Numpy array in row-major shape order.
        """
        # GGUF stores shape in GGML (column-major) order; reverse
        # to get numpy (row-major) shape.
        np_shape = tuple(reversed(tensor.shape))
        return self.dequantize_raw_tensor(tensor.data, tensor.tensor_type, np_shape)

    def dequantize_raw_tensor(
        self,
        raw_data: np.ndarray,
        quant_type: Any,
        np_shape: tuple[int, ...],
    ) -> np.ndarray:
        """Dequantize raw GGUF tensor data into its logical numpy shape.

        K-quant blocks are contiguous over the flattened tensor and may cross
        logical row boundaries. Delegating the complete raw array to gguf's
        reference dequantizer before reshaping preserves that layout.
        """
        from gguf import GGMLQuantizationType, dequantize

        if quant_type in (GGMLQuantizationType.F32, GGMLQuantizationType.F16):
            return raw_data.reshape(np_shape)
        # All other types (quantized, BF16) go through dequantize().
        # BF16 is intentionally NOT in the fast path above because
        # numpy has no native bfloat16 dtype — the gguf library's
        # dequantize() converts BF16 bytes to float32.
        return dequantize(raw_data, quant_type).reshape(np_shape)

    def tensor_items(self) -> Iterator[tuple[str, np.ndarray]]:
        """Iterate over ``(name, dequantized_array)`` pairs.

        Each tensor is dequantized to float32 (for quantized and BF16
        types) or returned as-is (for F32/F16). Shapes follow the
        numpy (row-major) convention — GGUF's reversed shape is
        corrected automatically.

        Yields:
            Tuples of ``(tensor_name, numpy_array)``.
        """
        for tensor in self._reader.tensors:
            yield tensor.name, self._dequantize_tensor(tensor)

    def tensor_items_raw(
        self,
    ) -> Iterator[tuple[str, np.ndarray, Any, tuple[int, ...]]]:
        """Iterate over raw tensor data without dequantization.

        Used by the quantized import path to access raw GGUF block
        data for repacking into MatMulNBits format.

        Yields:
            Tuples of ``(name, raw_data, quant_type, np_shape)`` where:

            - *name*: GGUF tensor name
            - *raw_data*: Raw tensor storage. Quantized K-blocks are
              contiguous over the flattened logical tensor and are not
              independently padded at row boundaries.
            - *quant_type*: :class:`gguf.GGMLQuantizationType` value
            - *np_shape*: Logical shape in numpy (row-major) order
        """
        for tensor in self._reader.tensors:
            np_shape = tuple(reversed(tensor.shape))
            yield tensor.name, tensor.data, tensor.tensor_type, np_shape

    def get_tensor(self, name: str) -> np.ndarray:
        """Get a single dequantized tensor by name.

        Args:
            name: The GGUF tensor name
                (e.g. ``'blk.0.attn_q.weight'``).

        Returns:
            The dequantized tensor as a numpy array.

        Raises:
            KeyError: If the tensor name is not found.
        """
        if name not in self._tensor_index:
            raise KeyError(
                f"Tensor '{name}' not found in GGUF file. "
                f"Available: {self.tensor_names[:10]}..."
            )
        tensor = self._reader.get_tensor(self._tensor_index[name])
        return self._dequantize_tensor(tensor)

    def get_tensor_type(self, name: str) -> Any:
        """Get the quantization type of a tensor.

        Args:
            name: The GGUF tensor name.

        Returns:
            The :class:`gguf.GGMLQuantizationType` enum value.

        Raises:
            KeyError: If the tensor name is not found.
        """
        if name not in self._tensor_index:
            raise KeyError(f"Tensor '{name}' not found in GGUF file.")
        return self._reader.get_tensor(self._tensor_index[name]).tensor_type

    def tensor_storage_range(self, name: str) -> tuple[int, int, str]:
        """Return the exact file offset, byte length, and qtype for a tensor."""
        if name not in self._tensor_index:
            raise KeyError(f"Tensor '{name}' not found in GGUF file.")
        tensor = self._reader.get_tensor(self._tensor_index[name])
        return (
            int(tensor.data_offset),
            int(tensor.n_bytes),
            str(getattr(tensor.tensor_type, "name", tensor.tensor_type)),
        )

    @property
    def source_models(self) -> tuple[GGUFModel, ...]:
        """Opened source files, including files without tensor payloads."""
        return (self,)

    def tensor_source_model(self, name: str) -> GGUFModel:
        """Return the file owning a tensor, without reading its payload."""
        if name not in self._tensor_index:
            raise KeyError(f"Tensor {name!r} not found in GGUF file.")
        return self

    def get_tensor_shape(self, name: str) -> tuple[int, ...]:
        """Get a tensor's logical numpy shape without reading its payload."""
        if name not in self._tensor_index:
            raise KeyError(f"Tensor '{name}' not found in GGUF file.")
        tensor = self._reader.get_tensor(self._tensor_index[name])
        return tuple(int(dim) for dim in reversed(tensor.shape))

    def __repr__(self) -> str:
        arch = self.architecture if self._reader else "?"
        n_tensors = len(self._tensor_index)
        return f"GGUFModel(path='{self._path}', arch='{arch}', tensors={n_tensors})"
