# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Build-time EP context for components.

Provides a thread-safe, async-safe mechanism for components to query
EP capabilities during graph construction. Uses contextvars so
concurrent builds (threads, asyncio) are fully isolated.

Usage::

    from mobius._build_context import build_context, ep_capabilities, get_build_dtype

    # Components can read the active EP capabilities at any point:
    capabilities = ep_capabilities()
    if ir.DataType.FLOAT16 in capabilities.gqa_dtypes:
        ...  # emit GQA-specific ops

    # Build orchestration wraps graph construction in a context:
    with build_context(cuda_capabilities, ir.DataType.FLOAT16):
        pkg = task.build(module, config)
"""

from __future__ import annotations

import contextvars
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Literal

import onnx
import onnx_ir as ir

from mobius._constants import OPSET_VERSION
from mobius._execution_providers import EpCapabilities
from mobius._flags import flags

__all__ = [
    "build_context",
    "ep_capabilities",
    "get_build_dtype",
    "get_build_opset_version",
    "get_last_token_indices",
    "get_matmul_nbits_accuracy_level",
    "has_standard_op_schema",
    "is_prefill_prefix_pruning_enabled",
    "prefill_prefix_pruning",
    "validate_matmul_nbits_accuracy_level",
]

_DEFAULT_CAPABILITIES = EpCapabilities(name="default", supports_fused_moe=True)

_current_ep: contextvars.ContextVar[EpCapabilities] = contextvars.ContextVar(
    "mobius_ep_capabilities", default=_DEFAULT_CAPABILITIES
)
_current_dtype: contextvars.ContextVar[ir.DataType] = contextvars.ContextVar(
    "mobius_build_dtype", default=ir.DataType.FLOAT
)
_current_opset: contextvars.ContextVar[int] = contextvars.ContextVar(
    "mobius_build_opset", default=OPSET_VERSION
)
_matmul_nbits_accuracy_level: contextvars.ContextVar[int | None] = contextvars.ContextVar(
    "mobius_matmul_nbits_accuracy_level", default=None
)
_prune_prefill_prefix: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "mobius_prune_prefill_prefix", default=False
)
_last_token_indices: contextvars.ContextVar[ir.Value | None] = contextvars.ContextVar(
    "mobius_last_token_indices", default=None
)


@contextmanager
def build_context(
    capabilities: EpCapabilities,
    dtype: ir.DataType = ir.DataType.FLOAT,
    *,
    matmul_nbits_accuracy_level: int | None = None,
) -> Iterator[None]:
    """Activate EP capabilities for the duration of graph construction.

    The context is thread-safe and async-safe: each thread or coroutine
    maintains its own independent context stack.

    Args:
        capabilities: EP capability descriptor to activate. Typically obtained
            via ``ep_registry.require(execution_provider)``.
        dtype: Active build dtype. Defaults to ``ir.DataType.FLOAT``.
        matmul_nbits_accuracy_level: Override every emitted ``MatMulNBits``
            accuracy level (0 through 4), regardless of weight bit width.
            ``None`` preserves the EP-specific defaults.

    Example::

        from mobius._build_context import build_context
        from mobius._execution_providers import ep_registry

        capabilities = ep_registry.require("cuda")
        with build_context(capabilities, ir.DataType.FLOAT16):
            pkg = task.build(module, config)
    """
    validate_matmul_nbits_accuracy_level(matmul_nbits_accuracy_level)
    capabilities_token = _current_ep.set(capabilities)
    dtype_token = _current_dtype.set(dtype)
    accuracy_token = _matmul_nbits_accuracy_level.set(matmul_nbits_accuracy_level)
    opset_token = _current_opset.set(
        29
        if flags.experimental_opset29 and not capabilities.supports_fused_moe
        else OPSET_VERSION
    )
    try:
        yield
    finally:
        _current_ep.reset(capabilities_token)
        _current_dtype.reset(dtype_token)
        _matmul_nbits_accuracy_level.reset(accuracy_token)
        _current_opset.reset(opset_token)


def get_build_opset_version() -> int:
    """Return the opset snapshotted at build-context entry, or the default outside it.

    The public inliner rejects mismatched function/model opsets. Snapshotting
    prevents nested flag overrides during a build from mixing those versions.
    """
    return _current_opset.get()


def has_standard_op_schema(op_type: str, opset_version: int) -> bool:
    """Check whether the installed ONNX exposes an operator at the target opset."""
    return onnx.defs.has(op_type, opset_version)


def validate_matmul_nbits_accuracy_level(level: int | None) -> None:
    """Reject values outside the ORT ``MatMulNBits`` accuracy-level domain."""
    if level is not None and (type(level) is not int or not 0 <= level <= 4):
        raise ValueError("matmul_nbits_accuracy_level must be an integer from 0 to 4 or None")


def get_matmul_nbits_accuracy_level() -> int | None:
    """Return the explicit override, or ``None`` to preserve EP defaults."""
    return _matmul_nbits_accuracy_level.get()


def ep_capabilities() -> EpCapabilities:
    """Return the active EP capabilities.

    Returns the default descriptor (no fusion, portable ONNX) when
    no :func:`build_context` is active.

    Example::

        from mobius._build_context import ep_capabilities
        import onnx_ir as ir

        capabilities = ep_capabilities()
        if ir.DataType.FLOAT16 in capabilities.gqa_dtypes:
            # emit GQA with fp16 inputs
            ...
    """
    return _current_ep.get()


def get_build_dtype() -> ir.DataType:
    """Return the active build dtype.

    Returns ``ir.DataType.FLOAT`` when no :func:`build_context` is active.

    Example::

        from mobius._build_context import get_build_dtype

        dtype = get_build_dtype()
        if dtype == ir.DataType.BFLOAT16:
            ...
    """
    return _current_dtype.get()


PrefillPrefixPruning = bool | Literal["runtime"]
"""``prune_prefill_prefix`` policy.

``False`` keeps every logit, ``True`` keeps the last physical sequence
position, and ``"runtime"`` keeps a caller-provided position per sequence
through an INT32 ``last_token_indices`` ``[batch, 1, 1]`` graph input.
"""


def normalize_prefill_prefix_pruning(value: object) -> PrefillPrefixPruning:
    """Validate a ``prune_prefill_prefix`` value and return it unchanged."""
    if value is False or value is True or value == "runtime":
        return value  # type: ignore[return-value]
    raise ValueError(f"prune_prefill_prefix must be False, True, or 'runtime'; got {value!r}")


@contextmanager
def prefill_prefix_pruning(
    enabled: bool, last_token_indices: ir.Value | None = None
) -> Iterator[None]:
    """Enable or disable prefill token-prefix pruning during graph construction.

    With *last_token_indices*, models keep that position per sequence instead of
    the last physical position.
    """
    if last_token_indices is not None and not enabled:
        raise ValueError("last_token_indices requires prefill prefix pruning to be enabled.")
    token = _prune_prefill_prefix.set(enabled)
    indices_token = _last_token_indices.set(last_token_indices)
    try:
        yield
    finally:
        _last_token_indices.reset(indices_token)
        _prune_prefill_prefix.reset(token)


def is_prefill_prefix_pruning_enabled() -> bool:
    """Return whether the active task discards prefill tokens before the final token."""
    return _prune_prefill_prefix.get()


def get_last_token_indices() -> ir.Value | None:
    """Return the active runtime ``last_token_indices`` graph input, if any."""
    return _last_token_indices.get()
