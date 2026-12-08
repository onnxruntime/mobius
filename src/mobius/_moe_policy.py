# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Capability checks for sparse routed expert export."""

from __future__ import annotations

import onnx_ir as ir

from mobius._build_context import ep_capabilities, get_build_dtype, get_build_opset_version
from mobius._execution_providers import EpCapabilities


class SparseMoEExportError(NotImplementedError):
    """No supported selected-expert route exists for this export."""


def unsupported_moe(detail: str) -> SparseMoEExportError:
    return SparseMoEExportError(
        f"Sparse MoE export unavailable: {detail} "
        "Use a provider-qualified com.microsoft::MoE/QMoE or, for supported "
        "floating-point experts, enable experimental_opset29 with "
        "execution_provider='onnx-standard'. Dense expert execution and full "
        "packed expert-bank decoding are not supported."
    )


def require_grouped_moe() -> None:
    if get_build_opset_version() != 29:
        raise unsupported_moe(
            f"No exact native route for this layer on {ep_capabilities().name!r}."
        )


def supports_native_moe(*, packed: bool = False) -> bool:
    return native_moe_available(ep_capabilities(), get_build_dtype(), packed=packed)


def native_moe_available(caps: EpCapabilities, dtype: ir.DataType, *, packed: bool) -> bool:
    if not caps.supports_fused_moe:
        return False
    if dtype == ir.DataType.FLOAT:
        return True
    if caps.name == "cuda":
        return dtype in {ir.DataType.FLOAT16, ir.DataType.BFLOAT16}
    return packed and dtype == ir.DataType.FLOAT16


def reject_dense_moe_opt_in(value: bool | None = None) -> None:
    from mobius._flags import flags

    if value or flags.allow_dense_moe_experts:
        raise unsupported_moe(
            "Remove allow_dense_moe=True or MOBIUS_ALLOW_DENSE_MOE_EXPERTS; "
            "the dense fallback opt-in was removed."
        )
