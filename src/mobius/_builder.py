# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Core ONNX graph construction.

This ecosystem-agnostic module builds :class:`~mobius._model_package.ModelPackage`
instances from ``onnxscript.nn.Module`` objects. Hugging Face Transformers and
Diffusers discovery, configuration, and weight loading live under
:mod:`mobius.integrations`.
"""

from __future__ import annotations

__all__ = [
    "DTYPE_MAP",
    "build_from_module",
    "resolve_dtype",
]

import logging

import onnx_ir as ir
import torch
from onnx_ir import tensor_adapters
from onnxscript import nn

from mobius._build_context import (
    PrefillPrefixPruning,
    build_context,
    normalize_prefill_prefix_pruning,
)
from mobius._component_manifest import ComponentManifest
from mobius._component_quantization import configure_component_quantization
from mobius._configs import BaseModelConfig
from mobius._execution_providers import ep_registry
from mobius._flags import flags
from mobius._model_package import ModelPackage
from mobius._optimizations import optimize_model, validate_standard_onnx
from mobius.tasks import ModelTask, get_task

logger = logging.getLogger(__name__)


DTYPE_MAP: dict[str, ir.DataType] = {
    "f32": ir.DataType.FLOAT,
    "float32": ir.DataType.FLOAT,
    "f16": ir.DataType.FLOAT16,
    "float16": ir.DataType.FLOAT16,
    "bf16": ir.DataType.BFLOAT16,
    "bfloat16": ir.DataType.BFLOAT16,
}


def resolve_dtype(dtype: str | ir.DataType | None) -> ir.DataType | None:
    """Resolve a dtype string to an ``ir.DataType``."""
    if dtype is None or isinstance(dtype, ir.DataType):
        return dtype
    if dtype not in DTYPE_MAP:
        raise ValueError(f"Unknown dtype '{dtype}'. Available: {sorted(DTYPE_MAP)}")
    return DTYPE_MAP[dtype]


def _cast_module_dtype(module: nn.Module, dtype: ir.DataType) -> None:
    """Cast FLOAT module parameters to *dtype* before graph construction."""
    if dtype == ir.DataType.FLOAT:
        return
    torch_dtype = tensor_adapters.to_torch_dtype(dtype)
    for param in module.parameters():
        if param.dtype != ir.DataType.FLOAT or getattr(param, "_keep_float32", False):
            continue
        param.type = ir.TensorType(dtype)
        if param.const_value is not None:
            cast_tensor = torch.from_numpy(param.const_value.numpy()).to(torch_dtype)
            param.const_value = tensor_adapters.TorchTensor(cast_tensor)


# Map ModelPackage entry names to semantic model roles. GQA fusion is only
# applied to decoder-role models.
_MODEL_ROLE_MAP: dict[str, str] = {
    "model": "decoder",
    "decoder": "decoder",
    "vision_encoder": "vision",
    "embedding": "embedding",
    "encoder": "encoder",
    "audio_encoder": "encoder",
    "vision": "vision",
    "audio": "encoder",
    "speech": "encoder",
}


def build_from_module(
    module: nn.Module,
    config: BaseModelConfig,
    task: str | ModelTask = "text-generation",
    *,
    execution_provider: str = "default",
    matmul_nbits_accuracy_level: int | None = None,
    trace_optimization: bool = False,
    fp8_kv_cache: bool = False,
    kv_cache_scales: dict[int, tuple[float, float]] | None = None,
    prune_prefill_prefix: PrefillPrefixPruning = False,
    component_manifest: ComponentManifest | None = None,
) -> ModelPackage:
    """Build an ONNX :class:`ModelPackage` from a module instance and config.

    Args:
        module: An ``onnxscript.nn.Module`` whose ``forward`` signature is
            compatible with *task*.
        config: Architecture configuration. Its ``dtype`` controls model
            precision and its ``validate`` method runs before build.
        task: Task name or :class:`ModelTask` instance.
        execution_provider: Target for EP-aware optimizations.
        matmul_nbits_accuracy_level: Optional accuracy level (0 through 4) for
            every emitted ``MatMulNBits``, including 2-, 4-, and 8-bit weights.
            ``None`` preserves the EP-specific defaults. This does not change
            weight quantization or ``GatherBlockQuantized``.
        trace_optimization: Log optimization diagnostics when true.
        fp8_kv_cache: Store supported decoder KV caches as FLOAT8E4M3FN.
        kv_cache_scales: Optional per-layer FP8 key/value scales.
        prune_prefill_prefix: Prefill logit pruning policy for supported
            causal generation tasks. ``False`` keeps all logits, ``True``
            keeps the last physical sequence position, and ``"runtime"``
            adds an INT32 ``last_token_indices`` ``[batch, 1, 1]`` input
            selecting each sequence's position (for right-padded batches).
            A supplied task enabling a different mode is rejected.

    Returns:
        The built :class:`ModelPackage`.
    """
    prune_prefill_prefix = normalize_prefill_prefix_pruning(prune_prefill_prefix)
    if hasattr(config, "validate"):
        config.validate()
    from mobius.tasks._causal_lm import DENSE_PAGED_MODEL_TYPES

    if (
        getattr(config, "export_paged_attention", False)
        and getattr(config, "model_type", None) in DENSE_PAGED_MODEL_TYPES
        and (fp8_kv_cache or kv_cache_scales is not None)
    ):
        raise ValueError(
            "Dense PagedAttention requires FP16 page pools; fp8_kv_cache "
            "and kv_cache_scales are unsupported."
        )
    if (
        prune_prefill_prefix
        and getattr(config, "export_paged_attention", False)
        and getattr(config, "model_type", None) in DENSE_PAGED_MODEL_TYPES
    ):
        raise ValueError("Dense PagedAttention cannot use prune_prefill_prefix.")
    dtype = getattr(config, "dtype", ir.DataType.FLOAT)
    resolved_task = get_task(task)
    if prune_prefill_prefix:
        resolved_task = resolved_task._with_prefill_prefix_pruning(prune_prefill_prefix)
    component_manifest = configure_component_quantization(
        module,
        config,
        resolved_task,
        manifest=component_manifest,
    )
    _cast_module_dtype(module, dtype)
    capabilities = ep_registry.require(execution_provider)
    with build_context(
        capabilities, dtype, matmul_nbits_accuracy_level=matmul_nbits_accuracy_level
    ):
        package = resolved_task.build(module, config)

    for name, model in package.items():
        descriptor = component_manifest.get(name)
        role = (
            descriptor.role if descriptor is not None else _MODEL_ROLE_MAP.get(name, "decoder")
        )
        optimize_model(
            model,
            ep=execution_provider,
            dtype=dtype,
            model_role=role,
            trace=trace_optimization,
            fp8_kv_cache=fp8_kv_cache,
            kv_cache_scales=kv_cache_scales,
        )

    _maybe_apply_opset_lowering(package, execution_provider)
    if execution_provider == "onnx-standard":
        for name, model in package.items():
            validate_standard_onnx(model, component=name)
    return package


# Attention input index for the optional ``nonpad_kv_seqlen`` operand. This
# operand and TensorScatter are defined only in opset 24.
_ATTENTION_NONPAD_KV_SEQLEN_INPUT_INDEX = 6


def _maybe_apply_opset_lowering(package: ModelPackage, execution_provider: str) -> None:
    """Lower default-domain opset 24 to 23 for sub-models where it is safe."""
    if not flags.ort_lower_opset_for_ep:
        return
    if execution_provider in ("default", "cpu"):
        return
    for name, model in package.items():
        if model.graph.opset_imports.get("") != 24:
            continue
        if _graph_requires_opset24(model.graph):
            logger.info(
                "Skipped opset→23 lowering for '%s' (EP=%s): graph uses "
                "opset-24-only ops (TensorScatter / Attention nonpad_kv_seqlen). "
                "Preserving opset 24 to keep the static-cache Flash path valid.",
                name,
                execution_provider,
            )
            continue
        original = model.graph.opset_imports[""]
        model.graph.opset_imports[""] = 23
        logger.warning(
            "Lowered opset %d→23 for '%s' (EP=%s). "
            "ORT does not yet register opset %d kernels for this EP. "
            "Track https://github.com/microsoft/onnxruntime/issues/27729",
            original,
            name,
            execution_provider,
            original,
        )


def _graph_requires_opset24(graph: ir.Graph) -> bool:
    """Return whether *graph* uses opset-24-only default-domain semantics."""
    for node in ir.traversal.RecursiveGraphIterator(graph):
        if node.domain not in ("", "ai.onnx"):
            continue
        if node.op_type == "TensorScatter":
            return True
        if node.op_type == "Attention":
            inputs = node.inputs
            if (
                len(inputs) > _ATTENTION_NONPAD_KV_SEQLEN_INPUT_INDEX
                and inputs[_ATTENTION_NONPAD_KV_SEQLEN_INPUT_INDEX] is not None
            ):
                return True
    return False
