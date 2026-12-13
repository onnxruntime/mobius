# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Original native K3.1 safetensors ranges; all layout changes remain graph ops."""

from __future__ import annotations

import math
import re
from pathlib import Path

import onnx_ir as ir

from mobius._configs import KimiK31Config
from mobius._model_package import ModelPackage
from mobius.integrations._original_safetensors import attach_original_safetensors
from mobius.integrations._original_safetensors_weights import read_safetensors_headers
from mobius.integrations._weight_loading import _resolve_shard_paths
from mobius.integrations.compressed_tensors._mxfp4 import decode_sglang_mxfp4
from mobius.tasks._base import _make_graph

_DTYPES = {"BF16": ir.DataType.BFLOAT16, "F32": ir.DataType.FLOAT, "U8": ir.DataType.UINT8}


def _shape(value: ir.Value) -> list[int]:
    if value.shape is None or any(not isinstance(dim, int) for dim in value.shape):
        raise ValueError(f"Native weight requires concrete shape: {value.name}")
    return [dim for dim in value.shape if isinstance(dim, int)]


def bind_kimi_k31_native(
    package: ModelPackage,
    model_id: str,
    config: KimiK31Config,
    *,
    revision: str | None,
) -> None:
    """Validate headers and bind packed/scaled source bytes without materializing."""
    paths = [Path(path) for path in _resolve_shard_paths(model_id, revision=revision)]
    headers = read_safetensors_headers(paths)
    used_paths: set[Path] = set()
    used: set[str] = set()
    for model in package.values():
        graph = model.graph
        prefix_graph, builder = _make_graph()
        builder.push_module("native_weight_views", "OriginalSafetensors")
        op = builder.op
        external: dict[tuple[str, ir.DataType], ir.Value] = {}

        def source(
            name: str,
            *,
            dtype: ir.DataType | None = None,
            graph: ir.Graph = graph,
            external: dict[tuple[str, ir.DataType], ir.Value] = external,
        ) -> ir.Value:
            if name not in headers:
                raise ValueError(f"Missing native K3.1 tensor: {name}")
            path, metadata, base = headers[name]
            stored = _DTYPES.get(metadata["dtype"])
            if stored is None:
                raise ValueError(f"Unsupported native K3.1 dtype: {name}")
            if stored == ir.DataType.UINT8 and not (
                ".block_sparse_moe.experts." in name
                and (
                    (name.endswith(".weight_packed") and dtype == ir.DataType.FLOAT4E2M1)
                    or (
                        name.endswith(".weight_scale")
                        and dtype in {None, ir.DataType.FLOAT8E8M0}
                    )
                )
            ):
                raise ValueError(
                    f"UINT8 is only supported for explicit native MXFP4 layouts: {name}"
                )
            if stored != ir.DataType.UINT8:
                fp32 = name.endswith(
                    (".A_log", ".dt_bias", ".e_score_correction_bias")
                ) or any(part in name for part in ("conv1d.weight", ".o_norm.weight"))
                expected_dtype = ir.DataType.FLOAT if fp32 else ir.DataType.BFLOAT16
                if stored != expected_dtype:
                    raise ValueError(f"Invalid released native K3.1 source dtype: {name}")
            key = name, dtype or stored
            if key in external:
                return external[key]
            shape = list(metadata["shape"])
            if dtype == ir.DataType.FLOAT4E2M1:
                if stored != ir.DataType.UINT8 or len(shape) != 2:
                    raise ValueError(f"MXFP4 payload must be a uint8 matrix: {name}")
                shape[-1] *= 2
            elif dtype == ir.DataType.FLOAT8E8M0 and stored != ir.DataType.UINT8:
                raise ValueError(f"MXFP4 scales must be raw uint8 exponents: {name}")
            start, end = metadata["data_offsets"]
            if (
                start < 0
                or end < start
                or base + end > path.stat().st_size
                or (end - start) * 8 != math.prod(metadata["shape"]) * stored.bitwidth
            ):
                raise ValueError(f"Invalid native K3.1 tensor byte range: {name}")
            tensor_name = (
                "original_safetensors/"
                + name
                + (f".{dtype.name}" if dtype is not None else "")
            )
            tensor = ir.ExternalTensor(
                path.name,
                base + start,
                end - start,
                dtype or stored,
                shape=ir.Shape(shape),
                name=tensor_name,
                base_dir=path.parent,
            )
            value = ir.Value(
                name=tensor_name,
                type=ir.TensorType(dtype or stored),
                shape=ir.Shape(shape),
                const_value=tensor,
            )
            graph.initializers[tensor_name] = value
            external[key] = value
            used.add(name)
            used_paths.add(path)
            return value

        for target, value in list(graph.initializers.items()):
            if value.const_value is not None:
                continue
            expected = _shape(value)
            if target.startswith(("vision_tower.", "mm_projector.")):
                source_name = target
            else:
                source_name = "language_model." + target
                source_name = source_name.replace(
                    ".block_sparse_moe.moe.", ".block_sparse_moe."
                )
                source_name = source_name.replace(
                    ".routed_down_proj.", ".routed_expert_down_proj."
                )
                source_name = source_name.replace(
                    ".routed_up_proj.", ".routed_expert_up_proj."
                )
                source_name = source_name.replace(".routed_norm.", ".routed_expert_norm.")
                for ours, native in (
                    ("gate_proj", "w1"),
                    ("down_proj", "w2"),
                    ("up_proj", "w3"),
                ):
                    source_name = re.sub(
                        rf"(\.experts\.\d+)\.{ours}\.", rf"\1.{native}.", source_name
                    )
            if ".experts." in source_name:
                root = source_name.removesuffix(".weight")
                packed = source(root + ".weight_packed", dtype=ir.DataType.FLOAT4E2M1)
                scale = source(root + ".weight_scale", dtype=ir.DataType.FLOAT8E8M0)
                raw_scale = source(root + ".weight_scale")
                if (
                    _shape(packed) != expected
                    or _shape(raw_scale) != [expected[0], expected[1] // 32]
                    or expected[1] % 32
                ):
                    raise ValueError(f"Invalid native MXFP4 logical matrix: {source_name}")
                replacement = decode_sglang_mxfp4(
                    op, packed, scale, raw_scale, dtype=value.dtype
                )
            elif target.endswith(
                ("attn_res_score.weight", "ffn_res_score.weight", "output_res_score.weight")
            ):
                suffix = target.rsplit(".", 2)[-2]
                norm, proj = {
                    "attn_res_score": ("self_attention_res_norm", "self_attention_res_proj"),
                    "ffn_res_score": ("mlp_res_norm", "mlp_res_proj"),
                    "output_res_score": ("output_attn_res_norm", "output_attn_res_proj"),
                }[suffix]
                root = source_name.removesuffix(suffix + ".weight")
                norm_value, proj_value = (
                    source(root + norm + ".weight"),
                    source(root + proj + ".weight"),
                )
                if _shape(norm_value) != expected[1:] or _shape(proj_value) != expected:
                    raise ValueError(f"Invalid native residual score geometry: {target}")
                replacement = op.Mul(
                    op.Cast(proj_value, to=ir.DataType.FLOAT),
                    op.Unsqueeze(op.Cast(norm_value, to=ir.DataType.FLOAT), [0]),
                )
            elif target.endswith(("k_b_proj.weight", "v_b_proj.weight")):
                is_key = target.endswith("k_b_proj.weight")
                root = source_name.rsplit(".", 2)[0]
                original = source(root + ".kv_b_proj.weight")
                heads = config.num_attention_heads
                nope, vdim, rank = (
                    config.qk_nope_head_dim,
                    config.v_head_dim,
                    config.kv_lora_rank,
                )
                assert nope is not None and vdim is not None and rank is not None
                if _shape(original) != [heads * (nope + vdim), rank]:
                    raise ValueError(f"Invalid native interleaved K/V geometry: {target}")
                combined = op.Reshape(original, [heads, nope + vdim, rank])
                selected = op.Slice(
                    combined, [0 if is_key else nope], [nope if is_key else nope + vdim], [1]
                )
                replacement = op.Reshape(selected, expected)
            else:
                original = source(source_name)
                if target.endswith(".A_log") and _shape(original) == [
                    config.linear_key_head_dim
                ]:
                    original = op.Slice(original, [0], [config.linear_num_key_heads], [0])
                elif "conv1d.weight" in target and _shape(original) == [
                    expected[0],
                    1,
                    expected[1],
                ]:
                    original = op.Reshape(original, expected)
                elif _shape(original) != expected:
                    raise ValueError(f"Invalid native K3.1 tensor geometry: {target}")
                replacement = op.Cast(original, to=value.dtype)
            replacement = op.Cast(replacement, to=value.dtype)
            value.replace_all_uses_with(replacement)
            del graph.initializers[target]
        if prefix_graph.num_nodes():
            for name, constant in list(prefix_graph.initializers.items()):
                del prefix_graph.initializers[name]
                constant.name = "native_weight_views/" + name
                graph.initializers[constant.name] = constant
            nodes = list(prefix_graph)
            prefix_graph.remove(nodes, safe=False)
            graph.insert_before(next(iter(graph)), nodes)
        model.metadata_props["mobius.native_mxfp4"] = (
            "original compressed-tensors E2M1 low-nibble-first; group32/raw E8M0; "
            "SGLang 3517ced zero-scale/saturating BF16 decode; no export-time conversion"
        )
    missing = {
        name
        for name in headers
        if ".block_sparse_moe.experts." in name
        or name.endswith((".weight_packed", ".weight_scale"))
    } - used
    if missing:
        raise ValueError(f"Unbound native K3.1 expert tensors: {sorted(missing)[:5]}")
    attach_original_safetensors(package, sorted(used_paths))
