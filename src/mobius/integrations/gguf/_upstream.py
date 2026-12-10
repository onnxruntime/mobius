# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Pinned llama.cpp support census.

The JSON payload in ``_upstream_data/llamacpp_pin.json`` was extracted
mechanically from llama.cpp at commit
``8d9af256337d1a501250f9bbf4c0859a654bddd6``: 147 real ``llm_arch`` entries and
all 43 ``ggml_type`` slots. One newer artifact-owned architecture,
``qwen4exp``, is pinned separately to the exact Unsloth GGUF revision that
introduced it; keeping that extension explicit avoids pretending it existed at
the older llama.cpp census commit.

This data exists to make coverage *measurable*, not to make claims. Nothing
here implies mobius supports an architecture — support lives in
:mod:`mobius.integrations.gguf._arch_registry`, and the census is used only to

* validate that every architecture mobius registers is a real upstream
  architecture string rather than a mobius ``model_type`` that leaked into the
  architecture namespace,
* validate that the quantization registry covers all 43 slots with the pinned
  block geometry, and
* turn an unrecognized architecture into an actionable message that names the
  upstream cohort it belongs to.

This module is an import leaf: it depends on nothing else in the package.
"""

from __future__ import annotations

__all__ = [
    "UPSTREAM_COMMIT",
    "UPSTREAM_DATE",
    "EXTERNAL_ARCHITECTURE_PINS",
    "UpstreamArchitecture",
    "UpstreamQuantType",
    "upstream_architecture",
    "upstream_architectures",
    "upstream_quant_types",
]

import dataclasses
import functools
import json

# Importing from ``importlib.resources`` keeps the payload readable from a
# zipped wheel as well as a source checkout.
from importlib import resources
from typing import Any

UPSTREAM_COMMIT = "8d9af256337d1a501250f9bbf4c0859a654bddd6"
EXTERNAL_ARCHITECTURE_PINS = {
    "hy_v4": (
        "AngelSlim/Hy4-GGUF@3ab6319e385d482075b5e9eb6e4bc1c3ffede8ec;"
        "Little0o0/llama.cpp@f8d4cc414546b8320a281f4c1364aba5f07d4149"
    ),
    "qwen4exp": (
        "unsloth/Qwen3.8-Flash-Next-GGUF@d3bc75ee6ccef3efc1e228ec00a6cc2cdb1e2249;"
        "unsloth/Qwen4-35B-A3B-GGUF@3ef64303abd0e81681d257437fc35d1ab0d49519;"
        "llama.cpp@59b716523f1ba73be12a9f0f51eb4c072b7fa523"
    ),
}

_DATA_PACKAGE = "mobius.integrations.gguf._upstream_data"
_DATA_FILE = "llamacpp_pin.json"
UPSTREAM_DATE = str(
    json.loads(
        resources.files(_DATA_PACKAGE).joinpath(_DATA_FILE).read_text(encoding="utf-8")
    )["commit_date"]
)


@dataclasses.dataclass(frozen=True, slots=True)
class UpstreamArchitecture:
    """One ``LLM_ARCH_NAMES`` entry as it exists at the pinned commit.

    Only the facts the registry reasons about are vendored; the full 24-column
    survey stays out of the repository.

    Attributes:
        gguf_arch: The ``general.architecture`` string.
        cohort: Survey cohort, e.g. ``"C01-dense-transformer"``. Used to tell a
            caller which family an unimported architecture belongs to.
        cpp_loader: Whether a ``llama_model_*`` class exists. ``gptj`` is the
            one architecture where this is ``False``, so no tool can load it.
        dual_moe: Whether tensor shapes switch on ``expert_count`` rather than
            on the architecture name. True for 47 architectures.
        tensor_families: Exact entries from the pinned
            ``gguf-py/gguf/constants.py::MODEL_TENSORS`` table. Vendored for
            architectures whose tensor-map support mobius claims and for audited
            cohorts whose explicit deferral depends on proving the graph mismatch.
        tensor_names: Exact full tensor names, including suffixes, created by
            architecture-specific pinned C++ tensor creation sites.
        converter_extra_tensor_names: Exact full tensor names emitted by a pinned
            converter but not created by the architecture-specific C++ loader.
            These are semantic sidecars, not part of the loader-required closure.
        expert_tensor_suffixes: Exact suffixes created for routed expert tensors
            by the pinned C++ generic loader pass.
        tensor_suffixes: Per-family suffix closure for architectures whose tensor
            families do not share one suffix set.
        tensor_closure_status: Whether ``tensor_names`` is an exact direct-loader
            closure or the strongest mechanically available converter-family inventory.
        converter_inventory_status: Whether converter-only extras are exact or remain
            unresolved because inherited/conditional converter hooks were not evaluated.
        loader_source: Pinned architecture loader source file.
        loader_helpers: Shared loader helpers whose complete conditional tensor union is
            expanded into ``tensor_names``.
        required_metadata: Architecture-specific metadata keys read without an optional
            default by the pinned loader.
        optional_metadata: Architecture-specific metadata keys read with a default or
            otherwise marked optional by the pinned loader.
        array_metadata: Metadata keys read through the pinned loader's array API. Each
            key is also classified as required or optional.
    """

    gguf_arch: str
    cohort: str
    cpp_loader: bool
    dual_moe: bool
    tensor_families: tuple[str, ...] = ()
    tensor_names: tuple[str, ...] = ()
    converter_extra_tensor_names: tuple[str, ...] = ()
    expert_tensor_suffixes: tuple[str, ...] = ()
    tensor_suffixes: tuple[tuple[str, tuple[str, ...]], ...] = ()
    tensor_closure_status: str = ""
    converter_inventory_status: str = ""
    loader_source: str = ""
    loader_helpers: tuple[str, ...] = ()
    required_metadata: tuple[str, ...] = ()
    optional_metadata: tuple[str, ...] = ()
    array_metadata: tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True, slots=True)
class UpstreamQuantType:
    """One ``enum ggml_type`` slot as it exists at the pinned commit.

    Block geometry was read from a compiled ``libggml-base`` via
    ``ggml_get_type_traits()``, so ``block_elements``/``block_bytes`` are exact.

    Attributes:
        ggml_type_id: Numeric enum value.
        enum_name: C enum name, e.g. ``"GGML_TYPE_Q4_K"``. Removed slots have no
            type name, so this is what identifies them in a message.
        name: Lower-case type name, empty for removed slots.
        role: Upstream storage role string.
        block_elements: ``blck_size``. ``0`` for removed slots.
        block_bytes: ``type_size``. ``0`` for removed slots.
        readable: Whether the GGUF parse layer accepts the type.
        dequant_impl: Whether ``gguf-py`` ships a Python dequantizer, which is
            what the mobius float import path actually calls.
        removed_note: Upstream deprecation note, when present.
    """

    ggml_type_id: int
    enum_name: str
    name: str
    role: str
    block_elements: int
    block_bytes: int
    readable: bool
    dequant_impl: bool
    removed_note: str


@functools.lru_cache(maxsize=1)
def _payload() -> dict[str, Any]:
    """Load and cache the pinned census payload."""
    text = resources.files(_DATA_PACKAGE).joinpath(_DATA_FILE).read_text(encoding="utf-8")
    data: dict[str, Any] = json.loads(text)
    if data.get("commit") != UPSTREAM_COMMIT:
        raise ValueError(
            f"{_DATA_FILE} records commit {data.get('commit')!r} but this module pins "
            f"{UPSTREAM_COMMIT!r}. Re-extract the census or update the pin."
        )
    return data


@functools.lru_cache(maxsize=1)
def upstream_architectures() -> dict[str, UpstreamArchitecture]:
    """Return the llama.cpp census plus explicitly pinned post-census formats."""
    architectures = {
        name: UpstreamArchitecture(
            gguf_arch=name,
            cohort=fields["cohort"],
            cpp_loader=fields["cpp_loader"],
            dual_moe=fields["dual_moe"],
            tensor_families=tuple(fields.get("tensor_families", ())),
            tensor_names=tuple(fields.get("tensor_names", ())),
            converter_extra_tensor_names=tuple(fields.get("converter_extra_tensor_names", ())),
            expert_tensor_suffixes=tuple(fields.get("expert_tensor_suffixes", ())),
            tensor_suffixes=tuple(
                (family, tuple(suffixes))
                for family, suffixes in fields.get("tensor_suffixes", {}).items()
            ),
            tensor_closure_status=fields.get("tensor_closure_status", ""),
            converter_inventory_status=fields.get("converter_inventory_status", ""),
            loader_source=fields.get("loader_source", ""),
            loader_helpers=tuple(fields.get("loader_helpers", ())),
            required_metadata=tuple(fields.get("required_metadata", ())),
            optional_metadata=tuple(fields.get("optional_metadata", ())),
            array_metadata=tuple(fields.get("array_metadata", ())),
        )
        for name, fields in _payload()["architectures"].items()
    }
    architectures["hy_v4"] = UpstreamArchitecture(
        gguf_arch="hy_v4",
        cohort="post-census-final-hy4",
        cpp_loader=True,
        dual_moe=False,
        tensor_names=(
            "token_embd.weight",
            "output.weight",
            "output_norm.weight",
            "output_hc_fn.weight",
            "output_hc_base.weight",
            "output_hc_scale.weight",
            *(
                f"blk.{{bid}}.{name}.weight"
                for name in (
                    "attn_norm",
                    "attn_sinks",
                    "attn_q_a",
                    "attn_q_a_norm",
                    "attn_q_b",
                    "attn_kv_a_mqa",
                    "attn_kv_a_norm",
                    "attn_k_b",
                    "attn_v_b",
                    "attn_gate",
                    "attn_output",
                    "ffn_norm",
                    "hc_attn_fn",
                    "hc_attn_base",
                    "hc_attn_scale",
                    "hc_ffn_fn",
                    "hc_ffn_base",
                    "hc_ffn_scale",
                    "ffn_gate",
                    "ffn_up",
                    "ffn_down",
                    "ffn_gate_inp",
                    "ffn_gate_exps",
                    "ffn_up_exps",
                    "ffn_down_exps",
                    "ffn_gate_shexp",
                    "ffn_up_shexp",
                    "ffn_down_shexp",
                    "indexer.attn_q_b",
                    "indexer.attn_k",
                    "indexer.k_norm",
                    "indexer.proj",
                )
            ),
            "blk.{bid}.indexer.k_norm.bias",
            "blk.{bid}.exp_probs_b.bias",
        ),
        expert_tensor_suffixes=("weight",),
        tensor_closure_status="exact final Hy4 native split-MLA/iHC/DSA text tensor closure",
        loader_source=EXTERNAL_ARCHITECTURE_PINS["hy_v4"],
    )
    common = (
        "blk.{bid}.ffn_down_exps.weight",
        "blk.{bid}.ffn_gate_exps.weight",
        "blk.{bid}.ffn_up_exps.weight",
        "blk.{bid}.ffn_gate_inp.weight",
        "blk.{bid}.ffn_down_shexp.weight",
        "blk.{bid}.ffn_gate_shexp.weight",
        "blk.{bid}.ffn_up_shexp.weight",
        "blk.{bid}.ffn_gate_inp_shexp.weight",
        "blk.{bid}.hc_attn_down.weight",
        "blk.{bid}.hc_attn_up.weight",
        "blk.{bid}.hc_attn_norm.weight",
        "blk.{bid}.hc_attn_inject.weight",
        "blk.{bid}.hc_ffn_down.weight",
        "blk.{bid}.hc_ffn_up.weight",
        "blk.{bid}.hc_ffn_norm.weight",
        "blk.{bid}.hc_ffn_inject.weight",
    )
    deltanet = (
        "blk.{bid}.attn_gate.weight",
        "blk.{bid}.attn_qkv.weight",
        "blk.{bid}.ssm_a",
        "blk.{bid}.ssm_alpha.weight",
        "blk.{bid}.ssm_beta.weight",
        "blk.{bid}.ssm_conv1d.weight",
        "blk.{bid}.ssm_dt.bias",
        "blk.{bid}.ssm_norm.weight",
        "blk.{bid}.ssm_out.weight",
    )
    qsa = (
        "blk.{bid}.attn_q.weight",
        "blk.{bid}.attn_k.weight",
        "blk.{bid}.attn_v.weight",
        "blk.{bid}.attn_output.weight",
        "blk.{bid}.attn_q_norm.weight",
        "blk.{bid}.attn_k_norm.weight",
        "blk.{bid}.indexer.q_proj.weight",
        "blk.{bid}.indexer.k_proj.weight",
        "blk.{bid}.indexer.q_norm.weight",
        "blk.{bid}.indexer.k_norm.weight",
    )
    ple = (
        "blk.{bid}.ple_conv1d.weight",
        "blk.{bid}.ple_key.weight",
        "blk.{bid}.ple_value.weight",
        "blk.{bid}.ple_norm_key.weight",
        "blk.{bid}.ple_norm_query.weight",
        "blk.{bid}.ple_norm_conv.weight",
    )
    architectures["qwen4exp"] = UpstreamArchitecture(
        gguf_arch="qwen4exp",
        cohort="C06-hybrid-attn-ssm",
        cpp_loader=True,
        dual_moe=False,
        tensor_names=(
            "output.weight",
            "output_hc_down.weight",
            "output_hc_norm.weight",
            "output_hc_up.weight",
            "per_layer_token_embd.weight",
            "token_embd.weight",
            *common,
            *deltanet,
            *qsa,
            *ple,
            "blk.{bid}.attn_qkv_gate.weight",
            "blk.{bid}.ssm_beta_alpha.weight",
            "blk.{bid}.hc_attn_down_inject.weight",
            "blk.{bid}.hc_ffn_down_inject.weight",
            "blk.{bid}.nextn.eh_proj.weight",
            "blk.{bid}.nextn.enorm.weight",
            "blk.{bid}.nextn.hnorm.weight",
            "blk.{bid}.nextn.hc_head_norm.weight",
            "blk.{bid}.nextn.hc_head_down.weight",
            "blk.{bid}.nextn.hc_head_up.weight",
        ),
        expert_tensor_suffixes=("weight",),
        tensor_closure_status="pinned legacy/Qwen4 fused layouts and physical MTP closure",
        loader_source=EXTERNAL_ARCHITECTURE_PINS["qwen4exp"],
        required_metadata=(
            "attention.compress_ratios",
            "attention.indexer.head_count",
            "attention.indexer.key_length",
            "attention.indexer.top_k",
            "hyper_connection.count",
            "hyper_connection.low_rank",
            "ple.layers",
        ),
    )
    return architectures


@functools.lru_cache(maxsize=1)
def upstream_quant_types() -> dict[int, UpstreamQuantType]:
    """Return every pinned ``ggml_type`` slot keyed by numeric type id."""
    return {
        int(type_id): UpstreamQuantType(
            ggml_type_id=int(type_id),
            enum_name=fields["enum"],
            name=fields["name"],
            role=fields["role"],
            block_elements=fields["block_elements"],
            block_bytes=fields["block_bytes"],
            readable=fields["readable"],
            dequant_impl=fields["dequant_impl"],
            removed_note=fields["removed_note"],
        )
        for type_id, fields in _payload()["ggml_types"].items()
    }


def upstream_architecture(gguf_arch: str) -> UpstreamArchitecture | None:
    """Return the pinned entry for *gguf_arch*, or ``None`` if it is not upstream."""
    return upstream_architectures().get(gguf_arch)
