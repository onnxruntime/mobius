# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""EP-aware model optimization pipeline.

Exposes :func:`optimize_model` which applies a four-stage pass pipeline to an
ONNX IR model:

1. **Cleanup** — identity elimination, CSE, dead-code removal, constant
   folding, shape inference. EP-agnostic; always applied.
2. **Fusion** — promote standard ops to EP-supported fused ops
   (GQA, SkipNorm, GeluFusion). Gated by ``(ep, dtype)`` and ``model_role``.
3. **Lowering** — decompose ops the EP cannot execute
   (SeparateRoPE).
4. **Fold** — final dead-node removal and constant folding.

All EP knowledge is encoded in :class:`~mobius._execution_providers.EpCapabilities`
entries in the :data:`~mobius._execution_providers.ep_registry`. Adding EP
support requires only a new registry entry — no changes to this module.

Post-weight passes
------------------
:func:`fold_initializers_after_weights` should be called after weights are loaded.
It lazily folds initializer matrix Transpose and Concat nodes for projection
packing. Generic Reshape/Transpose layout chains remain explicit.
"""

from __future__ import annotations

__all__ = [
    # Public API
    "optimize_model",
    "fold_initializers_after_weights",
    # Passes (used by tests and _builder re-exports)
    "CleanupMetadataPass",
    "StripDebugMetadataPass",
    "SymbolicShapeInferencePass",
    "strip_debug_metadata",
    "DEBUG_METADATA_PREFIXES",
    "DEBUG_METADATA_KEYS",
    "FUNCTIONAL_METADATA_PREFIX",
    # Diagnostic helpers
    "_count_all_ops",
    "_count_ops",
]

import contextlib
import dataclasses
import functools
import logging
import warnings
from collections.abc import Callable
from typing import Concatenate, ParamSpec

import onnx
import onnx_ir as ir
import onnx_shape_inference
import onnxscript.optimizer._constant_folding
from onnx_ir.passes import common as common_passes
from onnxscript.rewriter import rewrite

from mobius._constants import LAZY_SOURCE_FILES_META_KEY
from mobius._execution_providers import EpCapabilities, ep_registry
from mobius._flags import flags
from mobius._moe_policy import native_moe_available, unsupported_moe
from mobius._passes import (
    FoldConcatInitializersPass,
    FoldTransposedInitializerPass,
    Fp8KvCachePass,
    RemoveDeadGraphInputsPass,
    TransposedWeightMatMulPass,
)
from mobius._pipeline_contract import requires_arbitrary_attention_mask
from mobius.functions import register_function_bodies
from mobius.rewrite_rules import (
    clip_to_min_max_rules,
    decompose_attention_pass,
    decompose_rope_rules,
    gelu_fusion_rules,
    group_query_attention_rules,
    htp_rank4_rmsnorm_rules,
    pack_matmul_nbits_qkv_pass,
    pack_qkv_for_gqa_rules,
    pack_qkv_projections_pass,
    separate_rope_rules,
    skip_layer_norm_rules,
    skip_norm_rules,
    static_empty_kv_rules,
    tensor_scatter_to_scatternd_rules,
    unpack_qkv_rules,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Utility passes
# ---------------------------------------------------------------------------


class SymbolicShapeInferencePass(ir.passes.InPlacePass):
    """ONNX IR pass that applies symbolic shape inference to all nodes."""

    def __init__(self, policy: onnx_shape_inference.ShapeMergePolicy = "refine"):
        super().__init__()
        self.policy = policy

    def call(self, model: ir.Model) -> ir.passes.PassResult:
        try:
            onnx_shape_inference.infer_symbolic_shapes(model, policy=self.policy)
        except Exception:
            # Upstream onnx_shape_inference bugs: e.g. comparison between int
            # and SymbolicDim, or ShapeInferenceError on complex models.
            # Non-fatal — skip gracefully.
            logger.warning("Symbolic shape inference failed (upstream bug); skipping")
        return ir.passes.PassResult(model, modified=True)


class CleanupMetadataPass(ir.passes.InPlacePass):
    """ONNX IR pass that removes redundant metadata from all nodes."""

    def __init__(self):
        self.keys_to_remove = ["pkg.onnxscript.shape_inference_error"]

    def call(self, model: ir.Model) -> ir.passes.PassResult:
        modified = False
        for node in model.graph.all_nodes():
            for key in self.keys_to_remove:
                if key in node.metadata_props:
                    modified = True
                    del node.metadata_props[key]
        return ir.passes.PassResult(model, modified=modified)


#: Metadata written by the build toolchain to describe *where a node came from*.
#: Useful when debugging a graph, carried into every serialized model, and read
#: by nothing at inference time.
#:
#: Prefixes are matched with ``startswith``; bare names are matched exactly.
#: Keeping this explicit rather than "strip everything that is not ours" means a
#: new provenance key from a toolchain upgrade is *kept* until someone lists it,
#: which is the safe direction to fail: a graph that is larger than it needs to
#: be, rather than one missing metadata a runtime depended on.
DEBUG_METADATA_PREFIXES: tuple[str, ...] = (
    "pkg.onnxscript.",
    "pkg.onnx_shape_inference.",
)
DEBUG_METADATA_KEYS: tuple[str, ...] = ("namespace",)

#: Everything mobius itself writes for a runtime to read back is under this
#: prefix — pipeline component presence, optional-input presence, generation
#: policy contracts, conv-cache spatial scales, batch-padding sensitivity. The
#: strip pass must never touch it; ``StripDebugMetadataPass`` asserts as much.
FUNCTIONAL_METADATA_PREFIX = "mobius."


def _is_debug_metadata(key: str) -> bool:
    return key.startswith(DEBUG_METADATA_PREFIXES) or key in DEBUG_METADATA_KEYS


class StripDebugMetadataPass(ir.passes.InPlacePass):
    """Remove build-time provenance metadata from every node and value.

    ``onnxscript`` annotates each node with the ``nn.Module`` path that produced
    it (``namespace``, ``pkg.onnxscript.class_hierarchy``,
    ``pkg.onnxscript.name_scopes``), which rewrite rule created it
    (``pkg.onnxscript.rewriter.rule_name``), and symbolic-inference internals on
    values (``pkg.onnx_shape_inference.sym_data``). That is exactly what you want
    when reading a graph in Netron and tracing a node back to the source module,
    and it is dead weight in a shipped artifact: on the tiny test models it is
    **36-39% of the serialized graph** (weights excluded), and it scales with
    node count, so the fraction holds for real models.

    Deliberately *not* driven by "delete anything not prefixed ``mobius.``".
    Metadata this pass does not recognise is preserved, so an unrecognised key
    costs bytes rather than breaking a runtime that reads it.
    """

    def call(self, model: ir.Model) -> ir.passes.PassResult:
        removed = 0

        def strip(props) -> None:
            nonlocal removed
            for key in [key for key in props if _is_debug_metadata(key)]:
                assert not key.startswith(FUNCTIONAL_METADATA_PREFIX), (
                    f"{key!r} is both functional and debug metadata; the two "
                    "namespaces must stay disjoint"
                )
                del props[key]
                removed += 1

        seen: set[int] = set()
        for node in model.graph.all_nodes():
            strip(node.metadata_props)
            for value in (*node.inputs, *node.outputs):
                if value is not None and id(value) not in seen:
                    seen.add(id(value))
                    strip(value.metadata_props)

        if removed:
            logger.debug("Stripped %d debug metadata entries", removed)
        return ir.passes.PassResult(model, modified=bool(removed))


def strip_debug_metadata(model: ir.Model) -> ir.Model:
    """Run :class:`StripDebugMetadataPass` over ``model`` in place."""
    return StripDebugMetadataPass()(model).model


# Maximum number of elements allowed in a constant-folded output tensor.
# Large weight tensors (Transpose, Concat/QKV packing) are handled by
# FoldTransposedInitializerPass and FoldConcatInitializersPass after weight
# loading, so the general constant-fold pass no longer needs a high limit.
_FOLD_OUTPUT_SIZE_LIMIT = 262144

_DEFAULT_PASSES = [
    common_passes.IdentityEliminationPass(),
    common_passes.LiftConstantsToInitializersPass(),
    common_passes.DeduplicateInitializersPass(),
    common_passes.CommonSubexpressionEliminationPass(),
    common_passes.RemoveUnusedNodesPass(),
    common_passes.RemoveUnusedOpsetsPass(),
    SymbolicShapeInferencePass(),
    onnxscript.optimizer._constant_folding.FoldConstantsPass(
        shape_inference=False,
        input_size_limit=8192,
        output_size_limit=_FOLD_OUTPUT_SIZE_LIMIT,
    ),
    CleanupMetadataPass(),
]


class _SuppressNoConstValueWarning(logging.Filter):
    """Filter out 'has no constant value' warnings from initializer dedup.

    Mobius runs optimization passes before weight loading, so weight
    initializers intentionally have no const_value at that point.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        return "has no constant value" not in record.getMessage()


@contextlib.contextmanager
def _suppress_dedup_empty_initializer_warnings():
    """Temporarily suppress 'has no constant value' dedup warnings."""
    dedup_logger = logging.getLogger("onnx_ir.passes.common.initializer_deduplication")
    log_filter = _SuppressNoConstValueWarning()
    dedup_logger.addFilter(log_filter)
    try:
        yield
    finally:
        dedup_logger.removeFilter(log_filter)


# Standard ONNX domains — functions from these domains are never expanded by InlinePass.
_STANDARD_ONNX_DOMAINS: frozenset[str] = frozenset({"", "ai.onnx", "ai.onnx.ml"})


def validate_standard_onnx(model: ir.Model, *, component: str = "model") -> None:
    """Reject nonstandard operator identifiers, including lexical subgraphs/functions."""

    def get_version(domain: str, imports: dict[str, int]) -> int | None:
        version = imports.get(domain)
        # Only core-domain aliases share an import; ML has its own opset.
        if version is None and domain in {"", "ai.onnx"}:
            version = imports.get("", imports.get("ai.onnx"))
        return version

    def check(
        domain: str, op_type: str, version: int | None, path: str, *, overload: str
    ) -> None:
        if overload == "" and domain in _STANDARD_ONNX_DOMAINS and version is not None:
            try:
                onnx.defs.get_schema(op_type, version, "" if domain == "ai.onnx" else domain)
            except onnx.defs.SchemaError:
                pass
            else:
                return
        raise ValueError(
            f"onnx-standard component {component!r} at {path}: "
            f"domain={domain!r}, op={op_type!r}, overload={overload!r}, "
            f"opset={version!r} has no standard "
            "ONNX schema. Provide a standard-ONNX decomposition before export."
        )

    def visit(graph: ir.Graph, imports: dict[str, int], path: str) -> None:
        # Serialized subgraphs inherit imports from their enclosing model/function.
        for index, node in enumerate(graph):
            node_path = f"{path}/{node.name or index}:{node.op_type}"
            version = get_version(node.domain, imports)
            check(node.domain, node.op_type, version, node_path, overload=node.overload)
            for name, attribute in node.attributes.items():
                if attribute.type == ir.AttributeType.GRAPH:
                    visit(attribute.as_graph(), imports, f"{node_path}/{name}")
                elif attribute.type == ir.AttributeType.GRAPHS:
                    for i, subgraph in enumerate(attribute.as_graphs()):
                        visit(subgraph, imports, f"{node_path}/{name}[{i}]")

    model_imports = dict(model.graph.opset_imports)
    visit(model.graph, model_imports, "graph")
    for function in model.functions.values():
        path = f"function/{function.domain}::{function.name}"
        imports = dict(function.opset_imports)
        # The model versions the function identifier; its own imports version its body.
        check(
            function.domain,
            function.name,
            get_version(function.domain, model_imports),
            path,
            overload=function.overload,
        )
        visit(function.graph, imports, path)


# ---------------------------------------------------------------------------
# Op counting helpers
# ---------------------------------------------------------------------------


def _count_ops(model: ir.Model, op_type: str) -> int:
    """Count nodes of a given op_type in all model graph nodes."""
    return sum(1 for node in model.graph.all_nodes() if node.op_type == op_type)


def _count_all_ops(model: ir.Model) -> dict[str, int]:
    """Count all op types present in the model graph (including subgraphs)."""
    counts: dict[str, int] = {}
    for node in model.graph.all_nodes():
        counts[node.op_type] = counts.get(node.op_type, 0) + 1
    return counts


# ---------------------------------------------------------------------------
# Trace infrastructure
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class _TraceEntry:
    """Per-stage diagnostic data collected during traced optimization."""

    name: str
    added: dict[str, int]  # op_type → count added
    removed: dict[str, int]  # op_type → count removed (positive values)

    @property
    def nodes_added(self) -> int:
        return sum(self.added.values())

    @property
    def nodes_removed(self) -> int:
        return sum(self.removed.values())

    @property
    def matched(self) -> int:
        """Nodes consumed/replaced by this stage (proxy for 'rules matched')."""
        return self.nodes_removed


def _make_trace_entry(name: str, before: dict[str, int], after: dict[str, int]) -> _TraceEntry:
    all_ops = set(before) | set(after)
    added = {
        op: after.get(op, 0) - before.get(op, 0)
        for op in all_ops
        if after.get(op, 0) > before.get(op, 0)
    }
    removed = {
        op: before.get(op, 0) - after.get(op, 0)
        for op in all_ops
        if before.get(op, 0) > after.get(op, 0)
    }
    return _TraceEntry(name=name, added=added, removed=removed)


def _apply_stage(model: ir.Model, rules_or_pass: list | ir.passes.InPlacePass) -> None:
    """Apply a single optimization stage — either a rewrite-rule list or an IR pass."""
    if isinstance(rules_or_pass, ir.passes.InPlacePass):
        rules_or_pass(model)
    elif rules_or_pass:
        rewrite(model, pattern_rewrite_rules=rules_or_pass)


def _apply_stages(
    model: ir.Model, stages: list[tuple[str, list | ir.passes.InPlacePass]]
) -> None:
    """Batch adjacent rule groups without dropping or reordering IR passes."""
    pending: list = []
    for _, rules_or_pass in stages:
        if isinstance(rules_or_pass, list):
            pending.extend(rules_or_pass)
        else:
            _apply_stage(model, pending)
            pending = []
            _apply_stage(model, rules_or_pass)
    _apply_stage(model, pending)


def _inline_function_bodies(model: ir.Model, criteria: Callable[[ir.Function], bool]) -> None:
    """Run the standard inliner, preserving call-output docs and metadata.

    IR preserves output names/types/shapes, but not docs or metadata at the call
    boundary. Restore those by the preserved name in the same lexical graph.
    Inline leaf functions first: IR may recursively expand newly inserted calls
    in one pass, before their annotations can be restored at this boundary.
    """
    # Each productive round must retire at least one selected leaf. One extra
    # round handles the empty selection after retiring the last function.
    for _ in range(len(model.functions) + 1):
        # Validate before adapting any alias boundaries, including empty selections.
        common_passes.InlinePass(criteria=criteria).requires(model)
        selected = {
            identifier: function
            for identifier, function in model.functions.items()
            if criteria(function)
        }
        if not selected:
            # Empty selection still requires public validation, including cycles.
            common_passes.InlinePass(criteria=criteria)(model)
            return
        leaves = {
            identifier
            for identifier, function in selected.items()
            if not any(node.op_identifier() in selected for node in function.graph.all_nodes())
        }
        if not leaves:
            # No selected leaves: let the public inliner report its cycle precondition.
            common_passes.InlinePass(criteria=criteria)(model)
            return
        for identifier in leaves:
            function = model.functions[identifier]
            # Aliased returns need distinct boundaries so restoring call-site
            # annotations cannot overwrite inputs or merge separate outputs.
            outputs = set(function.outputs)
            if not outputs.intersection(function.inputs) and len(outputs) == len(
                function.outputs
            ):
                continue
            # Do not mutate caller-owned function objects. The public cloner
            # preserves body annotations, metadata and lexical captures.
            function = function.clone()
            seen = set(function.inputs)
            for index, value in enumerate(tuple(function.outputs)):
                if value in seen:
                    boundary = ir.Value(
                        type=value.type,
                        shape=value.shape.copy() if value.shape is not None else None,
                    )
                    function.graph.append(ir.Node("", "Identity", [value], outputs=[boundary]))
                    function.outputs[index] = boundary
                seen.add(value)
            model.functions[identifier] = function
        annotations: list[
            tuple[ir.Graph, str | None, str | None, dict[str, str], dict[str, object]]
        ] = []
        roots = [model.graph, *(fn.graph for fn in model.functions.values())]
        used_names = {
            value.name
            for root in roots
            for graph in (root, *root.subgraphs())
            for value in (
                *graph.inputs,
                *graph.initializers.values(),
                *(v for node in graph for v in node.outputs),
            )
        }
        for root in roots:
            for node in root.all_nodes():
                if node.op_identifier() in leaves:
                    assert node.graph is not None
                    for value in node.outputs:
                        if value.name is None:
                            name = f"mobius_inline_output_{len(annotations)}"
                            while name in used_names:
                                name += "_"
                            value.name = name
                            used_names.add(name)
                        annotations.append(
                            (
                                node.graph,
                                value.name,
                                value.doc_string,
                                dict(value.metadata_props),
                                dict(value.meta),
                            )
                        )
        if not annotations:
            # Unused leaves can coexist with a cyclic component; defer validation.
            common_passes.InlinePass(criteria=criteria)(model)
            return

        def is_leaf(
            function: ir.Function, leaf_identifiers: set[ir.OperatorIdentifier] = leaves
        ) -> bool:
            return function.identifier() in leaf_identifiers

        result = common_passes.InlinePass(criteria=is_leaf)(model)
        values_by_graph = {
            graph: {
                value.name: value
                for value in (
                    *graph.inputs,
                    *graph.outputs,
                    *graph.initializers.values(),
                    *(
                        value
                        for node in graph
                        for value in (*node.inputs, *node.outputs)
                        if value is not None
                    ),
                )
            }
            for root in [model.graph, *(fn.graph for fn in model.functions.values())]
            for graph in (root, *root.subgraphs())
        }
        for graph, output_name, doc, props, meta in annotations:
            # A missing boundary means inlining broke the restoration invariant.
            restored_value = values_by_graph[graph][output_name]
            if doc is not None:
                restored_value.doc_string = doc
            restored_value.metadata_props.update(props)
            restored_value.meta.update(meta)
        if not result.modified or not leaves.difference(model.functions):
            raise RuntimeError("Function inlining made no progress retiring selected leaves")
        # Recompute leaves: expansion can make their selected callers eligible.
    raise RuntimeError("Function inlining exhausted its initial function-count bound")


def _log_trace_entry(entry: _TraceEntry) -> None:
    if not entry.added and not entry.removed:
        logger.info("[EP Trace]   %-25s: no matches (0 nodes affected)", entry.name)
        return
    parts = [f"+{count} {op}" for op, count in sorted(entry.added.items())]
    parts += [f"-{count} {op}" for op, count in sorted(entry.removed.items())]
    logger.info("[EP Trace]   %-25s: %s", entry.name, ", ".join(parts))


def _log_trace_summary(entries: list[_TraceEntry]) -> None:
    if not entries:
        return
    logger.info("[EP Trace] Summary:")
    logger.info("[EP Trace]   %-25s | %7s | %6s | %6s", "Rule", "Matched", "+Nodes", "-Nodes")
    logger.info("[EP Trace]   %s", "-" * 57)
    for e in entries:
        logger.info(
            "[EP Trace]   %-25s | %7d | %6d | %6d",
            e.name,
            e.matched,
            e.nodes_added,
            e.nodes_removed,
        )


# ---------------------------------------------------------------------------
# Optimization pass selection
# ---------------------------------------------------------------------------


def _get_optimization_passes(
    caps: EpCapabilities,
    dtype: ir.DataType,
    model_role: str = "decoder",
) -> tuple[
    list[tuple[str, list | ir.passes.InPlacePass]],
    list[tuple[str, list | ir.passes.InPlacePass]],
]:
    """Return ``(fuse_stages, lower_stages)`` for the given capabilities.

    Queries the :class:`EpCapabilities` object rather than branching on EP
    name strings. Adding a new EP requires only a new registry entry —
    no changes to this function.

    Args:
        caps: EP capability descriptor from :data:`~mobius._execution_providers.ep_registry`.
        dtype: Model dtype for GQA/PackedAttn support checks.
        model_role: Semantic role. GQA fusion only applies to ``"decoder"``.

    Returns:
        ``(fuse_stages, lower_stages)`` — each a list of ``(name, payload)``
        tuples where payload is a rule list or IR pass.
    """
    fuse: list[tuple[str, list | ir.passes.InPlacePass]] = []
    lower: list[tuple[str, list | ir.passes.InPlacePass]] = []

    # --- Attention fusion (decoder only) ---
    if model_role == "decoder" and dtype in caps.gqa_dtypes:
        fuse.append(
            (
                "GQAFusion",
                list(group_query_attention_rules()),
            )
        )

    # --- QKV packing (decoder only, gated by qkv_pack_dtypes) ---
    if model_role == "decoder" and dtype in caps.qkv_pack_dtypes:
        fuse.append(("PackQKV", list(pack_qkv_for_gqa_rules())))

    if model_role in {"decoder", "masked-decoder"}:
        if dtype in caps.qkv_projection_pack_dtypes:
            fuse.append(("PackQKVProjections", pack_qkv_projections_pass()))
        if dtype in caps.matmul_nbits_qkv_pack_dtypes:
            fuse.append(("PackMatMulNBitsQKV", pack_matmul_nbits_qkv_pass()))

    # --- Normalization fusions (all roles, all dtypes) ---
    # When supports_skip_layer_norm=False (e.g. trt-rtx), fusion is skipped;
    # InlinePass in optimize_model() expands any pre-existing nodes instead.
    if caps.supports_skip_layer_norm:
        fuse.append(("SkipNorm", list(skip_norm_rules())))
        fuse.append(("SkipLayerNorm", list(skip_layer_norm_rules())))

    # --- Activation fusions (all roles, all dtypes) ---
    fuse.append(("GeluFusion", list(gelu_fusion_rules())))

    # --- Lowering passes ---
    # SkipLayerNorm/SimplifiedLayerNorm decomposition is handled by InlinePass
    # using registered ir.Function bodies — not rewrite rules.
    if not caps.supports_fused_rope:
        lower.append(("SeparateRoPE", list(separate_rope_rules())))
        lower.append(("UnpackQKV", list(unpack_qkv_rules())))

    # Reshape rank-4 RMSNorm (q/k norm) to rank-3 for the QNN HTP, which miscomputes it.
    if not caps.supports_rank4_rmsnorm:
        lower.append(("HtpRank4RMSNorm", list(htp_rank4_rmsnorm_rules())))

    # Decompose the opset-24 RotaryEmbedding op into rotate-half primitives for
    # EPs without a RotaryEmbedding kernel (QNN HTP), where the op falls to CPU.
    if not caps.supports_rotary_embedding:
        lower.append(("DecomposeRotaryEmbedding", list(decompose_rope_rules())))

    # Rewrite the static-cache TensorScatter KV write into ScatterND for EPs
    # without a TensorScatter kernel (QNN HTP), where it falls to CPU.
    if not caps.supports_tensor_scatter:
        lower.append(("TensorScatterToScatterND", list(tensor_scatter_to_scatternd_rules())))

    # Decompose the fused opset-24 Attention op into SDPA primitives for EPs
    # without an Attention kernel (QNN HTP), where the fused op falls to CPU.
    # An IR pass (not a rewrite rule) so it can rewire the op's 3 outputs, whose
    # KV-cache present tensors are graph outputs on some layers and dead on
    # shared-KV layers. Runs after the batched rewrite rules (lower_ir_passes).
    if not caps.supports_attention:
        lower.append(("DecomposeAttention", decompose_attention_pass()))

    # NOTE: MatMulNBits → QDQ lowering is handled by the InlinePass mechanism
    # (a registered com.microsoft::MatMulNBits function body), not a rewrite
    # rule — see optimize_model()'s _should_inline and mobius.functions. It is
    # gated by ``supports_matmul_nbits`` there.

    # --- Graph-capture rewrite ---
    # Supports graph capture for shared-KV layer models on WebGPU EP
    # (currently Gemma4). Pattern-based: only fires on models that emit the
    # dynamic Shape → ConstantOfShape → Cast empty-KV pattern. Gated by
    # requires_graph_capture_rewrite rather than enable_graph_capture because
    # not all graph-capture EPs need it — e.g. CUDA EP's Shape kernel is
    # already graph-capture-safe.
    if caps.requires_graph_capture_rewrite:
        lower.append(("StaticEmptyKV", list(static_empty_kv_rules())))

    # --- bfloat16 Clip lowering (all EPs) ---
    # ORT has no bfloat16 Clip kernel and expands the op's ONNX function body
    # into Less/Where, which also lack bfloat16 kernels — the unassigned nodes
    # abort session creation. Min/Max are kernel-backed and exactly equivalent.
    if dtype == ir.DataType.BFLOAT16:
        lower.append(("ClipToMinMax", list(clip_to_min_max_rules())))

    return fuse, lower


# ---------------------------------------------------------------------------
# Main optimization entry point
# ---------------------------------------------------------------------------


_P = ParamSpec("_P")


def _preserve_gguf_external_initializers(
    function: Callable[Concatenate[ir.Model, _P], None],
) -> Callable[Concatenate[ir.Model, _P], None]:
    @functools.wraps(function)
    def wrapped(model: ir.Model, *args: _P.args, **kwargs: _P.kwargs) -> None:
        if model.metadata_props.get("mobius.gguf.original_external_data") != "1":
            function(model, *args, **kwargs)
            return
        external = [
            (value, value.const_value)
            for graph in model.graphs()
            for value in graph.initializers.values()
            if isinstance(value.const_value, ir.ExternalTensor)
        ]
        # Shape/type inference and graph fusions remain available, but folding
        # must never decode or transcode original container-backed weights.
        for value, _ in external:
            value.const_value = None
        try:
            function(model, *args, **kwargs)
        finally:
            for value, tensor in external:
                value.const_value = tensor

    return wrapped


@_preserve_gguf_external_initializers
def optimize_model(
    model: ir.Model,
    ep: str = "default",
    dtype: ir.DataType = ir.DataType.FLOAT,
    model_role: str = "decoder",
    trace: bool = False,
    fp8_kv_cache: bool = False,
    kv_cache_scales: dict[int, tuple[float, float]] | None = None,
    transposed_matmul: bool = False,
) -> None:
    """Apply EP-aware optimization passes to *model* in-place.

    Runs a five-stage pipeline:

    1. **Cleanup** — identity elimination, CSE, dead-code removal, constant
       folding, shape inference (EP-agnostic; always applied).
    2. **Fusion** — promote standard ops to EP-supported fused ops
       (e.g. GQA, SkipNorm, GeluFusion). Gated by ``(ep, dtype)`` and role.
    3. **Lowering** — decompose ops the EP cannot execute
       (e.g. SeparateRoPE for DML).
    4. **Fold** — final dead-node removal and constant folding.

    After fusion, if GQA was expected for ``(ep, dtype)`` but zero
    ``GroupQueryAttention`` nodes were produced while ``Attention`` nodes
    remain, a warning is emitted. This catches silent rule-match failures.

    Args:
        model: The ONNX IR model to optimize in-place.
        ep: Target execution provider. Must be registered in
            :data:`~mobius._execution_providers.ep_registry`.
        dtype: Model dtype for support-matrix lookups.
        model_role: Semantic role of this model component.
        trace: When ``True``, emit per-stage diagnostic logs at INFO level.
        fp8_kv_cache: When ``True``, convert decoder
            ``GroupQueryAttention`` KV caches to ``FLOAT8E4M3FN`` (per-tensor
            E4M3) via :class:`~mobius._passes.Fp8KvCachePass`. Only applied
            when GQA fusion is active for ``(ep, dtype)``,
            ``model_role == "decoder"``, and the EP ships the FP8 GQA kernel
            (``caps.supports_fp8_kv_cache`` — currently CUDA only); otherwise a
            warning is emitted and the request is ignored.
        kv_cache_scales: Optional ``layer_id -> (k_scale, v_scale)`` map of
            per-tensor FP8 scales (from offline calibration). Only used when
            ``fp8_kv_cache`` is ``True``; layers absent from the map use a unit
            scale of ``1.0``.
        transposed_matmul: When ``True``, rewrite decoder projections into
            ``com.microsoft::FusedMatMul`` with ``transB=1`` via
            :class:`~mobius._passes.TransposedWeightMatMulPass`, so their
            weights keep the checkpoint's ``[out, in]`` layout. Runs after the
            fusion and lowering stages, so GQA fusion and Q/K/V packing match
            the ``MatMul`` nodes first. Only applied when
            ``caps.supports_transposed_matmul`` (currently CUDA only);
            otherwise a warning is emitted and the request is ignored. Other
            roles (encoders, embeddings) are left alone.

    Raises:
        ValueError: If *ep* is not a registered execution provider or a native
            ``MatMulNBits`` block size is incompatible with its capabilities.
    """
    # Stage 1: Base cleanup (EP-agnostic — always applied).
    if trace:
        before_total = sum(_count_all_ops(model).values())
        logger.info("[EP Trace] Target: %s, dtype: %s, role: %s", ep, dtype, model_role)
        logger.info("[EP Trace] Stage 1: Cleanup (%d passes)", len(_DEFAULT_PASSES))

    cleanup_pass = ir.passes.PassManager(_DEFAULT_PASSES, steps=2)
    if flags.suppress_dedup_warning:
        with _suppress_dedup_empty_initializer_warnings():
            cleanup_pass(model)
    else:
        cleanup_pass(model)

    if trace:
        after_total = sum(_count_all_ops(model).values())
        logger.info(
            "[EP Trace]   Cleanup: %d → %d nodes (%+d)",
            before_total,
            after_total,
            after_total - before_total,
        )

    # Stage 2+3: Fusion + InlinePass + Lowering — gated by EP capabilities.
    caps = ep_registry.get(ep)
    if caps is None:
        raise ValueError(
            f"Unknown execution provider {ep!r}. Supported: {sorted(ep_registry)}"
        )

    if caps.supports_matmul_nbits and caps.requires_power_of_two_matmul_nbits_blocks:
        for node in model.graph.all_nodes():
            if node.domain != "com.microsoft" or node.op_type != "MatMulNBits":
                continue
            block_size = node.attributes.get_int("block_size", 128)
            if block_size < 16 or block_size & (block_size - 1):
                raise ValueError(
                    f"MatMulNBits node {node.name!r} with block_size={block_size} "
                    f"is incompatible with execution provider {caps.name!r}: "
                    "native blocks must be a power of two >= 16. "
                    "Choose a compatible EP or quantization layout; "
                    "weights are not automatically reblocked."
                )

    gqa_allowed = model_role == "decoder" and not requires_arbitrary_attention_mask(
        model.graph
    )
    optimization_role = (
        model_role if gqa_allowed or model_role != "decoder" else "masked-decoder"
    )
    fuse_stages, lower_stages = _get_optimization_passes(
        caps,
        dtype,
        optimization_role,
    )

    # Register standard-ONNX ir.Function bodies for all known custom ops.
    # InlinePass below uses these to expand ops the EP cannot execute.
    moe_fallback = flags.experimental_opset29 and (
        caps.name == "onnx-standard" or not caps.supports_fused_moe
    )
    qmoe_fallback = moe_fallback and caps.name == "onnx-standard"
    for root in (model.graph, *(function.graph for function in model.functions.values())):
        for node in root.all_nodes():
            if node.domain != "com.microsoft" or node.op_type not in {"MoE", "QMoE"}:
                continue
            if node.op_type == "MoE" and moe_fallback:
                continue
            if node.op_type == "QMoE" and qmoe_fallback:
                if node.overload and node.op_identifier() not in model.functions:
                    raise unsupported_moe(
                        "Cannot lower a QMoE overload with no function body."
                    )
                continue
            if node.overload or node.op_identifier() in model.functions:
                raise unsupported_moe(
                    f"A local {node.op_type} function cannot substitute for the native kernel."
                )
            data = node.inputs[0] if node.inputs else None
            node_dtype = data.dtype if data is not None and data.dtype is not None else dtype
            if not native_moe_available(caps, node_dtype, packed=node.op_type == "QMoE"):
                raise unsupported_moe(
                    f"{caps.name!r} cannot execute native {node.op_type} at {node_dtype}; "
                    "Selected-expert INT4/INT3 QDQ requires experimental opset 29 on onnx-standard."
                )
            if node.op_type == "QMoE":
                if any(
                    node.attributes.get_int(name, 4) not in {4, 8}
                    for name in (
                        "expert_weight_bits",
                        "fc1_expert_weight_bits",
                        "fc2_expert_weight_bits",
                        "fc3_expert_weight_bits",
                    )
                ):
                    raise unsupported_moe("Native QMoE has no qualified packed bit-width ABI.")
                if node.attributes.get_string("quant_type", "int") == "fp4" and (
                    caps.name != "cuda"
                    or node_dtype not in {ir.DataType.FLOAT16, ir.DataType.BFLOAT16}
                ):
                    raise unsupported_moe("Native FP4 QMoE requires CUDA FP16 or BF16.")
                if (
                    caps.name == "cuda"
                    and len(node.inputs) > 14
                    and node.inputs[14] is not None
                ):
                    raise unsupported_moe("CUDA QMoE does not honor explicit routing weights.")
    register_function_bodies(model, moe_fallback=moe_fallback, qmoe_fallback=qmoe_fallback)

    # Build InlinePass criteria: expand custom ops this EP doesn't support.
    def _should_inline(func: ir.Function) -> bool:
        # onnx-standard EP: inline every function whose domain is not a standard
        # ONNX domain. This covers both the well-known ops below AND parametric
        # ops like CausalConvWithState and LinearAttention registered per-model.
        if caps.name == "onnx-standard" and func.domain not in _STANDARD_ONNX_DOMAINS:
            return True
        # ORT's CUDA EP has no CausalConvWithState kernel. Keeping the local
        # function call causes TransformerMemcpy to inspect a node without a
        # provider assignment and abort session initialization. Inline its
        # standard Conv-based body so hybrid decoders run on CUDA.
        if (
            caps.name == "cuda"
            and func.domain == "com.microsoft"
            and func.name == "CausalConvWithState"
        ):
            return True
        if func.domain == "com.microsoft" and func.name in (
            "SkipLayerNormalization",
            "SkipSimplifiedLayerNormalization",
        ):
            return not caps.supports_skip_layer_norm
        if func.domain == "com.microsoft" and func.name == "PackedMultiHeadAttention":
            return not caps.supports_packed_multi_head_attention
        # MatMulNBits (blockwise-INT4) → QDQ (DequantizeLinear + MatMul) for EPs
        # without a MatMulNBits kernel (QNN HTP). Supported EPs (CPU/CUDA/…) keep
        # the compact contrib op and its native kernel; the function body stays
        # registered but uninlined (kernels take precedence over local functions).
        if func.domain == "com.microsoft" and func.name == "MatMulNBits":
            return not caps.supports_matmul_nbits
        if func.domain == "com.microsoft" and func.name == "MoE":
            return moe_fallback
        if func.domain == "com.microsoft" and func.name == "QMoE":
            return qmoe_fallback
        return False

    trace_entries: list[_TraceEntry] = []

    if trace:
        logger.info("[EP Trace] Stage 2: Fusion (%d rule groups)", len(fuse_stages))
        for name, rules_or_pass in fuse_stages:
            before = _count_all_ops(model)
            _apply_stage(model, rules_or_pass)
            after = _count_all_ops(model)
            entry = _make_trace_entry(name, before, after)
            trace_entries.append(entry)
            _log_trace_entry(entry)

        logger.info("[EP Trace] Stage 2b: InlinePass (expand unsupported custom ops)")
        before = _count_all_ops(model)
        _inline_function_bodies(model, _should_inline)
        after = _count_all_ops(model)
        trace_entries.append(_make_trace_entry("InlinePass", before, after))
        _log_trace_entry(trace_entries[-1])

        logger.info(
            "[EP Trace] Stage 3: Lowering (%d rule groups for %s)", len(lower_stages), ep
        )
        for name, rules_or_pass in lower_stages:
            before = _count_all_ops(model)
            _apply_stage(model, rules_or_pass)
            after = _count_all_ops(model)
            entry = _make_trace_entry(name, before, after)
            trace_entries.append(entry)
            _log_trace_entry(entry)
    else:
        _apply_stages(model, fuse_stages)

        # Expand unsupported custom ops via registered ir.Function bodies.
        _inline_function_bodies(model, _should_inline)

        _apply_stages(model, lower_stages)

    # Transposed-weight projections: after fusion and lowering, so the GQA
    # and PackQKV rewrites have matched the plain MatMul nodes, and before
    # weights are loaded, so FoldTransposedInitializerPass finds no Transpose
    # left to fold for the rewritten projections.
    if transposed_matmul and model_role == "decoder":
        if caps.supports_transposed_matmul:
            TransposedWeightMatMulPass()(model)
        else:
            warnings.warn(
                f"transposed_matmul=True was requested but ep={ep!r} does not "
                f"enable transposed-weight projections (currently only "
                f"--execution-provider cuda). Ignoring the request.",
                stacklevel=4,
            )

    # Stage 4: Final dead-node removal, constant folding, and dead input
    # cleanup after rewrites.
    if trace:
        before_fold = sum(_count_all_ops(model).values())
        logger.info("[EP Trace] Stage 4: Constant folding")

    fold_pass = ir.passes.PassManager(
        [
            common_passes.RemoveUnusedNodesPass(),
            # CSE after lowering collapses duplicate Gather(cos/sin, position_ids)
            # nodes introduced by SeparateRoPE in Stage 3 (2 per layer → 2 total).
            common_passes.CommonSubexpressionEliminationPass(),
            onnxscript.optimizer._constant_folding.FoldConstantsPass(
                shape_inference=False,
                input_size_limit=8192,
                output_size_limit=_FOLD_OUTPUT_SIZE_LIMIT,
            ),
            # Remove graph inputs whose consumers were all eliminated by
            # fusion (e.g. position_ids when GQA absorbs RoPE).
            RemoveDeadGraphInputsPass(),
        ]
    )
    fold_pass(model)

    if trace:
        after_fold = sum(_count_all_ops(model).values())
        logger.info(
            "[EP Trace]   Fold: %d → %d nodes (%+d)",
            before_fold,
            after_fold,
            after_fold - before_fold,
        )
        logger.info(
            "[EP Trace] Summary: %d nodes total, ep=%s, dtype=%s",
            after_fold,
            ep,
            dtype.name,
        )

    # Fusion assertion: warn if GQA was expected but no GQA nodes produced.
    if gqa_allowed and dtype in caps.gqa_dtypes:
        gqa_count = _count_ops(model, "GroupQueryAttention")
        attn_count = sum(
            node.op_type == "Attention"
            and node.metadata_props.get("mobius.attention.preserve_standard") != "true"
            for node in model.graph.all_nodes()
        )
        if gqa_count == 0 and attn_count > 0:
            warnings.warn(
                f"GQA fusion expected for ep={ep!r}/dtype={dtype} but found "
                f"0 GroupQueryAttention and {attn_count} Attention nodes. "
                f"The model may run slower than expected on this EP. "
                f"Check that the attention pattern matches the GQA rewrite rule.",
                stacklevel=4,
            )

    # FP8 KV cache: convert GroupQueryAttention KV caches to FLOAT8E4M3FN.
    # Runs after fusion so the GQA nodes exist. Requires GQA (a decoder on a
    # GQA-capable EP/dtype); otherwise there is no KV-cache op to convert.
    if fp8_kv_cache:
        gqa_active = gqa_allowed and dtype in caps.gqa_dtypes
        if not gqa_active or not caps.supports_fp8_kv_cache:
            warnings.warn(
                f"fp8_kv_cache=True was requested but the FP8 GQA KV-cache kernel "
                f"is not available for ep={ep!r}/dtype={dtype}/role={model_role!r}. "
                f"FP8 KV cache requires a GroupQueryAttention decoder on an EP with "
                f"the FP8 kernel (currently only --execution-provider cuda with an "
                f"fp16/bf16 dtype). Ignoring the request.",
                stacklevel=4,
            )
        else:
            fp8_pass = Fp8KvCachePass(kv_cache_scales)
            fp8_pass(model)
            if fp8_pass.converted == 0:
                # The gate above tests the *intent* to fuse GQA; only the pass
                # knows the outcome. FP8 KV storage is a property of the
                # attention operator, because the scales that dequantize the
                # cache on read are node inputs: GroupQueryAttention has
                # ``k_scale``/``v_scale``, ai.onnx ``Attention`` has no such
                # slot. Retyping a cache that no operator can dequantize would
                # declare FP8 over data that is read as fp16 — silently wrong
                # numerics — and quietly leaving the cache at the model dtype
                # would hand back a package that does not do what was asked.
                raise ValueError(
                    "fp8_kv_cache=True was requested but the optimized graph "
                    "exposes no GroupQueryAttention KV cache to convert. FP8 KV "
                    "storage needs an attention operator with k_scale/v_scale "
                    "inputs to dequantize the cache on read; a static-cache "
                    "export scatters into fixed buffers read by ai.onnx "
                    "Attention, which has no such inputs. Build without "
                    "--features fp8-kv-cache, or without --features static-cache "
                    "so the decoder fuses to GroupQueryAttention."
                )

    # Rewrites may insert producers after existing consumers.
    model.graph.sort()
    if caps.name == "onnx-standard":
        validate_standard_onnx(model, component=model.graph.name or model_role)


@_preserve_gguf_external_initializers
def fold_initializers_after_weights(model: ir.Model) -> None:
    """Lazily fold initializer matrix Transpose and Concat nodes.

    Preserve the shipped root Transpose naming convention and fold projection
    packing to a fixed point. Generic weight layout chains remain explicit.
    """
    # size_limit=1 (default 16) also lifts rank-0 scalars, as onnxscript's ORT path does.
    common_passes.LiftConstantsToInitializersPass(size_limit=1)(model)
    for graph in model.graphs():
        for value in graph.initializers.values():
            tensor = value.const_value
            if tensor is not None:
                source_files = (
                    (tensor.path,)
                    if isinstance(tensor, ir.ExternalTensor)
                    else tensor.meta.get(LAZY_SOURCE_FILES_META_KEY, ())
                )
                if source_files:
                    model.meta[LAZY_SOURCE_FILES_META_KEY] = frozenset(
                        (*model.meta.get(LAZY_SOURCE_FILES_META_KEY, ()), *source_files)
                    )
    common_passes.RemoveUnusedNodesPass()(model)
    lazy_passes = (
        FoldTransposedInitializerPass(),
        FoldConcatInitializersPass(),
    )
    while True:
        modified = False
        for lazy_pass in lazy_passes:
            modified = lazy_pass(model).modified or modified
        common_passes.RemoveUnusedNodesPass()(model)
        if not modified:
            break
