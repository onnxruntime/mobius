# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Original-layout final Hy4 GGUF import, without weight materialization.

Sources: tencent/Hy4 d5189e504c89ca3bcf58a2d1b58e5a9f2ecdbe3d;
AngelSlim/Hy4-GGUF 3ab6319e385d482075b5e9eb6e4bc1c3ffede8ec.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import onnx_ir as ir

from mobius.models.hy_v4 import Hy4Config


def hy4_config(source) -> tuple[Hy4Config, float]:
    """Read final Hy4's explicitly serialized MLA/iHC/DSA geometry."""
    md = source.metadata

    def integer(key):
        value = md[f"hy_v4.{key}"]
        if type(value) is not int or value <= 0:
            raise ValueError(f"hy_v4.{key} must be a positive integer")
        return value

    def positive(key):
        value = md[f"hy_v4.{key}"]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
        ):
            raise ValueError(f"hy_v4.{key} must be finite and positive")
        return float(value)

    layers = integer("block_count")
    schedule = md["hy_v4.attention.indexer.types"]
    if (
        not isinstance(schedule, list)
        or len(schedule) != layers
        or any(type(v) is not bool for v in schedule)
        or not schedule[0]
    ):
        raise ValueError("Hy4 indexer.types must contain one boolean per layer and start full")
    clamp = md["hy_v4.swiglu_clamp_exp"]
    if (
        not isinstance(clamp, list)
        or len(clamp) != layers
        or any(v != clamp[0] for v in clamp)
    ):
        raise ValueError("Hy4 requires an explicit uniform per-layer routed SwiGLU clamp")
    if (
        isinstance(clamp[0], bool)
        or not isinstance(clamp[0], (int, float))
        or not math.isfinite(clamp[0])
        or clamp[0] <= 0
    ):
        raise ValueError("Hy4 routed SwiGLU clamp must be finite and positive")
    rope = integer("rope.dimension_count")
    rank = integer("attention.kv_lora_rank")
    key = integer("attention.key_length_mla")
    index = integer("attention.indexer.key_length")
    if (
        rope % 2
        or key <= rope
        or index <= rope
        or integer("attention.key_length") != rank + rope
        or integer("attention.value_length") != rank
    ):
        raise ValueError("Hy4 MLA/indexer/cache dimensions are inconsistent")
    sections = md.get("hy_v4.rope.dimension_sections")
    if md.get("hy_v4.rope.scaling.type", "none") not in {"none", "default"}:
        raise ValueError("Hy4 scaled RoPE metadata is not implemented")
    if md.get("hy_v4.attention.head_count_kv", 1) != 1:
        raise ValueError("Hy4 compressed MLA requires one shared KV latent")
    if sections is not None and (
        not isinstance(sections, list)
        or len(sections) != 4
        or any(type(v) is not int or v < 0 for v in sections)
        or 2 * sum(sections) != rope
    ):
        raise ValueError("Hy4 M-RoPE sections must sum to half the rotated dimension")
    if (
        md.get("hy_v4.expert_gating_func") != 2
        or md.get("hy_v4.expert_weights_norm") is not True
    ):
        raise ValueError("Hy4 requires normalized sigmoid expert routing")
    if (
        md.get("hy_v4.expert_group_count", 1) != 1
        or md.get("hy_v4.expert_group_used_count", 1) != 1
    ):
        raise ValueError("Hy4 GGUF grouped-router metadata is not supported")
    dense = md["hy_v4.leading_dense_block_count"]
    if type(dense) is not int or not 0 <= dense < layers:
        raise ValueError("Hy4 leading_dense_block_count must identify a dense prefix")
    experts, topk = integer("expert_count"), integer("expert_used_count")
    if topk > experts:
        raise ValueError("Hy4 expert_used_count exceeds expert_count")
    config = Hy4Config(
        model_type="hy_v4",
        hidden_size=integer("embedding_length"),
        intermediate_size=integer("feed_forward_length"),
        num_hidden_layers=layers,
        num_attention_heads=integer("attention.head_count"),
        num_key_value_heads=1,
        head_dim=key,
        vocab_size=integer("vocab_size"),
        max_position_embeddings=integer("context_length"),
        rms_norm_eps=positive("attention.layer_norm_rms_epsilon"),
        rope_theta=positive("rope.freq_base"),
        rope_type="default",
        hy4_rope_interleaved=sections is None,
        q_lora_rank=integer("attention.q_lora_rank"),
        kv_lora_rank=rank,
        qk_rope_head_dim=rope,
        qk_nope_head_dim=key - rope,
        v_head_dim=integer("attention.value_length_mla"),
        num_local_experts=experts,
        num_experts_per_tok=topk,
        moe_intermediate_size=integer("expert_feed_forward_length"),
        n_shared_experts=integer("expert_shared_count"),
        first_k_dense_replace=dense,
        routed_scaling_factor=positive("expert_weights_scale"),
        swiglu_limit=float(clamp[0]),
        index_n_heads=integer("attention.indexer.head_count"),
        index_head_dim=index,
        index_topk=integer("attention.indexer.top_k"),
        indexer_types=["full" if v else "shared" for v in schedule],
        hc_mult=integer("hyper_connection.count"),
        hc_eps=positive("hyper_connection.epsilon"),
        dtype=ir.DataType.FLOAT,
        hidden_act="silu",
        tie_word_embeddings=False,
    )
    return config, positive("hyper_connection.magnitude")


def hy4_weight_name(name: str, architecture: str) -> str:
    """Preserve native source axes and banks; change only parameter names."""
    if architecture != "hy_v4":
        raise ValueError("Hy4 weight mapper requires hy_v4 architecture")
    name = re.sub(r"^blk\.(\d+)\.", r"layers.\1.", name)
    if name.endswith(".bias"):
        name = name.removesuffix(".bias")
        if name.endswith("indexer.k_norm"):
            return name.replace("indexer.k_norm", "indexer_k_norm_bias")
    else:
        name = name.removesuffix(".weight")
    return name.replace("indexer.", "indexer_")


def build_hy4_from_source(
    source,
    *,
    dtype,
    execution_provider,
    source_path: Path,
    source_filename: str,
    dfly2=None,
    target_config=None,
    multimodal=False,
    defer_dfly2=False,
):
    """Bind the full validated text tensor closure to original external bytes."""
    from mobius._builder import build_from_module, resolve_dtype
    from mobius._flags import flags
    from mobius.integrations.gguf._packed import _PACKED_FORMATS, bind_packed_weights
    from mobius.integrations.gguf._tokenizer import inspect_gguf_tokenizer
    from mobius.models.hy_v4 import Hy4GGUFModel
    from mobius.tasks._hy_v4 import Hy4Task

    if not flags.experimental_opset29 or execution_provider != "onnx-standard":
        raise ValueError(
            "Hy4 original-byte import requires experimental opset 29 and ep=onnx-standard"
        )
    compute_dtype = resolve_dtype(dtype) or ir.DataType.BFLOAT16
    if compute_dtype not in (ir.DataType.FLOAT, ir.DataType.BFLOAT16):
        raise ValueError(
            "Hy4 implements float32 or bfloat16 compute; original stored weight dtypes are unchanged"
        )
    if not source.is_little_endian:
        raise ValueError("Hy4 original-byte import requires little-endian GGUF storage")
    tokenizer_verdict = inspect_gguf_tokenizer(source.metadata, source=str(source_path))
    config, magnitude = hy4_config(source)
    config.dtype = compute_dtype
    if multimodal:
        sections = source.metadata.get("hy_v4.rope.dimension_sections")
        if sections is None or sections[3] != 0:
            raise ValueError(
                "Hy4 multimodal import requires the exact three-axis M-RoPE sections"
            )
        config.mrope_section = sections[:3]
        config.mrope_interleaved = True
    draft_layers = ()
    if dfly2 is not None:
        if target_config is None:
            raise ValueError("Hy4 DFly2 requires the exact official target_config")
        from mobius.integrations.gguf._hy_v4_dfly2 import _config

        draft_layers = _config(target_config, config).target_kv_layers
    elif target_config is not None:
        raise ValueError("Hy4 target_config requires an original DFly2 shard")
    module = Hy4GGUFModel(
        config, magnitude=magnitude, draft_target_layers=draft_layers, multimodal=multimodal
    )
    expected = {}
    for name, param in module.named_parameters():
        if param.const_value is None:
            assert param.shape is not None
            expected[name] = tuple(param.shape)
    # RoPE owns only generated constants, not checkpoint parameters.
    actual = {}
    for name in source.tensor_names:
        target = hy4_weight_name(name, source.architecture)
        if target in actual:
            raise ValueError(f"Hy4 source tensors collide at {target}")
        actual[target] = tuple(source.get_tensor_shape(name))
        qtype = source.tensor_storage_range(name)[2]
        if (
            qtype not in {"F32", "F16", "BF16"}
            and f"gguf:{qtype.lower()}" not in _PACKED_FORMATS
        ):
            raise ValueError(
                f"Hy4 tensor {name} has unsupported original codec {qtype}; no transcoding is permitted"
            )
    if actual != expected:
        missing = sorted(expected.keys() - actual.keys())
        extra = sorted(actual.keys() - expected.keys())
        wrong = sorted(
            name for name in actual.keys() & expected.keys() if actual[name] != expected[name]
        )
        raise ValueError(
            f"Hy4 tensor closure mismatch: missing={missing[:5]}, extra={extra[:5]}, shapes={wrong[:5]}"
        )
    package = build_from_module(
        module, config, task=Hy4Task(), execution_provider=execution_provider
    )
    bind_packed_weights(
        package,
        source,
        module,
        config,
        name_mapper=hy4_weight_name,
        preprocess=lambda state: state,
    )
    package.gguf_architecture = "hy_v4"
    package.gguf_execution_provider = execution_provider
    package.gguf_source_path = str(source_path.resolve())
    package.gguf_source_filename = source_filename
    if not source.source_matches_path():
        raise ValueError("Hy4 GGUF source changed during graph construction")
    identities = getattr(source, "source_identities", None)
    package.gguf_source_identity = (
        tuple(identities) if identities is not None else source.source_identity
    )
    from mobius.integrations.gguf._component_export import (
        attach_tokenizer_export_report,
        resolve_tokenizer_export_verdict,
    )

    tokenizer_verdict = resolve_tokenizer_export_verdict(
        source, source_path, verdict=tokenizer_verdict
    )
    package.gguf_tokenizer_verdict = tokenizer_verdict
    attach_tokenizer_export_report(package, tokenizer_verdict, model_route="hy_v4")
    if dfly2 is not None and not defer_dfly2:
        from mobius.integrations.gguf._hy_v4_dfly2 import attach_hy4_dfly2

        attach_hy4_dfly2(package, source, dfly2, target_config, execution_provider)
    return package
