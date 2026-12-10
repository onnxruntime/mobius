# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Physical MiniMax-M3/M3.1 GGUF topology and source-byte scale contracts."""

from __future__ import annotations

import dataclasses
import math

import onnx_ir as ir

from mobius.models.gguf_minimax_m3 import MiniMaxM3GGUFConfig


def minimax_m3_postprocess(config, metadata, model):
    arch = "minimax-m3"

    def integer(suffix, *, minimum=1):
        value = metadata[f"{arch}.{suffix}"]
        if type(value) is not int or value < minimum:
            raise ValueError(f"{arch}.{suffix} must be an integer >= {minimum}")
        return value

    layers = integer("block_count")
    dense = integer("leading_dense_block_count", minimum=0)
    if dense > layers:
        raise ValueError("MiniMax leading dense FFN count exceeds block count")
    names = set(model.tensor_names)
    sparse = []
    scales = []
    for i in range(layers):
        family = {
            f"blk.{i}.indexer.{projection}_{parameter}.weight"
            for projection in ("q", "k")
            for parameter in ("proj", "norm")
        }
        found = names & family
        if found and found != family:
            raise ValueError(f"MiniMax layer {i} has a partial sparse indexer family")
        sparse.append(bool(found))
        scale_names = {f"blk.{i}.ffn_{p}_exps.scale" for p in ("gate", "up", "down")}
        found = names & scale_names
        scales.extend(sorted(found))
    declared = metadata.get(f"{arch}.attention.indexer.types")
    if declared is not None and (
        len(declared) != layers
        or any(type(x) not in (bool, int) or x not in (0, 1) for x in declared)
        or list(map(bool, declared)) != sparse
    ):
        raise ValueError("MiniMax indexer.types contradicts physical indexer tensors")
    # Older M3 lacks leading indexers; M3.1 has them. FFN density is not an
    # attention schedule, and names/general.name must not override physical state.
    heads = integer("attention.head_count")
    kv_heads = integer("attention.head_count_kv")
    dim = integer("attention.key_length")
    index_heads = integer("attention.indexer.head_count")
    index_dim = integer("attention.indexer.key_length")
    rotary = integer("rope.dimension_count")
    if (
        heads % kv_heads
        or index_heads != kv_heads
        or rotary % 2
        or rotary > min(dim, index_dim)
    ):
        raise ValueError("MiniMax requires GQA-aligned index heads and even partial RoPE")
    if integer("attention.value_length") != dim:
        raise ValueError("MiniMax requires equal key/value head dimensions")
    if (
        integer("expert_gating_func") != 2
        or metadata.get(f"{arch}.expert_weights_norm") is not True
    ):
        raise ValueError("MiniMax requires normalized sigmoid expert routing")
    experts, topk = integer("expert_count"), integer("expert_used_count")
    if topk > experts:
        raise ValueError("MiniMax expert top-k exceeds expert count")
    epsilon = float(metadata[f"{arch}.attention.layer_norm_rms_epsilon"])
    theta = float(metadata[f"{arch}.rope.freq_base"])
    scale = float(metadata[f"{arch}.expert_weights_scale"])
    if any(not math.isfinite(x) or x <= 0 for x in (epsilon, theta, scale)):
        raise ValueError("MiniMax epsilon, RoPE base and expert scale must be finite positive")
    block_size = integer("attention.indexer.block_size")
    budget = integer("attention.indexer.top_k")
    local = integer("attention.indexer.local_blocks", minimum=0)
    if local > budget:
        raise ValueError("MiniMax local blocks exceed sparse top-k budget")
    fields = dataclasses.asdict(config)
    fields.update(
        model_type="minimax_m3_gguf",
        dtype=ir.DataType.BFLOAT16,
        hidden_act="silu",
        num_hidden_layers=layers,
        num_attention_heads=heads,
        num_key_value_heads=kv_heads,
        head_dim=dim,
        partial_rotary_factor=rotary / dim,
        rope_theta=theta,
        rms_norm_eps=epsilon,
        intermediate_size=integer("feed_forward_length"),
        moe_intermediate_size=integer("expert_feed_forward_length"),
        num_local_experts=experts,
        num_experts_per_tok=topk,
        n_shared_experts=integer("expert_shared_count"),
        routed_scaling_factor=scale,
        tie_word_embeddings=False,
        msa_heads=index_heads,
        msa_head_dim=index_dim,
        msa_block_size=block_size,
        msa_topk=budget,
        msa_local_blocks=local,
        msa_layers=tuple(sparse),
        dense_layers=dense,
        expert_scale_names=tuple(scales),
    )
    result = MiniMaxM3GGUFConfig(**fields)
    validate_minimax_m3_tensors(model, result)
    return result


def validate_minimax_m3_tensors(model, config):
    c = config
    expected = {
        "token_embd.weight": (c.vocab_size, c.hidden_size),
        "output.weight": (c.vocab_size, c.hidden_size),
        "output_norm.weight": (c.hidden_size,),
    }
    for i in range(c.num_hidden_layers):
        prefix = f"blk.{i}."
        shapes = {
            "attn_norm.weight": (c.hidden_size,),
            "ffn_norm.weight": (c.hidden_size,),
            "attn_q_norm.weight": (c.head_dim,),
            "attn_k_norm.weight": (c.head_dim,),
            "attn_q.weight": (c.num_attention_heads * c.head_dim, c.hidden_size),
            "attn_k.weight": (c.num_key_value_heads * c.head_dim, c.hidden_size),
            "attn_v.weight": (c.num_key_value_heads * c.head_dim, c.hidden_size),
            "attn_output.weight": (c.hidden_size, c.num_attention_heads * c.head_dim),
        }
        if c.msa_layers[i]:
            shapes.update(
                {
                    "indexer.q_proj.weight": (c.msa_heads * c.msa_head_dim, c.hidden_size),
                    "indexer.k_proj.weight": (c.msa_head_dim, c.hidden_size),
                    "indexer.q_norm.weight": (c.msa_head_dim,),
                    "indexer.k_norm.weight": (c.msa_head_dim,),
                }
            )
        if i < c.dense_layers:
            for p in ("gate", "up", "down"):
                shapes[f"ffn_{p}.weight"] = (
                    (c.hidden_size, c.intermediate_size)
                    if p == "down"
                    else (c.intermediate_size, c.hidden_size)
                )
        else:
            shapes["ffn_gate_inp.weight"] = (c.num_local_experts, c.hidden_size)
            shapes["exp_probs_b.bias"] = (c.num_local_experts,)
            width = c.moe_intermediate_size
            for p in ("gate", "up", "down"):
                matrix = (c.hidden_size, width) if p == "down" else (width, c.hidden_size)
                shapes[f"ffn_{p}_exps.weight"] = (c.num_local_experts, *matrix)
                shared = width * c.n_shared_experts
                shapes[f"ffn_{p}_shexp.weight"] = (
                    (c.hidden_size, shared) if p == "down" else (shared, c.hidden_size)
                )
                if f"{prefix}ffn_{p}_exps.scale" in c.expert_scale_names:
                    shapes[f"ffn_{p}_exps.scale"] = (c.num_local_experts,)
        expected.update({prefix + key: value for key, value in shapes.items()})
    actual = {name: tuple(model.get_tensor_shape(name)) for name in model.tensor_names}
    malformed = {
        name: (actual[name], shape)
        for name, shape in expected.items()
        if name in actual and actual[name] != shape
    }
    if expected.keys() != actual.keys() or malformed:
        raise ValueError(
            f"Invalid MiniMax GGUF tensor closure: missing={sorted(expected.keys() - actual.keys())}, "
            f"unexpected={sorted(actual.keys() - expected.keys())}, malformed={malformed}"
        )
