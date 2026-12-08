# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Qwen4 MoE GGUF storage adapters.

Reference: llama.cpp 59b716523f1ba73be12a9f0f51eb4c072b7fa523,
conversion/qwen4exp.py and src/models/qwen4exp.cpp. The official
Qwen4Moe decoder inherits Qwen4Exp in transformers c7dbc44b01662fbf53f9e39bd0ab1902f3e4a20c.
"""

from __future__ import annotations

import dataclasses
import re

import torch


def validate_qwen4_moe_tensors(model, *, source: str) -> None:
    """Validate the concrete fused layout, including the optional physical MTP block."""
    from mobius.integrations.gguf._qwen4_exp import _expected_shapes

    metadata = model.metadata
    from mobius.integrations.gguf._config_mapping import gguf_to_config
    from mobius.models.qwen4_exp import _build_layer_multipliers, _find_nth_prime_after

    config = gguf_to_config(model)
    ratios = list(metadata["qwen4exp.attention.compress_ratios"])
    recurrent = metadata.get("qwen4exp.attention.recurrent_layers")
    if recurrent is not None and list(recurrent) != [ratio == 0 for ratio in ratios]:
        raise ValueError(
            f"{source}: qwen4exp.attention.recurrent_layers contradicts compress_ratios. "
            "Restore the original per-layer schedules before importing."
        )
    if (
        metadata["qwen4exp.attention.value_length"]
        != metadata["qwen4exp.attention.key_length"]
    ):
        raise ValueError(
            f"{source}: Qwen4 QSA requires matching key_length and value_length. "
            "Use the matching original configuration and tensor set."
        )
    # PLE resets on the model's end-of-text token, not necessarily the
    # tokenizer's generation stop token (e.g. Qwen4 chat uses <|im_end|>).
    for field in ("qwen4exp.ple.eos_token_id", "tokenizer.ggml.eos_token_id"):
        token_id = metadata.get(field)
        if type(token_id) is not int or not 0 <= token_id < config.vocab_size:
            raise ValueError(f"{source}: {field} must be an integer within the vocabulary.")
    if metadata["qwen4exp.ple.layers"] != [1]:
        raise ValueError(
            f"{source}: Qwen4's combined GGUF engram table requires ple.layers=[1]. "
            "Use the official safetensors input for a different PLE layout."
        )
    if ratios[1] != 0:
        raise ValueError(
            f"{source}: Qwen4 PLE requires a linear-attention layer at index 1. "
            "Supply the original layer schedule."
        )
    if config.ple_embed_dim != (
        int(metadata["qwen4exp.embedding_length_per_layer_input"])
        * (config.ngram_size - 1)
        * config.heads_per_ngram
    ):
        raise ValueError(
            f"{source}: the GGUF PLE head width/count does not match the text embedding "
            "width. Supply matching engram metadata and weights."
        )
    vocab_sizes = [
        _find_nth_prime_after(config.ngram_vocab_size_base - 1, index + 1)
        for index in range((config.ngram_size - 1) * config.heads_per_ngram)
    ]
    offsets, offset = [], 0
    for size in vocab_sizes:
        offsets.append(offset)
        offset += size
    hashes = {
        "head_vocab_sizes": vocab_sizes,
        "head_offsets": offsets,
        "layer_multipliers": _build_layer_multipliers(
            config.vocab_size, config.ngram_size, 0, 1234
        ).tolist(),
    }
    for field, expected_values in hashes.items():
        if list(metadata[f"qwen4exp.ple.{field}"]) != expected_values:
            raise ValueError(
                f"{source}: qwen4exp.ple.{field} disagrees with the graph's ngram "
                "hash contract. Use an unmodified complete checkpoint; the importer "
                "cannot substitute different hash tables."
            )
    expected = _expected_shapes(metadata)
    actual = {
        name: tuple(int(dim) for dim in shape)
        for name, _data, _qtype, shape in model.tensor_items_raw()
    }
    hidden = int(metadata["qwen4exp.embedding_length"])
    streams = int(metadata["qwen4exp.hyper_connection.count"])
    rank = int(metadata["qwen4exp.hyper_connection.low_rank"])
    values = int(metadata["qwen4exp.ssm.inner_size"])
    heads = int(metadata["qwen4exp.ssm.time_step_rank"])
    layers = int(metadata["qwen4exp.block_count"])
    for index in range(layers):
        prefix = f"blk.{index}."
        for block in ("attn", "ffn"):
            fused = f"{prefix}hc_{block}_down_inject.weight"
            if fused in actual:
                del expected[f"{prefix}hc_{block}_down.weight"]
                del expected[f"{prefix}hc_{block}_inject.weight"]
                expected[fused] = (rank + streams, streams * hidden)
        fused = f"{prefix}attn_qkv_gate.weight"
        if ratios[index] != 0 and (
            fused in actual or f"{prefix}ssm_beta_alpha.weight" in actual
        ):
            raise ValueError(
                f"{source}: {prefix!r} contains fused DeltaNet weights but is declared "
                "as QSA. Restore the original per-layer schedules."
            )
        if fused in actual:
            qkv = expected.pop(f"{prefix}attn_qkv.weight")
            del expected[f"{prefix}attn_gate.weight"]
            expected[fused] = (qkv[0] + values, hidden)
        fused = f"{prefix}ssm_beta_alpha.weight"
        if fused in actual:
            del expected[f"{prefix}ssm_beta.weight"]
            del expected[f"{prefix}ssm_alpha.weight"]
            expected[fused] = (2 * heads, hidden)
        gate = f"{prefix}ffn_gate_inp_shexp.weight"
        if actual.get(gate) == (1, hidden):
            expected[gate] = (1, hidden)
    mtp = int(metadata.get("qwen4exp.nextn_predict_layers", 0))
    if mtp not in {0, 1}:
        raise ValueError(f"{source}: Qwen4 GGUF requires zero or one MTP block, got {mtp}.")
    if mtp:
        if (
            int(metadata["qwen4exp.attention.compress_ratios"][-1])
            != config.indexer_compress_ratio
        ):
            raise ValueError(
                f"{source}: the trailing Qwen4 MTP block must use QSA with the decoder's "
                "indexer compression ratio. Supply matching original metadata."
            )
        prefix = f"blk.{layers - 1}.nextn."
        expected.update(
            {
                f"{prefix}eh_proj.weight": (hidden, 2 * hidden),
                f"{prefix}enorm.weight": (hidden,),
                f"{prefix}hnorm.weight": (streams * hidden,),
                f"{prefix}hc_head_norm.weight": (streams * hidden,),
                f"{prefix}hc_head_down.weight": (rank, streams * hidden),
                f"{prefix}hc_head_up.weight": (streams * hidden, rank),
            }
        )
    # GGUF pads the concrete combined table to the source checkpoint's 512-row boundary.
    total_rows = sum(int(x) for x in metadata["qwen4exp.ple.head_vocab_sizes"])
    expected["per_layer_token_embd.weight"] = (
        (total_rows + 511) // 512 * 512,
        int(metadata["qwen4exp.embedding_length_per_layer_input"]),
    )
    missing, extra = (
        sorted(expected.keys() - actual.keys()),
        sorted(actual.keys() - expected.keys()),
    )
    malformed = {
        name: (actual[name], shape)
        for name, shape in expected.items()
        if name in actual and actual[name] != shape
    }
    if missing or extra or malformed:
        raise ValueError(
            f"Invalid Qwen4 GGUF tensor contract for {source!r}: missing={missing}, "
            f"unexpected={extra}, shapes(actual, expected)={malformed}. "
            "Provide the complete original split set, including its engram shard."
        )


def normalize_qwen4_weights(state: dict[str, torch.Tensor], config) -> dict[str, torch.Tensor]:
    """Unpack fused projections without decoding or copying the source banks."""
    result = {}
    expert_banks: dict[str, dict[str, torch.Tensor]] = {}
    for name, value in state.items():
        if ".mlp.experts." in name and name.endswith("_proj.weight"):
            prefix, projection = name.rsplit(".experts.", 1)
            expert_banks.setdefault(prefix, {})[projection] = value
        elif name.endswith(".linear_attn.in_proj_qkv_gate.weight"):
            prefix = name.removesuffix("in_proj_qkv_gate.weight")
            key_width = config.linear_num_key_heads * config.linear_key_head_dim
            value_width = config.linear_num_value_heads * config.linear_value_head_dim
            qkv, gate = value.split([2 * key_width + value_width, value_width], dim=0)
            result[f"{prefix}in_proj_qkv.weight"] = qkv
            result[f"{prefix}in_proj_z.weight"] = gate
        elif name.endswith(".linear_attn.in_proj_beta_alpha.weight"):
            prefix = name.removesuffix("in_proj_beta_alpha.weight")
            beta, alpha = value.chunk(2, dim=0)
            result[f"{prefix}in_proj_b.weight"] = beta
            result[f"{prefix}in_proj_a.weight"] = alpha
        elif name.endswith(".input_mix_weight_down_inject.weight"):
            prefix = name.removesuffix("input_mix_weight_down_inject.weight")
            down, inject = value.split([config.hc_lowrank, config.hc_count], dim=0)
            result[f"{prefix}input_mix_weight_down.weight"] = down
            result[f"{prefix}block_inject_weight.weight"] = inject
        else:
            result[name] = value
    for prefix, banks in expert_banks.items():
        if set(banks) != {"gate_proj.weight", "up_proj.weight", "down_proj.weight"}:
            raise ValueError(
                f"Qwen4 GGUF expert bank {prefix!r} is incomplete: {sorted(banks)}. "
                "Provide all original gate, up and down tensors."
            )
        result[f"{prefix}.experts.gate_up_proj"] = torch.cat(
            [banks["gate_proj.weight"], banks["up_proj.weight"]], dim=1
        )
        result[f"{prefix}.experts.down_proj"] = banks["down_proj.weight"]
    return result


def qwen4_backbone_mapper(config):
    """Keep the physical MTP block out of backbone preprocessing."""
    from mobius.integrations.gguf._tensor_mapping import map_gguf_to_hf_names

    def mapper(name, architecture):
        match = re.match(r"blk\.(\d+)\.", name)
        if match and int(match[1]) >= config.num_hidden_layers:
            return None
        if name == "per_layer_token_embd.weight" and config.split_ngram_parts == 1:
            # Keep Gather adjacent to the packed weight so only selected rows decode.
            return "model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"
        return map_gguf_to_hf_names(name, architecture)

    return mapper


def build_qwen4_mtp(source, config, *, execution_provider, allow_dense_moe):
    """Bind the physical Qwen4 MTP block to the original GGUF byte ranges."""
    from mobius._builder import build_from_module
    from mobius.integrations.gguf._builder import (
        _assert_grouped_moe_capability,
        _normalize_gguf_weights,
    )
    from mobius.integrations.gguf._packed import bind_packed_weights, use_original_gguf_norms
    from mobius.integrations.gguf._tensor_mapping import map_gguf_to_hf_names
    from mobius.models.qwen4_mtp import Qwen4MTPModel
    from mobius.tasks._qwen4_mtp import Qwen4MTPTask

    mtp_config = dataclasses.replace(
        config,
        num_hidden_layers=1,
        layer_types=["qwen_sparse_attention"],
        ple_layer_ids=[],
        output_layer_indices=None,
        output_final_hidden_state=False,
    )
    module = Qwen4MTPModel(mtp_config)
    _assert_grouped_moe_capability(
        module, source="qwen4exp MTP head", allow_dense=allow_dense_moe
    )
    use_original_gguf_norms(module, "qwen4exp")
    package = build_from_module(
        module, mtp_config, Qwen4MTPTask(), execution_provider=execution_provider
    )
    prefix = f"blk.{config.num_hidden_layers}."
    special = {
        "eh_proj": "fc",
        "enorm": "pre_fc_norm_embedding",
        "hnorm": "pre_fc_norm_hidden",
        "hc_head_norm": "head.hc_norm",
        "hc_head_down": "head.input_mix_weight_down",
        "hc_head_up": "head.input_mix_weight_up",
    }

    def mapper(name, architecture):
        if name == "token_embd.weight":
            return "embed_tokens.weight"
        if name == "output.weight":
            return "lm_head.weight"
        if not name.startswith(prefix):
            return None
        suffix = name[len(prefix) :]
        if suffix.startswith("nextn.") and suffix.endswith(".weight"):
            return f"{special[suffix[len('nextn.') : -len('.weight')]]}.weight"
        target = map_gguf_to_hf_names(name, architecture)
        return (
            None
            if target is None
            else target.replace(f"model.layers.{config.num_hidden_layers}.", "layer.", 1)
        )

    def preprocess(state):
        state = _normalize_gguf_weights(state, "qwen4exp", mtp_config, effective_norms=True)
        index_prefix = "layer.self_attn.indexer."
        query = state.pop(f"{index_prefix}index_q_proj.weight")
        key = state.pop(f"{index_prefix}index_k_proj.weight")
        state[f"{index_prefix}index_qk_proj.weight"] = torch.cat([query, key], dim=0)
        return state

    bind_packed_weights(
        package,
        source,
        module,
        mtp_config,
        name_mapper=mapper,
        preprocess=preprocess,
    )
    return package


def build_qwen4_vlm(
    text_path,
    mmproj_path,
    *,
    dtype,
    execution_provider,
    image_token_id,
    allow_dense_moe,
    text_source=None,
):
    """Compose the verified Qwen4 image pipeline using ordinary packed bindings."""
    from mobius import ModelPackage, build_from_gguf, build_from_module
    from mobius.integrations.gguf._builder import (
        _assert_grouped_moe_capability,
        _resolve_gguf_path,
        _resolve_mmproj_companion_path,
        _validate_gguf_model,
    )
    from mobius.integrations.gguf._mmproj import _preflight_standalone_mmproj
    from mobius.integrations.gguf._mmproj_mapping import map_mmproj_qwen3_vision_to_onnx
    from mobius.integrations.gguf._packed import bind_packed_weights, use_original_gguf_norms
    from mobius.integrations.gguf._qwen_glm_projector import read_qwen3vl_sidecar_config
    from mobius.integrations.gguf._reader import GGUFModel
    from mobius.integrations.gguf._shard_set import open_gguf_model
    from mobius.models.qwen4_exp import Qwen4ExpForConditionalGeneration
    from mobius.models.qwen4_mtp import Qwen4MTPVLDecoderModel

    text_source = text_source or open_gguf_model(_resolve_gguf_path(text_path))
    if text_source.architecture != "qwen4exp":
        raise ValueError(
            "Lossless paired GGUF export currently requires a Qwen4 text backbone "
            "and its qwen3vl_merger mmproj. Export other architectures text-only."
        )
    sidecar = GGUFModel(_resolve_mmproj_companion_path(mmproj_path))
    _validate_gguf_model(sidecar, source=str(mmproj_path), allow_mmproj_companion=True)
    _preflight_standalone_mmproj(
        sidecar, projector_type="qwen3vl_merger", target_architecture="qwen4exp"
    )
    backbone = build_from_gguf(
        text_path,
        dtype=dtype,
        execution_provider=execution_provider,
        allow_dense_moe=allow_dense_moe,
        _gguf_model=text_source,
    )
    config = backbone.config
    vision = read_qwen3vl_sidecar_config(sidecar, dtype=config.dtype).vision
    if vision.out_hidden_size != config.hidden_size or vision.deepstack_visual_indexes:
        raise ValueError(
            "Qwen4 mmproj must project to the text hidden size without DeepStack. "
            "Use the companion mmproj from the same model revision."
        )
    tokens = text_source.metadata.get("tokenizer.ggml.tokens", [])

    def token_id(token):
        if token not in tokens:
            raise ValueError(
                f"Qwen4 GGUF tokenizer is missing {token!r}. Supply the complete "
                "original text checkpoint, not a standalone MTP or engram asset."
            )
        return tokens.index(token)

    config = dataclasses.replace(
        config,
        model_type=config.model_type.removesuffix("_text"),
        vision=vision,
        image_token_id=token_id("<|image_pad|>") if image_token_id is None else image_token_id,
        video_token_id=None,
        unsupported_video_token_id=token_id("<|video_pad|>"),
        vision_start_token_id=token_id("<|vision_start|>"),
        vision_end_token_id=token_id("<|vision_end|>"),
    )
    module = Qwen4ExpForConditionalGeneration(config)
    if backbone.mtp_head is not None:
        module.decoder = Qwen4MTPVLDecoderModel(config)
    _assert_grouped_moe_capability(module, source=str(text_path), allow_dense=allow_dense_moe)
    use_original_gguf_norms(module, "qwen4exp")
    from mobius.integrations.gguf._packed import use_original_gguf_decay

    decay_paths = frozenset(
        name.removeprefix("decoder.") for name in use_original_gguf_decay(module, config)
    )
    package = build_from_module(
        module, config, "qwen4-exp-vision-language", execution_provider=execution_provider
    )
    text_package = ModelPackage(
        {name: package[name] for name in ("decoder", "embedding")}, config=config
    )
    bind_packed_weights(
        text_package,
        text_source,
        module,
        config,
        name_mapper=qwen4_backbone_mapper(config),
        effective_norms=True,
        original_decay_paths=decay_paths,
    )
    package.gguf_packed_sources = text_package.gguf_packed_sources
    vision_package = ModelPackage({"vision_encoder": package["vision_encoder"]}, config=config)

    def vision_mapper(name, _architecture):
        if name in {"v.patch_embd.weight", "v.patch_embd.weight.1"}:
            return name
        mapped = map_mmproj_qwen3_vision_to_onnx(name, deepstack_layers=())
        return None if mapped is None else f"vision_encoder.{mapped}"

    def vision_preprocess(state):
        state["vision_encoder.visual.patch_embed.proj.weight"] = torch.stack(
            [state.pop("v.patch_embd.weight"), state.pop("v.patch_embd.weight.1")], dim=2
        )
        return state

    bind_packed_weights(
        vision_package,
        sidecar,
        module,
        config,
        name_mapper=vision_mapper,
        preprocess=vision_preprocess,
    )
    for location, record in vision_package.gguf_packed_sources.items():
        if location in package.gguf_packed_sources:
            raise ValueError(
                f"Qwen4 text and vision sources share filename {location!r}. "
                "Give the original files distinct names before composing them."
            )
        package.gguf_packed_sources[location] = record
    for name, value in vars(backbone).items():
        if name.startswith("gguf_") and name != "gguf_packed_sources":
            setattr(package, name, value)
    package.mtp_head = (
        build_qwen4_mtp(
            text_source,
            config,
            execution_provider=execution_provider,
            allow_dense_moe=allow_dense_moe,
        )
        if backbone.mtp_head is not None
        else None
    )
    package.register_lazy_source_artifacts(
        files=[record["path"] for record in package.gguf_packed_sources.values()]
    )
    return package
