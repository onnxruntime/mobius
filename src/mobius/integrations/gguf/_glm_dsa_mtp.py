# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Original-byte GLM-DSA NextN import for the observed Unsloth GLM-5.3 layout."""

from __future__ import annotations

import dataclasses

import torch

from mobius._configs import ArchitectureConfig
from mobius._flags import flags
from mobius._model_package import ModelPackage
from mobius.integrations.gguf._reader import GGUFModel

_NEXTN = {
    "eh_proj": "fc",
    "enorm": "pre_fc_norm_embedding",
    "hnorm": "pre_fc_norm_hidden",
    "shared_head_norm": "norm",
}


def validate_glm_dsa_mtp(source: GGUFModel) -> None:
    """Validate the observed one-head topology without enabling unknown layouts."""
    from mobius.integrations.gguf._config_mapping import gguf_to_config

    metadata = source.metadata
    count = metadata.get("glm-dsa.nextn_predict_layers")
    if type(count) is not int or count != 1:
        raise ValueError("GLM-DSA NextN requires exactly one appended block")
    unexpected_metadata = [
        key
        for key in metadata
        if (".mtp" in key.lower() or "nextn" in key.lower())
        and key != "glm-dsa.nextn_predict_layers"
    ]
    if unexpected_metadata:
        raise ValueError(f"GLM-DSA unsupported MTP metadata: {sorted(unexpected_metadata)}")
    config = gguf_to_config(source)
    prefix = f"blk.{config.num_hidden_layers}."
    expected = {
        "attn_k_b.weight",
        "attn_v_b.weight",
        "attn_kv_a_mqa.weight",
        "attn_kv_a_norm.weight",
        "attn_q_a.weight",
        "attn_q_a_norm.weight",
        "attn_q_b.weight",
        "attn_output.weight",
        "attn_norm.weight",
        "ffn_norm.weight",
        "exp_probs_b.bias",
        "ffn_gate_inp.weight",
        *(
            f"ffn_{projection}_{kind}.weight"
            for projection in ("gate", "up", "down")
            for kind in ("exps", "shexp")
        ),
        *(f"nextn.{name}.weight" for name in _NEXTN),
        "indexer.attn_k.weight",
        "indexer.attn_q_b.weight",
        "indexer.proj.weight",
        "indexer.k_norm.weight",
        "indexer.k_norm.bias",
    }
    actual = {
        name.removeprefix(prefix) for name in source.tensor_names if name.startswith(prefix)
    }
    if actual != expected:
        raise ValueError(
            f"GLM-DSA NextN tensor contract: missing={sorted(expected - actual)}, "
            f"unexpected={sorted(actual - expected)}"
        )
    if not {"token_embd.weight", "output.weight"} <= set(source.tensor_names):
        raise ValueError("GLM-DSA NextN requires the target's shared embedding and LM head")
    misplaced = [
        name
        for name in source.tensor_names
        if (".nextn." in name or ".mtp." in name or name.startswith(("nextn.", "mtp.")))
        and not name.startswith(prefix + "nextn.")
    ]
    if misplaced:
        raise ValueError(f"GLM-DSA misplaced MTP tensors: {sorted(misplaced)}")


def build_glm_dsa_mtp(
    source: GGUFModel,
    config: ArchitectureConfig,
    *,
    execution_provider: str,
    lossless_packed: bool,
) -> ModelPackage:
    """Build the sidecar only through the opset-29 original-external-byte path."""
    from mobius._builder import build_from_module
    from mobius.integrations.gguf._builder import (
        _normalize_gguf_weights,
    )
    from mobius.integrations.gguf._packed import bind_packed_weights
    from mobius.integrations.gguf._tensor_mapping import map_gguf_to_hf_names
    from mobius.integrations.gguf._tensor_processors import process_tensors
    from mobius.models.glm_dsa_mtp import GlmDsaMtpModel
    from mobius.tasks._glm_dsa_mtp import GlmDsaMtpTask

    if not lossless_packed or not flags.experimental_opset29:
        raise ValueError("GLM-DSA NextN requires opset 29 and original GGUF external weights")
    validate_glm_dsa_mtp(source)
    block = config.num_hidden_layers
    head_config = dataclasses.replace(
        config,
        num_hidden_layers=1,
        first_k_dense_replace=0,
        use_expert_bias=True,
        output_layer_indices=None,
        output_final_hidden_state=False,
        indexer_types=["full"],
    )
    module = GlmDsaMtpModel(head_config)
    package = build_from_module(
        module, head_config, GlmDsaMtpTask(), execution_provider=execution_provider
    )

    def mapper(name: str, arch: str) -> str | None:
        prefix = f"blk.{block}."
        if not name.startswith(prefix):
            return None
        suffix = name.removeprefix(prefix)
        if suffix.startswith("indexer."):
            return None  # The pinned upstream NextN graph does not execute its indexer.
        if suffix.startswith("nextn."):
            stem = suffix.removeprefix("nextn.").removesuffix(".weight")
            return _NEXTN[stem] + ".weight"
        mapped = map_gguf_to_hf_names(name, arch)
        return mapped.replace(f"model.layers.{block}.", "layers.0.") if mapped else None

    def preprocess(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        state = process_tensors(state, head_config)
        state = _normalize_gguf_weights(state, "glm-dsa", head_config)
        # GGUF normalization already separates expert banks; only module nesting differs.
        return {
            key.replace(".mlp.gate.", ".mlp.moe.gate.").replace(
                ".mlp.experts.", ".mlp.moe.experts."
            ): value
            for key, value in state.items()
        }

    bind_packed_weights(
        package, source, module, head_config, name_mapper=mapper, preprocess=preprocess
    )
    return package
