# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

from __future__ import annotations

import torch

from mobius._configs import ArchitectureConfig
from mobius._registry import registry


def _config(tie_word_embeddings: bool) -> ArchitectureConfig:
    return ArchitectureConfig(
        model_type="exaone",
        vocab_size=64,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        hidden_act="silu",
        max_position_embeddings=128,
        rope_type="default",
        tie_word_embeddings=tie_word_embeddings,
    )


def _exaone_checkpoint(num_layers: int, with_lm_head: bool) -> dict[str, torch.Tensor]:
    """Weight names as stored in the LGAI-EXAONE/EXAONE-3.x checkpoints."""
    state_dict = {
        "transformer.wte.weight": torch.zeros(64, 32),
        "transformer.ln_f.weight": torch.ones(32),
    }
    if with_lm_head:
        state_dict["lm_head.weight"] = torch.zeros(64, 32)
    for i in range(num_layers):
        prefix = f"transformer.h.{i}"
        state_dict[f"{prefix}.ln_1.weight"] = torch.ones(32)
        state_dict[f"{prefix}.ln_2.weight"] = torch.ones(32)
        state_dict[f"{prefix}.attn.attention.q_proj.weight"] = torch.zeros(32, 32)
        state_dict[f"{prefix}.attn.attention.k_proj.weight"] = torch.zeros(16, 32)
        state_dict[f"{prefix}.attn.attention.v_proj.weight"] = torch.zeros(16, 32)
        state_dict[f"{prefix}.attn.attention.out_proj.weight"] = torch.zeros(32, 32)
        state_dict[f"{prefix}.mlp.c_fc_0.weight"] = torch.zeros(48, 32)
        state_dict[f"{prefix}.mlp.c_fc_1.weight"] = torch.zeros(48, 32)
        state_dict[f"{prefix}.mlp.c_proj.weight"] = torch.zeros(32, 48)
    return state_dict


def _parameter_names(model) -> set[str]:
    # RoPE caches are computed at build time, not loaded from the checkpoint.
    return {name for name, _ in model.named_parameters() if ".rotary_emb." not in name}


def test_exaone_checkpoint_names_map_to_model_parameters():
    config = _config(tie_word_embeddings=False)
    model = registry.get("exaone")(config)
    state_dict = model.preprocess_weights(_exaone_checkpoint(2, with_lm_head=True))
    assert set(state_dict) == _parameter_names(model)


def test_exaone_tied_checkpoint_names_map_to_model_parameters():
    # EXAONE-3.5-2.4B ties the embeddings and ships no lm_head.weight.
    config = _config(tie_word_embeddings=True)
    model = registry.get("exaone")(config)
    state_dict = model.preprocess_weights(_exaone_checkpoint(2, with_lm_head=False))
    assert _parameter_names(model) <= set(state_dict)
    assert not any(name.startswith("transformer.") for name in state_dict)
