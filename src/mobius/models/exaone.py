# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""EXAONE 3.0 / 3.5 causal language model.

The architecture is Llama-like, but the HuggingFace checkpoints keep the
original ``ExaoneForCausalLM`` (GPT-2 style) weight names.
"""

from __future__ import annotations

import re

import torch

from mobius.models.base import CausalLMModel

# Same renames as transformers' checkpoint conversion mapping for "exaone".
_EXAONE_RENAMES = (
    (re.compile(r"^transformer\.wte\."), "model.embed_tokens."),
    (re.compile(r"^transformer\.h\."), "model.layers."),
    (re.compile(r"^transformer\.ln_f\."), "model.norm."),
    (re.compile(r"\.attn\.attention\."), ".self_attn."),
    (re.compile(r"\.self_attn\.out_proj\."), ".self_attn.o_proj."),
    (re.compile(r"\.ln_1\."), ".input_layernorm."),
    (re.compile(r"\.ln_2\."), ".post_attention_layernorm."),
    (re.compile(r"\.mlp\.c_fc_0\."), ".mlp.gate_proj."),
    (re.compile(r"\.mlp\.c_fc_1\."), ".mlp.up_proj."),
    (re.compile(r"\.mlp\.c_proj\."), ".mlp.down_proj."),
)


class ExaOneCausalLMModel(CausalLMModel):
    """EXAONE 3.x model: Llama layers with ``transformer.h.*`` checkpoint names."""

    def preprocess_weights(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        renamed: dict[str, torch.Tensor] = {}
        for name, tensor in state_dict.items():
            for pattern, replacement in _EXAONE_RENAMES:
                name = pattern.sub(replacement, name)
            renamed[name] = tensor
        return super().preprocess_weights(renamed)
