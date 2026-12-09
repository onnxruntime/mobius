# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Kimi K3.1 text configuration; native compressed-tensors loading is deferred."""

from __future__ import annotations

import dataclasses

from mobius._configs._base import KimiK3Config, _as_attribute_config, _shallow_fields


@dataclasses.dataclass
class KimiK31Config(KimiK3Config):
    index_topk_freq: int | None = 1
    index_skip_topk_offset: int | None = 1
    indexer_norm_eps: float = 1e-5

    @classmethod
    def from_transformers(cls, config, parent_config=None) -> KimiK31Config:
        text = _as_attribute_config(getattr(config, "text_config", None)) or config
        dsa = _as_attribute_config(getattr(text, "dsa_config", None))
        if dsa is None:
            raise ValueError("Kimi K3.1 requires text_config.dsa_config")
        linear = _as_attribute_config(getattr(text, "linear_attn_config", None))
        dsa_fields = vars(dsa)
        linear_fields = {} if linear is None else vars(linear)
        if (
            linear is None
            or list(dsa_fields["dsa_layers"]) != list(linear_fields["full_attn_layers"])
            or int(dsa_fields["index_rope_dim"]) != 0
            or str(dsa_fields["index_k_norm_type"]) != "layernorm"
            or int(dsa_fields["index_topk_freq"]) != 1
            or int(dsa_fields["index_skip_topk_offset"]) != 1
        ):
            raise ValueError("Kimi K3.1 supports the released all-full NoPE DSA schedule")
        base = KimiK3Config.from_transformers(config, parent_config)
        fields = _shallow_fields(base)
        fields.update(
            model_type="kimi_k31",
            use_dsa=True,
            index_n_heads=int(dsa_fields["index_num_heads"]),
            index_head_dim=int(dsa_fields["index_head_dim"]),
            index_topk=int(dsa_fields["index_topk"]),
            index_topk_freq=1,
            index_skip_topk_offset=1,
            indexer_norm_eps=1e-5,
        )
        return cls(**fields)
