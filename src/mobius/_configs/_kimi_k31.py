# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Kimi K3.1 DSA/KDA configuration and released native MXFP4/vision contract."""

from __future__ import annotations

import dataclasses
import types

import onnx_ir as ir

from mobius._configs._base import KimiK3Config, _as_attribute_config, _shallow_fields


@dataclasses.dataclass
class KimiK31Config(KimiK3Config):
    dtype: ir.DataType = ir.DataType.BFLOAT16
    index_topk_freq: int | None = 1
    index_skip_topk_offset: int | None = 1
    indexer_norm_eps: float = 1e-5
    native_mxfp4: bool = False
    vision_config_fields: dict | None = None
    media_placeholder_token_id: int = 163605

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
        quantization = getattr(text, "quantization_config", None)
        native = quantization is not None
        if native:
            from mobius.integrations.compressed_tensors._loader import _normalize_config_value

            quantization = _normalize_config_value(quantization)
            if not isinstance(quantization, dict):
                raise TypeError("Kimi K3.1 native quantization config must be an object")
            groups = quantization.get("config_groups", {})
            group = groups.get("group_0", {})
            weights = group.get("weights", {})
            if (
                quantization.get("quant_method") != "compressed-tensors"
                or quantization.get("format") != "mxfp4-pack-quantized"
                or quantization.get("quantization_status") != "compressed"
                or set(groups) != {"group_0"}
                or group.get("format") != "mxfp4-pack-quantized"
                or group.get("targets") != ["Linear"]
                or group.get("input_activations") is not None
                or group.get("output_activations") is not None
                or weights.get("group_size") != 32
                or weights.get("num_bits") != 4
                or weights.get("type") != "float"
                or weights.get("strategy") != "group"
                or weights.get("scale_dtype") != "torch.uint8"
                or weights.get("symmetric") is not True
                or weights.get("dynamic") is not False
            ):
                raise ValueError("Kimi K3.1 requires its released native MXFP4 scheme")
            clean_text = types.SimpleNamespace(**vars(text))
            clean_text.quantization_config = None
            clean_parent = types.SimpleNamespace(**vars(parent_config or config))
            clean_parent.text_config = clean_text
            clean_parent.quantization_config = None
            base = KimiK3Config.from_transformers(clean_text, clean_parent)
        else:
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
            native_mxfp4=native,
            dtype=ir.DataType.BFLOAT16,
        )
        parent = parent_config or config
        vision = getattr(parent, "vision_config", None)
        if vision is not None:
            from mobius.integrations.compressed_tensors._loader import _normalize_config_value

            vision = _normalize_config_value(vision)
            if not isinstance(vision, dict):
                raise TypeError("Kimi K3.1 vision config must be an object")
            fields["vision_config_fields"] = vision
        fields["media_placeholder_token_id"] = int(
            getattr(parent, "media_placeholder_token_id", 163605)
        )
        return cls(**fields)
