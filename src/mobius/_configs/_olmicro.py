# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import onnx_ir as ir

from mobius._configs._base import ArchitectureConfig, CausalLMConfig, _shallow_fields


@dataclasses.dataclass
class OlmicroConfig(CausalLMConfig):
    """Olmicro's NoPE, peri-norm hybrid decoder configuration."""

    model_type: str = "olmicro"
    hidden_act: str = "silu"
    attn_qk_norm: bool = True
    rope_theta: float | None = None
    rope_type: str | None = None
    mamba_ssm_dtype: ir.DataType = ir.DataType.FLOAT
    embed_scale: float = 1.0
    embedding_norm_eps: float = 1e-6
    linear_allow_neg_eigval: bool = True
    use_attention_gate: bool = True
    use_head_qk_norm: bool = True

    def __post_init__(self) -> None:
        self.attn_qk_norm = True
        self.attn_qk_norm_full = not self.use_head_qk_norm
        self.rope = None
        self.rope_type = None
        self.rope_theta = None
        if self.mamba_ssm_dtype != ir.DataType.FLOAT:
            raise ValueError(
                "Olmicro recurrent accumulation requires mamba_ssm_dtype=FLOAT; "
                "keep dtype=BFLOAT16 for BF16 projections."
            )
        allowed = {"linear_attention", "full_attention"}
        if (
            self.layer_types is None
            or len(self.layer_types) != self.num_hidden_layers
            or not set(self.layer_types) <= allowed
        ):
            raise ValueError(
                "Olmicro layer_types must contain one 'linear_attention' or "
                "'full_attention' entry per decoder layer; use the pinned upstream config."
            )

    @classmethod
    def from_transformers(cls, config, parent_config=None) -> OlmicroConfig:
        if isinstance(config, dict):
            config = SimpleNamespace(**config)
        base = ArchitectureConfig.from_transformers(config, parent_config)
        fields = _shallow_fields(base)
        fields.update(
            embed_scale=getattr(config, "embed_scale", base.hidden_size**0.5),
            embedding_norm_eps=getattr(config, "embedding_norm_eps", 1e-6),
            linear_allow_neg_eigval=getattr(config, "linear_allow_neg_eigval", True),
            use_attention_gate=getattr(config, "use_attention_gate", True),
            use_head_qk_norm=getattr(config, "use_head_qk_norm", True),
            attn_qk_norm=True,
            attn_qk_norm_full=not getattr(config, "use_head_qk_norm", True),
            attn_qkv_bias=getattr(config, "attention_bias", False),
            attn_o_bias=getattr(config, "attention_bias", False),
            rope=None,
            rope_type=None,
            rope_theta=None,
            mamba_ssm_dtype=ir.DataType.FLOAT,
        )
        return cls(**fields)
