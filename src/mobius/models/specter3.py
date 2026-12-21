# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""SPECTER3-small scientific embeddings, matching SentenceTransformer's Gemma3 pipeline."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

import onnx_ir as ir
from onnxscript import OpBuilder, nn

from mobius._configs import ArchitectureConfig
from mobius.models.gemma3_text import Gemma3TextModel

if TYPE_CHECKING:
    import torch

SPECTER3_MODEL_ID = "allenai/specter3-small"
SPECTER3_REVISION = "8a5075f072373099637dddf69e66e4d9c1ab5e16"


def is_specter3_checkpoint(model_id: str) -> bool:
    """Recognize the official ID or the exact pinned local pipeline configuration."""
    if model_id == SPECTER3_MODEL_ID:
        return True
    directory = Path(model_id)
    if not directory.is_dir() or not (directory / "modules.json").is_file():
        return False
    config = directory / "config.json"
    if not config.is_file():
        return False
    if json.loads(config.read_text(encoding="utf-8")).get("model_type") != "gemma3_text":
        return False
    signatures = {
        "config.json": "4ea1ea40a158ce9a93b8042134e5f57717ac92e915f94ac12dbc6a7106302940",
        "modules.json": "fa7d796a215e1b2416773062891923b191fc5a4849bc44e322997433c90f459c",
        "1_Pooling/config.json": "ed3fb647b7df6cf6c4f9a3f829cf46aeaf32ca350022d7973d28d19d9f8a3eab",
    }
    for name, digest in signatures.items():
        path = directory.joinpath(*name.split("/"))
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(
                f"Local Gemma3 sentence-embedding configuration differs at {name!r}; "
                f"download {SPECTER3_MODEL_ID}@{SPECTER3_REVISION} without rewriting "
                "its config and Sentence Transformers pooling/normalization files."
            )
    return True


@dataclass
class Specter3Config(ArchitectureConfig):
    """Causal Gemma3 configuration for the small SPECTER3 checkpoint."""

    use_bidirectional_attention: bool = False

    def validate(self) -> None:
        super().validate()
        if (
            self.use_bidirectional_attention
            or not self.layer_types
            or len(self.layer_types) != self.num_hidden_layers
            or any(kind != "full_attention" for kind in self.layer_types)
        ):
            raise ValueError(
                "SPECTER3-small requires one causal full-attention entry per layer; "
                f"load the config from {SPECTER3_MODEL_ID}@{SPECTER3_REVISION}."
            )

    @classmethod
    def from_transformers(cls, config, parent_config=None):
        source = SimpleNamespace(**config) if isinstance(config, dict) else config
        if getattr(source, "use_bidirectional_attention", False):
            raise ValueError(
                "SPECTER3-small requires use_bidirectional_attention=False; "
                f"load the config from {SPECTER3_MODEL_ID}@{SPECTER3_REVISION}."
            )
        if isinstance(config, dict):
            parameters = config.get("rope_parameters") or {}
            full = parameters.get("full_attention")
            local = parameters.get("sliding_attention")
            if isinstance(full, dict):
                source.rope_theta = full["rope_theta"]
            if isinstance(local, dict):
                source.rope_local_base_freq = local["rope_theta"]
        return super().from_transformers(source, parent_config=parent_config)


class Specter3SmallModel(nn.Module):
    """SPECTER3-small causal Gemma3 encoder with last-token pooling and L2 normalization.

    Replicates the pinned SentenceTransformer pipeline, returning [batch, 640]
    embeddings from input_ids and attention_mask. Matryoshka truncation to 512
    or 256 dimensions requires renormalizing the sliced vector.
    """

    default_task = "specter3-embedding"
    category = "encoder"
    config_class = Specter3Config

    def __init__(self, config: Specter3Config):
        super().__init__()
        config.validate()
        self.model = Gemma3TextModel(config)
        # Upstream casts sqrt(hidden_size) directly to the compute dtype, not via FP16.
        self.model.embed_tokens.embed_scale = math.sqrt(config.hidden_size)

    def forward(
        self,
        op: OpBuilder,
        input_ids: ir.Value,
        attention_mask: ir.Value,
        token_type_ids: ir.Value | None = None,
    ):
        length = op.Squeeze(op.Shape(input_ids, start=1, end=2))
        positions = op.Range(op.Constant(value_int=0), length, op.Constant(value_int=1))
        positions = op.Expand(op.Unsqueeze(positions, [0]), op.Shape(input_ids))
        hidden, _ = self.model(op, input_ids, attention_mask, positions)

        # Select the last nonpadding token independently in each batch row.
        last = op.ArgMax(attention_mask, axis=1, keepdims=1, select_last_index=1)
        index_shape = op.Concat(op.Shape(last), op.Shape(hidden, start=2, end=3), axis=0)
        indices = op.Expand(op.Unsqueeze(last, [2]), index_shape)
        selected = op.GatherElements(hidden, indices, axis=1)
        pooled = op.Gather(selected, op.Constant(value_int=0), axis=1)  # (B, H)
        valid = op.ReduceMax(attention_mask, axes=[1], keepdims=1)
        pooled = op.Mul(pooled, op.CastLike(valid, pooled))

        # torch.linalg.vector_norm accumulates in FP32, then returns model dtype.
        values = op.Cast(pooled, to=ir.DataType.FLOAT)
        norm = op.Sqrt(op.ReduceSum(op.Mul(values, values), axes=[1], keepdims=1))
        norm = op.CastLike(norm, pooled)
        return op.Div(pooled, op.Max(norm, op.CastLike(1e-12, norm)))

    def preprocess_weights(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        return {
            name if name.startswith("model.") else f"model.{name}": tensor
            for name, tensor in state_dict.items()
        }
