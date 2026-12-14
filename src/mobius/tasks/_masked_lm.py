# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Stateless masked language modeling with full per-token vocabulary logits."""

from __future__ import annotations

from mobius._configs import BaseModelConfig
from mobius.tasks._feature_extraction import FeatureExtractionTask


class MaskedLMTask(FeatureExtractionTask):
    """Map encoder token inputs to logits; padding does not impose causal masking."""

    def output_name(self, config: BaseModelConfig) -> str:
        return "logits"
