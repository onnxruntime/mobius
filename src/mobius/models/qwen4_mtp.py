# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Qwen4's one-block MTP graph and unmixed residual seed.

Matches llama.cpp 59b716523f1ba73be12a9f0f51eb4c072b7fa523
``qwen4exp.cpp:graph_mtp``: each of the HC streams receives independently
normalized token/hidden conditioning before QSA and routed/shared experts.
The output seed is the residual before the learned head mixer, not logits
or the mixed H-wide last hidden state. Speculative acceptance is runtime-owned.
"""

from __future__ import annotations

from onnxscript import OpBuilder, nn

from mobius.components import Embedding, Linear, create_attention_bias, initialize_rope
from mobius.models.qwen4_exp import (
    Qwen4ExpCausalLMModel,
    Qwen4ExpDecoderLayer,
    Qwen4ExpGatedResidual,
    Qwen4ExpGroupedRMSNorm,
    Qwen4ExpOffsetRMSNorm,
    Qwen4ExpTextModel,
    Qwen4ExpVLDecoderModel,
)


class _SeedTextModel(Qwen4ExpTextModel):
    def forward(self, op: OpBuilder, *args, **kwargs):
        seed, presents, positions = self._decode(op, *args, **kwargs)
        return self.hyper_connection_mixer(op, seed), presents, positions, seed


class Qwen4MTPSeedModel(Qwen4ExpCausalLMModel):
    """Ordinary Qwen4 decoder exposing its HC-wide seed for an attached MTP block."""

    def __init__(self, config):
        super().__init__(config)
        self.model = _SeedTextModel(config)

    def forward(self, op, input_ids, attention_mask, position_ids, past_position_ids, states):
        hidden, presents, positions, seed = self.model(
            op, input_ids, attention_mask, position_ids, past_position_ids, states
        )
        return self.lm_head(op, hidden), presents, positions, seed


class Qwen4MTPVLDecoderModel(Qwen4ExpVLDecoderModel):
    """Image-conditioned decoder retaining the same unmixed residual seed."""

    def __init__(self, config):
        super().__init__(config)
        self.model = _SeedTextModel(config)


class Qwen4MTPModel(nn.Module):
    """Single QSA MTP block: token IDs + HC residual + independent QSA/position state."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embed_tokens = Embedding(config.vocab_size, config.hidden_size)
        self.pre_fc_norm_embedding = Qwen4ExpOffsetRMSNorm(
            config.hidden_size, config.rms_norm_eps
        )
        self.pre_fc_norm_hidden = Qwen4ExpGroupedRMSNorm(
            config.hc_count * config.hidden_size, config.hidden_size, config.rms_norm_eps
        )
        self.fc = Linear(2 * config.hidden_size, config.hidden_size, bias=False)
        self.layer = Qwen4ExpDecoderLayer(config, 0)
        self.head = Qwen4ExpGatedResidual(config, use_combine=False)
        self.rotary_emb = initialize_rope(config)
        self.lm_head = Linear(config.hidden_size, config.vocab_size, bias=False)

    def forward(
        self, op, input_ids, attention_mask, position_ids, past_position_ids, states, seed
    ):
        cfg = self.config
        tokens = self.pre_fc_norm_embedding(op, self.embed_tokens(op, input_ids))
        token_streams = op.Expand(
            op.Unsqueeze(tokens, [2]),
            op.Concat(
                op.Shape(tokens, start=0, end=2), [cfg.hc_count, cfg.hidden_size], axis=0
            ),
        )
        hidden = op.Reshape(
            self.pre_fc_norm_hidden(op, seed),
            [0, 0, cfg.hc_count, cfg.hidden_size],
        )
        conditioned = self.fc(op, op.Concat(token_streams, hidden, axis=-1))
        conditioned = op.Reshape(conditioned, [0, 0, cfg.hc_count * cfg.hidden_size])
        positions = op.Concat(past_position_ids, position_ids, axis=-1)
        rope_positions = position_ids
        full_rope_positions = positions
        if cfg.vision is not None:
            rope_positions = op.Slice(position_ids, [1], [4], [0])
            full_rope_positions = op.Slice(positions, [1], [4], [0])
        current_rope = self.rotary_emb(op, rope_positions)
        full_rope = self.rotary_emb(op, full_rope_positions)
        bias = create_attention_bias(
            op, input_ids=input_ids, attention_mask=attention_mask, dtype=cfg.dtype
        )
        total = op.Shape(attention_mask, start=1, end=2)
        start = op.Sub(total, op.Shape(input_ids, start=1, end=2))
        current_mask = op.Not(op.Equal(op.Slice(attention_mask, start, total, [1]), 0))
        residual, present = self.layer(
            op,
            conditioned,
            input_ids,
            bias,
            current_rope,
            current_rope,
            full_rope,
            states[0],
            current_mask,
        )
        return self.lm_head(op, self.head(op, residual)), [present], positions, residual

    def preprocess_weights(self, state):
        return state
