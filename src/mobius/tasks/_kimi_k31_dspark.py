# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Released DSpark feature/cache graph and greedy Markov proposal graph."""

from __future__ import annotations

import onnx_ir as ir

from mobius._model_package import ModelPackage
from mobius.tasks._base import ModelTask, _make_graph, _make_model


class KimiK31DSparkTask(ModelTask):
    def build(self, module, config):
        graph, builder = _make_graph()

        def floating(name, shape):
            return builder.input(name, dtype=config.dtype, shape=shape)

        def positions(name, length):
            return builder.input(name, dtype=ir.DataType.INT64, shape=["batch", length])

        noise = floating("noise_embedding", ["batch", config.block_size, config.hidden_size])
        context = floating(
            "target_hidden",
            ["batch", "context", len(config.target_layer_ids) * config.hidden_size],
        )
        context_positions = positions("context_position_ids", "context")
        query = positions("query_position_ids", config.block_size)
        past_positions = positions("past_positions", "past")
        mask = positions("context_attention_mask", "committed")
        states = []
        for i in range(config.num_hidden_layers):
            states.append(
                tuple(
                    floating(
                        f"past_key_values.{i}.{kind}",
                        ["batch", config.num_key_value_heads, "past", config.head_dim],
                    )
                    for kind in ("key", "value")
                )
            )
        hidden, present_positions, present = module(
            builder.op, noise, context, context_positions, query, past_positions, mask, states
        )
        builder.add_output(hidden, "draft_hidden")
        builder.add_output(present_positions, "present_positions")
        for i, state in enumerate(present):
            for kind, value in zip(("key", "value"), state, strict=True):
                builder.add_output(value, f"present.{i}.{kind}")
        proposal_graph, proposal = _make_graph()
        base = proposal.input(
            "base_logits",
            dtype=ir.DataType.FLOAT,
            shape=["batch", config.block_size, config.vocab_size],
        )
        features = proposal.input(
            "draft_hidden",
            dtype=config.dtype,
            shape=["batch", config.block_size, config.hidden_size],
        )
        previous = proposal.input("anchor_tokens", dtype=ir.DataType.INT64, shape=["batch", 1])
        tokens, logits, confidence = [], [], []
        op = proposal.op
        for index in range(config.block_size):
            bias, latent = module.markov_head(op, previous)
            step = op.Add(
                op.Gather(base, [index], axis=1), op.Cast(bias, to=ir.DataType.FLOAT)
            )
            confidence.append(
                module.confidence_head(op, op.Gather(features, [index], axis=1), latent)
            )
            previous = op.ArgMax(step, axis=-1, keepdims=False)
            tokens.append(previous)
            logits.append(step)
        proposal.add_output(op.Concat(*tokens, axis=1), "draft_tokens")
        proposal.add_output(op.Concat(*logits, axis=1), "step_logits")
        proposal.add_output(op.Concat(*confidence, axis=1), "confidence")
        model = _make_model(graph)
        model.metadata_props["mobius.draft_contract"] = (
            "Inferact DSpark; causal sliding-window context injection, context-only KV state; "
            "parallel [anchor, mask...] features then greedy sequential Markov proposals; "
            "shared target embedding/head supplied by embedding/lm_head bridge graphs. "
            "Target recurrent-state partial acceptance requires replay, not truncation."
        )
        return ModelPackage(
            {"draft": model, "draft_proposal": _make_model(proposal_graph)}, config=config
        )
