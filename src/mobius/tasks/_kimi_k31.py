# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Explicit Kimi K3.1 KDA and latent-DSA state contract."""

from __future__ import annotations

import onnx_ir as ir
from onnxscript import nn

from mobius._configs import ArchitectureConfig
from mobius._model_package import ModelPackage
from mobius.functions import causal_conv_nd_with_state, linear_attention
from mobius.tasks._base import ModelTask, _make_graph, _make_model


class KimiK31CausalLMTask(ModelTask):
    """Dynamic KDA/DSA state, optional MoonViT3d, and target draft bridges."""

    @staticmethod
    def bind_shared_initializers(package):
        if "lm_head" not in package:
            return
        from mobius.tasks._draft_target import DraftTargetCausalLMTask

        # The existing shared-weight bridge helper uses the legacy model key.
        view = (
            package
            if "model" in package
            else ModelPackage(
                {
                    "model": package["decoder"],
                    "embedding": package["embedding"],
                    "lm_head": package["lm_head"],
                }
            )
        )
        DraftTargetCausalLMTask.bind_shared_initializers(view)

    def __init__(self, *, static_cache: bool = False, **_: object):
        if static_cache:
            raise ValueError("Kimi K3.1 requires dynamic heterogeneous KDA/DSA state")

    def build(self, module: nn.Module, config: ArchitectureConfig) -> ModelPackage:
        from mobius._configs import KimiK31Config
        from mobius.models.kimi_k31 import KimiK31CausalLMModel

        if not isinstance(config, KimiK31Config) or not isinstance(
            module, KimiK31CausalLMModel
        ):
            raise TypeError("KimiK31CausalLMTask requires a K3.1 model/config")
        graph, builder = _make_graph()
        batch, seq, past = "batch", "sequence_len", "past_sequence_len"
        vision = getattr(config, "vision_config_fields", None) is not None
        ids = (
            None
            if vision
            else builder.input("input_ids", dtype=ir.DataType.INT64, shape=[batch, seq])
        )
        embeds = (
            builder.input(
                "inputs_embeds", dtype=config.dtype, shape=[batch, seq, config.hidden_size]
            )
            if vision
            else None
        )
        mask = builder.input(
            "attention_mask", dtype=ir.DataType.INT64, shape=[batch, "total_sequence_len"]
        )
        positions = builder.input("position_ids", dtype=ir.DataType.INT64, shape=[batch, seq])
        assert config.linear_num_key_heads is not None
        assert config.linear_num_value_heads is not None
        assert config.linear_key_head_dim is not None
        assert config.linear_value_head_dim is not None
        assert config.kv_lora_rank is not None and config.qk_rope_head_dim is not None
        assert config.layer_types is not None
        width = config.linear_num_key_heads * config.linear_key_head_dim
        history = config.linear_conv_kernel_dim - 1
        states, names = [], []
        for i, kind in enumerate(config.layer_types):
            specs: list[tuple[str, ir.DataType, list[int | str | None]]]
            if kind == "kimi_k3_attention":
                specs = [
                    (name, config.dtype, [batch, width, history])
                    for name in ("q_conv_state", "k_conv_state", "v_conv_state")
                ]
                specs.append(
                    (
                        "recurrent_state",
                        ir.DataType.FLOAT,
                        [
                            batch,
                            config.linear_num_key_heads,
                            config.linear_key_head_dim,
                            config.linear_value_head_dim,
                        ],
                    )
                )
            else:
                specs = [
                    (
                        "latent",
                        config.dtype,
                        [batch, past, config.kv_lora_rank + config.qk_rope_head_dim],
                    ),
                    ("index_key", config.dtype, [batch, past, config.index_head_dim]),
                ]
            names.append([name for name, _, _ in specs])
            states.append(
                tuple(
                    builder.input(f"past_key_values.{i}.{name}", dtype=dtype, shape=shape)
                    for name, dtype, shape in specs
                )
            )
        kwargs = {"inputs_embeds": embeds} if vision else {}
        result = module(
            builder.op,
            input_ids=ids,
            attention_mask=mask,
            position_ids=positions,
            past_key_values=states,
            **kwargs,
        )
        logits, present = result[:2]
        builder.add_output(logits, "logits")
        if len(result) > 2:
            builder.add_output(builder.op.Concat(*result[2], axis=-1), "target_hidden")
        for i, (state_names, values) in enumerate(zip(names, present)):
            for name, value in zip(state_names, values):
                builder.add_output(value, f"present.{i}.{name}")
        model = _make_model(graph)
        if model.opset_imports.get("", 0) != 29:
            raise ValueError("Kimi K3.1 requires opset 29")
        conv = causal_conv_nd_with_state(
            opset_version=29,
            kernel_size=config.linear_conv_kernel_dim,
            channels=width,
            activation="silu",
        )
        recurrence = linear_attention(
            opset_version=29,
            q_num_heads=config.linear_num_key_heads,
            kv_num_heads=config.linear_num_value_heads,
            update_rule="gated_delta",
            scale=config.linear_key_head_dim**-0.5,
            stash_type=ir.DataType.FLOAT,
        )
        model.functions[conv.identifier()] = conv
        model.functions[recurrence.identifier()] = recurrence
        model.metadata_props["mobius.cache_abi"] = (
            "KDA:q_conv_state,k_conv_state,v_conv_state,recurrent_state;"
            "DSA:latent,index_key(cell-aligned-growing-prefix);batch-axis=0;"
            "rollback=whole-state;replay=exact-prior-state"
        )
        model.metadata_props["mobius.runtime_support"] = (
            "Dynamic heterogeneous-state decoder. Reorder/rollback the complete state; "
            "partial acceptance requires replay from the pre-verification state. "
            "No generic ORT GenAI heterogeneous cache adapter."
        )
        if not vision and not config.output_layer_indices:
            return ModelPackage({"model": model}, config=config)
        if not vision:
            embed_graph, embedding = _make_graph()
            tokens = embedding.input("input_ids", dtype=ir.DataType.INT64, shape=[batch, seq])
            embedding.push_module("model", type(module.model).__qualname__)
            try:
                embedding.add_output(
                    module.model.embed_tokens(embedding.op, tokens), "inputs_embeds"
                )
            finally:
                embedding.pop_module()
            package = ModelPackage(
                {
                    "model": model,
                    "embedding": _make_model(embed_graph),
                    "lm_head": _lm_head_model(module, config),
                },
                config=config,
            )
            self.bind_shared_initializers(package)
            return package
        encoder_graph, encoder = _make_graph()
        fields = config.vision_config_fields
        assert fields is not None
        pixels = encoder.input(
            "pixel_values",
            dtype=ir.DataType.FLOAT,
            shape=["patches", 3, fields["patch_size"], fields["patch_size"]],
        )
        grid = encoder.input("grid_thw", dtype=ir.DataType.INT64, shape=[3])
        features = module.mm_projector(
            encoder.op, module.vision_tower(encoder.op, pixels, grid)
        )
        encoder.add_output(features, "image_features")

        embed_graph, embedding = _make_graph()
        tokens = embedding.input("input_ids", dtype=ir.DataType.INT64, shape=[batch, seq])
        media = embedding.input(
            "image_features",
            dtype=config.dtype,
            shape=["image_tokens", config.hidden_size],
        )
        op = embedding.op
        mask = op.Equal(tokens, config.media_placeholder_token_id)
        safe_tokens = op.Where(mask, op.CastLike(0, tokens), tokens)
        # Enter the parent scope explicitly when exporting the shared token table.
        embedding.push_module("model", type(module.model).__qualname__)
        try:
            text = module.model.embed_tokens(op, safe_tokens)
        finally:
            embedding.pop_module()
        zero = op.Expand(op.CastLike(0.0, media), [1, config.hidden_size])
        padded = op.Concat(zero, media, axis=0)
        offsets = op.CumSum(op.Cast(op.Reshape(mask, [-1]), to=ir.DataType.INT64), 0)
        selected = op.Reshape(op.Gather(padded, offsets, axis=0), op.Shape(text))
        embedding.add_output(
            op.Where(op.Unsqueeze(mask, [-1]), selected, text), "inputs_embeds"
        )
        vision_model = _make_model(encoder_graph)
        vision_model.metadata_props["mobius.vision_contract"] = (
            "One processor-native media grid per call; T/H/W packed patch order; "
            "bilinear divided-fixed position embedding; temporal mean and 2x2 spatial merge. "
            "Concatenate output features in flattened-batch placeholder order."
        )
        components = {
            "decoder": model,
            "vision_encoder": vision_model,
            "embedding": _make_model(embed_graph),
        }
        if config.output_layer_indices:
            components["lm_head"] = _lm_head_model(module, config)
        package = ModelPackage(components, config=config)
        self.bind_shared_initializers(package)
        return package


def _lm_head_model(module, config):
    graph, builder = _make_graph()
    hidden = builder.input(
        "hidden_states", dtype=config.dtype, shape=["batch", "sequence", config.hidden_size]
    )
    builder.add_output(
        builder.op.Cast(module.lm_head(builder.op, hidden), to=ir.DataType.FLOAT), "logits"
    )
    return _make_model(graph)
