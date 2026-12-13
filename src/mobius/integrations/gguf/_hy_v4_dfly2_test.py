# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Reduced independent AngelSpec CPU-method parity; no full checkpoint downloads."""

from __future__ import annotations

import ast
import dataclasses
import hashlib
import json
import os
import struct
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnx
import onnx_ir as ir
import pytest
import torch
from onnx.reference import ReferenceEvaluator
from safetensors.torch import save_file

from mobius._builder import build_from_module
from mobius._flags import override_flags
from mobius.integrations.gguf._hy_v4_dfly2 import _bind_original_draft
from mobius.integrations.gguf._hy_v4_test import _bf16_reference_ops, requires_schemas
from mobius.models.hy_v4_dfly2 import Hy4DFly2Config, Hy4DFly2Model
from mobius.tasks._hy_v4_dfly2 import Hy4DFly2Task


def _config(dtype):
    return Hy4DFly2Config(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=3,
        num_attention_heads=4,
        head_dim=8,
        vocab_size=64,
        q_lora_rank=16,
        kv_lora_rank=8,
        qk_nope_head_dim=4,
        qk_rope_head_dim=4,
        v_head_dim=8,
        index_head_dim=8,
        indexer_types=["full", "full", "shared"],
        target_kv_layers=[0, 1],
        rope_theta=10000000.0,
        rope_type="default",
        max_position_embeddings=64,
        rms_norm_eps=1e-5,
        dtype=dtype,
    )


def _upstream():
    # Execute only immutable, unchanged CPU math methods. This avoids optional
    # CUDA training imports, not any inference math in the numerical oracle.
    root = os.environ.get("MOBIUS_HY4_ANGELSPEC_SOURCE")
    if not root:
        pytest.skip("Set MOBIUS_HY4_ANGELSPEC_SOURCE to the pinned AngelSpec source directory")
    hashes = {
        "dflash": "82db944db20b1be5427f869ae53acdfb240f14d7008e9606f397dbd6bc044f5b",
        "dspark": "e815726dab720e07565e87618ba9ee4cf17fd845b00b6a8fea2a8434d3ced9f0",
        "hy4_mla": "caf427e2c6e1814231e597e40e60c1a98ca526c50dc541711c331014d321bd85",
        "mtp": "2ead737eab2496eec937f1d532c061f0f538c0852c20bf7cdd687b1f916d1da6",
    }
    namespace = {
        "torch": torch,
        "nn": torch.nn,
        "F": torch.nn.functional,
        "MTP_FUSION_MODES": ("slot0", "slot1", "broadcast"),
    }
    classes = {
        "DFlashRMSNorm",
        "DFlashMLP",
        "DFlashDecoderLayer",
        "MTPFusion",
        "HiddenStatesCorrection",
        "AcceptRatePredictor",
    }
    methods = {
        "_project_q",
        "_project_kv_latent",
        "_decompress_kv",
        "_softmax_with_sink",
        "_attend_torch",
        "_output_tail",
    }
    functions = {"_interleaved_to_split_rope", "_apply_rope_split", "_rotate_half_split"}
    for stem, digest in hashes.items():
        path = Path(root) / f"angelspec-{stem}.py"
        content = path.read_bytes()
        assert hashlib.sha256(content).hexdigest() == digest
        tree = ast.parse(content)
        selected = []
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name in classes:
                selected.append(node)
            elif isinstance(node, ast.ClassDef) and node.name == "Hy4DraftMLAAttention":
                selected.extend(
                    n
                    for n in node.body
                    if isinstance(n, ast.FunctionDef) and n.name in methods
                )
            elif isinstance(node, ast.FunctionDef) and node.name in functions:
                selected.append(node)
        selected.insert(
            0,
            ast.ImportFrom(
                module="__future__", names=[ast.alias(name="annotations")], level=0
            ),
        )
        exec(
            compile(
                ast.fix_missing_locations(ast.Module(body=selected, type_ignores=[])),
                str(path),
                "exec",
            ),
            namespace,
        )
    return namespace


def _reference(c):
    source = _upstream()
    norm = source["DFlashRMSNorm"]

    class Attention(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q_lora_rank = c.q_lora_rank
            self.num_heads = c.num_attention_heads
            self.qk_head_dim = c.qk_nope_head_dim + c.qk_rope_head_dim
            self.qk_nope_head_dim = c.qk_nope_head_dim
            self.qk_rope_head_dim = c.qk_rope_head_dim
            self.kv_lora_rank = c.kv_lora_rank
            self.v_head_dim = c.v_head_dim
            self.scaling = self.qk_head_dim**-0.5
            self.gated_mla, self.learnable_sink = True, True
            self.gate_projection_size, self.post_proj_norm = c.v_head_dim, None
            for name, width, height in (
                ("q_a_proj", c.hidden_size, c.q_lora_rank),
                ("q_b_proj", c.q_lora_rank, self.num_heads * self.qk_head_dim),
                ("kv_a_proj_with_mqa", c.hidden_size, c.kv_lora_rank + c.qk_rope_head_dim),
                (
                    "kv_b_proj",
                    c.kv_lora_rank,
                    self.num_heads * (c.qk_nope_head_dim + c.v_head_dim),
                ),
                ("linear_gate", c.hidden_size, self.num_heads * c.v_head_dim),
                ("o_proj", self.num_heads * c.v_head_dim, c.hidden_size),
            ):
                setattr(self, name, torch.nn.Linear(width, height, bias=False))
            self.q_a_layernorm = norm(c.q_lora_rank, c.rms_norm_eps)
            self.kv_a_layernorm = norm(c.kv_lora_rank, c.rms_norm_eps)
            self.learnable_sink_param = torch.nn.Parameter(torch.randn(self.num_heads) * 0.1)

        def forward(
            self,
            draft_hidden,
            context_hidden,
            draft_position_ids,
            context_position_ids,
            block_mask,
            context_latent,
            **kwargs,
        ):
            inv = c.rope_theta ** (
                -torch.arange(0, c.qk_rope_head_dim, 2).float() / c.qk_rope_head_dim
            )
            freq = draft_position_ids.float().unsqueeze(-1) * inv
            angles = torch.cat((freq, freq), dim=-1)
            cos, sin = angles.cos().to(draft_hidden.dtype), angles.sin().to(draft_hidden.dtype)
            query, positional, _ = self._project_q(draft_hidden)
            positional = source["_apply_rope_split"](
                source["_interleaved_to_split_rope"](positional), cos, sin
            )
            latent = torch.cat(
                (context_latent, self._project_kv_latent(draft_hidden, cos, sin)), dim=1
            )
            out = self._attend_torch(
                torch.cat((query, positional), dim=-1), latent, block_mask
            )
            return self._output_tail(out, draft_hidden)

    for name in (
        "_project_q",
        "_project_kv_latent",
        "_decompress_kv",
        "_softmax_with_sink",
        "_attend_torch",
        "_output_tail",
    ):
        setattr(Attention, name, source[name])
    model = torch.nn.Module()
    model.embed_tokens = torch.nn.Embedding(c.vocab_size, c.hidden_size)
    model.lm_head = torch.nn.Linear(c.hidden_size, c.vocab_size, bias=False)
    model.layers = torch.nn.ModuleList(
        [
            source["DFlashDecoderLayer"](
                SimpleNamespace(**dataclasses.asdict(c)), i, self_attn=Attention()
            )
            for i in c.target_kv_layers
        ]
    )
    model.final_norm = norm(c.hidden_size, c.rms_norm_eps)
    model.mtp_fusion = source["MTPFusion"](c.hidden_size, "slot0", c.rms_norm_eps)
    model.hidden_correction = source["HiddenStatesCorrection"](
        c.hidden_size, c.hidden_size, c.hidden_size, c.rms_norm_eps
    )
    model.confidence_head = source["AcceptRatePredictor"](c.hidden_size)
    with torch.no_grad():
        model.mtp_fusion.gate.uniform_(-0.3, 0.3)
        model.hidden_correction.down_proj.weight.normal_(std=0.05)
    return model


def _numpy(tensor):
    import ml_dtypes

    tensor = tensor.detach().contiguous()
    if tensor.dtype == torch.bfloat16:
        return tensor.view(torch.uint16).numpy().view(ml_dtypes.bfloat16)
    return tensor.numpy()


@requires_schemas
@pytest.mark.parametrize("dtype", [ir.DataType.FLOAT, ir.DataType.BFLOAT16])
@pytest.mark.parametrize("past", [0, 5])
def test_original_draft_components_and_read_only_state(tmp_path, dtype, past):
    torch.manual_seed(17)
    c = _config(dtype)
    reference = _reference(c).to(
        dtype=torch.bfloat16 if dtype == ir.DataType.BFLOAT16 else torch.float32
    )
    reference.lm_head.float()
    shard = tmp_path / "original-dfly.safetensors"
    save_file(
        {
            "model.dfly_layers." + name.removeprefix("layers."): value
            for name, value in reference.state_dict().items()
            if name not in {"embed_tokens.weight", "lm_head.weight"}
        },
        shard,
    )
    before = hashlib.sha256(shard.read_bytes()).hexdigest()
    with override_flags(experimental_opset29=True):
        module = Hy4DFly2Model(c)
        package = build_from_module(
            module, c, task=Hy4DFly2Task(), execution_provider="onnx-standard"
        )
    _bind_original_draft(package, module, shard)
    for model in package.values():
        for name in ("embed_tokens", "lm_head"):
            if name in model.graph.initializers:
                model.graph.initializers[name].const_value = ir.tensor(
                    _numpy(getattr(reference, name).weight)
                )
    ids = torch.tensor([[2, 3, 4], [5, 6, 7]])
    positions = torch.arange(past, past + 3).expand(2, -1) + torch.tensor([[2], [6]])
    compute = reference.embed_tokens.weight.dtype
    previous = torch.randn(2, 32).to(compute)
    caches = [
        (torch.randn(2, 1, past, 16).to(compute), torch.randn(2, 1, past, 4).to(compute))
        for _ in c.target_kv_layers
    ]
    selection = torch.ones(2, past, dtype=torch.bool)
    if past:
        selection[0, 1::2] = False
        selection[1, ::2] = False
    with torch.no_grad():
        hidden = reference.embed_tokens(ids)
        hidden = hidden + reference.mtp_fusion(hidden[:, 0], previous, 3)
        keep = torch.cat(
            (
                selection[:, None].expand(-1, 3, -1),
                torch.ones(3, 3, dtype=torch.bool).tril().expand(2, -1, -1),
            ),
            dim=-1,
        )[:, None]
        for layer, cache in zip(reference.layers, caches, strict=True):
            latent = torch.cat((cache[0][:, 0, :, :8], cache[1][:, 0]), dim=-1)
            hidden = layer(
                hidden, None, positions, None, block_mask=keep, context_latent=latent
            )
        hidden = reference.final_norm(hidden)
        expected = (
            hidden,
            reference.lm_head(hidden.float()),
            reference.confidence_head(hidden),
        )
        corrected = reference.lm_head(
            reference.hidden_correction(hidden, reference.embed_tokens(ids)).float()
        )
    feeds = {
        "input_ids": ids.numpy(),
        "position_ids": positions.numpy(),
        "target_hidden": _numpy(previous),
    }
    for i, cache in zip(c.target_kv_layers, caches, strict=True):
        feeds[f"target_cache.{i}.key"], feeds[f"target_cache.{i}.value"] = map(_numpy, cache)
        feeds[f"target_selection.{i}"] = selection.numpy()
    snapshots = {name: value.copy() for name, value in feeds.items()}
    for name, model in package.items():
        path = tmp_path / f"{name}.onnx"
        ir.save(model, path)
        onnx.checker.check_model(str(path), full_check=True)
        runner = ReferenceEvaluator(
            str(path), new_ops=_bf16_reference_ops() if dtype == ir.DataType.BFLOAT16 else None
        )
        actual = runner.run(
            None,
            feeds
            if name == "draft"
            else {"hidden_states": _numpy(hidden), "previous_token_ids": ids.numpy()},
        )
        wanted = expected if name == "draft" else (corrected,)
        for result, target in zip(actual, wanted, strict=True):
            np.testing.assert_allclose(
                result.astype(np.float32),
                target.float().numpy(),
                atol=0.02 if dtype == ir.DataType.BFLOAT16 else 1e-5,
                rtol=1e-3,
            )
    for name, value in snapshots.items():
        np.testing.assert_array_equal(feeds[name], value)
    assert hashlib.sha256(shard.read_bytes()).hexdigest() == before


@requires_schemas
@pytest.mark.parametrize(
    ("with_vision", "interleaved"), [(False, False), (False, True), (True, False)]
)
@pytest.mark.parametrize("dtype", [None, "f32"])
def test_public_mixed_original_package_roundtrip(tmp_path, with_vision, dtype, interleaved):
    from mobius import ModelPackage, build_from_gguf
    from mobius._export_report import ComponentExportDisposition, ComponentExportReport
    from mobius.integrations.gguf._hy_v4 import hy4_config
    from mobius.integrations.gguf._hy_v4_dfly2 import _config as draft_config
    from mobius.integrations.gguf._hy_v4_test import _reference as target_reference
    from mobius.integrations.gguf._hy_v4_test import _write
    from mobius.integrations.gguf._hy_v4_vision_test import _stable_source

    text = target_reference()
    text_path = tmp_path / "source.gguf"
    _write(text_path, text, interleaved=interleaved)
    source = _stable_source(text_path)
    native, _ = hy4_config(source)
    fields = {
        "dfly_enable_ihc": False,
        "dfly_mtp_fusion": "slot0",
        "dfly_enable_hidden_correction": True,
        "dfly_mlp_type": "dense",
        "dfly_attn_causal": True,
        "dfly_context_local_window": None,
        "dfly_target_kv_layers": [1, 0],
        "dfly_target_index_layer": [1, 0],
        "dfly_num_hidden_layers": 2,
        "dfly_target_index_topk": 2,
        "dfly_block_size": 3,
        "dfly_mask_token_id": 3,
    }
    draft = _reference(draft_config(fields, native)).to(torch.bfloat16)
    shard = tmp_path / "original-dfly.safetensors"
    save_file(
        {
            "model.dfly_layers." + name.removeprefix("layers."): value
            for name, value in draft.state_dict().items()
            if name not in {"embed_tokens.weight", "lm_head.weight"}
        },
        shard,
    )
    kwargs = {}
    if dtype is not None:
        kwargs["dtype"] = dtype
    if with_vision:
        from mobius.integrations.gguf._hy_v4_vision_test import (
            _reference as vision_reference,
        )
        from mobius.integrations.gguf._hy_v4_vision_test import (
            _write as write_vision,
        )

        vision = vision_reference()
        vision.config.out_hidden_size = native.hidden_size
        vision = type(vision)(vision.config).eval()
        companion = tmp_path / "vision.gguf"
        write_vision(companion, vision)
        _stable_source(companion)
        kwargs.update(mmproj=companion, image_token_id=40)
    originals = [text_path, shard] + ([companion] if with_vision else [])
    hashes = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in originals}
    with override_flags(experimental_opset29=True):
        package = build_from_gguf(
            text_path,
            dfly2=shard,
            target_config=fields,
            execution_provider="onnx-standard",
            **kwargs,
        )
    package.export_report = ComponentExportReport.create(
        tuple(
            ComponentExportDisposition(
                name=name,
                route="native",
                requested=True,
                discovered=True,
                support="supported",
                output="exported",
                runtime_validation_status="unvalidated",
                blocker_category="runtime",
                reason="Full-checkpoint runtime is not qualified",
                impact="No production runtime claim",
                remediation="Qualify independently",
            )
            for name in sorted(package)
        ),
        end_to_end_runnable=False,
    )
    package.save(tmp_path)
    restored = ModelPackage.load(str(tmp_path))
    assert restored.export_report == package.export_report
    restored.save(tmp_path)
    restored = ModelPackage.load(str(tmp_path))
    assert restored.export_report == package.export_report
    filenames = json.loads((tmp_path / "original-safetensors.json").read_text())["models"]
    assert set(restored) == {"model", "draft", "draft_correction"} | (
        {"vision_encoder", "embedding"} if with_vision else set()
    )
    runners = {}
    for name in restored:
        path = tmp_path / filenames[name]
        onnx.checker.check_model(str(path), full_check=True)
        runners[name] = ReferenceEvaluator(
            str(path), new_ops=_bf16_reference_ops() if dtype is None else None
        )
    compute = ir.DataType.BFLOAT16 if dtype is None else ir.DataType.FLOAT
    assert restored["model"].graph.inputs[-1].dtype == compute
    cache_dtype = compute.numpy()
    tolerance = 1e-2 if dtype is None else 1e-5
    if dtype is None:
        oracle = type(text)._from_config(text.config, dtype=torch.bfloat16)
        oracle.load_state_dict(text.state_dict(), strict=True)
        text = oracle.eval()
        if with_vision:
            vision.to(torch.bfloat16)
            vision.embeddings.position_embedding.float()
            for layer in vision.layers:
                layer.layer_norm1.float()
                layer.layer_norm2.float()
    ids = np.array([[1, 40, 40], [2, 40, 40]])
    feeds = {
        "input_ids": ids,
        "position_ids": np.tile(np.arange(3), (2, 1)),
        "attention_mask": np.ones((2, 3), dtype=np.int64),
    }
    if with_vision:
        from transformers.models.hy_v4_vl.configuration_hy_v4_vl import HYV4VLTextConfig
        from transformers.models.hy_v4_vl.modeling_hy_v4_vl import HYV4VLTextModel

        values = text.config.to_dict()
        values["mrope_section"] = [1, 1, 0]
        values["rope_parameters"].update(mrope_section=[1, 1, 0])
        vl_config = HYV4VLTextConfig(**values)
        upstream = HYV4VLTextModel._from_config(
            vl_config, dtype=torch.bfloat16 if dtype is None else torch.float32
        ).eval()
        upstream.load_state_dict(text.model.state_dict(), strict=True)
        patch = vision.config.patch_size
        pixels = (
            np.random.default_rng(42)
            .standard_normal((8, 3 * patch * patch))
            .astype(np.float32)
        )
        features = runners["vision_encoder"].run(
            None, {"pixel_values": pixels, "grid_thw": np.array([[1, 2, 2], [1, 2, 2]])}
        )[1]
        feeds["inputs_embeds"] = runners["embedding"].run(
            None,
            {
                "input_ids": ids,
                "image_features": features,
                "video_features": np.zeros((1, 0, native.hidden_size), dtype=cache_dtype),
            },
        )[0]
        np.testing.assert_array_equal(feeds["inputs_embeds"][0, 1:], features[0, :2])
        np.testing.assert_array_equal(feeds["inputs_embeds"][1, 1:], features[0, 2:])
        feeds["position_ids"] = np.repeat(feeds["position_ids"][None], 3, axis=0)
        feeds["position_ids"][1, :, 1:] += 10
        with torch.no_grad():
            upstream_features = vision(
                torch.from_numpy(pixels), torch.tensor([[1, 2, 2], [1, 2, 2]])
            ).pooler_output
            upstream_embeds = text.model.embed_tokens(torch.from_numpy(ids))
            upstream_embeds[torch.from_numpy(ids) == 40] = upstream_features[0]
    else:
        upstream = text.model
        upstream_embeds = text.model.embed_tokens(torch.from_numpy(ids))
    for i, indexer in enumerate(native.indexer_types):
        feeds[f"past_key_values.{i}.key"] = np.zeros(
            (
                2,
                1,
                0,
                native.kv_lora_rank + (native.index_head_dim if indexer == "full" else 0),
            ),
            cache_dtype,
        )
        feeds[f"past_key_values.{i}.value"] = np.zeros(
            (2, 1, 0, native.qk_rope_head_dim), cache_dtype
        )
    target_outputs = runners["model"].run(None, feeds)
    with torch.no_grad():
        expected = upstream(
            inputs_embeds=upstream_embeds,
            attention_mask=torch.from_numpy(feeds["attention_mask"]),
            position_ids=torch.from_numpy(feeds["position_ids"]),
            use_cache=True,
        )
    np.testing.assert_allclose(
        target_outputs[0],
        text.lm_head(expected.last_hidden_state.float()).detach().numpy(),
        atol=tolerance,
        rtol=1e-4,
    )
    target = dict(
        zip((v.name for v in restored["model"].graph.outputs), target_outputs, strict=True)
    )
    decode_ids = np.array([[7], [8]])
    decode_positions = np.full(
        (3, 2, 1) if with_vision else (2, 1), 14 if with_vision else 3, np.int64
    )
    decode = {
        "input_ids": decode_ids,
        "position_ids": decode_positions,
        "attention_mask": np.ones((2, 4), np.int64),
    }
    for i in range(3):
        for kind in ("key", "value"):
            decode[f"past_key_values.{i}.{kind}"] = target[f"present.{i}.{kind}"]
    if with_vision:
        decode["inputs_embeds"] = runners["embedding"].run(
            None,
            {
                "input_ids": decode_ids,
                "image_features": np.zeros((1, 0, native.hidden_size), cache_dtype),
                "video_features": np.zeros((1, 0, native.hidden_size), cache_dtype),
            },
        )[0]
    decoded = runners["model"].run(None, decode)
    with torch.no_grad():
        expected_decode = upstream(
            input_ids=torch.from_numpy(decode_ids),
            position_ids=torch.from_numpy(decode_positions),
            attention_mask=torch.ones(2, 4, dtype=torch.int64),
            past_key_values=expected.past_key_values,
            use_cache=True,
        )
    np.testing.assert_allclose(
        decoded[0],
        text.lm_head(expected_decode.last_hidden_state.float()).detach().numpy(),
        atol=tolerance,
        rtol=1e-4,
    )
    target = dict(zip((v.name for v in restored["model"].graph.outputs), decoded, strict=True))
    start = 15 if with_vision else 4
    positions = np.tile(np.arange(start, start + 3), (2, 1))
    if with_vision:
        positions = np.repeat(positions[None], 3, axis=0)
    draft_feeds = {
        "input_ids": np.array([[4, 3, 3], [5, 3, 3]]),
        "position_ids": positions,
        "target_hidden": target["hidden_states"][:, -1],
    }
    for i in [0, 1]:
        for kind in ("key", "value"):
            draft_feeds[f"target_cache.{i}.{kind}"] = target[f"present.{i}.{kind}"]
        draft_feeds[f"target_selection.{i}"] = target[f"index_selection.{i}"][:, -1]
    proposed = runners["draft"].run(None, draft_feeds)
    corrected = runners["draft_correction"].run(
        None,
        {
            "hidden_states": proposed[0],
            "previous_token_ids": draft_feeds["input_ids"],
        },
    )[0]
    draft.to(torch.bfloat16 if dtype is None else torch.float32)
    draft.lm_head.float()
    with torch.no_grad():
        draft.embed_tokens.weight.copy_(text.model.embed_tokens.weight)
        draft.lm_head.weight.copy_(text.lm_head.weight)

        def tensor(value):
            return torch.from_numpy(value.astype(np.float32)).to(
                draft.embed_tokens.weight.dtype
            )

        tokens = torch.from_numpy(draft_feeds["input_ids"])
        hidden = draft.embed_tokens(tokens)
        hidden = hidden + draft.mtp_fusion(
            hidden[:, 0], tensor(draft_feeds["target_hidden"]), 3
        )
        for layer, index in zip(draft.layers, fields["dfly_target_kv_layers"], strict=True):
            latent = torch.cat(
                (
                    tensor(draft_feeds[f"target_cache.{index}.key"])[
                        :, 0, :, : native.kv_lora_rank
                    ],
                    tensor(draft_feeds[f"target_cache.{index}.value"])[:, 0],
                ),
                dim=-1,
            )
            selected = torch.from_numpy(draft_feeds[f"target_selection.{index}"])
            keep = torch.cat(
                (
                    selected[:, None].expand(-1, 3, -1),
                    torch.ones(3, 3, dtype=torch.bool).tril().expand(2, -1, -1),
                ),
                dim=-1,
            )[:, None]
            hidden = layer(
                hidden,
                None,
                torch.from_numpy(positions[0] if with_vision else positions),
                None,
                block_mask=keep,
                context_latent=latent,
            )
        hidden = draft.final_norm(hidden)
        for actual, expected in zip(
            proposed,
            (hidden, draft.lm_head(hidden.float()), draft.confidence_head(hidden)),
            strict=True,
        ):
            np.testing.assert_allclose(
                actual.astype(np.float32),
                expected.float().numpy(),
                atol=0.02 if dtype is None else 1e-5,
                rtol=1e-3,
            )
        expected_correction = draft.lm_head(
            draft.hidden_correction(hidden, draft.embed_tokens(tokens)).float()
        )
        np.testing.assert_allclose(
            corrected,
            expected_correction.numpy(),
            atol=0.02 if dtype is None else 1e-5,
            rtol=1e-3,
        )
    assert all(
        hashlib.sha256(path.read_bytes()).hexdigest() == digest
        for path, digest in hashes.items()
    )


@requires_schemas
@pytest.mark.parametrize("damage", ["dtype", "bounds", "overlap"])
def test_original_draft_rejects_malformed_ranges(tmp_path, damage):
    from mobius.integrations.gguf._hy_v4_dfly2 import _source_name

    c = _config(ir.DataType.FLOAT)
    module = Hy4DFly2Model(c)
    shard = tmp_path / "draft.safetensors"
    save_file(
        {
            _source_name(name): torch.zeros(tuple(parameter.shape))
            for name, parameter in module.named_parameters()
            if parameter.const_value is None and name not in {"embed_tokens", "lm_head"}
        },
        shard,
    )
    content = shard.read_bytes()
    length = struct.unpack("<Q", content[:8])[0]
    header = json.loads(content[8 : 8 + length])
    first = header["model.dfly_layers.0.input_layernorm.weight"]
    second = header["model.dfly_layers.0.post_attention_layernorm.weight"]
    if damage == "dtype":
        first["dtype"] = "U8"
    elif damage == "bounds":
        first["data_offsets"][1] = len(content)
    else:
        second["data_offsets"] = first["data_offsets"]
    encoded = json.dumps(header).encode()
    shard.write_bytes(struct.pack("<Q", len(encoded)) + encoded + content[8 + length :])
    with override_flags(experimental_opset29=True):
        package = build_from_module(
            module, c, task=Hy4DFly2Task(), execution_provider="onnx-standard"
        )
    with pytest.raises(ValueError, match=r"storage|overlap"):
        _bind_original_draft(package, module, shard)


@pytest.mark.parametrize("prefix", [b"bad", struct.pack("<Q", 2**63)])
def test_original_draft_bounds_header_before_read(tmp_path, prefix):
    path = tmp_path / "bad.safetensors"
    path.write_bytes(prefix)
    with pytest.raises(ValueError, match="header"):
        _bind_original_draft({}, Hy4DFly2Model(_config(ir.DataType.FLOAT)), path)


def test_public_multimodal_draft_cannot_be_silently_dropped(tmp_path):
    from mobius import build_from_gguf

    with (
        override_flags(experimental_opset29=True),
        pytest.raises(ValueError, match="preserved weights"),
    ):
        build_from_gguf(
            tmp_path / "source.gguf",
            mmproj=tmp_path / "vision.gguf",
            dfly2=tmp_path / "draft.safetensors",
            keep_quantized=False,
        )


def test_media_streams_preserve_flat_batch_order_and_exact_counts(tmp_path):
    from mobius.integrations.gguf._hy_v4_vlm import _Embedding, _EmbeddingTask

    c = _config(ir.DataType.FLOAT)
    c.vocab_size, c.hidden_size = 120125, 4
    package = build_from_module(
        _Embedding(c, 40), c, task=_EmbeddingTask(), execution_provider="onnx-standard"
    )
    package["embedding"].graph.initializers["token_embd"].const_value = ir.tensor(
        np.zeros((c.vocab_size, 4), np.float32)
    )
    path = tmp_path / "embedding.onnx"
    ir.save(package["embedding"], path)
    runner = ReferenceEvaluator(str(path))
    ids = np.array([[40, 2, 120124, 40], [120124, 3, 40, 120124]])
    images = np.arange(12, dtype=np.float32).reshape(1, 3, 4) + 10
    videos = np.arange(12, dtype=np.float32).reshape(1, 3, 4) + 100
    feeds = {"input_ids": ids, "image_features": images, "video_features": videos}
    actual = runner.run(None, feeds)[0]
    np.testing.assert_array_equal(actual[ids == 40], images[0])
    np.testing.assert_array_equal(actual[ids == 120124], videos[0])
    for kind in ("image", "video"):
        with pytest.raises((ValueError, RuntimeError)):
            runner.run(None, {**feeds, f"{kind}_features": np.zeros((1, 4, 4), np.float32)})
    empty = runner.run(
        None,
        {
            "input_ids": np.ones((2, 1), np.int64),
            "image_features": images[:, :0],
            "video_features": videos[:, :0],
        },
    )[0]
    np.testing.assert_array_equal(empty, np.zeros((2, 1, 4), np.float32))
