# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Final Hy4 original-layout public import and upstream numerical checks."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import time
from types import SimpleNamespace

import numpy as np
import onnx
import pytest
import torch

from mobius import ModelPackage, build_from_gguf
from mobius._flags import override_flags

pytestmark = pytest.mark.opset29

requires_schemas = pytest.mark.skipif(
    any(
        not onnx.defs.has(name, 29) or onnx.defs.get_schema(name, 29).since_version != 29
        for name in ("DequantizePacked", "GroupedMatMul")
    ),
    reason="DequantizePacked-29 and GroupedMatMul-29 schemas are required",
)


# One original block per quantized codec, HTTP-range-read at immutable
# AngelSlim/Hy4-GGUF revision 3ab6319e385d482075b5e9eb6e4bc1c3ffede8ec.
# Q8_0/Q4_K/Q6_K: Hy4-Q4_K_M.gguF; IQ2_XS: Hy4-IQ2.gguf.
@pytest.mark.parametrize(
    ("codec", "offset", "hex_data"),
    [
        (
            "Q8_0",
            2975037504,
            "6f0be5d474173eb7049f8126d53f070420edc226d76fe9201df234c905fa333020f6",
        ),
        (
            "Q4_K",
            3763828800,
            (
                "dc09e616eef3f1e9e8a89c9fffb8a7f453976a0a8dfae67c6ac8ae98779c6bcc70c77f8df1b924a8"
                "b55b7dd35ca9bc52757455878c07894838afa24478b474b8aad5c3617384f59213c25775741230499"
                "c679a3f6cff306cce0d7d684a6dcb6c857a899c857a9b990d8d135b2cc988776b688875604b8b4966"
                "7483098485e88e4cd598cf869cf1c7446bc687a664d6b5"
            ),
        ),
        (
            "Q6_K",
            3945791808,
            (
                "541881da59eacb0b4b0211c9f4c501f15ea587068d99907d1b67f2fef62cba1308e2f3ec1c5b8e76"
                "b0a1e07f4daaafefab7e0f1504eb918a113b0347142c13ef317d25a43e3753681cbad90990e5505d1"
                "44086e261869d1be066aab7112210571b49188d8a508098ed230c35ee70b712e521292eb75694bb0acf"
                "00e333930472ad6aa89e108996aa92b9e15782e14613699de502ea1558656226e5c499a4a6639447262"
                "a1662e986daae91895799ae9c9aac2284da6bae69d6e9c31fb72a086dbb47cc446480aeadc2433fc3a"
                "19847bc8b01"
            ),
        ),
        (
            "IQ2_XS",
            4840747712,
            (
                "2f10fd6f703b22476fbacdf22721104166c0784185caa47d899b0b831cafd6f2c8ccae215e3798160"
                "d4055e029739e469651bf7aca8558be38c095c9cab90d4a6c87a57f8997abb8a7a8"
            ),
        ),
    ],
)
@requires_schemas
def test_original_publisher_codec_blocks(tmp_path, codec, offset, hex_data):
    import gguf
    import onnx_ir as ir
    from onnx.reference import ReferenceEvaluator

    qtype = gguf.GGMLQuantizationType[codec]
    elements, size = gguf.GGML_QUANT_SIZES[qtype]
    data = np.frombuffer(bytes.fromhex(hex_data), dtype=np.uint8)
    assert data.size == size
    expected_hash = {
        "Q8_0": "48cc6873dc78e28a447d92fd050f8db9a765cb7e6b9991adb520e6296a24ae8c",
        "Q4_K": "1fd5d031041ac5d1dc2ba4d479f75f275102f496c75f8b34cb74195cbc11a206",
        "Q6_K": "0a499c10419bf6dfd17f4f0e1b379586cf719adf79187749528743be7566636d",
        "IQ2_XS": "d42278fabe322f4d942b1627be55910e58c4d1c0a29bea221a0a44a1a1d6e441",
    }[codec]
    assert hashlib.sha256(data.tobytes()).hexdigest() == expected_hash
    packed = ir.Value(name="original", const_value=ir.Tensor(data))
    node = ir.Node(
        "",
        "DequantizePacked",
        [packed],
        attributes=[
            ir.AttrString("format", f"gguf:{codec.lower()}"),
            ir.AttrInt64s("shape", [elements]),
            ir.AttrInt64("output_dtype", int(ir.DataType.FLOAT)),
        ],
    )
    node.outputs[0].name = "decoded"
    node.outputs[0].type = ir.TensorType(ir.DataType.FLOAT)
    node.outputs[0].shape = ir.Shape([elements])
    graph = ir.Graph(
        [],
        list(node.outputs),
        nodes=[node],
        initializers=[packed],
        opset_imports={"": 29},
        name="hy4_original_codec",
    )
    path = tmp_path / f"{codec}-{offset}.onnx"
    ir.save(ir.Model(graph, ir_version=10), path)
    onnx.checker.check_model(str(path), full_check=True)
    actual = ReferenceEvaluator(str(path)).run(None, {})[0]
    expected = gguf.dequantize(data.reshape(1, -1), qtype).reshape(-1)
    np.testing.assert_array_equal(actual, expected)


@pytest.fixture
def tiny_source():
    fields = {
        "block_count": 3,
        "context_length": 32,
        "embedding_length": 32,
        "feed_forward_length": 64,
        "attention.head_count": 2,
        "attention.q_lora_rank": 16,
        "attention.kv_lora_rank": 8,
        "attention.key_length": 12,
        "attention.value_length": 8,
        "attention.key_length_mla": 8,
        "attention.value_length_mla": 8,
        "rope.dimension_count": 4,
        "vocab_size": 64,
        "expert_count": 4,
        "expert_used_count": 2,
        "expert_feed_forward_length": 16,
        "expert_shared_count": 1,
        "leading_dense_block_count": 1,
        "attention.indexer.head_count": 8,
        "attention.indexer.key_length": 8,
        "attention.indexer.top_k": 2,
        "hyper_connection.count": 4,
        "expert_gating_func": 2,
        "attention.layer_norm_rms_epsilon": 1e-5,
        "rope.freq_base": 10000000.0,
        "expert_weights_scale": 2.827,
        "hyper_connection.epsilon": 1e-6,
        "hyper_connection.magnitude": 2.0,
        "expert_weights_norm": True,
        "attention.indexer.types": [True, True, False],
        "swiglu_clamp_exp": [0.1, 0.1, 0.1],
    }
    metadata = {f"hy_v4.{key}": value for key, value in fields.items()}
    return SimpleNamespace(
        metadata=metadata,
        get_metadata=metadata.get,
        tensor_names=(),
        architecture="hy_v4",
        is_little_endian=True,
    )


@requires_schemas
def test_native_graph_config_and_mapping(tiny_source):
    from mobius import build_from_module
    from mobius.integrations.gguf._config_mapping import gguf_to_config
    from mobius.integrations.gguf._tensor_mapping import map_gguf_to_hf_names
    from mobius.integrations.gguf._upstream import upstream_architecture
    from mobius.models.hy_v4 import Hy4GGUFModel
    from mobius.tasks import Hy4Task

    config = gguf_to_config(tiny_source)
    module = Hy4GGUFModel(config)
    with override_flags(experimental_opset29=True):
        package = build_from_module(
            module, config, task=Hy4Task(), execution_provider="onnx-standard"
        )
    assert package["model"].opset_imports[""] == 29
    assert sum(node.op_type == "GroupedMatMul" for node in package["model"].graph) == 6
    spec = upstream_architecture("hy_v4")
    assert spec is not None
    native_names = set()
    for template in spec.tensor_names:
        for i in range(3) if "{bid}" in template else [None]:
            if i is not None:
                if ".indexer." in template and i == 2:
                    continue
                dense = any(
                    f".ffn_{part}.weight" in template for part in ("gate", "up", "down")
                )
                routed = any(
                    x in template for x in ("_exps.", "_shexp.", "_inp.", "exp_probs_b.")
                )
                if (dense and i != 0) or (routed and i == 0):
                    continue
            name = template.replace("{bid}", str(i))
            native_names.add(map_gguf_to_hf_names(name, "hy_v4"))
    assert native_names == {
        name for name, parameter in module.named_parameters() if parameter.const_value is None
    }
    assert map_gguf_to_hf_names("blk.0.dfly2.weight", "hy_v4") is None


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("attention.indexer.types", [False, True, False], "start full"),
        ("attention.indexer.types", [True, True], "one boolean"),
        ("attention.indexer.types", [True, 1, False], "one boolean"),
        ("swiglu_clamp_exp", [0.1, 0.2, 0.1], "uniform"),
        ("swiglu_clamp_exp", [-1.0, -1.0, -1.0], "positive"),
        ("attention.key_length", 13, "inconsistent"),
        ("expert_used_count", 5, "exceeds"),
        ("expert_weights_norm", False, "normalized sigmoid"),
        ("rope.dimension_sections", [1, 1, 1, 0], "half"),
        ("hyper_connection.magnitude", float("nan"), "finite"),
        ("rope.scaling.type", "yarn", "scaled RoPE"),
        ("attention.head_count_kv", 2, "one shared KV"),
    ],
)
def test_invalid_metadata(tiny_source, key, value, message):
    from mobius.integrations.gguf._hy_v4 import hy4_config

    tiny_source.metadata["hy_v4." + key] = value
    with pytest.raises(ValueError, match=message):
        hy4_config(tiny_source)


@pytest.mark.parametrize("defect", ["missing", "extra", "axes", "shared_indexer", "codec"])
def test_native_tensor_contract_fails_before_binding(tiny_source, tmp_path, defect):
    from mobius.integrations.gguf._hy_v4 import build_hy4_from_source, hy4_config
    from mobius.models.hy_v4 import Hy4GGUFModel

    config, magnitude = hy4_config(tiny_source)
    module = Hy4GGUFModel(config, magnitude=magnitude)
    shapes = {}
    for name, parameter in module.named_parameters():
        if parameter.const_value is not None:
            continue
        native = name.replace("layers.", "blk.").replace("indexer_", "indexer.")
        if native.endswith("indexer.k_norm_bias"):
            native = native.removesuffix("_bias") + ".bias"
        elif native.endswith("exp_probs_b"):
            native += ".bias"
        else:
            native += ".weight"
        shapes[native] = tuple(parameter.shape)
    if defect == "missing":
        shapes.pop("blk.0.attn_k_b.weight")
    elif defect == "extra":
        shapes["blk.3.dfly2.weight"] = (32, 32)
    elif defect == "axes":
        shapes["blk.0.attn_k_b.weight"] = (2, 4, 8)
    elif defect == "shared_indexer":
        shapes["blk.2.indexer.attn_k.weight"] = (8, 32)
    tiny_source.tensor_names = tuple(shapes)
    tiny_source.get_tensor_shape = shapes.__getitem__
    tiny_source.tensor_storage_range = lambda name: (
        0,
        0,
        "STQ1_0" if defect == "codec" else "F32",
    )
    with (
        override_flags(experimental_opset29=True),
        pytest.raises(
            ValueError,
            match="unsupported original codec" if defect == "codec" else "tensor closure",
        ),
    ):
        build_hy4_from_source(
            tiny_source,
            dtype=None,
            execution_provider="onnx-standard",
            source_path=tmp_path / "source.gguf",
            source_filename="source.gguf",
        )


@pytest.mark.parametrize(
    ("flag", "ep", "dtype", "message"),
    [
        (False, "onnx-standard", None, "experimental opset 29"),
        (True, "cuda", None, "ep=onnx-standard"),
        (True, "onnx-standard", "f16", "float32 or bfloat16 compute"),
    ],
)
def test_unsupported_compute_routes(tiny_source, tmp_path, flag, ep, dtype, message):
    from mobius.integrations.gguf._hy_v4 import build_hy4_from_source

    with override_flags(experimental_opset29=flag), pytest.raises(ValueError, match=message):
        build_hy4_from_source(
            tiny_source,
            dtype=dtype,
            execution_provider=ep,
            source_path=tmp_path / "source.gguf",
            source_filename="source.gguf",
        )


def _require_reference_revision():
    distribution = importlib.metadata.distribution("transformers")
    provenance = json.loads(distribution.read_text("direct_url.json") or "{}")
    if provenance.get("url") != (
        "https://github.com/huggingface/transformers/archive/"
        "61a74f023997861252da227d113bb57c18e03067.zip"
    ):
        pytest.skip(
            "Numerical oracle requires immutable final-Hy4 Transformers revision 61a74f0"
        )


def _reference():
    _require_reference_revision()
    from types import SimpleNamespace

    from transformers.models.hy_v4_vl.configuration_hy_v4_vl import HYV4VLTextConfig
    from transformers.models.hy_v4_vl.modeling_hy_v4_vl import HYV4VLTextModel

    class Reference(torch.nn.Module):
        def __init__(self, config, dtype=torch.float32):
            super().__init__()
            self.config = config
            self.model = HYV4VLTextModel._from_config(config, dtype=dtype)
            self.lm_head = torch.nn.Linear(
                config.hidden_size, config.vocab_size, bias=False, dtype=torch.float32
            )

        @classmethod
        def _from_config(cls, config, dtype):
            return cls(config, dtype)

        def forward(self, *, past_key_values=None, **kwargs):
            result = self.model(cache=past_key_values, **kwargs)
            return SimpleNamespace(
                logits=self.lm_head(result.last_hidden_state.float()),
                past_key_values=result.past_key_values,
            )

    torch.manual_seed(7)
    config = HYV4VLTextConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=3,
        num_attention_heads=2,
        vocab_size=64,
        max_position_embeddings=32,
        q_lora_rank=16,
        kv_lora_rank=8,
        qk_nope_head_dim=4,
        qk_rope_head_dim=4,
        head_dim=4,
        mrope_section=[1, 1, 0],
        v_head_dim=8,
        index_head_dim=8,
        index_n_heads=8,
        index_topk=2,
        indexer_types=["full", "full", "shared"],
        hc_mult=4,
        n_routed_experts=4,
        num_experts_per_tok=3,
        moe_intermediate_size=16,
        n_shared_experts=1,
        swiglu_limit=0.1,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000000.0,
            "mrope_section": [1, 1, 0],
        },
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    config._attn_implementation = "eager"
    model = Reference(config).eval()
    # Nontrivial parameters exercise selection-only bias, sinks and iHC gates.
    with torch.no_grad():
        for name, value in model.named_parameters():
            if any(
                part in name
                for part in (
                    ".fn",
                    ".base",
                    ".scale",
                    "hc_fn",
                    "hc_base",
                    "hc_scale",
                    ".sinks",
                )
            ):
                value.uniform_(-0.15, 0.15)
        for layer in model.model.layers[1:]:
            layer.mlp.gate.e_score_correction_bias.copy_(torch.tensor([0.3, -0.2, 0.1, 0.0]))
    return model


def _native_weights(reference, *, interleaved=False):
    sd = reference.state_dict()
    c = reference.config

    def neox(tensor, width):
        if interleaved:
            return tensor
        prefix, rope = tensor[..., :-width, :], tensor[..., -width:, :]
        rope = rope.reshape(*rope.shape[:-2], width // 2, 2, rope.shape[-1])
        rope = rope.transpose(-3, -2).reshape(*prefix.shape[:-2], width, prefix.shape[-1])
        return torch.cat((prefix, rope), dim=-2)

    weights = {
        "token_embd.weight": sd["model.embed_tokens.weight"],
        "output.weight": sd["lm_head.weight"],
        "output_norm.weight": sd["model.norm.weight"],
        "output_hc_fn.weight": sd["model.hc_head.hc_fn"],
        "output_hc_base.weight": sd["model.hc_head.hc_base"],
        "output_hc_scale.weight": sd["model.hc_head.hc_scale"],
    }
    for i in range(c.num_hidden_layers):
        prefix = f"model.layers.{i}."
        native = f"blk.{i}."
        mapping = {
            "attn_norm.weight": "input_layernorm.weight",
            "ffn_norm.weight": "post_attention_layernorm.weight",
            "attn_q_a.weight": "self_attn.q_a_proj.weight",
            "attn_q_a_norm.weight": "self_attn.q_a_layernorm.weight",
            "attn_kv_a_norm.weight": "self_attn.kv_a_layernorm.weight",
            "attn_gate.weight": "self_attn.gate_proj.weight",
            "attn_output.weight": "self_attn.o_proj.weight",
            "attn_sinks.weight": "self_attn.sinks",
        }
        for block in ("attn", "ffn"):
            for kind in ("fn", "base", "scale"):
                mapping[f"hc_{block}_{kind}.weight"] = f"{block}_hc.{kind}"
        if i == 0:
            for kind in ("gate", "up", "down"):
                mapping[f"ffn_{kind}.weight"] = f"mlp.{kind}_proj.weight"
        else:
            mapping["ffn_gate_inp.weight"] = "mlp.gate.weight"
            mapping["exp_probs_b.bias"] = "mlp.gate.e_score_correction_bias"
            for kind in ("gate", "up", "down"):
                mapping[f"ffn_{kind}_shexp.weight"] = f"mlp.shared_experts.{kind}_proj.weight"
            gate, up = sd[prefix + "mlp.experts.gate_up_proj"].chunk(2, dim=1)
            weights[native + "ffn_gate_exps.weight"] = gate
            weights[native + "ffn_up_exps.weight"] = up
            weights[native + "ffn_down_exps.weight"] = sd[prefix + "mlp.experts.down_proj"]
        for dest, src in mapping.items():
            weights[native + dest] = sd[prefix + src]
        query = sd[prefix + "self_attn.q_b_proj.weight"].reshape(
            c.num_attention_heads, c.qk_head_dim, c.q_lora_rank
        )
        weights[native + "attn_q_b.weight"] = neox(query, c.qk_rope_head_dim).reshape(
            -1, c.q_lora_rank
        )
        weights[native + "attn_kv_a_mqa.weight"] = neox(
            sd[prefix + "self_attn.kv_a_proj_with_mqa.weight"], c.qk_rope_head_dim
        )
        kv = sd[prefix + "self_attn.kv_b_proj.weight"].reshape(
            c.num_attention_heads, c.qk_nope_head_dim + c.v_head_dim, c.kv_lora_rank
        )
        weights[native + "attn_k_b.weight"] = kv[:, : c.qk_nope_head_dim].transpose(1, 2)
        weights[native + "attn_v_b.weight"] = kv[:, c.qk_nope_head_dim :]
        if c.indexer_types[i] == "full":
            base = prefix + "self_attn.indexer."
            weights[native + "indexer.attn_q_b.weight"] = neox(
                sd[base + "wq_b.weight"].reshape(
                    c.index_n_heads, c.index_head_dim, c.q_lora_rank
                ),
                c.qk_rope_head_dim,
            ).reshape(-1, c.q_lora_rank)
            # Key LayerNorm parameters must follow the same RoPE-row permutation.
            weights[native + "indexer.attn_k.weight"] = neox(
                sd[base + "wk.weight"], c.qk_rope_head_dim
            )
            for kind in ("weight", "bias"):
                weights[native + f"indexer.k_norm.{kind}"] = neox(
                    sd[base + f"k_norm.{kind}"].unsqueeze(-1), c.qk_rope_head_dim
                ).squeeze(-1)
            weights[native + "indexer.proj.weight"] = sd[base + "weights_proj.weight"]
    return weights


def _write(
    path, reference, *, quantized=False, interleaved=False, metadata_only_primary=False
):
    import gguf

    c = reference.config
    writer = gguf.GGUFWriter(
        str(path),
        "hy_v4",
        small_first_shard=metadata_only_primary,
        split_max_tensors=10_000 if metadata_only_primary else 0,
    )
    if not interleaved:
        writer.add_array("hy_v4.rope.dimension_sections", [1, 1, 0, 0])
    integers = {
        "block_count": c.num_hidden_layers,
        "context_length": c.max_position_embeddings,
        "embedding_length": c.hidden_size,
        "feed_forward_length": c.intermediate_size,
        "attention.head_count": c.num_attention_heads,
        "attention.head_count_kv": 1,
        "attention.q_lora_rank": c.q_lora_rank,
        "attention.kv_lora_rank": c.kv_lora_rank,
        "attention.key_length": c.kv_lora_rank + c.qk_rope_head_dim,
        "attention.value_length": c.kv_lora_rank,
        "attention.key_length_mla": c.qk_head_dim,
        "attention.value_length_mla": c.v_head_dim,
        "rope.dimension_count": c.qk_rope_head_dim,
        "vocab_size": c.vocab_size,
        "expert_count": c.n_routed_experts,
        "expert_used_count": c.num_experts_per_tok,
        "expert_feed_forward_length": c.moe_intermediate_size,
        "expert_shared_count": c.n_shared_experts,
        "leading_dense_block_count": 1,
        "attention.indexer.head_count": c.index_n_heads,
        "attention.indexer.key_length": c.index_head_dim,
        "attention.indexer.top_k": c.index_topk,
        "hyper_connection.count": c.hc_mult,
        "expert_gating_func": 2,
    }
    for key, value in integers.items():
        writer.add_uint32("hy_v4." + key, value)
    for key, value in {
        "attention.layer_norm_rms_epsilon": c.rms_norm_eps,
        "rope.freq_base": 10000000.0,
        "expert_weights_scale": c.routed_scaling_factor,
        "hyper_connection.epsilon": c.hc_eps,
        "hyper_connection.magnitude": c.hc_magnitude,
    }.items():
        writer.add_float32("hy_v4." + key, value)
    writer.add_bool("hy_v4.expert_weights_norm", True)
    writer.add_array("hy_v4.attention.indexer.types", [x == "full" for x in c.indexer_types])
    writer.add_array("hy_v4.swiglu_clamp_exp", [c.swiglu_limit] * c.num_hidden_layers)
    for name, value in _native_weights(reference, interleaved=interleaved).items():
        array = value.detach().contiguous().numpy()
        if quantized and array.ndim >= 2 and array.shape[-1] % 32 == 0:
            array = gguf.quantize(array, gguf.GGMLQuantizationType.Q8_0)
            writer.add_tensor(name, array, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
        else:
            writer.add_tensor(name, array)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


@requires_schemas
def test_metadata_only_primary_shard_remains_sealed(tmp_path):
    from onnx.reference import ReferenceEvaluator

    from mobius.integrations.gguf._reader import GGUFModel

    reference = _reference()
    _write(tmp_path / "split", reference, metadata_only_primary=True)
    shards = sorted(tmp_path.glob("split-*.gguf"))
    assert len(shards) == 2
    assert GGUFModel(shards[0]).num_tensors == 0
    hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in shards}
    with override_flags(experimental_opset29=True):
        package = build_from_gguf(shards[0], dtype="f32", execution_provider="onnx-standard")
    assert set(package.gguf_packed_sources) == set(hashes)
    package.save(tmp_path)
    restored = ModelPackage.load(tmp_path)
    restored.save(tmp_path)
    manifest = json.loads((tmp_path / "gguf-packed.json").read_text())
    assert {name: info["sha256"] for name, info in manifest["sources"].items()} == hashes
    model_path = tmp_path / manifest["models"][0]["file"]
    evaluator = ReferenceEvaluator(str(model_path))
    ids = np.array([[1, 2]], dtype=np.int64)
    feeds = {
        "input_ids": ids,
        "position_ids": np.array([[0, 1]], dtype=np.int64),
        "attention_mask": np.ones((1, 2), dtype=np.int64),
    }
    for i, indexer in enumerate(reference.config.indexer_types):
        feeds[f"past_key_values.{i}.key"] = np.zeros(
            (1, 1, 0, 8 + (8 if indexer == "full" else 0)), dtype=np.float32
        )
        feeds[f"past_key_values.{i}.value"] = np.zeros((1, 1, 0, 4), dtype=np.float32)
    with torch.no_grad():
        expected = reference(
            input_ids=torch.from_numpy(ids),
            position_ids=torch.from_numpy(feeds["position_ids"]),
            attention_mask=torch.from_numpy(feeds["attention_mask"]),
        ).logits.numpy()
    np.testing.assert_allclose(evaluator.run(None, feeds)[0], expected, atol=1e-5, rtol=1e-4)
    assert {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in shards
    } == hashes
    with shards[0].open("ab") as stream:
        stream.write(b"\x00")
    with pytest.raises(ValueError, match="changed"):
        ModelPackage.load(tmp_path)


def _bf16_reference_ops():
    """CPU BF16 kernels for NumPy gaps; never widen graph edges or saved I/O."""
    import ml_dtypes
    from onnx.reference.op_run import OpRun

    def tensor(array):
        if array.dtype == ml_dtypes.bfloat16:
            return torch.from_numpy(array.copy().view(np.uint16)).view(torch.bfloat16)
        return torch.from_numpy(array.copy())

    def array(value):
        if value.dtype == torch.bfloat16:
            return value.contiguous().view(torch.uint16).numpy().view(ml_dtypes.bfloat16)
        return value.numpy()

    class MatMul(OpRun):
        op_domain = ""

        def _run(self, a, b):
            return (array(torch.matmul(tensor(a), tensor(b))),)

    class Einsum(OpRun):
        op_domain = ""

        def _run(self, *values, equation=None):
            return (array(torch.einsum(equation, *(tensor(v) for v in values))),)

    class Swish(OpRun):
        op_domain = ""

        def _run(self, x, alpha=1.0):
            value = tensor(x)
            return (
                array((value.float() * torch.sigmoid(value.float() * alpha)).to(value.dtype)),
            )

    class Sigmoid(OpRun):
        op_domain = ""

        def _run(self, x):
            return (array(torch.sigmoid(tensor(x))),)

    class Gelu(OpRun):
        op_domain = ""

        def _run(self, x, approximate=None):
            return (
                array(torch.nn.functional.gelu(tensor(x), approximate=approximate or "none")),
            )

    class GroupedMatMul(OpRun):
        op_domain = ""

        def _run(self, a, b, indices, **kwargs):
            assert kwargs["transB"] == 1
            selected = tensor(b)[tensor(indices)]
            return (array(torch.einsum("td,tkod->tko", tensor(a), selected)),)

    return [MatMul, Einsum, Swish, Sigmoid, Gelu, GroupedMatMul]


@pytest.mark.parametrize("compute_dtype", ["f32", "bf16"])
@pytest.mark.parametrize("quantized", [False, True])
@pytest.mark.parametrize("left_padding", [False, True])
@pytest.mark.parametrize("interleaved", [False, True])
@requires_schemas
def test_prefill_cached_decode_and_original_bytes(
    tmp_path, quantized, left_padding, compute_dtype, interleaved
):
    from onnx.reference import ReferenceEvaluator

    reference = _reference()
    path = tmp_path / "source.gguf"
    _write(path, reference, quantized=quantized, interleaved=interleaved)
    if quantized:
        import gguf

        # Row permutations and native expert splits do not change Q8_0's
        # innermost 32-value blocks. Decode independently into the HF oracle.
        with torch.no_grad():
            for value in reference.parameters():
                if value.ndim >= 2 and value.shape[-1] % 32 == 0:
                    packed = gguf.quantize(
                        value.detach().contiguous().numpy(), gguf.GGMLQuantizationType.Q8_0
                    )
                    value.copy_(
                        torch.from_numpy(
                            gguf.dequantize(packed, gguf.GGMLQuantizationType.Q8_0)
                        )
                    )
    if compute_dtype == "bf16":
        oracle = type(reference)._from_config(reference.config, dtype=torch.bfloat16)
        oracle.load_state_dict(reference.state_dict())
        reference = oracle.eval()
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    chunks = (
        np.array([[0 if left_padding else 1, 3, 5], [2, 4, 6]]),
        np.array([[7], [8]]),
        np.array([[9, 10], [11, 12]]),
    )
    expected_logits = []
    expected_states = []

    def inputs(total, length):
        mask = np.ones((2, total + length), dtype=np.int64)
        if left_padding:
            mask[0, 0] = 0
        positions = np.tile(np.arange(total, total + length), (2, 1))
        positions += np.array([[3], [7]])
        return mask, positions

    cache = None
    total = 0
    for ids in chunks:
        mask, positions = inputs(total, ids.shape[1])
        with torch.no_grad():
            expected = reference(
                input_ids=torch.from_numpy(ids),
                attention_mask=torch.from_numpy(mask),
                position_ids=torch.from_numpy(positions),
                past_key_values=cache,
                use_cache=True,
            )
        cache = expected.past_key_values
        expected_logits.append(expected.logits.numpy())
        expected_states.append(
            [
                (
                    layer.keys.float().numpy().copy(),
                    layer.values.float().numpy().copy(),
                    layer.compressed_states.get("indexer", None),
                )
                for layer in cache.layers
            ]
        )
        total += ids.shape[1]
    if os.name == "nt":
        # Windows background scanners may update new-file NTFS ChangeTime.
        # Wait for the fixture to settle; production identity checks stay intact.
        from mobius.integrations.gguf._reader import GGUFModel

        probe = GGUFModel(path)
        _ = probe.metadata
        deadline = time.monotonic() + 20
        stable_since = time.monotonic()
        while time.monotonic() - stable_since < 3:
            time.sleep(0.1)
            if not probe.source_matches_path():
                probe = GGUFModel(path)
                stable_since = time.monotonic()
            if time.monotonic() > deadline:
                pytest.fail("Windows fixture metadata did not become quiescent")
    with override_flags(experimental_opset29=True):
        package = build_from_gguf(
            path, dtype=compute_dtype, execution_provider="onnx-standard"
        )
    directory = tmp_path
    package.save(directory)
    restored = ModelPackage.load(directory)
    manifest = json.loads((directory / "gguf-packed.json").read_text())
    model_path = directory / manifest["models"][0]["file"]
    onnx.checker.check_model(str(model_path), full_check=True)
    evaluator = ReferenceEvaluator(
        str(model_path), new_ops=_bf16_reference_ops() if compute_dtype == "bf16" else None
    )
    import ml_dtypes

    cache_dtype = ml_dtypes.bfloat16 if compute_dtype == "bf16" else np.float32
    state = {
        f"past_key_values.{i}.{kind}": np.zeros((2, 1, 0, width), cache_dtype)
        for i, indexer in enumerate(reference.config.indexer_types)
        for kind, width in (
            ("key", 8 + (8 if indexer == "full" else 0)),
            ("value", 4),
        )
    }
    total = 0
    for ids, expected, cache_reference in zip(
        chunks, expected_logits, expected_states, strict=True
    ):
        mask, positions = inputs(total, ids.shape[1])
        outputs = evaluator.run(
            None,
            {"input_ids": ids, "attention_mask": mask, "position_ids": positions, **state},
        )
        np.testing.assert_allclose(
            outputs[0], expected, atol=1e-2 if compute_dtype == "bf16" else 1e-5, rtol=1e-4
        )
        assert outputs[0].dtype == np.float32
        assert all(output.dtype == cache_dtype for output in outputs[1:])
        state = dict(zip(state, outputs[1:], strict=True))
        for i, (latent, rotated, indexed) in enumerate(cache_reference):
            key = state[f"past_key_values.{i}.key"].astype(np.float32)
            value = state[f"past_key_values.{i}.value"].astype(np.float32)
            tolerance = 1e-2 if compute_dtype == "bf16" else 1e-5
            np.testing.assert_allclose(key[..., :8], latent, atol=tolerance, rtol=1e-3)
            np.testing.assert_allclose(value, rotated, atol=tolerance, rtol=1e-3)
            if indexed is not None:
                for row in range(2):
                    valid = mask[row].astype(bool)
                    np.testing.assert_allclose(
                        key[row, 0, valid, 8:],
                        indexed[row, : valid.sum()].float().numpy(),
                        atol=tolerance,
                        rtol=1e-3,
                    )
        total += ids.shape[1]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before
    assert (
        restored["model"].metadata_props["mobius.hy4.scope"] == "text-only;no-vision;no-dfly2"
    )
    assert any(node.op_type == "GroupedMatMul" for node in package["model"].graph)
    if quantized:
        assert any(node.op_type == "DequantizePacked" for node in package["model"].graph)
    assert all(
        value.const_value is not None for value in package["model"].graph.initializers.values()
    )
    for value in restored["model"].graph.inputs:
        if value.name.startswith("past_key_values."):
            assert value.dtype.numpy() == cache_dtype
