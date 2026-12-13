# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

from __future__ import annotations

import numpy as np
import onnx
import onnx_ir as ir
import pytest
import torch
from onnx.reference import ReferenceEvaluator
from torch.nn import functional

from mobius import build_from_module
from mobius._flags import override_flags
from mobius.models.kimi_k31 import KimiK31CausalLMModel
from mobius.models.kimi_k31_test import _config, _weights
from mobius.tasks import KimiK31CausalLMTask


def _vision_config():
    return {
        "vt_hidden_size": 8,
        "qkv_hidden_size": 16,
        "vt_num_attention_heads": 2,
        "vt_num_hidden_layers": 2,
        "vt_intermediate_size": 12,
        "patch_size": 14,
        "init_pos_emb_height": 3,
        "init_pos_emb_width": 5,
        "init_pos_emb_time": 4,
        "pos_emb_type": "divided_fixed",
        "pos_emb_interpolation_mode": "bilinear",
        "merge_type": "sd2_tpool",
        "merge_kernel_size": [2, 2],
        "norm_type": "rmsnorm",
        "mlp_type": "mlp2",
        "activation_func": "gelu_pytorch_tanh",
        "attn_bias": False,
        "linear_bias": False,
        "patch_embed_proj_bias": False,
        "mm_projector_type": "patchmergerv2",
        "projector_hidden_act": "gelu",
        "mm_hidden_size": 8,
        "text_hidden_size": 32,
        "projector_ln_eps": 1e-5,
    }


def _reference(pixels, grid, weights, dtype):
    """Direct reduced equations of pinned MoonViT3d, including nonstandard QKV width."""
    t, h, w = grid
    width, heads, dim = 8, 2, 8
    root = "vision_tower."

    def weight(name):
        return weights[name].to(dtype)

    def linear(x, name):
        return functional.linear(x, weight(name + ".weight"))

    def rms(x, name, eps=None):
        return functional.rms_norm(x, (x.shape[-1],), weight(name + ".weight"), eps)

    x = functional.conv2d(
        pixels.to(dtype), weight(root + "patch_embed.proj.weight"), stride=14
    ).flatten(1)
    position = weight(root + "patch_embed.pos_emb.weight").permute(2, 0, 1)[None]
    position = functional.interpolate(
        position, size=(h, w), mode="bilinear", align_corners=False
    )
    position = position[0].permute(1, 2, 0).flatten(0, 1).repeat(t, 1)
    if t > 1:
        omega = 1.0 / (10000 ** (torch.arange(width // 2, dtype=torch.float32) / (width / 2)))
        angles = torch.arange(t, dtype=torch.float32)[:, None] * omega[None]
        temporal = torch.cat((angles.sin(), angles.cos()), -1).to(dtype)
        position = position + temporal.repeat_interleave(h * w, dim=0)
    x = x + position
    positions = torch.arange(h * w * t)
    freq = 1.0 / (10000 ** (torch.arange(0, dim, 4, dtype=torch.float32) / dim))
    angles = torch.stack(
        ((positions % w)[:, None] * freq, (positions // w % h)[:, None] * freq),
        dim=-1,
    ).flatten(1)
    rot = torch.polar(torch.ones_like(angles), angles)[:, None]
    for i in range(2):
        block = root + f"encoder.blocks.{i}."
        qkv = linear(rms(x, block + "norm0"), block + "wqkv").view(-1, 3, heads, dim)
        q, k, v = qkv.unbind(1)

        def rotate(value):
            z = torch.view_as_complex(value.float().reshape(-1, heads, dim // 2, 2))
            return torch.view_as_real(z * rot).flatten(-2).to(dtype)

        q, k = rotate(q).transpose(0, 1), rotate(k).transpose(0, 1)
        v = v.transpose(0, 1)
        attention = (
            functional.scaled_dot_product_attention(q, k, v)
            .transpose(0, 1)
            .reshape(-1, heads * dim)
        )
        x = x + linear(attention, block + "wo")
        x = x + linear(
            functional.gelu(
                linear(rms(x, block + "norm1"), block + "mlp.fc0"), approximate="tanh"
            ),
            block + "mlp.fc1",
        )
    x = rms(x, root + "encoder.final_layernorm")
    x = x.view(t, h // 2, 2, w // 2, 2, width).permute(0, 1, 3, 2, 4, 5)
    x = x.mean(0).reshape(-1, 4 * width)
    x = linear(functional.gelu(linear(x, "mm_projector.proj.0")), "mm_projector.proj.2")
    return rms(x, "mm_projector.post_norm", 1e-5)


@pytest.mark.parametrize("dtype", [ir.DataType.FLOAT, ir.DataType.BFLOAT16])
@pytest.mark.opset29
@pytest.mark.skipif(
    not all(onnx.defs.has(name, 29) for name in ("GroupedMatMul", "LinearAttention")),
    reason="Integrated K3.1 decoder requires GroupedMatMul/LinearAttention-29 schemas.",
)
def test_vision_position_rope_tpool_projector_and_global_insertion(dtype):
    import ml_dtypes

    config = _config(dtype=dtype, vision_config_fields=_vision_config())
    with override_flags(experimental_opset29=True):
        package = build_from_module(
            KimiK31CausalLMModel(config),
            config=config,
            task=KimiK31CausalLMTask(),
            execution_provider="onnx-standard",
        )
    assert set(package) == {"decoder", "vision_encoder", "embedding"}
    vision = package["vision_encoder"]
    weights = _weights(vision)
    _weights(package["decoder"])
    embedding_weights = _weights(package["embedding"])
    runtime = ReferenceEvaluator(ir.serde.serialize_model(vision))
    np_dtype = ml_dtypes.bfloat16 if dtype == ir.DataType.BFLOAT16 else np.float32
    torch_dtype = torch.bfloat16 if dtype == ir.DataType.BFLOAT16 else torch.float32
    rng = np.random.default_rng(42)
    features = []
    for grid in ([1, 4, 4], [2, 4, 2]):
        pixels = rng.uniform(-1, 1, (np.prod(grid), 3, 14, 14)).astype(np.float32)
        output = runtime.run(
            None, {"pixel_values": pixels, "grid_thw": np.array(grid, np.int64)}
        )[0]
        expected = (
            _reference(torch.from_numpy(pixels), grid, weights, torch_dtype).float().numpy()
        )
        np.testing.assert_allclose(
            output.astype(np.float32),
            expected,
            atol=0.035 if dtype == ir.DataType.BFLOAT16 else 1e-5,
            rtol=0.035 if dtype == ir.DataType.BFLOAT16 else 1e-4,
        )
        features.append(output)
    # Distinguishable media from two rows must not reuse row zero's features.
    placeholder = config.media_placeholder_token_id
    ids = np.array(
        [
            [1, placeholder, placeholder, placeholder, placeholder, 2],
            [3, placeholder, placeholder, 4, 5, 6],
        ],
        dtype=np.int64,
    )
    embedding = ReferenceEvaluator(ir.serde.serialize_model(package["embedding"]))
    combined = np.concatenate(features)
    actual = embedding.run(None, {"input_ids": ids, "image_features": combined})[0]
    np.testing.assert_array_equal(actual[0, 1:5], features[0])
    np.testing.assert_array_equal(actual[1, 1:3], features[1])
    empty_ids = np.array([[1], [3]], np.int64)
    empty = embedding.run(
        None, {"input_ids": empty_ids, "image_features": np.empty((0, 32), np_dtype)}
    )[0]
    np.testing.assert_array_equal(
        empty.astype(np.float32),
        embedding_weights["model.embed_tokens.weight"].float().numpy()[empty_ids],
    )
