# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Final AngelSlim Hy4 mmproj import: retain all original BF16/F32 ranges.

Verified header: AngelSlim/Hy4-GGUF@3ab6319e385d482075b5e9eb6e4bc1c3ffede8ec,
mmproj-HY4-VL-BF16.gguf (649 tensors, 2675613952 bytes). This is not a
claim of full-checkpoint inference qualification.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import onnx_ir as ir

from mobius.models.hy_v4_vision import Hy4VisionConfig, Hy4VisionModel


def hy4_vision_weight_name(name: str, architecture: str) -> str:
    """Rename only: kernels stay OIHW and position grid stays CLS-free."""
    if architecture != "clip":
        raise ValueError("Final Hy4 mmproj requires clip architecture")
    name = re.sub(r"^v\.blk\.(\d+)\.", r"layers.\1.", name)
    for source, target in (
        ("mm.pre_norm.weight", "pre_norm"),
        ("mm.0.", "proj_conv."),
        ("mm.2.", "proj_out."),
        ("v.image_newline", "image_newline"),
        ("v.patch_embd.", "patch_embd."),
        ("v.position_embd.weight", "position_embd"),
    ):
        if name.startswith(source):
            return target + name[len(source) :]
    return name


def hy4_vision_config(source, *, dtype=ir.DataType.FLOAT) -> Hy4VisionConfig:
    """Require the final mmproj discriminator; never alias preview/flash CLIP."""
    md = source.metadata
    if (
        source.architecture != "clip"
        or md.get("clip.projector_type") != "hy_v4_vl"
        or md.get("clip.has_vision_encoder") is not True
        or md.get("clip.use_gelu") is not True
    ):
        raise ValueError("Not a final Hy4 hy_v4_vl vision mmproj")

    def integer(key):
        value = md[f"clip.vision.{key}"]
        if type(value) is not int or value <= 0:
            raise ValueError(f"clip.vision.{key} must be a positive integer")
        return value

    h, heads = integer("embedding_length"), integer("attention.head_count")
    p, image = integer("patch_size"), integer("image_size")
    eps = md["clip.vision.attention.layer_norm_epsilon"]
    if (
        h % heads
        or image % p
        or isinstance(eps, bool)
        or not isinstance(eps, (int, float))
        or not math.isfinite(eps)
        or eps <= 0
    ):
        raise ValueError("Invalid final Hy4 vision head/position/norm geometry")
    return Hy4VisionConfig(
        model_type="hy_v4_vision",
        vocab_size=0,
        hidden_size=h,
        num_attention_heads=heads,
        num_key_value_heads=heads,
        head_dim=h // heads,
        intermediate_size=integer("feed_forward_length"),
        num_hidden_layers=integer("block_count"),
        patch_size=p,
        image_size=image,
        spatial_merge_size=integer("spatial_merge_size"),
        out_hidden_size=integer("projection_dim"),
        layer_norm_eps=float(eps),
        # The public final HF vision configuration fixes this merger RMS epsilon.
        rms_norm_eps=1e-5,
        temporal_patch_size=1,
        hidden_act="gelu",
        dtype=dtype,
    )


def build_hy4_vision_from_source(
    source,
    *,
    dtype=None,
    execution_provider="onnx-standard",
    source_path: Path,
    source_filename: str,
):
    """Validate the entire native closure, then bind unchanged external ranges."""
    from mobius._builder import build_from_module, resolve_dtype
    from mobius._flags import flags
    from mobius.integrations.gguf._packed import bind_packed_weights
    from mobius.tasks._hy_v4_vision import Hy4VisionTask

    compute = resolve_dtype(dtype) or ir.DataType.BFLOAT16
    if not flags.experimental_opset29:
        raise ValueError("Final Hy4 original-byte vision requires experimental opset 29")
    if compute not in (ir.DataType.FLOAT, ir.DataType.BFLOAT16):
        raise ValueError("Final Hy4 vision supports f32 or bf16 compute")
    if execution_provider != "onnx-standard" or not source.is_little_endian:
        raise ValueError("Final Hy4 mmproj requires little-endian and onnx-standard")
    config = hy4_vision_config(source, dtype=compute)
    module = Hy4VisionModel(config)
    expected = {}
    for name, param in module.named_parameters():
        assert param.shape is not None
        expected[name] = tuple(param.shape)
    actual = {}
    for name in source.tensor_names:
        target = hy4_vision_weight_name(name, source.architecture)
        if target in actual:
            raise ValueError(f"Final Hy4 mmproj name collision: {target}")
        actual[target] = tuple(source.get_tensor_shape(name))
        if source.tensor_storage_range(name)[2] not in {"F32", "BF16"}:
            raise ValueError(f"Final Hy4 mmproj unsupported original dtype: {name}")
    if actual != expected:
        missing, extra = (
            sorted(expected.keys() - actual.keys()),
            sorted(actual.keys() - expected.keys()),
        )
        wrong = sorted(k for k in actual.keys() & expected.keys() if actual[k] != expected[k])
        raise ValueError(
            f"Hy4 vision tensor closure mismatch: missing={missing[:5]}, extra={extra[:5]}, shapes={wrong[:5]}"
        )
    package = build_from_module(
        module, config, task=Hy4VisionTask(), execution_provider=execution_provider
    )
    bind_packed_weights(
        package,
        source,
        module,
        config,
        name_mapper=hy4_vision_weight_name,
        preprocess=lambda state: state,
    )
    package.gguf_architecture = "clip"
    package.gguf_execution_provider = execution_provider
    package.gguf_source_path = str(source_path.resolve())
    package.gguf_source_filename = source_filename
    if not source.source_matches_path():
        raise ValueError("Hy4 mmproj source changed during graph construction")
    identities = getattr(source, "source_identities", None)
    package.gguf_source_identity = (
        tuple(identities) if identities is not None else source.source_identity
    )
    return package
