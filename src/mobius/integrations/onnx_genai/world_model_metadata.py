# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Generic v1.27 omnimodal world-model `inference_metadata.yaml` builder.

Emits a model-agnostic `schema_version: v1.27` metadata document declaring:
- A unified component registry (`pipeline.workflow.components`) shared across
  every modality program with zero duplicate weight loading.
- Root `pipeline.workflow` for multimodal understanding / reasoning (`/v1/chat/completions`).
- `pipeline.additional_workflows` for modality-specialized generation programs
  (`generate_image`, `generate_video`, `generate_video_audio`, `generate_action`)
  so the runtime executes only the components needed for each request's inputs.
"""

from __future__ import annotations

import dataclasses
from typing import Any


@dataclasses.dataclass(frozen=True)
class WorldModelMetadataSpec:
    """Architecture-neutral description of an omnimodal world-model package."""

    vocab_size: int
    eos_token_ids: tuple[int, ...]
    bos_token_id: int | None = None
    reasoner_artifact: str = "decoder/model.onnx"
    context_prefill_artifact: str = "transformer/context_prefill.onnx"
    denoiser_artifact: str = "transformer/denoiser.onnx"
    vae_encoder_artifact: str | None = "vae/encoder.onnx"
    vae_decoder_artifact: str = "vae/decoder.onnx"
    audio_decoder_artifact: str | None = "sound_tokenizer/audio_decoder.onnx"
    num_hidden_layers: int = 36
    action_dim: int | None = 64
    audio_sample_rate_hz: int = 48000
    audio_channels: int = 2
    default_fps: float = 24.0
    default_num_frames: int = 189
    default_width: int = 1280
    default_height: int = 720
    default_steps: int = 35
    default_guidance_scale: float = 6.0
    tokenizer_artifact: str = "tokenizer.json"

    def __post_init__(self) -> None:
        for field_name in (
            "reasoner_artifact",
            "context_prefill_artifact",
            "denoiser_artifact",
            "vae_decoder_artifact",
            "tokenizer_artifact",
        ):
            val = getattr(self, field_name)
            if not isinstance(val, str) or not val.strip():
                raise ValueError(
                    f"WorldModelMetadataSpec.{field_name} must be a non-empty artifact path, got {val!r}"
                )
        if self.num_hidden_layers < 1:
            raise ValueError(
                f"WorldModelMetadataSpec.num_hidden_layers must be >= 1, got {self.num_hidden_layers}"
            )


def build_world_model_workflow_metadata(spec: WorldModelMetadataSpec) -> dict[str, Any]:
    """Build a schema v1.27 omnimodal world-model metadata dictionary.

    All model dimensions and artifact paths come from *spec*; no model family
    name is hardcoded.
    """
    components: dict[str, Any] = {
        "reasoner": {"implementation": {"kind": "onnx", "artifact": spec.reasoner_artifact}},
        "context_prefill": {
            "implementation": {"kind": "onnx", "artifact": spec.context_prefill_artifact}
        },
        "denoiser": {"implementation": {"kind": "onnx", "artifact": spec.denoiser_artifact}},
        "vae_decoder": {"implementation": {"kind": "onnx", "artifact": spec.vae_decoder_artifact}},
    }
    if spec.vae_encoder_artifact is not None:
        components["vae_encoder"] = {
            "implementation": {"kind": "onnx", "artifact": spec.vae_encoder_artifact}
        }
    if spec.audio_decoder_artifact is not None:
        components["audio_decoder"] = {
            "implementation": {"kind": "onnx", "artifact": spec.audio_decoder_artifact}
        }

    prompt_input = {
        "contract": {
            "dtype": "int64",
            "shape": ["batch", "sequence"],
            "batch_layout": {"kind": "request_aligned", "axis": 0},
        },
        "role": {"kind": "runtime", "version": "1.0", "role": "prompt_tokens"},
        "source": {"kind": "request"},
        "required": True,
    }
    neg_prompt_input = {
        "contract": {
            "dtype": "int64",
            "shape": ["batch", "sequence"],
            "batch_layout": {"kind": "request_aligned", "axis": 0},
        },
        "role": {"kind": "runtime", "version": "1.0", "role": "negative_prompt_tokens"},
        "source": {"kind": "request"},
        "required": False,
        "default": 0,
    }

    def _scalar_input(dtype: str, role: str, default: Any) -> dict[str, Any]:
        return {
            "contract": {"dtype": dtype, "shape": [1]},
            "role": {"kind": "runtime", "version": "1.0", "role": role},
            "source": {"kind": "request"},
            "required": False,
            "default": default,
        }

    def _optional_bytes_input(role: str, present_as: str) -> dict[str, Any]:
        return {
            "contract": {"dtype": "uint8", "shape": [f"{role}_bytes"]},
            "role": {"kind": "runtime", "version": "1.0", "role": role},
            "source": {"kind": "request"},
            "required": False,
            "present_as": present_as,
        }

    common_gen_inputs: dict[str, Any] = {
        "request.prompt_ids": prompt_input,
        "request.negative_prompt_ids": neg_prompt_input,
        "request.seed": _scalar_input("int64", "seed", 0),
        "request.steps": _scalar_input("int64", "max_iterations", spec.default_steps),
        "request.guidance_scale": _scalar_input(
            "float32", "guidance_scale", spec.default_guidance_scale
        ),
        "request.width": _scalar_input("int64", "width", spec.default_width),
        "request.height": _scalar_input("int64", "height", spec.default_height),
    }

    additional_workflows: dict[str, Any] = {
        "generate_image": {
            "manifest": {},
            "publication_mode": "commit_only",
            "components": {},
            "inputs": dict(common_gen_inputs),
            "outputs": {
                "image": {
                    "contract": {
                        "dtype": "float32",
                        "shape": ["batch", 3, "height", "width"],
                        "batch_layout": {"kind": "request_aligned", "axis": 0},
                    },
                    "role": "image",
                    "family": {"kind": "materialized"},
                    "value_range": "negative_one_to_one",
                    "stage": "pre_adapter",
                }
            },
            "steps": [
                {
                    "kind": "invoke",
                    "component": "context_prefill",
                    "inputs": {"input_ids": "request.prompt_ids"},
                    "outputs": {"und_kv": "image.und_kv"},
                },
                {
                    "kind": "invoke",
                    "component": "denoiser",
                    "inputs": {
                        "und_kv": "image.und_kv",
                        "steps": "request.steps",
                        "guidance_scale": "request.guidance_scale",
                        "seed": "request.seed",
                    },
                    "outputs": {"latent": "image.latent"},
                },
                {
                    "kind": "invoke",
                    "component": "vae_decoder",
                    "inputs": {"latent": "image.latent"},
                    "outputs": {"sample": "image.pixels"},
                },
                {"kind": "emit", "value": "image.pixels", "output": "image", "mode": "replace"},
            ],
        },
        "generate_video": {
            "manifest": {},
            "publication_mode": "commit_only",
            "components": {},
            "inputs": {
                **common_gen_inputs,
                "request.num_frames": _scalar_input("int64", "num_frames", spec.default_num_frames),
                "request.fps": _scalar_input("float32", "fps", spec.default_fps),
                "request.media": _optional_bytes_input("media", "has_image_ref"),
                "request.video_media": _optional_bytes_input("video_media", "has_video_ref"),
                "request.denoising_strength": _scalar_input("float32", "denoising_strength", 1.0),
            },
            "outputs": {
                "video": {
                    "contract": {
                        "dtype": "float32",
                        "shape": ["batch", 3, "frames", "height", "width"],
                        "batch_layout": {"kind": "request_aligned", "axis": 0},
                    },
                    "role": "video",
                    "family": {"kind": "materialized"},
                    "value_range": "negative_one_to_one",
                    "stage": "pre_adapter",
                }
            },
            "steps": [
                {
                    "kind": "invoke",
                    "component": "context_prefill",
                    "inputs": {"input_ids": "request.prompt_ids"},
                    "outputs": {"und_kv": "video.und_kv"},
                },
                {
                    "kind": "invoke",
                    "component": "denoiser",
                    "inputs": {
                        "und_kv": "video.und_kv",
                        "num_frames": "request.num_frames",
                        "fps": "request.fps",
                        "steps": "request.steps",
                        "guidance_scale": "request.guidance_scale",
                        "seed": "request.seed",
                    },
                    "outputs": {"latent": "video.latent"},
                },
                {
                    "kind": "invoke",
                    "component": "vae_decoder",
                    "inputs": {"latent": "video.latent"},
                    "outputs": {"sample": "video.pixels"},
                },
                {"kind": "emit", "value": "video.pixels", "output": "video", "mode": "replace"},
            ],
        },
    }

    if spec.audio_decoder_artifact is not None:
        additional_workflows["generate_video_audio"] = {
            "manifest": {},
            "publication_mode": "commit_only",
            "components": {},
            "inputs": {
                **common_gen_inputs,
                "request.num_frames": _scalar_input("int64", "num_frames", spec.default_num_frames),
                "request.fps": _scalar_input("float32", "fps", spec.default_fps),
                "request.enable_audio": _scalar_input("bool", "enable_audio", True),
                "request.media": _optional_bytes_input("media", "has_image_ref"),
                "request.video_media": _optional_bytes_input("video_media", "has_video_ref"),
            },
            "outputs": {
                "video": {
                    "contract": {
                        "dtype": "float32",
                        "shape": ["batch", 3, "frames", "height", "width"],
                        "batch_layout": {"kind": "request_aligned", "axis": 0},
                    },
                    "role": "video",
                    "family": {"kind": "materialized"},
                    "value_range": "negative_one_to_one",
                    "stage": "pre_adapter",
                },
                "audio": {
                    "contract": {
                        "dtype": "float32",
                        "shape": ["batch", spec.audio_channels, "samples"],
                        "batch_layout": {"kind": "request_aligned", "axis": 0},
                    },
                    "role": "audio",
                    "family": {"kind": "materialized"},
                    "stage": "pre_adapter",
                    "media": {
                        "container": "raw",
                        "encoding": "pcm_f32_le",
                        "sample_rate_hz": spec.audio_sample_rate_hz,
                        "channels": spec.audio_channels,
                    },
                },
            },
            "steps": [
                {
                    "kind": "invoke",
                    "component": "context_prefill",
                    "inputs": {"input_ids": "request.prompt_ids"},
                    "outputs": {"und_kv": "av.und_kv"},
                },
                {
                    "kind": "invoke",
                    "component": "denoiser",
                    "inputs": {
                        "und_kv": "av.und_kv",
                        "num_frames": "request.num_frames",
                        "fps": "request.fps",
                        "enable_audio": "request.enable_audio",
                        "steps": "request.steps",
                        "guidance_scale": "request.guidance_scale",
                        "seed": "request.seed",
                    },
                    "outputs": {"latent": "av.video_latent", "sound_latent": "av.sound_latent"},
                },
                {
                    "kind": "invoke",
                    "component": "vae_decoder",
                    "inputs": {"latent": "av.video_latent"},
                    "outputs": {"sample": "av.video_pixels"},
                },
                {
                    "kind": "invoke",
                    "component": "audio_decoder",
                    "inputs": {"latents": "av.sound_latent"},
                    "outputs": {"waveform": "av.audio_waveform"},
                },
                {"kind": "emit", "value": "av.video_pixels", "output": "video", "mode": "replace"},
                {"kind": "emit", "value": "av.audio_waveform", "output": "audio", "mode": "replace"},
            ],
        }

    if spec.action_dim is not None:
        additional_workflows["generate_action"] = {
            "manifest": {},
            "publication_mode": "commit_only",
            "components": {},
            "inputs": {
                **common_gen_inputs,
                "request.num_frames": _scalar_input("int64", "num_frames", 17),
                "request.fps": _scalar_input("float32", "fps", spec.default_fps),
                "request.action_domain_id": _scalar_input("int64", "action_domain_id", 0),
                "request.action_chunk_size": _scalar_input("int64", "action_chunk_size", 16),
                "request.action_input": {
                    "contract": {
                        "dtype": "float32",
                        "shape": ["batch", "action_steps", spec.action_dim],
                        "batch_layout": {"kind": "request_aligned", "axis": 0},
                    },
                    "role": {"kind": "runtime", "version": "1.0", "role": "action_input"},
                    "source": {"kind": "request"},
                    "required": False,
                    "present_as": "has_action_input",
                },
                "request.media": _optional_bytes_input("media", "has_image_ref"),
                "request.video_media": _optional_bytes_input("video_media", "has_video_ref"),
            },
            "outputs": {
                "actions": {
                    "contract": {
                        "dtype": "float32",
                        "shape": ["batch", "action_steps", spec.action_dim],
                        "batch_layout": {"kind": "request_aligned", "axis": 0},
                    },
                    "role": "action",
                    "family": {"kind": "materialized"},
                    "stage": "pre_adapter",
                },
                "video": {
                    "contract": {
                        "dtype": "float32",
                        "shape": ["batch", 3, "frames", "height", "width"],
                        "batch_layout": {"kind": "request_aligned", "axis": 0},
                    },
                    "role": "video",
                    "family": {"kind": "materialized"},
                    "value_range": "negative_one_to_one",
                    "stage": "pre_adapter",
                },
            },
            "steps": [
                {
                    "kind": "invoke",
                    "component": "context_prefill",
                    "inputs": {"input_ids": "request.prompt_ids"},
                    "outputs": {"und_kv": "act.und_kv"},
                },
                {
                    "kind": "invoke",
                    "component": "denoiser",
                    "inputs": {
                        "und_kv": "act.und_kv",
                        "action_domain_id": "request.action_domain_id",
                        "action_chunk_size": "request.action_chunk_size",
                        "steps": "request.steps",
                        "guidance_scale": "request.guidance_scale",
                        "seed": "request.seed",
                    },
                    "outputs": {"latent": "act.video_latent", "actions": "act.actions"},
                },
                {
                    "kind": "invoke",
                    "component": "vae_decoder",
                    "inputs": {"latent": "act.video_latent"},
                    "outputs": {"sample": "act.video_pixels"},
                },
                {"kind": "emit", "value": "act.actions", "output": "actions", "mode": "replace"},
                {"kind": "emit", "value": "act.video_pixels", "output": "video", "mode": "replace"},
            ],
        }

    special_tokens: dict[str, Any] = {"eos_token_id": list(spec.eos_token_ids)}
    if spec.bos_token_id is not None:
        special_tokens["bos_token_id"] = spec.bos_token_id

    return {
        "schema_version": "v1.27",
        "package": {
            "tokenizer": {
                "vocab_size": spec.vocab_size,
                "artifacts": [{"location": spec.tokenizer_artifact}],
                "special_tokens": special_tokens,
            }
        },
        "pipeline": {
            "workflow": {
                "manifest": {},
                "publication_mode": "commit_only",
                "inputs": {"request.prompt_ids": prompt_input},
                "outputs": {
                    "tokens": {
                        "contract": {
                            "dtype": "int64",
                            "shape": ["batch", "generated"],
                            "batch_layout": {"kind": "request_aligned", "axis": 0},
                        },
                        "role": "tokens",
                        "family": {"kind": "materialized"},
                        "stage": "pre_adapter",
                    }
                },
                "components": components,
                "steps": [
                    {
                        "kind": "invoke",
                        "component": "reasoner",
                        "inputs": {"input_ids": "request.prompt_ids"},
                        "outputs": {"tokens": "reasoner.tokens"},
                    },
                    {
                        "kind": "emit",
                        "value": "reasoner.tokens",
                        "output": "tokens",
                        "mode": "replace",
                    },
                ],
            },
            "additional_workflows": additional_workflows,
        },
    }


__all__ = [
    "WorldModelMetadataSpec",
    "build_world_model_workflow_metadata",
]
