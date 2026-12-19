# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Independent pinned NandiBERT synthetic and full-checkpoint parity."""

from __future__ import annotations

import os

import numpy as np
import onnx_ir as ir
import pytest
import torch
from transformers import AutoConfig, AutoModelForMaskedLM, AutoTokenizer
from transformers.dynamic_module_utils import get_class_from_dynamic_module

from mobius import ModelPackage, build, build_from_module
from mobius._testing.nandi import nandi_session
from mobius.models.nandi import NandiForMaskedLM
from mobius.models.nandi_test import tiny_nandi_config

MODEL_ID = "FrontiersMind/NandiBERT-150M"
REVISION = "d5b5f366e3fd12279613bb5333b0ba37699743a3"


def _session(package):
    device = os.environ.get("MOBIUS_TEST_DEVICE", "cpu")
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    return nandi_session(package, device)


@pytest.mark.integration
@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {"layer_sharing": True, "layer_sharing_repeats": 2},
        {"factorized_embedding": False, "qk_norm": False, "mlm_head_decoder_bias": True},
        {"mlm_head": "tied_factorized", "tie_word_embeddings": True},
    ],
)
def test_nandi_synthetic_parity(overrides):
    torch.manual_seed(42)
    config = tiny_nandi_config(**overrides)
    hf_config = AutoConfig.from_pretrained(MODEL_ID, revision=REVISION, trust_remote_code=True)
    for name in (
        "vocab_size",
        "hidden_size",
        "intermediate_size",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "num_hidden_layers",
        "embedding_rank",
        "max_position_embeddings",
        "factorized_embedding",
        "qk_norm",
        "layer_sharing",
        "layer_sharing_repeats",
        "mlm_head",
        "mlm_head_decoder_bias",
        "tie_word_embeddings",
    ):
        setattr(hf_config, name, getattr(config, name))
    hf_config._attn_implementation = "eager"
    reference_class = get_class_from_dynamic_module(
        "modeling_nandi_encoder.NandiForMaskedLM", MODEL_ID, revision=REVISION
    )
    reference = reference_class(hf_config).float().eval()
    module = NandiForMaskedLM(config)
    package = build_from_module(module, config, task="fill-mask")
    package.apply_weights(module.preprocess_weights(reference.state_dict()))
    ids = np.array([[0, 7, 4, 9, 3], [0, 11, 12, 4, 13]], dtype=np.int64)
    mask = np.array([[1, 1, 1, 1, 0], [1, 1, 1, 1, 1]], dtype=np.int64)
    with torch.inference_mode():
        expected = reference(
            input_ids=torch.from_numpy(ids), attention_mask=torch.from_numpy(mask)
        ).logits.numpy()
    with _session(package) as session:
        actual = session.run({"input_ids": ids, "attention_mask": mask})["logits"]
    np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=1e-4)


@pytest.mark.integration
@pytest.mark.parametrize("dtype", ["f32", "bf16"])
def test_nandi_full_checkpoint_parity_and_mask_semantics(dtype, tmp_path):
    """Full logits plus masked-token ranking, padded batch and persisted public build."""
    torch_dtype = torch.float32 if dtype == "f32" else torch.bfloat16
    device = os.environ.get("MOBIUS_TEST_DEVICE", "cpu")
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID, revision=REVISION, trust_remote_code=True
    )
    reference = (
        AutoModelForMaskedLM.from_pretrained(
            MODEL_ID,
            revision=REVISION,
            trust_remote_code=True,
            dtype=torch_dtype,
            attn_implementation="eager",
        )
        .to(device)
        .eval()
    )
    prompts = [
        "Paris is the <|mask|> of France.",
        "The capital of India is <|mask|>.",
        "The cat sat on the <|mask|> near the window.",
    ]
    # Use the checkpoint's actual mask spelling, not a guessed vocabulary token.
    prompts = [text.replace("<|mask|>", tokenizer.mask_token) for text in prompts]
    encoded = tokenizer(prompts, padding=True, return_tensors="pt")
    ids, mask = encoded["input_ids"], encoded["attention_mask"]
    assert (mask == 0).any()
    assert (ids == tokenizer.mask_token_id).sum() == len(prompts)
    with torch.inference_mode():
        expected = (
            reference(input_ids=ids.to(device), attention_mask=mask.to(device))
            .logits.float()
            .cpu()
            .numpy()
        )
    del reference
    package = build(
        MODEL_ID,
        revision=REVISION,
        trust_remote_code=True,
        dtype=dtype,
        load_weights=True,
    )
    package.save(tmp_path / "package")
    reloaded = ModelPackage.load(tmp_path / "package")
    assert set(reloaded) == {"model"}
    with _session(reloaded) as session:
        actual = session.run({"input_ids": ids.numpy(), "attention_mask": mask.numpy()})[
            "logits"
        ].astype(np.float32)
        changed_ids = ids.numpy().copy()
        changed_ids[mask.numpy() == 0] = 17
        changed = session.run({"input_ids": changed_ids, "attention_mask": mask.numpy()})[
            "logits"
        ].astype(np.float32)
    tolerance = 1e-4 if dtype == "f32" else 1e-2
    np.testing.assert_allclose(actual, expected, atol=tolerance, rtol=tolerance)
    valid = mask.numpy().astype(bool)
    np.testing.assert_allclose(actual[valid], changed[valid], atol=tolerance, rtol=tolerance)
    masked = ids.numpy() == tokenizer.mask_token_id
    np.testing.assert_array_equal(actual[masked].argmax(-1), expected[masked].argmax(-1))
    assert reloaded["model"].graph.outputs[0].dtype == (
        ir.DataType.FLOAT if dtype == "f32" else ir.DataType.BFLOAT16
    )
