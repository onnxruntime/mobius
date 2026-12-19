# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""CPU precision probes; BF16 export is distinct from CPU kernel availability."""

from __future__ import annotations

import inspect
from pathlib import Path

import onnx_ir as ir
import pytest
import torch

from mobius import ModelPackage, build
from mobius._testing.golden import load_test_case
from mobius._testing.nemotron_sigma_golden import assert_golden
from mobius._testing.nemotron_sigma_reference import MODEL_ID, REVISION, load_reference


@pytest.mark.integration
@pytest.mark.integration_slow
def test_sigma_full_checkpoint_float32_cpu_generation():
    """CPU generation regression against exact independent CUDA noise replay."""
    root = Path(__file__).parents[2]
    case = load_test_case(root / "testdata" / "cases" / "causal-lm" / "nemotron-sigma.yaml")
    package = build(
        MODEL_ID,
        revision=REVISION,
        trust_remote_code=True,
        dtype="f32",
        load_weights=True,
    )
    assert_golden(
        package,
        root / "testdata" / "golden" / "causal-lm" / "nemotron-sigma.json",
        case=case,
        level="L5",
        provider="CPUExecutionProvider",
    )


@pytest.mark.integration
@pytest.mark.integration_slow
def test_sigma_full_checkpoint_bf16_cpu_export(tmp_path):
    """Bind the complete BF16 checkpoint through the public builder and reload."""
    package = build(
        MODEL_ID,
        revision=REVISION,
        trust_remote_code=True,
        dtype="bf16",
        load_weights=True,
    )
    package.save(str(tmp_path))
    restored = ModelPackage.load(str(tmp_path))
    model = restored["model"]
    assert (
        model.graph.initializers["encoder.embed_tokens.weight"].dtype == ir.DataType.BFLOAT16
    )
    assert any(node.op_type == "Attention" for node in model.graph)
    assert all(
        node.inputs[0].dtype == ir.DataType.BFLOAT16
        for node in model.graph
        if node.op_type == "Attention"
    )


@pytest.mark.integration
@pytest.mark.integration_slow
def test_sigma_full_checkpoint_bf16_cpu_reference():
    """Exercise unchanged upstream BF16 decoder and FP32 diffusion boundaries."""
    model, tokenizer = load_reference(device="cpu", dtype=torch.bfloat16)
    assert model.encoder.embed_tokens.weight.dtype == torch.bfloat16
    ids = tokenizer("Here is my poem:", return_tensors="pt")["input_ids"]
    upstream = inspect.getmodule(model)
    cache = upstream.KVCache(model.config.num_hidden_layers)
    valid = torch.ones_like(ids, dtype=torch.bool)
    positions = torch.arange(ids.shape[1])[None, :]
    with torch.no_grad():
        hidden = model._encode_clean(ids, 0, positions, valid, cache)
        logits = model.ar_head(hidden)
        assert logits.dtype == torch.bfloat16
        assert logits.isfinite().all() and logits.float().std() > 0
        z = torch.randn(1, 2, model.config.embed_dim, dtype=torch.float64)
        outputs = model._denoise_block(
            z,
            torch.tensor(2.0, dtype=torch.float64),
            cache,
            valid,
            ids.shape[1] + torch.arange(2)[None, :],
            model.replaid_embedding_matrix(),
            torch.zeros_like(z, dtype=torch.float32),
            1.0,
        )
        assert outputs[0].dtype == torch.float32
        assert outputs[0].isfinite().all() and outputs[0].std() > 0
        assert outputs[1].isfinite().all()
        torch.manual_seed(20261116)
        speculative, stats = model.generate_speculative(
            ids, max_new_tokens=65, return_stats=True
        )
        assert speculative.shape == (1, ids.shape[1] + 65)
        assert stats["committed"] == 65
        torch.manual_seed(20261117)
        diffusion, nfe = model.generate(
            ids,
            max_new_tokens=65,
            time_schedule="log_snr",
            score_temp=1.0,
            guidance_scale=1.0,
        )
        assert diffusion.shape == (1, ids.shape[1] + 65)
        assert nfe == 9
