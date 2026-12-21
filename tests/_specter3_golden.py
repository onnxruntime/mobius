# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Full-checkpoint numeric and semantic replay for SPECTER3-small."""

from __future__ import annotations

import json
import os

import numpy as np
import onnx_ir as ir
import onnxruntime as ort
import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open

from mobius import ModelPackage, build
from mobius._testing.golden import golden_path_for_case
from mobius._testing.ort_inference import OnnxModelSession


def _validate_provenance(case, golden) -> None:
    assert golden["model_id"] == case.model_id
    assert golden["revision"] == case.revision
    assert golden["dtype"] == case.dtype
    assert golden["prompts"] == case.prompts
    assert golden["reference"]["transformers_commit"] == (
        "640a08a597034221ca1c4fc0c129cf0118179225"
    )
    assert golden["reference"]["sentence_transformers"] == "6.3.0"


def _assert_cuda_placement(session, profile_path) -> None:
    assert session.providers[0] == "CUDAExecutionProvider"
    events = json.loads(profile_path.read_text(encoding="utf-8"))
    numerical = []
    for event in events:
        args = event.get("args", {})
        if event.get("cat") != "Node" or not args.get("provider"):
            continue
        outputs = args.get("output_type_shape", [])
        floating = any("float" in dtype for output in outputs for dtype in output)
        if args.get("op_name") in {"MatMul", "Attention", "GroupQueryAttention"} or floating:
            if not args.get("op_name", "").startswith("Memcpy"):
                numerical.append(args)
    assert numerical, "ORT profile contains no numerical backbone placement evidence"
    assert all(args["provider"] == "CUDAExecutionProvider" for args in numerical), (
        f"Numerical computation fell back to CPU: {numerical}"
    )


def run_specter3_golden(case, tmp_path, *, semantic: bool) -> None:
    device = os.environ.get("MOBIUS_TEST_DEVICE", "cpu")
    if device == "cuda" and (
        not torch.cuda.is_available()
        or "CUDAExecutionProvider" not in ort.get_available_providers()
    ):
        raise RuntimeError(
            "SPECTER3 CUDA replay requires an available NVIDIA GPU, CUDA PyTorch, "
            "and ONNX Runtime CUDAExecutionProvider; no CPU fallback is permitted."
        )
    path = golden_path_for_case(case)
    golden = json.loads(path.read_text(encoding="utf-8"))
    _validate_provenance(case, golden)
    package = build(
        case.model_id,
        revision=case.revision,
        dtype=case.dtype,
        execution_provider=os.environ.get("MOBIUS_TEST_BUILD_EP", "default"),
    )
    expected_dtype = ir.DataType.BFLOAT16 if case.dtype == "bfloat16" else ir.DataType.FLOAT
    graph = package["model"].graph
    assert graph.outputs[0].dtype == expected_dtype
    weights = [value for name, value in graph.initializers.items() if name.endswith(".weight")]
    with safe_open(
        hf_hub_download(case.model_id, "model.safetensors", revision=case.revision),
        framework="pt",
    ) as source:
        names = source.keys()
        assert len(names) == 236
        assert {source.get_slice(name).get_dtype() for name in names} == {"BF16"}
    assert weights
    assert all(value.dtype == expected_dtype for value in weights)
    projections = [node for node in graph if node.op_type == "MatMul"]
    assert len(projections) == 126
    assert all(
        node.inputs[0].dtype == node.inputs[1].dtype == node.outputs[0].dtype == expected_dtype
        for node in projections
    )
    package.save(tmp_path)
    restored = ModelPackage.load(tmp_path)
    session = OnnxModelSession(
        restored["model"],
        device=device,
        enable_profiling=device == "cuda",
        profile_file_prefix=str(tmp_path / "ort-profile"),
    )
    feeds = {
        name: np.asarray(value, dtype=np.int64) for name, value in golden["inputs"].items()
    }
    assert np.any(feeds["attention_mask"] == 0), "Fixture must actually exercise padding"
    actual = session.run(feeds)["sentence_embedding"]
    expected = np.asarray(golden["embeddings"], dtype=np.float32)
    assert actual.shape == expected.shape == (len(case.prompts), 640)
    tolerance = 1e-2 if case.dtype == "bfloat16" else 1e-4
    np.testing.assert_allclose(
        actual.astype(np.float32), expected, atol=tolerance, rtol=tolerance
    )
    if not semantic:
        for row in range(len(case.prompts)):
            valid = feeds["attention_mask"][row].astype(bool)
            single = {name: value[row : row + 1, valid] for name, value in feeds.items()}
            output = session.run(single)["sentence_embedding"]
            np.testing.assert_allclose(
                output.astype(np.float32),
                np.asarray(golden["singleton_embeddings"][row : row + 1]),
                atol=tolerance,
                rtol=tolerance,
            )
    else:
        path = path.with_name(path.stem + "_generation.json")
        golden = json.loads(path.read_text(encoding="utf-8"))
        _validate_provenance(case, golden)
        values = torch.from_numpy(actual.astype(np.float32))
        if case.dtype == "bfloat16":
            values = values.bfloat16()
        for dim in (640, 512, 256):
            vectors = torch.nn.functional.normalize(values[:, :dim], dim=-1)
            scores = (vectors @ vectors.T).float().numpy()
            expected = np.asarray(golden["similarities"][str(dim)])
            np.testing.assert_allclose(scores, expected, atol=tolerance, rtol=tolerance)
            ranking = np.argsort(-scores[0, 1:]).tolist()
            assert ranking == golden["rankings"][str(dim)] == [0, 1]
    if device == "cuda":
        from pathlib import Path

        profile = Path(session._session.end_profiling())
        _assert_cuda_placement(session, profile)
