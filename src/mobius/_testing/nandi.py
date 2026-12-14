# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Pinned Nandi masked-LM goldens: numeric L4 and masked-token/padding semantic L5."""

from __future__ import annotations

import json
import os
from contextlib import contextmanager
from importlib.metadata import distribution
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from mobius import ModelPackage, build
from mobius._testing.golden import golden_path_for_case
from mobius._testing.ort_inference import OnnxModelSession


@contextmanager
def nandi_session(package, device: str):
    """Require actual CUDA placement of compute nodes when claiming GPU parity."""
    cuda = device == "cuda"
    if cuda:
        import onnxruntime as ort

        assert torch.cuda.is_available(), "CUDA qualification requires a real CUDA device."
        assert "CUDAExecutionProvider" in ort.get_available_providers()
    with TemporaryDirectory() as directory:
        session = OnnxModelSession(
            package["model"],
            device=device,
            intra_op_num_threads=2,
            enable_profiling=cuda,
            profile_file_prefix=str(Path(directory) / "ort"),
            providers=[("CUDAExecutionProvider", {"use_tf32": "0"})] if cuda else (),
        )
        try:
            yield session
            if cuda:
                profile = Path(session._session.end_profiling())
                events = json.loads(profile.read_text(encoding="utf-8"))
                compute = [
                    event["args"]
                    for event in events
                    if event.get("cat") == "Node"
                    and event.get("args", {}).get("op_name")
                    in {
                        "MatMul",
                        "FusedMatMul",
                        "Attention",
                        "GroupQueryAttention",
                        "RotaryEmbedding",
                        "Softmax",
                        "RMSNormalization",
                    }
                    and "provider" in event.get("args", {})
                ]
                assert compute, (
                    "CUDA qualification produced no compute-node placement evidence."
                )
                assert all(node["provider"] == "CUDAExecutionProvider" for node in compute), (
                    f"Nandi compute fell back from CUDA: {compute}"
                )
        finally:
            session.close()


def generate_nandi_golden(case, json_path: Path, device: str) -> None:
    """Invoke only the independent upstream masked LM, never the Mobius graph."""
    import transformers
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    if device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(
        case.model_id, revision=case.revision, trust_remote_code=case.trust_remote_code
    )
    prompts = [text.replace("[MASK]", tokenizer.mask_token) for text in case.prompts]
    encoded = tokenizer(prompts, padding=True, return_tensors="pt")
    model = (
        AutoModelForMaskedLM.from_pretrained(
            case.model_id,
            revision=case.revision,
            trust_remote_code=case.trust_remote_code,
            dtype=getattr(torch, case.dtype),
            attn_implementation="eager",
        )
        .to(device)
        .eval()
    )
    with torch.inference_mode():
        logits = (
            model(
                input_ids=encoded["input_ids"].to(device),
                attention_mask=encoded["attention_mask"].to(device),
            )
            .logits.float()
            .cpu()
            .numpy()
        )
    ids = encoded["input_ids"].numpy()
    mask_positions = np.argwhere(ids == tokenizer.mask_token_id)
    if len(mask_positions) != len(prompts):
        raise ValueError("Nandi golden prompts must each contain exactly one [MASK].")
    selected = logits[mask_positions[:, 0], mask_positions[:, 1]]
    top_ids = np.argsort(-selected, axis=-1)[:, :20]
    top_logits = np.take_along_axis(selected, top_ids, axis=-1)
    data = {
        "model_id": case.model_id,
        "revision": case.revision,
        "dtype": case.dtype,
        "reference": {
            "class": type(model).__name__,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "transformers_commit": json.loads(
                distribution("transformers").read_text("direct_url.json") or "{}"
            )
            .get("vcs_info", {})
            .get("commit_id"),
            "device": device,
            "attention": "eager",
            "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        },
        "input_ids": ids.tolist(),
        "attention_mask": encoded["attention_mask"].tolist(),
        "mask_positions": mask_positions.tolist(),
        "logits_shape": list(logits.shape),
        "top20_ids": top_ids.tolist(),
        "top20_logits": top_logits.tolist(),
        "masked_logits_mean": selected.mean(-1).tolist(),
        "masked_logits_norm": np.linalg.norm(selected, axis=-1).tolist(),
        "predicted_tokens": tokenizer.convert_ids_to_tokens(top_ids[:, 0].tolist()),
    }
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    # L5 is masked-token reconstruction, not autoregressive token generation.
    semantic = json_path.with_name(json_path.stem + "_generation.json")
    semantic.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def run_nandi_golden(case, tmp_path: Path, *, level: str) -> None:
    """Replay the saved public package and assert numeric or semantic MLM output."""
    path = golden_path_for_case(case)
    if level == "L5":
        path = path.with_name(path.stem + "_generation.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["revision"] == case.revision
    assert data["dtype"] == case.dtype
    dtype = {"float32": "f32", "float16": "f16", "bfloat16": "bf16"}[case.dtype]
    package = build(
        case.model_id,
        revision=case.revision,
        trust_remote_code=case.trust_remote_code,
        dtype=dtype,
        load_weights=True,
        execution_provider=os.environ.get("MOBIUS_TEST_BUILD_EP", "default"),
    )
    package.save(tmp_path / "package")
    package = ModelPackage.load(tmp_path / "package")
    ids = np.asarray(data["input_ids"], dtype=np.int64)
    mask = np.asarray(data["attention_mask"], dtype=np.int64)
    assert (mask == 0).any(), "Nandi semantic goldens must exercise actual padding."
    device = os.environ.get("MOBIUS_TEST_DEVICE", "cpu")
    with nandi_session(package, device) as session:
        logits = session.run({"input_ids": ids, "attention_mask": mask})["logits"]
        logits = logits.astype(np.float32)
        assert list(logits.shape) == data["logits_shape"]
        positions = np.asarray(data["mask_positions"])
        selected = logits[positions[:, 0], positions[:, 1]]
        tolerance = 1e-4 if case.dtype == "float32" else 1e-2
        if level == "L4":
            top_ids = np.asarray(data["top20_ids"])
            np.testing.assert_allclose(
                np.take_along_axis(selected, top_ids, axis=-1),
                data["top20_logits"],
                atol=tolerance,
                rtol=tolerance,
            )
            np.testing.assert_allclose(
                np.linalg.norm(selected, axis=-1),
                data["masked_logits_norm"],
                atol=tolerance,
                rtol=tolerance,
            )
            np.testing.assert_allclose(
                selected.mean(-1),
                data["masked_logits_mean"],
                atol=tolerance,
                rtol=tolerance,
            )
        else:
            expected = np.asarray(data["top20_ids"])[:, 0]
            assert selected.shape[0] == len(expected)
            np.testing.assert_array_equal(selected.argmax(-1), expected)
            changed = ids.copy()
            changed[mask == 0] = 17
            altered = session.run({"input_ids": changed, "attention_mask": mask})["logits"]
            np.testing.assert_allclose(
                logits[mask.astype(bool)],
                altered.astype(np.float32)[mask.astype(bool)],
                atol=tolerance,
                rtol=tolerance,
            )
