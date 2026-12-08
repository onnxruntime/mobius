# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Split export persistence and direct CPU state handoff."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnx_ir as ir
import onnxruntime as ort
import pytest
import torch

from mobius import ModelPackage, build_from_module
from mobius._configs import QuantizationConfig
from mobius._registry import registry
from mobius._split_package import WEIGHTS_FILENAME, split_paths
from mobius._testing import make_config
from mobius.tasks import CausalLMTask


def _package(model_type="llama", *, split=True, quantization=None, **kwargs):
    config = make_config(
        model_type=model_type,
        hidden_size=32,
        intermediate_size=48,
        head_dim=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=2,
        tie_word_embeddings=True,
        rope_type="default",
        num_local_experts=3 if model_type.endswith("_moe") else None,
        num_experts_per_tok=2 if model_type.endswith("_moe") else None,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32 if model_type == "qwen2_moe" else None,
        quantization=quantization,
    )
    package = build_from_module(
        registry.get(model_type)(config), config, split_prefill_decode=split, **kwargs
    )
    generator = torch.Generator().manual_seed(129)
    state = {}
    unbound = {
        name: value
        for model in package.values()
        for name, value in model.graph.initializers.items()
        if value.const_value is None
    }
    for name, value in sorted(unbound.items()):
        shape = tuple(value.shape)
        if value.dtype == ir.DataType.UINT8:
            state[name] = torch.randint(256, shape, dtype=torch.uint8, generator=generator)
        elif "scales" in name:
            state[name] = torch.rand(shape, generator=generator) * 0.025 + 0.005
        else:
            state[name] = torch.randn(shape, generator=generator) * 0.1
    assert package.apply_weights(state) == state.keys()
    return package


def _session(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    return ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])


def _run(session, inputs):
    names = [output.name for output in session.get_outputs()]
    return dict(zip(names, session.run(names, inputs), strict=True))


def _past(outputs):
    return {
        f"past_key_values.{name.removeprefix('present.')}": value
        for name, value in outputs.items()
        if name.startswith("present.")
    }


@pytest.mark.parametrize("model_type", ["llama", "qwen2", "qwen3", "qwen2_moe", "qwen3_moe"])
def test_direct_cpu_split_state_handoff(tmp_path, model_type):
    quantization = (
        QuantizationConfig(bits=4, group_size=16, quant_method="olive", sym=True)
        if model_type.endswith("_moe")
        else None
    )
    if quantization is not None:
        from onnxruntime.capi import _pybind_state  # pylint: disable=no-name-in-module

        if not any(
            kernel.op_name == "QMoE" and kernel.provider == "CPUExecutionProvider"
            for kernel in _pybind_state.get_all_opkernel_def()
        ):
            pytest.skip("ORT CPU QMoE kernel is required")
    split = _package(model_type, quantization=quantization)
    original = _package(model_type, split=False, quantization=quantization)
    if quantization is not None:
        assert all(
            sum(n.op_type == "QMoE" for n in m.graph) == original.config.num_hidden_layers
            for m in split.values()
        )
    combined_dir = tmp_path / "combined"
    split_dir = tmp_path / "split"
    original.save(str(combined_dir), progress_bar=False)
    split.save(str(split_dir), progress_bar=False)
    assert {p.name for p in combined_dir.iterdir()} == {"model.onnx", WEIGHTS_FILENAME}
    assert list(ModelPackage.load(str(split_dir))) == ["model_prefill", "model_decode"]
    combined = _session(combined_dir / "model.onnx")
    prefill, decode = (_session(split_dir / path) for path in split_paths("model").values())
    ids = np.array([[10, 20, 30, 2], [2, 2, 40, 50]], dtype=np.int64)
    mask = np.array([[1, 1, 1, 0], [0, 0, 1, 1]], dtype=np.int64)
    positions = np.maximum(mask.cumsum(axis=1) - 1, 0)
    prompt = {"input_ids": ids, "attention_mask": mask, "position_ids": positions}
    empty = np.empty((2, 2, 0, 8), dtype=np.float32)
    present = _run(prefill, prompt)
    expected = _run(
        combined,
        {
            **prompt,
            **dict.fromkeys(
                (inp.name for inp in combined.get_inputs() if inp.name.startswith("past")),
                empty,
            ),
        },
    )
    expected["logits"] = expected["logits"][[0, 1], [2, 3]][:, None]
    for step in range(6):
        assert present.keys() == expected.keys()
        for name in present:
            np.testing.assert_allclose(present[name], expected[name], rtol=1e-4, atol=1e-5)
        assert all(value.shape[2] == ids.shape[1] + step for value in _past(present).values())
        token = present["logits"].argmax(axis=2)
        np.testing.assert_array_equal(token, expected["logits"].argmax(axis=2))
        if step == 5:
            break
        inputs = {"input_ids": token, "position_ids": mask.sum(axis=1, keepdims=True)}
        mask = np.concatenate((mask, np.ones_like(token)), axis=1)
        inputs["attention_mask"] = mask
        present = _run(decode, {**inputs, **_past(present)})
        expected = _run(combined, {**inputs, **_past(expected)})
    with pytest.raises(
        ort.capi.onnxruntime_pybind11_state.InvalidArgument, match="dimensions"
    ):
        _run(decode, {**inputs, **_past(present), "input_ids": ids})
    if model_type == "llama":
        with pytest.raises(ort.capi.onnxruntime_pybind11_state.InvalidArgument, match="index"):
            _run(prefill, {**prompt, "attention_mask": np.zeros_like(ids)})


def _external(model, name):
    tensor = model.graph.initializers[name].const_value
    assert isinstance(tensor, ir.ExternalTensor)
    return tensor.location, tensor.offset, tensor.length


def _add_initializer(model, name, array):
    tensor = ir.tensor(array, name=name)
    model.graph.register_initializer(
        ir.Value(
            name=name, shape=tensor.shape, type=ir.TensorType(tensor.dtype), const_value=tensor
        )
    )


def test_shared_ranges_and_round_trip(tmp_path):
    pkg = _package()
    prefill, decode = pkg.values()
    array = np.arange(128, dtype=np.float32)
    _add_initializer(prefill, "prefill_private", array)
    _add_initializer(decode, "renamed_equal", array.copy())
    _add_initializer(decode, "different_shape", array.reshape(16, 8))
    _add_initializer(decode, "different_dtype", array.view(np.int32))
    _add_initializer(decode, "different_bytes", array[::-1].copy())
    _add_initializer(decode, "inline", np.array([1], dtype=np.int64))
    pkg["unrelated"] = _package(split=False)["model"]
    dest = tmp_path / "split"
    pkg.save(str(dest), progress_bar=False)
    assert json.loads((dest / ".mobius-package.json").read_text())[
        "components"
    ] == split_paths("model")
    assert (dest / "unrelated" / "model.onnx").is_file()
    loaded = ModelPackage.load(str(dest))
    prefill, decode = loaded["model_prefill"], loaded["model_decode"]
    shared = _external(prefill, "prefill_private")
    assert shared == _external(decode, "renamed_equal")
    assert (
        len(
            {
                shared,
                *(
                    _external(decode, name)
                    for name in ("different_shape", "different_dtype", "different_bytes")
                ),
            }
        )
        == 4
    )
    embedding = "model.embed_tokens.weight"
    assert "lm_head.weight" not in decode.graph.initializers
    assert _external(prefill, embedding) == _external(decode, embedding)
    assert _external(prefill, "model.norm.weight") == _external(decode, "model.norm.weight")
    assert decode.graph.initializers["inline"].const_value.numpy().tolist() == [1]
    assert shared[0] == WEIGHTS_FILENAME
    reroot = tmp_path / "resaved"
    loaded.save(str(reroot), progress_bar=False)
    assert (dest / "model" / WEIGHTS_FILENAME).read_bytes() == (
        reroot / "model" / WEIGHTS_FILENAME
    ).read_bytes()


@pytest.mark.parametrize("damage", ["missing", "truncated"])
def test_reject_invalid_external_file(tmp_path, damage):
    dest = tmp_path / "split"
    _package().save(str(dest), progress_bar=False)
    data = dest / "model" / WEIGHTS_FILENAME
    if damage == "missing":
        data.unlink()
    else:
        with data.open("r+b") as stream:
            stream.truncate(data.stat().st_size - 1)
    with pytest.raises(
        ValueError, match=r"Missing or invalid|Invalid split external data range"
    ):
        ModelPackage.load(str(dest))


def test_reject_incompatible_serialized_range(tmp_path):
    dest = tmp_path / "split"
    _package().save(str(dest), progress_bar=False)
    path = dest / "model" / "model_decode.onnx"
    decode = ir.load(path)
    value = decode.graph.initializers["model.embed_tokens.weight"]
    tensor = value.const_value
    value.const_value = ir.ExternalTensor(
        WEIGHTS_FILENAME,
        tensor.offset,
        tensor.length,
        tensor.dtype,
        shape=ir.Shape([tensor.size]),
        name=value.name,
    )
    ir.save(decode, path)
    with pytest.raises(ValueError, match="Incompatible shared split external data"):
        ModelPackage.load(str(dest))


def test_mismatched_kv_abi_is_not_published(tmp_path):
    pkg = _package()
    kv = next(
        value
        for value in pkg["model_decode"].graph.inputs
        if value.name == "past_key_values.0.key"
    )
    kv.shape = ir.Shape(["batch", 1, "past_sequence_len", 8])
    with pytest.raises(ValueError, match="incompatible layouts"):
        pkg.save(str(tmp_path / "split"), progress_bar=False)
    assert list(tmp_path.iterdir()) == []


def test_failed_publish_never_leaves_partial_package(tmp_path, monkeypatch):
    pkg = _package()
    dest = tmp_path / "split"
    save = ir.save

    def fail_on_decode(model, path, **kwargs):
        if Path(path).name == "model_decode.onnx":
            raise OSError("simulated write failure")
        return save(model, path, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(ir, "save", fail_on_decode)
        with pytest.raises(OSError, match="simulated write failure"):
            pkg.save(str(dest), progress_bar=False)
    assert list(tmp_path.iterdir()) == []
    pkg.save(str(dest), progress_bar=False)
    with pytest.raises(FileExistsError, match="immutable"):
        pkg.save(str(dest), progress_bar=False)
    with pytest.raises(FileExistsError, match="immutable"):
        _package(split=False).save(str(dest), progress_bar=False)
    assert len(ModelPackage.load(str(dest))) == 2


def test_concurrent_destination_survives_failed_publication(tmp_path, monkeypatch):
    from mobius.integrations.gguf import _runtime_package

    dest = tmp_path / "split"

    def concurrent_publish(stage, destination):
        assert (stage / ".mobius-package.json").is_file()
        destination.mkdir()
        (destination / "marker").write_text("another exporter", encoding="utf-8")
        raise FileExistsError("destination was published concurrently")

    monkeypatch.setattr(_runtime_package, "_publish_directory_no_replace", concurrent_publish)
    with pytest.raises(FileExistsError, match="concurrently"):
        _package().save(str(dest), progress_bar=False)
    assert list(tmp_path.iterdir()) == [dest]
    assert list(dest.iterdir()) == [dest / "marker"]


def test_split_save_rejects_unsupported_layouts(tmp_path):
    package = _package()
    for options in (
        {"external_data": "safetensors"},
        {"max_shard_size_bytes": 4096},
        {"components": lambda name: name.endswith("_decode")},
        {"check_weights": False},
    ):
        with pytest.raises(ValueError, match="unsharded ONNX external data"):
            package.save(str(tmp_path / "export"), progress_bar=False, **options)
    assert list(tmp_path.iterdir()) == []


def test_runtime_packagers_reject_split_packages_before_writing(tmp_path):
    from mobius.integrations.onnx_genai import write_onnx_genai_config
    from mobius.integrations.ort_genai import export_package, write_ort_genai_config

    package = _package()
    for exporter in (export_package, write_ort_genai_config, write_onnx_genai_config):
        with pytest.raises(ValueError, match="support split"):
            exporter(package, str(tmp_path / "export"))
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "kwargs",
    [
        {"execution_provider": "cpu"},
        {"task": CausalLMTask(static_cache=True)},
        {"fp8_kv_cache": True},
        {"prune_prefill_prefix": True},
    ],
)
def test_split_rejects_unsupported_build_options(kwargs):
    with pytest.raises(ValueError, match="split_prefill_decode"):
        _package(**kwargs)


def test_split_rejects_dense_expert_fallback():
    with pytest.raises(ValueError, match="native packed QMoE"):
        _package("qwen3_moe")
