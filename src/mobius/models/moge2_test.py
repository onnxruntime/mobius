# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Task graph and optional raw forward parity with the pinned MoGe-2 reference."""

from __future__ import annotations

import dataclasses
import importlib.metadata
import json
import uuid
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnx_ir as ir
import pytest

from mobius._configs import _as_attribute_config
from mobius.integrations.transformers._config_resolver import _config_from_hf
from mobius.models.moge2 import MoGe2Config, MoGe2Model
from mobius.tasks._moge2 import MoGe2Task

_REFERENCE_COMMIT = "7ff472ddecc2f05fa2efc5396337b3e0de5f7247"


def test_tiny_graph_contract():
    config = MoGe2Config.tiny(image_height=35, image_width=57, num_tokens=13)
    graph = MoGe2Task().build(MoGe2Model(config), config)["model"].graph
    assert config.token_grid == (3, 5)
    assert [value.name for value in graph.inputs] == ["pixel_values"]
    assert list(graph.inputs[0].shape)[1:] == [3, 35, 57]
    assert all(value.shape[0] == graph.inputs[0].shape[0] for value in graph.outputs)
    assert [value.name for value in graph.outputs] == [
        "points",
        "normal",
        "mask",
        "metric_scale",
    ]
    assert [list(value.shape)[1:] for value in graph.outputs] == [
        [35, 57, 3],
        [35, 57, 3],
        [35, 57],
        [],
    ]


@pytest.mark.parametrize("dtype", [ir.DataType.FLOAT16, ir.DataType.BFLOAT16])
def test_unsupported_dtype(dtype):
    config = MoGe2Config.tiny()
    with pytest.raises(ValueError, match="only float32"):
        MoGe2Model(dataclasses.replace(config, dtype=dtype))
    with pytest.raises(ValueError, match="only float32"):
        MoGe2Task().build(MoGe2Model(config), dataclasses.replace(config, dtype=dtype))


def test_native_topology_is_fail_closed():
    native = MoGe2Config().model_config
    native["neck"]["res_block_hidden_norm"] = "group_norm"
    with pytest.raises(ValueError, match="Unsupported MoGe-2 topology"):
        MoGe2Config.from_native(native)


def test_native_config_adapters_preserve_export_geometry():
    config = MoGe2Config(image_height=140, image_width=182, num_tokens=64)
    serialized = config.to_dict()
    assert MoGe2Config.from_transformers(serialized) == config
    assert MoGe2Config.from_transformers(SimpleNamespace(**serialized)) == config
    with pytest.raises(ValueError, match="only float32"):
        MoGe2Config.from_transformers(dict(serialized, dtype="bfloat16"))


@pytest.mark.parametrize("as_object", [False, True])
def test_hf_resolver_preserves_native_topology(as_object):
    config = MoGe2Config(image_height=140, image_width=182, num_tokens=64)
    serialized = config.to_dict()
    source = _as_attribute_config(serialized) if as_object else serialized
    resolved = _config_from_hf(source, module_class=MoGe2Model)
    assert resolved == config
    assert resolved.to_dict() == serialized


@pytest.mark.integration
def test_pinned_raw_forward_cpu():
    """Compare every raw output against upstream v2 with the actual checkpoint."""
    torch = pytest.importorskip("torch")
    ort = pytest.importorskip("onnxruntime")
    reference = pytest.importorskip("moge.model.v2")
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    from mobius import build_from_module

    provenance = json.loads(
        importlib.metadata.distribution("moge").read_text("direct_url.json") or "{}"
    )
    assert provenance.get("url") == (
        f"https://github.com/microsoft/MoGe/archive/{_REFERENCE_COMMIT}.zip"
    ) or (
        provenance.get("url") == "https://github.com/microsoft/MoGe.git"
        and provenance.get("vcs_info", {}).get("commit_id") == _REFERENCE_COMMIT
    ), "Install the immutable upstream MoGe reference before running parity"
    try:
        path = hf_hub_download(
            "microsoft/moge-2-vits-normal",
            "model.pt",
            revision="3e105a1bb4e1b8e432f7533703854b9397fd8905",
            local_files_only=True,
        )
    except LocalEntryNotFoundError:
        pytest.skip("pinned MoGe-2 checkpoint is not present in the local HF cache")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    # Rectangular nonconstant pixels exercise the UV grid and antialiased downsampling.
    config = MoGe2Config.from_native(
        checkpoint["model_config"], image_height=140, image_width=182, num_tokens=64
    )
    model = MoGe2Model(config)
    pkg = build_from_module(model, config, task=MoGe2Task())
    weights = model.preprocess_weights(checkpoint["model"])
    assert pkg.apply_weights(weights) == set(weights)
    assert all(
        value.const_value is not None for value in pkg["model"].graph.initializers.values()
    )
    pixels = np.random.default_rng(42).random((2, 3, 140, 182), dtype=np.float32)
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        upstream = reference.MoGeModel(**checkpoint["model_config"]).eval()
        upstream.load_state_dict(checkpoint["model"], strict=True)
        with torch.inference_mode():
            expected = upstream(torch.from_numpy(pixels), num_tokens=config.num_tokens)
    finally:
        torch.set_num_threads(threads)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    model_path = Path(f".moge2-parity-{uuid.uuid4().hex}.onnx")
    try:
        ir.save(pkg["model"], model_path)
        session = ort.InferenceSession(
            str(model_path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        actual = dict(
            zip(
                (output.name for output in session.get_outputs()),
                session.run(None, {"pixel_values": pixels}),
            )
        )
        del session
    finally:
        model_path.unlink(missing_ok=True)
    assert actual.keys() == expected.keys()
    for name, value in actual.items():
        np.testing.assert_allclose(
            value, expected[name].numpy(), atol=1e-4, rtol=1e-4, err_msg=name
        )
