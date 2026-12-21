# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from mobius._testing import moge2


def test_reference_preflight_import_does_not_require_pillow(monkeypatch):
    monkeypatch.setitem(sys.modules, "PIL", None)
    importlib.reload(moge2)


@pytest.mark.parametrize("changed_package", ["moge", "utils3d_moge"])
def test_reference_rejects_substituted_source_repository(monkeypatch, changed_package):
    def distribution(name):
        url = moge2._REFERENCE_SOURCES[name]["url"]
        if name == changed_package:
            url = url.replace("github.com", "example.com")
        return SimpleNamespace(read_text=lambda _: json.dumps({"url": url}))

    monkeypatch.setattr(moge2.importlib.metadata, "distribution", distribution)
    with pytest.raises(RuntimeError, match=f"reference package {changed_package}"):
        moge2._reference_sources()


def test_explicit_cuda_provider_fails_before_build_without_cuda(monkeypatch, tmp_path):
    import onnxruntime as ort

    import mobius

    monkeypatch.delenv("MOBIUS_TEST_DEVICE", raising=False)
    monkeypatch.delenv("MOBIUS_TEST_BUILD_EP", raising=False)
    monkeypatch.setenv("MOBIUS_TEST_EP", "CUDAExecutionProvider")
    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CPUExecutionProvider"])
    monkeypatch.setattr(
        mobius, "build", lambda *args, **kwargs: pytest.fail("Must fail before build.")
    )
    metadata_path = (
        Path(__file__).resolve().parents[3]
        / "testdata"
        / "golden"
        / "vision"
        / "moge2-vits-normal.json"
    )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    case = SimpleNamespace(
        model_id=metadata["model_id"],
        revision=metadata["revision"],
        images=metadata["images"],
    )
    with pytest.raises(RuntimeError, match="requires the requested CUDAExecutionProvider"):
        moge2.run_moge2_golden(case, metadata_path, tmp_path, semantic=False)
