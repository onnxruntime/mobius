# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Regression coverage for architecture-diff graph construction."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest
from arch_diff import _BUILDER_SCRIPT, _DIFF_MODELS


@pytest.mark.parametrize(
    "model_type,overrides,task_name,build_kind",
    [
        entry
        for entry in _DIFF_MODELS
        if entry[0] in {"qwen3_5_moe", "qwen3_next", "qwen2_moe", "qwen3_moe"}
    ],
)
def test_sparse_architecture_builder(model_type, overrides, task_name, build_kind):
    entry = dict(
        model_type=model_type,
        overrides=overrides,
        task_name=task_name,
        build_kind=build_kind,
    )
    result = subprocess.run(
        [sys.executable, "-c", _BUILDER_SCRIPT, json.dumps(entry)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert "GroupedMatMul" in result.stdout
    assert json.loads(result.stdout)
