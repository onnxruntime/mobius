# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from tests._specter3_golden import _assert_cuda_placement, _validate_provenance


@pytest.mark.parametrize("field", ["prompts", "dtype", "model_id", "revision"])
def test_reject_stale_specter3_reference_identity(field):
    fields = {
        "prompts": ["new input"],
        "dtype": "float32",
        "model_id": "allenai/specter3-small",
        "revision": "pinned",
    }
    golden = {**fields, field: "stale"}
    with pytest.raises(AssertionError):
        _validate_provenance(SimpleNamespace(**fields), golden)


def test_reject_cpu_numerical_fallback_in_cuda_profile(tmp_path):
    path = tmp_path / "profile.json"
    path.write_text(
        json.dumps(
            [
                {
                    "cat": "Node",
                    "args": {
                        "op_name": "MatMul",
                        "provider": "CPUExecutionProvider",
                        "output_type_shape": [{"float": [3, 640]}],
                    },
                }
            ]
        )
    )
    session = SimpleNamespace(providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    with pytest.raises(AssertionError, match="fell back to CPU"):
        _assert_cuda_placement(session, path)
