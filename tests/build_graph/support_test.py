# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Regression tests for schema-dependent L1 validation."""

from __future__ import annotations

from unittest import mock

import onnx_ir as ir
import pytest

from build_graph import _support


@pytest.mark.parametrize(
    "op_type,has_schema,should_skip",
    [
        ("GroupedMatMul", False, True),
        ("GroupedMatMul", True, False),
        ("Identity", False, False),
    ],
)
def test_checker_skips_only_unavailable_grouped_matmul_schema(
    monkeypatch, op_type, has_schema, should_skip
):
    graph = ir.Graph(
        [], [], nodes=[ir.Node("", op_type, [], num_outputs=1)], opset_imports={"": 29}
    )
    model = ir.Model(graph, ir_version=10)
    checker = mock.Mock()
    monkeypatch.setattr(_support.onnx.defs, "has", lambda *args: has_schema)
    monkeypatch.setattr(_support, "_shape_inference", mock.Mock())
    monkeypatch.setattr(_support, "_onnx_checker", checker)

    if should_skip:
        with pytest.raises(pytest.skip.Exception, match="GroupedMatMul schema"):
            _support._run_onnx_checker({"model": model}, "test")
        checker.assert_not_called()
    else:
        _support._run_onnx_checker({"model": model}, "test")
        checker.assert_called_once_with(model)


def test_checker_does_not_hide_validation_errors(monkeypatch):
    model = ir.Model(ir.Graph([], [], nodes=[], opset_imports={"": 24}), ir_version=10)
    monkeypatch.setattr(_support, "_shape_inference", mock.Mock())
    monkeypatch.setattr(
        _support, "_onnx_checker", mock.Mock(side_effect=ValueError("invalid"))
    )

    with pytest.raises(ValueError, match="invalid"):
        _support._run_onnx_checker({"model": model}, "test")
