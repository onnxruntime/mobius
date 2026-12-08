# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Public GGUF export preserves compatible packed routed banks."""

from __future__ import annotations

import numpy as np
import onnx
import onnx_ir as ir
import pytest
from onnx.reference import ReferenceEvaluator
from onnx_ir.passes.common import InlinePass

from mobius._flags import override_flags
from mobius.integrations.gguf import SparseMoEExportError, build_from_gguf
from mobius.integrations.gguf._reader import GGUFModel

# Native IQ blocks encode 256 logical elements per block. Keep both matrix
# dimensions block-aligned so GGUFWriter records the intended logical shapes.
_E2E_HID = 256
_E2E_MOE_INTER = 256
_E2E_N_EXP = 4
_E2E_TOPK = 2
_E2E_HEADS = 4
_E2E_KV = 2
_E2E_VOCAB = 256


def _write_native_moe_gguf(
    path, *, down_fmt: str, arch: str = "qwen3_moe", shared: bool = False
) -> None:
    """Write a tiny single-layer native-block MoE GGUF (routed + optional shared).

    Routed ``fc1``/``fc3`` banks are ``iq1_s``; the routed ``fc2`` (down) bank is
    *down_fmt*. Attention projections use ordinary non-routed ``iq4_xs`` blocks.
    """
    from gguf import GGMLQuantizationType, GGUFWriter

    native_bytes = {
        "iq4_xs": (GGMLQuantizationType.IQ4_XS, 256, 136),
        "iq1_s": (GGMLQuantizationType.IQ1_S, 256, 50),
        "q4_0": (GGMLQuantizationType.Q4_0, 32, 18),
    }

    def add_native(name, shape, fmt):
        qtype, be, bb = native_bytes[fmt]
        *lead, k_in = shape
        nb = (k_in + be - 1) // be
        cols = nb * bb
        total = int(np.prod(lead)) * cols
        raw = np.arange(total, dtype=np.uint8).reshape(*lead, cols)
        if fmt == "q4_0":
            blocks = raw.reshape(-1, bb)
            blocks[:, :2] = np.frombuffer(np.array(0.125, dtype="<f2").tobytes(), np.uint8)
        w.add_tensor(name, raw, raw_dtype=qtype)

    def add_f32(name, shape):
        w.add_tensor(name, np.random.randn(*shape).astype(np.float32))

    w = GGUFWriter(str(path), arch)
    w.add_context_length(512)
    w.add_embedding_length(_E2E_HID)
    w.add_feed_forward_length(_E2E_HID * 2)
    w.add_block_count(1)
    w.add_head_count(_E2E_HEADS)
    w.add_head_count_kv(_E2E_KV)
    w.add_rope_freq_base(10000.0)
    w.add_layer_norm_rms_eps(1e-5)
    w.add_vocab_size(_E2E_VOCAB)
    w.add_expert_count(_E2E_N_EXP)
    w.add_expert_used_count(_E2E_TOPK)
    w.add_expert_feed_forward_length(_E2E_MOE_INTER)
    if shared:
        w.add_expert_shared_feed_forward_length(_E2E_MOE_INTER)

    head_dim = _E2E_HID // _E2E_HEADS
    add_f32("token_embd.weight", (_E2E_VOCAB, _E2E_HID))
    add_native("blk.0.attn_q.weight", (_E2E_HEADS * head_dim, _E2E_HID), "iq4_xs")
    add_native("blk.0.attn_k.weight", (_E2E_KV * head_dim, _E2E_HID), "iq4_xs")
    add_native("blk.0.attn_v.weight", (_E2E_KV * head_dim, _E2E_HID), "iq4_xs")
    add_native("blk.0.attn_output.weight", (_E2E_HID, _E2E_HEADS * head_dim), "iq4_xs")
    add_f32("blk.0.attn_q_norm.weight", (head_dim,))
    add_f32("blk.0.attn_k_norm.weight", (head_dim,))
    add_f32("blk.0.attn_norm.weight", (_E2E_HID,))
    add_f32("blk.0.ffn_norm.weight", (_E2E_HID,))
    add_f32("blk.0.ffn_gate_inp.weight", (_E2E_N_EXP, _E2E_HID))
    add_native("blk.0.ffn_gate_exps.weight", (_E2E_N_EXP, _E2E_MOE_INTER, _E2E_HID), "iq1_s")
    add_native("blk.0.ffn_up_exps.weight", (_E2E_N_EXP, _E2E_MOE_INTER, _E2E_HID), "iq1_s")
    add_native("blk.0.ffn_down_exps.weight", (_E2E_N_EXP, _E2E_HID, _E2E_MOE_INTER), down_fmt)
    if shared:
        add_f32("blk.0.ffn_gate_inp_shexp.weight", (1, _E2E_HID))
        add_native("blk.0.ffn_gate_shexp.weight", (_E2E_MOE_INTER, _E2E_HID), "iq1_s")
        add_native("blk.0.ffn_up_shexp.weight", (_E2E_MOE_INTER, _E2E_HID), "iq1_s")
        add_native("blk.0.ffn_down_shexp.weight", (_E2E_HID, _E2E_MOE_INTER), "iq1_s")
    add_f32("output_norm.weight", (_E2E_HID,))
    add_f32("output.weight", (_E2E_VOCAB, _E2E_HID))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


@pytest.mark.parametrize("down_fmt", ["iq1_s", "iq4_xs"])
@pytest.mark.parametrize("keep_quantized", [False, True])
def test_packed_routed_gguf_rejected(tmp_path, down_fmt, keep_quantized):
    path = tmp_path / "packed-moe.gguf"
    _write_native_moe_gguf(path, down_fmt=down_fmt)
    with pytest.raises(SparseMoEExportError, match="no native packed QMoE binding"):
        build_from_gguf(path, keep_quantized=keep_quantized)


@pytest.mark.opset29
@pytest.mark.skipif(
    not all(onnx.defs.has(op, 29) for op in ("GroupedMatMul", "DequantizePacked")),
    reason="Requires the opset-29 reference schemas",
)
def test_packed_routed_gguf_rejects_incompatible_range(tmp_path, monkeypatch):
    path = tmp_path / "packed-moe.gguf"
    _write_native_moe_gguf(path, down_fmt="q4_0")
    original = GGUFModel.tensor_storage_range

    def truncated(self, name):
        offset, length, qtype = original(self, name)
        return offset, length - int(name == "blk.0.ffn_down_exps.weight"), qtype

    monkeypatch.setattr(GGUFModel, "tensor_storage_range", truncated)
    with (
        override_flags(experimental_opset29=True),
        pytest.raises(SparseMoEExportError, match="does not match DequantizePacked"),
    ):
        build_from_gguf(path, execution_provider="onnx-standard")


@pytest.mark.opset29
@pytest.mark.skipif(
    not all(onnx.defs.has(op, 29) for op in ("GroupedMatMul", "DequantizePacked")),
    reason="Requires the opset-29 reference schemas",
)
def test_packed_routed_gguf_grouped_parity(tmp_path):
    path = tmp_path / "packed-moe.gguf"
    _write_native_moe_gguf(path, down_fmt="q4_0")
    with override_flags(experimental_opset29=True):
        pkg = build_from_gguf(path, execution_provider="onnx-standard")
    model = pkg["model"].clone()
    InlinePass()(model)
    source = GGUFModel(path)
    source_name = "blk.0.ffn_down_exps.weight"
    grouped = [node for node in model.graph if node.op_type == "GroupedMatMul"]
    assert len(grouped) == 3
    for node in grouped:
        assert node.inputs[1].producer().op_type == "DequantizePacked"
        indices = node.inputs[2]
        while indices.producer().op_type == "Reshape":
            indices = indices.producer().inputs[0]
        assert indices.producer().op_type == "TopK"
        assert indices.index() == 1
    down = next(
        node
        for node in grouped
        if node.inputs[1].producer().inputs[0].name == f"gguf.source.{source_name}"
    )
    decoder = down.inputs[1].producer()
    packed = decoder.inputs[0].const_value
    assert isinstance(packed, ir.ExternalTensor)
    offset, length, _ = source.tensor_storage_range(source_name)
    assert (packed.location, packed.offset, packed.length) == (path.name, offset, length)

    # Replay the emitted decode and projection in isolation, with noncontiguous IDs.
    x = ir.Value(name="x", type=ir.TensorType(ir.DataType.FLOAT), shape=ir.Shape([2, 256]))
    ids = ir.Value(name="ids", type=ir.TensorType(ir.DataType.INT64), shape=ir.Shape([2, 2]))
    payload = ir.Value(
        name="packed", const_value=packed, shape=packed.shape, type=ir.TensorType(packed.dtype)
    )
    bank = ir.Node("", "DequantizePacked", [payload], attributes=decoder.attributes).outputs[0]
    y = ir.Node("", "GroupedMatMul", [x, bank, ids], attributes=down.attributes).outputs[0]
    y.name = "y"
    y.type = x.type
    y.shape = ir.Shape([2, 2, 256])
    graph = ir.Graph(
        [x, ids],
        [y],
        nodes=[bank.producer(), y.producer()],
        initializers=[payload],
        opset_imports={"": 29},
        name="packed_routed_projection",
    )
    isolated = tmp_path / "projection.onnx"
    ir.save(ir.Model(graph, ir_version=12), isolated)
    onnx.checker.check_model(str(isolated), full_check=True)
    values = np.random.default_rng(42).normal(0, 0.5, (2, 256)).astype(np.float32)
    selected = np.array([[3, 1], [0, 3]], dtype=np.int64)
    expected = np.einsum("tkoh,th->tko", source.get_tensor(source_name)[selected], values)
    assert np.max(np.abs(expected)) > 1
    actual = ReferenceEvaluator(str(isolated)).run(None, {"x": values, "ids": selected})[0]
    np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=2e-5)
