# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Public GGUF export rejects packed routed banks before loading them."""

from __future__ import annotations

import pytest

from mobius.integrations.gguf import SparseMoEExportError, build_from_gguf

# Native IQ blocks encode 256 logical elements per block. Keep both matrix
# dimensions block-aligned so GGUFWriter records the intended logical shapes.
_E2E_HID = 256
_E2E_MOE_INTER = 256
_E2E_N_EXP = 4
_E2E_TOPK = 2
_E2E_HEADS = 4
_E2E_KV = 2
_E2E_VOCAB = 256

_E2E_NATIVE = {"iq4_xs": "IQ4_XS", "iq1_s": "IQ1_S"}


def _write_native_moe_gguf(
    path, *, down_fmt: str, arch: str = "qwen3_moe", shared: bool = False
) -> None:
    """Write a tiny single-layer native-block MoE GGUF (routed + optional shared).

    Routed ``fc1``/``fc3`` banks are ``iq1_s``; the routed ``fc2`` (down) bank is
    *down_fmt* (``iq1_s`` = uniform, ``iq4_xs`` = GLM-5.2-style per-projection
    mix). Attention projections are ``iq4_xs`` native blocks so they survive as
    ordinary BlockQuantizedMatMul and let the test prove *only* the routed storm
    collapsed.
    """
    import numpy as np
    from gguf import GGMLQuantizationType, GGUFWriter

    native_bytes = {
        "iq4_xs": (GGMLQuantizationType.IQ4_XS, 256, 136),
        "iq1_s": (GGMLQuantizationType.IQ1_S, 256, 50),
    }

    def add_native(name, shape, fmt):
        qtype, be, bb = native_bytes[fmt]
        *lead, k_in = shape
        nb = (k_in + be - 1) // be
        cols = nb * bb
        total = int(np.prod(lead)) * cols
        raw = np.arange(total, dtype=np.uint8).reshape(*lead, cols)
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
