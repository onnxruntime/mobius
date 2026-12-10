# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Tests for the Mamba3SISOScan component."""

from __future__ import annotations

import numpy as np
import onnx_ir as ir
import pytest

from mobius._testing import count_op_type, create_test_builder, create_test_input
from mobius._testing.ort_inference import OnnxModelSession
from mobius.components import Mamba3SISOScan


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _rotate(x, ang):
    x0, x1 = x[..., 0::2], x[..., 1::2]
    c, s = np.cos(ang), np.sin(ang)
    out = np.empty_like(x)
    out[..., 0::2] = x0 * c - x1 * s
    out[..., 1::2] = x0 * s + x1 * c
    return out


def reference(q, k, v, adt, dt, trap, q_bias, k_bias, angles, d=None, z=None, state=None):
    """float64 transcription of mamba-ssm 2.3.2's mamba3_siso_fwd / angle_dt_fwd kernels.

    Strictly causal masked form plus the separate diagonal term, as the kernel
    computes it. ``state`` is (ssm (B,H,dqk,dv), k (B,H,dqk), v (B,H,dv),
    angle (B,H,da)). Returns (out, new_state).
    """
    q, k, v, adt, dt, trap, q_bias, k_bias, angles = (
        np.asarray(a, np.float64) for a in (q, k, v, adt, dt, trap, q_bias, k_bias, angles)
    )
    b_, t_, hqk, dqk = q.shape
    h, dv = v.shape[2], v.shape[3]
    da = angles.shape[-1]
    rep = h // hqk
    out = np.zeros((b_, t_, h, dv))
    ang = np.cumsum(np.tanh(angles) * np.pi * dt.transpose(0, 2, 1)[..., None], axis=1)
    if state is not None:
        ang = ang + state[3][:, None]
    new_angle = np.mod(ang[:, -1], 2 * np.pi)
    ang = np.concatenate([ang, np.zeros((*ang.shape[:-1], dqk // 2 - da))], -1)
    new_ssm = np.zeros((b_, h, dqk, dv))
    new_k = np.zeros((b_, h, dqk))
    for b in range(b_):
        for hh in range(h):
            g = dt[b, hh] * _sigmoid(trap[b, hh])
            half = dt[b, hh] * (1 - _sigmoid(trap[b, hh]))
            shifted = np.append(half[1:], 0.0)
            scale = g + shifted
            qb = q[b, :, hh // rep] + q_bias[hh]
            kb = k[b, :, hh // rep] + k_bias[hh]
            diag = (qb * kb).sum(-1) * g
            kr = _rotate(kb, ang[b, :, hh])
            qr = _rotate(qb, ang[b, :, hh])
            new_k[b, hh] = kr[-1]
            ks = kr * scale[:, None]
            cs = np.cumsum(adt[b, hh])
            s = (qr @ ks.T) * np.exp(np.minimum(cs[:, None] - cs[None, :], 0.0))
            s = np.where(np.arange(t_)[:, None] > np.arange(t_)[None, :], s, 0.0)
            vv = v[b, :, hh]
            o = s @ vv + ((0.0 if d is None else d[hh]) + diag)[:, None] * vv
            s0 = np.zeros((dqk, dv))
            if state is not None:
                s0 = state[0][b, hh] + half[0] * np.outer(state[1][b, hh], state[2][b, hh])
                o = o + np.exp(cs)[:, None] * (qr @ s0)
            if z is not None:
                o = o * z[b, :, hh] * _sigmoid(z[b, :, hh])
            out[b, :, hh] = o
            decay = np.exp(cs[-1] - cs)
            new_ssm[b, hh] = np.exp(cs[-1]) * s0 + (ks * decay[:, None]).T @ vv
    return out, (new_ssm, new_k, v[:, -1].astype(np.float64), new_angle)


def _inputs(b, t, h, hqk, dqk, dv, da, seed):
    r = np.random.default_rng(seed)
    f = lambda *s: r.standard_normal(s).astype(np.float32)  # noqa: E731
    dt = np.log1p(np.exp(f(b, h, t) - 2.0)).astype(np.float32)
    a = -np.exp(r.uniform(-1, 1, (1, h, 1))).astype(np.float32)
    return dict(
        q=f(b, t, hqk, dqk) * 0.3,
        k=f(b, t, hqk, dqk) * 0.3,
        v=f(b, t, h, dv),
        adt=(a * dt).astype(np.float32),
        dt=dt,
        trap=f(b, h, t),
        q_bias=f(h, dqk) * 0.1,
        k_bias=f(h, dqk) * 0.1,
        angles=f(b, t, h, max(da, 1))[..., :da],
        d=f(h),
        z=f(b, t, h, dv),
    )


def _build(h, hqk, dqk, dv, da, with_state, with_d=True, with_z=True):
    scan = Mamba3SISOScan(h, hqk, dqk, dv, da)
    builder, op, graph = create_test_builder()
    graph.opset_imports["com.microsoft"] = 1
    shapes = dict(
        q=["B", "T", hqk, dqk],
        k=["B", "T", hqk, dqk],
        v=["B", "T", h, dv],
        adt=["B", h, "T"],
        dt=["B", h, "T"],
        trap=["B", h, "T"],
        q_bias=[h, dqk],
        k_bias=[h, dqk],
        angles=["B", "T", h, da],
        d=[h],
        z=["B", "T", h, dv],
    )
    if not with_d:
        del shapes["d"]
    if not with_z:
        del shapes["z"]
    if not da:
        del shapes["angles"]
    ins = {name: create_test_input(builder, name, shape) for name, shape in shapes.items()}
    if with_state:
        ins["ssm_state"] = create_test_input(builder, "ssm_state", ["B", h, dqk, dv])
        ins["k_state"] = create_test_input(builder, "k_state", ["B", h, dqk])
        ins["v_state"] = create_test_input(builder, "v_state", ["B", h, dv])
        if da:
            ins["angle_state"] = create_test_input(builder, "angle_state", ["B", h, da])
    out, ssm, k_state, v_state, angle = scan(op, **ins)
    builder.add_output(out, "out")
    builder.add_output(ssm, "new_ssm_state")
    builder.add_output(k_state, "new_k_state")
    builder.add_output(v_state, "new_v_state")
    if da:
        builder.add_output(angle, "new_angle_state")
    return ir.Model(graph, ir_version=10), graph, list(shapes)


def _run(model, feeds):
    session = OnnxModelSession(model)
    try:
        return session.run(feeds)
    finally:
        session.close()


def _assert_close(actual, expected, rtol=2e-5):
    scale = np.abs(expected).max()
    np.testing.assert_allclose(actual, expected, rtol=0, atol=rtol * scale)


SHAPES = [
    # b, t, h, hqk, dqk, dv, da
    (1, 1, 2, 1, 8, 4, 4),
    (2, 37, 4, 2, 16, 8, 2),
    (1, 300, 8, 1, 32, 16, 16),
    (3, 130, 6, 3, 64, 64, 8),
    (2, 20, 4, 4, 16, 8, 0),
]


class TestMamba3SISOScan:
    @pytest.mark.parametrize("shape", SHAPES)
    def test_prefill_matches_reference(self, shape):
        b, t, h, hqk, dqk, dv, da = shape
        model, _, names = _build(h, hqk, dqk, dv, da, with_state=False)
        x = _inputs(b, t, h, hqk, dqk, dv, da, seed=t)
        got = _run(model, {n: x[n] for n in names})
        want, (ssm, k_state, v_state, angle) = reference(**x)
        _assert_close(got["out"], want)
        _assert_close(got["new_ssm_state"], ssm)
        _assert_close(got["new_k_state"], k_state)
        _assert_close(got["new_v_state"], v_state)
        if da:
            _assert_close(got["new_angle_state"], angle)

    def test_without_skip_and_gate(self):
        b, t, h, hqk, dqk, dv, da = 2, 25, 4, 2, 16, 8, 4
        model, _, names = _build(
            h, hqk, dqk, dv, da, with_state=False, with_d=False, with_z=False
        )
        x = _inputs(b, t, h, hqk, dqk, dv, da, seed=1)
        got = _run(model, {n: x[n] for n in names})
        want, _ = reference(**{**x, "d": None, "z": None})
        _assert_close(got["out"], want)

    @pytest.mark.parametrize("da", [6, 0])
    def test_chunked_prefill_and_decode_match_one_pass(self, da):
        """Prefill 17 tokens, then 3 more, then decode 4 one at a time."""
        b, h, hqk, dqk, dv = 2, 4, 2, 16, 8
        t = 24
        x = _inputs(b, t, h, hqk, dqk, dv, da, seed=7)
        want, _ = reference(**x)
        first, _, first_names = _build(h, hqk, dqk, dv, da, with_state=False)
        cont, _, _ = _build(h, hqk, dqk, dv, da, with_state=True)

        def part(lo, hi):
            p = {}
            for n in first_names:
                a = x[n]
                if n in ("adt", "dt", "trap"):
                    a = a[:, :, lo:hi]
                elif n not in ("q_bias", "k_bias", "d"):
                    a = a[:, lo:hi]
                p[n] = a
            return p

        got = _run(first, part(0, 17))
        outs = [got["out"]]
        for lo, hi in [(17, 20), (20, 21), (21, 22), (22, 23), (23, 24)]:
            feeds = part(lo, hi)
            feeds.update(
                ssm_state=got["new_ssm_state"],
                k_state=got["new_k_state"],
                v_state=got["new_v_state"],
            )
            if da:
                feeds["angle_state"] = got["new_angle_state"]
            got = _run(cont, feeds)
            outs.append(got["out"])
        _assert_close(np.concatenate(outs, axis=1), want)

    def test_state_matches_reference(self):
        b, t, h, hqk, dqk, dv, da = 2, 9, 4, 1, 16, 8, 4
        x = _inputs(b, t, h, hqk, dqk, dv, da, seed=3)
        r = np.random.default_rng(4)
        state = (
            r.standard_normal((b, h, dqk, dv)).astype(np.float32),
            r.standard_normal((b, h, dqk)).astype(np.float32),
            r.standard_normal((b, h, dv)).astype(np.float32),
            r.uniform(0, 2 * np.pi, (b, h, da)).astype(np.float32),
        )
        model, _, names = _build(h, hqk, dqk, dv, da, with_state=True)
        feeds = {n: x[n] for n in names}
        feeds.update(
            ssm_state=state[0], k_state=state[1], v_state=state[2], angle_state=state[3]
        )
        got = _run(model, feeds)
        want, (ssm, _, _, angle) = reference(**x, state=state)
        _assert_close(got["out"], want)
        _assert_close(got["new_ssm_state"], ssm)
        _assert_close(got["new_angle_state"], angle)

    def test_one_gated_linear_attention(self):
        _, graph, _ = _build(4, 2, 16, 8, 4, with_state=True)
        assert count_op_type(graph, "LinearAttention") == 1
        node = next(n for n in graph if n.op_type == "LinearAttention")
        assert node.domain == "com.microsoft"
        assert node.attributes["update_rule"].value == "gated"

    def test_rejects_bad_dimensions(self):
        with pytest.raises(ValueError, match="multiple"):
            Mamba3SISOScan(6, 4, 16, 8, 4)
        with pytest.raises(ValueError, match="at most"):
            Mamba3SISOScan(4, 2, 16, 8, 9)
