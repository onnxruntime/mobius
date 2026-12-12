# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Mamba-3 SISO scan expressed with ``com.microsoft.LinearAttention``.

Mamba-3 (Lahoti et al., 2026) changes the Mamba-2 recurrence in three ways: a
trapezoidal discretization that mixes the previous and the current input, a
complex-valued state realized as data-dependent rotary embeddings on B and C,
and learned biases on B and C. In its SISO form the trapezoid only re-weights
the keys, so the whole scan is a gated linear attention:

    o_t = sum_{s<t} exp(sum_{r=s+1..t} adt_r) (q~_t . k~_s) scale_s v_s
          + (D + gamma_t * q_t . k_t) v_t

with ``q~``/``k~`` the biased, rotated C/B, ``gamma_t = dt_t * sigmoid(trap_t)``
and ``scale_s = gamma_s + dt_{s+1} * (1 - sigmoid(trap_{s+1}))``. The strictly
causal sum plus a ``scale_t q~_t . k~_t v_t`` diagonal is exactly the
inclusive ``LinearAttention`` (``update_rule="gated"``) on keys ``scale * k~``;
rotating both sides by the same angle keeps ``q~_t . k~_t = q_t . k_t``, so the
diagonal is corrected with an elementwise term. The result matches
``mamba_ssm.ops.triton.mamba3.mamba3_siso_combined`` (mamba-ssm 2.3.2).

Reference: https://github.com/state-spaces/mamba (``mamba_ssm/ops/triton/mamba3``).
"""

from __future__ import annotations

import math

import onnx_ir as ir
from onnxscript import OpBuilder, nn

from mobius.components._common import INT64_MAX


class Mamba3SISOScan(nn.Module):
    """Mamba-3 SISO selective scan over pre-projected inputs.

    The ONNX counterpart of mamba-ssm's ``mamba3_siso_combined``: it takes the
    same tensors in the same layouts, so a Mamba-3 block (in/out projections,
    convolution, norms) can be built around it. It owns no parameters.

    Prefill (T>1) and decode (T=1) share one path. The recurrent state is the
    one ``mamba3_siso_combined`` returns: the SSM state, the last token's rotated
    key and its value (the trapezoid's next step needs them), and the angle sum.

    Args:
        num_heads: Number of SSM heads (``nheads`` of V).
        num_qk_heads: Number of B/C heads; must divide ``num_heads``.
        qk_head_dim: B/C head dimension (``d_state``), even.
        v_head_dim: V head dimension.
        num_angles: Rotary angles per head (``headdim_angles``), at most
            ``qk_head_dim // 2``. Dimensions past it stay unrotated; 0 turns
            the rotation off.
        chunk_size: Chunk size hint for LinearAttention.
    """

    def __init__(
        self,
        num_heads: int,
        num_qk_heads: int,
        qk_head_dim: int,
        v_head_dim: int,
        num_angles: int,
        chunk_size: int = 64,
    ):
        super().__init__()
        if num_heads % num_qk_heads:
            raise ValueError(
                f"num_heads ({num_heads}) must be a multiple of num_qk_heads ({num_qk_heads})"
            )
        if qk_head_dim % 2 or not 0 <= num_angles <= qk_head_dim // 2:
            raise ValueError(
                f"qk_head_dim ({qk_head_dim}) must be even and num_angles ({num_angles}) "
                f"at most qk_head_dim // 2"
            )
        self.num_heads = num_heads
        self.num_qk_heads = num_qk_heads
        self.qk_head_dim = qk_head_dim
        self.v_head_dim = v_head_dim
        self.num_angles = num_angles
        self.chunk_size = chunk_size

    def forward(
        self,
        op: OpBuilder,
        q: ir.Value,
        k: ir.Value,
        v: ir.Value,
        adt: ir.Value,
        dt: ir.Value,
        trap: ir.Value,
        q_bias: ir.Value,
        k_bias: ir.Value,
        angles: ir.Value | None = None,
        d: ir.Value | None = None,
        z: ir.Value | None = None,
        ssm_state: ir.Value | None = None,
        k_state: ir.Value | None = None,
        v_state: ir.Value | None = None,
        angle_state: ir.Value | None = None,
    ):
        """Run the scan.

        Args:
            op: ONNX op builder.
            q: C, (B, T, num_qk_heads, qk_head_dim).
            k: B, (B, T, num_qk_heads, qk_head_dim).
            v: x, (B, T, num_heads, v_head_dim).
            adt: log decay A * dt, (B, num_heads, T).
            dt: time step, (B, num_heads, T).
            trap: trapezoid logits (before the sigmoid), (B, num_heads, T).
            q_bias: C bias, (num_heads, qk_head_dim).
            k_bias: B bias, (num_heads, qk_head_dim).
            angles: rotary angle rates, (B, T, num_heads, num_angles); the
                angle is ``cumsum(tanh(angles) * pi * dt)``. Ignored when
                ``num_angles`` is 0.
            d: skip weight, (num_heads,).
            z: output gate, (B, T, num_heads, v_head_dim); ``out *= silu(z)``.
            ssm_state: (B, num_heads, qk_head_dim, v_head_dim), the
                LinearAttention state layout (mamba-ssm's is transposed).
            k_state: previous token's rotated, biased key, (B, num_heads, qk_head_dim).
            v_state: previous token's value, (B, num_heads, v_head_dim).
            angle_state: angle sum so far, (B, num_heads, num_angles).
            The four states are given together or not at all.

        Returns:
            out: (B, T, num_heads, v_head_dim), float32.
            new_ssm_state, new_k_state, new_v_state, new_angle_state.
        """
        states: tuple[ir.Value | None, ...] = (ssm_state, k_state, v_state, angle_state)
        if self.num_angles == 0:
            states = states[:3]
        if any(s is None for s in states) and any(s is not None for s in states):
            raise ValueError("ssm_state, k_state, v_state and angle_state go together")
        has_state = ssm_state is not None

        f32 = lambda x: op.Cast(x, to=ir.DataType.FLOAT)  # noqa: E731
        h, dqk, dv = self.num_heads, self.qk_head_dim, self.v_head_dim
        rep = h // self.num_qk_heads

        # Biased B/C, expanded from num_qk_heads to num_heads: (B, T, H, dqk)
        def heads(x, bias):
            x = f32(x)
            if rep > 1:
                x = op.Unsqueeze(x, [3])
                x = op.Expand(x, op.Constant(value_ints=[1, 1, 1, rep, 1]))
                x = op.Reshape(x, [0, 0, h, dqk])
            return op.Add(x, f32(bias))

        q_h, k_h = heads(q, q_bias), heads(k, k_bias)
        qk = op.ReduceSum(op.Mul(q_h, k_h), [-1], keepdims=0)  # (B, T, H)

        # Trapezoid weights, (B, T, H). The last token's shifted weight is 0:
        # its next step is applied by the following call, from k_state/v_state.
        dt_t = op.Transpose(f32(dt), perm=[0, 2, 1])
        trap_s = op.Sigmoid(op.Transpose(f32(trap), perm=[0, 2, 1]))
        gamma = op.Mul(dt_t, trap_s)
        half = op.Mul(dt_t, op.Sub(op.Constant(value_float=1.0), trap_s))
        shifted = op.Pad(op.Slice(half, [1], [INT64_MAX], [1]), [0, 0, 0, 0, 1, 0])
        scale = op.Add(gamma, shifted)

        new_angle_state = None
        if self.num_angles:
            rate = op.Mul(op.Tanh(f32(angles)), op.Constant(value_float=math.pi))
            ang = op.CumSum(op.Mul(rate, op.Unsqueeze(dt_t, [-1])), op.Constant(value_int=1))
            if has_state:
                ang = op.Add(ang, op.Unsqueeze(f32(angle_state), [1]))
            last = op.Squeeze(op.Slice(ang, [-1], [INT64_MAX], [1]), [1])
            two_pi = op.Constant(value_float=2 * math.pi)
            new_angle_state = op.Sub(last, op.Mul(two_pi, op.Floor(op.Div(last, two_pi))))
            if self.num_angles < dqk // 2:
                ang = op.Pad(ang, [0, 0, 0, 0, 0, 0, 0, dqk // 2 - self.num_angles])
            cos, sin = op.Cos(ang), op.Sin(ang)

            def rotate(x):  # adjacent pairs (2i, 2i+1), as mamba-ssm
                pairs = op.Reshape(x, [0, 0, h, dqk // 2, 2])
                x0, x1 = op.Split(pairs, axis=-1, num_outputs=2, _outputs=2)
                x0, x1 = op.Squeeze(x0, [-1]), op.Squeeze(x1, [-1])
                r0 = op.Sub(op.Mul(x0, cos), op.Mul(x1, sin))
                r1 = op.Add(op.Mul(x0, sin), op.Mul(x1, cos))
                pair = op.Concat(op.Unsqueeze(r0, [-1]), op.Unsqueeze(r1, [-1]), axis=-1)
                return op.Reshape(pair, [0, 0, h, dqk])

            q_r, k_r = rotate(q_h), rotate(k_h)
        else:
            q_r, k_r = q_h, k_h

        v_f = f32(v)
        past = None
        if has_state:
            # The previous token's trapezoid half-step, weighted by this call's first dt/trap.
            first = op.Squeeze(op.Slice(half, [0], [1], [1]), [1])
            first = op.Unsqueeze(first, [-1, -2])  # (B, H, 1, 1)
            outer = op.Mul(op.Unsqueeze(f32(k_state), [-1]), op.Unsqueeze(f32(v_state), [-2]))
            past = op.Add(f32(ssm_state), op.Mul(first, outer))

        la, new_ssm_state = op.LinearAttention(
            op.Reshape(q_r, [0, 0, h * dqk]),
            op.Reshape(op.Mul(k_r, op.Unsqueeze(scale, [-1])), [0, 0, h * dqk]),
            op.Reshape(v_f, [0, 0, h * dv]),
            past,
            op.Transpose(f32(adt), perm=[0, 2, 1]),
            scale=1.0,
            q_num_heads=h,
            kv_num_heads=h,
            update_rule="gated",
            chunk_size=self.chunk_size,
            _domain="com.microsoft",
            _outputs=2,
        )
        out = op.Reshape(la, [0, 0, h, dv])

        # The kernel's diagonal is gamma_t q.k; LinearAttention's is scale_t q.k.
        diag = op.Neg(op.Mul(shifted, qk))
        if d is not None:
            diag = op.Add(diag, f32(d))
        out = op.Add(out, op.Mul(op.Unsqueeze(diag, [-1]), v_f))
        if z is not None:
            out = op.Mul(out, op.Swish(f32(z)))

        new_k_state = op.Squeeze(op.Slice(k_r, [-1], [INT64_MAX], [1]), [1])
        new_v_state = op.Squeeze(op.Slice(v_f, [-1], [INT64_MAX], [1]), [1])
        return out, new_ssm_state, new_k_state, new_v_state, new_angle_state
