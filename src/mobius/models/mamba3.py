# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Mamba-3 (SISO) causal language model.

Each layer is a pre-norm residual block with a Mamba-3 mixer, then a gated
MLP:

    h = h + Mamba3Mixer(RMSNorm(h))
    h = h + GatedMLP(RMSNorm(h))          (when intermediate_size > 0)

The mixer projects the input once into ``[z, x, B, C, dt, A, trap, angles]``,
RMS-normalizes B and C, derives the decay and time step, and runs the scan with
:class:`~mobius.components.Mamba3SISOScan` (one ``LinearAttention`` node).
There is no convolution. Like Mamba2, the model carries recurrent state instead
of a KV cache, and needs no attention mask or position IDs.

State per layer:
    angle_state: (batch, num_heads, num_rope_angles)
    ssm_state:   (batch, num_heads, state_size, head_dim)
    k_state:     (batch, num_heads, state_size)
    v_state:     (batch, num_heads, head_dim)

Reference: ``mamba_ssm.models.mixer_seq_simple.MambaLMHeadModel`` with
``mamba_ssm.modules.mamba3.Mamba3`` layers (state-spaces/mamba main), as in
the ``state-spaces/mamba3-siso-*`` checkpoints.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import onnx_ir as ir
import torch
from onnxscript import OpBuilder, nn

from mobius._configs import Mamba3Config
from mobius.components import Embedding, Linear, Mamba3SISOScan, RMSNorm

if TYPE_CHECKING:
    from collections.abc import Sequence

# One layer's recurrent state: (angle_state, ssm_state, k_state, v_state).
Mamba3State = tuple[ir.Value, ir.Value, ir.Value, ir.Value]


class Mamba3Mixer(nn.Module):
    """Mamba-3 SISO mixer: input projection, scan inputs, scan, output projection.

    Parameter names follow ``mamba_ssm.modules.mamba3.Mamba3``; ``B_bias`` and
    ``C_bias`` drop the MIMO rank axis, which is 1 for SISO.
    """

    def __init__(self, config: Mamba3Config):
        super().__init__()
        h, p, n, g = config.num_heads, config.head_dim, config.state_size, config.n_groups
        self.num_heads = h
        self.head_dim = p
        self.state_size = n
        self.n_groups = g
        self.num_rope_angles = config.num_rope_angles
        self.a_floor = config.a_floor
        self.d_inner = h * p
        # in_proj order: [z, x, B, C, dd_dt, dd_A, trap, angles]
        self.splits = [
            self.d_inner,
            self.d_inner,
            g * n,
            g * n,
            h,
            h,
            h,
            config.num_rope_angles,
        ]
        self.in_proj = Linear(config.hidden_size, sum(self.splits), bias=False)
        self.dt_bias = nn.Parameter([h])
        self.B_bias = nn.Parameter([h, n])
        self.C_bias = nn.Parameter([h, n])
        self.B_norm = RMSNorm(n, eps=1e-5)
        self.C_norm = RMSNorm(n, eps=1e-5)
        self.D = nn.Parameter([h])
        self.out_proj = Linear(self.d_inner, config.hidden_size, bias=False)
        self.scan = Mamba3SISOScan(
            num_heads=h,
            num_qk_heads=g,
            qk_head_dim=n,
            v_head_dim=p,
            num_angles=config.num_rope_angles,
            chunk_size=config.chunk_size,
        )

    def forward(
        self, op: OpBuilder, hidden_states: ir.Value, state: Mamba3State
    ) -> tuple[ir.Value, Mamba3State]:
        """Run the mixer.

        Args:
            op: ONNX op builder.
            hidden_states: (batch, seq_len, hidden_size), already normalized.
            state: The layer's (angle_state, ssm_state, k_state, v_state).

        Returns:
            output: (batch, seq_len, hidden_size)
            new_state: The updated (angle_state, ssm_state, k_state, v_state).
        """
        h, p, n, g = self.num_heads, self.head_dim, self.state_size, self.n_groups
        z, x, b, c, dd_dt, dd_a, trap, angles = op.Split(
            self.in_proj(op, hidden_states), self.splits, axis=-1, _outputs=8
        )
        z = op.Reshape(z, [0, 0, h, p])  # (batch, seq, H, P)
        x = op.Reshape(x, [0, 0, h, p])  # (batch, seq, H, P)
        # B and C, RMS-normalized over the state dimension: (batch, seq, G, N)
        b = self.B_norm(op, op.Reshape(b, [0, 0, g, n]))
        c = self.C_norm(op, op.Reshape(c, [0, 0, g, n]))

        # Data-dependent decay A = -heavy_tail(dd_A), at most -A_floor, with
        # heavy_tail(u) = u + 1 for u >= 0 and 1 / (1 - u) for u < 0.
        zero = op.Constant(value_float=0.0)
        one = op.Constant(value_float=1.0)
        neg = op.Min(dd_a, zero)
        heavy_tail = op.Add(op.Max(dd_a, zero), op.Reciprocal(op.Sub(one, neg)))
        a = op.Min(op.Neg(heavy_tail), op.Constant(value_float=-self.a_floor))
        dt = op.Softplus(op.Add(dd_dt, self.dt_bias))  # (batch, seq, H)
        adt = op.Mul(a, dt)

        # The scan takes per-head scalars as (batch, H, seq) and one set of
        # rotary angle rates per head: (batch, seq, H, num_rope_angles).
        angles = op.Expand(op.Unsqueeze(angles, [2]), [1, 1, h, 1])
        out, ssm_state, k_state, v_state, angle_state = self.scan(
            op,
            q=c,
            k=b,
            v=x,
            adt=op.Transpose(adt, perm=[0, 2, 1]),
            dt=op.Transpose(dt, perm=[0, 2, 1]),
            trap=op.Transpose(trap, perm=[0, 2, 1]),
            q_bias=self.C_bias,
            k_bias=self.B_bias,
            angles=angles,
            d=self.D,
            z=z,
            angle_state=state[0],
            ssm_state=state[1],
            k_state=state[2],
            v_state=state[3],
        )
        out = self.out_proj(op, op.Reshape(out, [0, 0, h * p]))  # (batch, seq, hidden)
        return out, (angle_state, ssm_state, k_state, v_state)


class Mamba3GatedMLP(nn.Module):
    """``mamba_ssm.modules.mlp.GatedMLP``: ``fc2(y * silu(gate))``, ``[y, gate] = fc1(x)``."""

    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.intermediate_size = intermediate_size
        self.fc1 = Linear(hidden_size, 2 * intermediate_size, bias=False)
        self.fc2 = Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, op: OpBuilder, hidden_states: ir.Value) -> ir.Value:
        y, gate = op.Split(
            self.fc1(op, hidden_states),
            [self.intermediate_size, self.intermediate_size],
            axis=-1,
            _outputs=2,
        )
        return self.fc2(op, op.Mul(y, op.Swish(gate)))


class Mamba3Block(nn.Module):
    """One layer: ``norm -> mixer -> add``, then ``norm2 -> mlp -> add``.

    mamba-ssm fuses each residual add into the next norm; the result is the
    same pre-norm residual stream.
    """

    def __init__(self, config: Mamba3Config):
        super().__init__()
        self.norm = RMSNorm(config.hidden_size, eps=config.layer_norm_epsilon)
        self.mixer = Mamba3Mixer(config)
        self.norm2: RMSNorm | None = None
        self.mlp: Mamba3GatedMLP | None = None
        if config.intermediate_size:
            self.norm2 = RMSNorm(config.hidden_size, eps=config.layer_norm_epsilon)
            self.mlp = Mamba3GatedMLP(config.hidden_size, config.intermediate_size)

    def forward(
        self, op: OpBuilder, hidden_states: ir.Value, state: Mamba3State
    ) -> tuple[ir.Value, Mamba3State]:
        mixed, new_state = self.mixer(op, self.norm(op, hidden_states), state)
        hidden_states = op.Add(hidden_states, mixed)
        if self.mlp is not None and self.norm2 is not None:
            hidden_states = op.Add(hidden_states, self.mlp(op, self.norm2(op, hidden_states)))
        return hidden_states, new_state


class Mamba3Backbone(nn.Module):
    """``MixerModel``: embedding -> N x Mamba3Block -> final RMSNorm."""

    def __init__(self, config: Mamba3Config):
        super().__init__()
        self.embedding = Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [Mamba3Block(config) for _ in range(config.num_hidden_layers)]
        )
        self.norm_f = RMSNorm(config.hidden_size, eps=config.layer_norm_epsilon)

    def forward(
        self, op: OpBuilder, input_ids: ir.Value, past_states: Sequence[Mamba3State]
    ) -> tuple[ir.Value, list[Mamba3State]]:
        hidden_states = self.embedding(op, input_ids)  # (batch, seq, hidden)
        present_states = []
        for layer, state in zip(self.layers, past_states):
            hidden_states, new_state = layer(op, hidden_states, state)
            present_states.append(new_state)
        return self.norm_f(op, hidden_states), present_states


class Mamba3CausalLMModel(nn.Module):
    """Mamba-3 SISO causal language model (mamba-ssm ``MambaLMHeadModel``).

    Pure SSM: every layer is a Mamba-3 SISO mixer followed by a gated MLP, with
    no attention. Prefill and decode share one graph; each layer carries
    ``angle_state``, ``ssm_state``, ``k_state`` and ``v_state`` instead of a KV
    cache. Only float32 is supported.

    Reference: ``mamba_ssm.models.mixer_seq_simple.MambaLMHeadModel`` with
    ``ssm_cfg={"layer": "Mamba3"}``, e.g. ``state-spaces/mamba3-siso-187m``.
    """

    default_task: str = "ssm3-text-generation"
    category: str = "Text Generation"
    config_class: type = Mamba3Config

    def __init__(self, config: Mamba3Config):
        super().__init__()
        self.config = config
        self.backbone = Mamba3Backbone(config)
        self.lm_head = Linear(config.hidden_size, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.backbone.embedding.weight

    def forward(
        self, op: OpBuilder, input_ids: ir.Value, past_states: Sequence[Mamba3State]
    ) -> tuple[ir.Value, list[Mamba3State]]:
        """Forward pass.

        Args:
            op: ONNX op builder.
            input_ids: (batch, seq_len)
            past_states: Per-layer (angle_state, ssm_state, k_state, v_state).

        Returns:
            logits: (batch, seq_len, vocab_size)
            present_states: Per-layer updated states, in the same order.
        """
        hidden_states, present_states = self.backbone(op, input_ids, past_states)
        return self.lm_head(op, hidden_states), present_states

    def preprocess_weights(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """Map mamba-ssm ``MambaLMHeadModel`` weights to ONNX names.

        Names match except that ``B_bias``/``C_bias`` are stored as
        (num_heads, 1, state_size), with a MIMO rank axis that is 1 for SISO.
        """
        for key in list(state_dict):
            if key.endswith((".mixer.B_bias", ".mixer.C_bias")):
                state_dict[key] = state_dict[key].squeeze(1)
        if self.config.tie_word_embeddings:
            if "backbone.embedding.weight" not in state_dict:
                state_dict["backbone.embedding.weight"] = state_dict["lm_head.weight"]
            state_dict.pop("lm_head.weight", None)
        return state_dict
