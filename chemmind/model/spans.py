"""Phase 4 — bounded span builder + span interaction (spec §1).

Spans of length L in 1..L_max with features ``[h_t ; h_{t+L-1} ; emb_L]``.
A single local Conv2d interaction layer runs over the ``(T, L_max)`` grid
(ADR-3). Span index convention used identically by collate and decoder:

    idx = start * L_max + (length - 1)

Dataset-bias embedding is applied during training only; inference passes
``dataset_id=None`` (spec: "Inf: senza bias dataset_id").
"""

from __future__ import annotations

import torch
from torch import nn


class SpanBottleneck(nn.Module):
    """V3.10 residual bottleneck replacing the dense ``d_span->d_span`` 3x3 Conv2d.

    The V3.8 ``spans.interaction`` is ``Conv2d(528, 528, k=3)`` = 2.50M params
    (~56% of the 4.48M backbone) and the dominant MAC cost. This block cuts it
    to ``Conv2d(d,b,1) -> GELU -> Conv2d(b,b,3) -> GELU -> Conv2d(b,d,1)`` plus a
    residual ``x + out`` (bottleneck width ``b``, e.g. 192 => ~0.54M params).
    Only Conv2d/GELU/add — ONNX-export safe and traceable, so the export view
    (``chemmind/export/onnx_view.py``) reuses this exact module and the release
    state_dict loads with identical parameter names under ``strict=True``.
    """

    def __init__(self, d_span: int, bottleneck: int):
        super().__init__()
        b = bottleneck
        self.reduce = nn.Conv2d(d_span, b, kernel_size=1)
        self.mid = nn.Conv2d(b, b, kernel_size=3, padding=1)
        self.expand = nn.Conv2d(b, d_span, kernel_size=1)
        self.gelu = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.gelu(self.reduce(x))
        h = self.gelu(self.mid(h))
        h = self.expand(h)
        return x + h


class SpanDepthwiseSeparable(nn.Module):
    """V3.10 depthwise-separable interaction — no rank bottleneck on the 528 channels.

    :class:`SpanBottleneck` compresses ``d_span -> b -> d_span`` (a rank ``b`` wall).
    This keeps every channel: ``Conv2d(d, d, 3, groups=d)`` (depthwise — one 3x3
    filter per channel, ``d*9`` params) -> GELU -> ``Conv2d(d, d, 1)`` (pointwise
    channel mixing, ``d*d`` params) + residual ``x + h``. ~284k params vs 2.51M
    dense and ~535k bottleneck(192). Only Conv2d/GELU/add — a grouped Conv2d is a
    standard ONNX ``Conv`` (group attr), so the export view reuses this module and
    releases load ``strict=True`` with identical parameter names.
    """

    def __init__(self, d_span: int):
        super().__init__()
        self.depthwise = nn.Conv2d(d_span, d_span, kernel_size=3, padding=1, groups=d_span)
        self.pointwise = nn.Conv2d(d_span, d_span, kernel_size=1)
        self.gelu = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.gelu(self.depthwise(x))
        h = self.pointwise(h)
        return x + h


def build_span_interaction(d_span: int, span_interaction: str,
                           span_bottleneck: int | None) -> nn.Module:
    """Resolve the ``spans.interaction`` block from ``(mode, bottleneck width)``.

    ``span_interaction``: ``"dense"`` (V3.0-V3.8 default, ``Conv2d(d,d,3)``),
    ``"bottleneck"`` (:class:`SpanBottleneck`, width ``span_bottleneck``), or
    ``"dwsep"`` (:class:`SpanDepthwiseSeparable`). Back-compat: a non-None
    ``span_bottleneck`` (b192/b256 configs that predate ``span_interaction``)
    still resolves to :class:`SpanBottleneck`; ``"dense"`` with
    ``span_bottleneck=None`` is byte-identical to V3.8 => strict state_dict load.
    """
    if span_interaction == "dwsep":
        return SpanDepthwiseSeparable(d_span)
    if span_interaction == "bottleneck" or span_bottleneck is not None:
        if span_bottleneck is None:
            raise ValueError("span_interaction='bottleneck' requires a span_bottleneck width")
        return SpanBottleneck(d_span, span_bottleneck)
    if span_interaction == "dense":
        return nn.Conv2d(d_span, d_span, kernel_size=3, padding=1)
    raise ValueError(
        f"unknown span_interaction {span_interaction!r} (want dense|bottleneck|dwsep)")


def interior_span_mean(h: torch.Tensor, l_max: int) -> torch.Tensor:
    """Exact interior span mean ``mean(h[start:start+L])`` for every span
    ``(start, L)``, ``L = 1..l_max``, via an inclusive prefix-sum.

    ONNX-safe by construction (``CumSum`` + ``Gather``/``index_select`` + ``Clip``
    + ``Mul``/``Sub``/``Div`` — no Python loop over ``L``, no dynamic-dim slice of a
    ``(B, T, L, D)`` grid), so :mod:`chemmind.export.onnx_view` reuses it verbatim
    and the dynamo exporter traces it with dynamic ``T``.

    ``h``: ``(B, T, D)``. Returns ``(B, T, L, D)`` with
    ``out[b, t, i] = mean(h[b, t : t+i+1])`` for every fillable cell
    (``t + i + 1 <= T``). Cells outside the fill region (``t + i + 1 > T``) hold a
    clamped partial sum and **must be masked by the caller** (the span builders zero
    them so the 3x3 interaction never mixes padding into a valid span).

    Float note: ``c[end] - c[prev]`` matches a per-span ``h[t:t+L].mean()`` reference
    to float32 addition order (~1e-6, inside the 1e-4 ONNX parity contract), not
    bitwise — a prefix-sum difference is not bit-identical to a direct slice sum.
    """
    b, t, d = h.shape
    c = torch.cumsum(h, dim=1)  # inclusive prefix sum: c[:, j] = sum(h[:, :j+1])
    start = torch.arange(t, device=h.device)  # (T,) start-token index
    length = torch.arange(l_max, device=h.device)  # (L,) i = L - 1
    # sum(h[t : t+L]) = c[t+L-1] - c[t-1] with c[-1] := 0, L = length+1. Clamp keeps
    # Gather in range; non-fillable cells (t+L > T) get a clamped partial sum.
    end_pos = (start.unsqueeze(1) + length.unsqueeze(0)).clamp(max=t - 1)  # (T, L)
    prev_pos = (start - 1).clamp(min=0)  # (T,) max(t-1, 0)
    end_sel = c.index_select(1, end_pos.reshape(-1)).view(b, t, l_max, d)  # (B,T,L,D)
    prev_sel = c.index_select(1, prev_pos).unsqueeze(2)  # (B, T, 1, D)
    has_prev = (start != 0).to(h.dtype).view(1, t, 1, 1)  # (1, T, 1, 1)
    sums = end_sel - prev_sel * has_prev  # (B, T, L, D)
    denom = (length + 1).view(1, 1, l_max, 1).to(h.dtype)  # (1, 1, L, 1) = L
    return sums / denom


class BoundedSpanBuilder(nn.Module):
    def __init__(
        self,
        l_max: int = 6,
        d_h: int = 256,
        len_emb_dim: int = 16,
        num_dataset_biases: int = 8,
        dropout: float = 0.15,
        span_bottleneck: int | None = None,
        span_interaction: str = "dense",
        span_interior_dim: int = 0,
    ):
        super().__init__()
        self.l_max = l_max
        self.d_h = d_h
        self.len_emb_dim = len_emb_dim
        self.d_span_base = 2 * d_h + len_emb_dim
        self.d_span = self.d_span_base + span_interior_dim
        self.span_interior_dim = span_interior_dim
        self.len_emb = nn.Embedding(l_max + 1, len_emb_dim, padding_idx=0)
        # V3.10 Phase 2 — interior span mean-pooling projection (opt-in). Absent when
        # span_interior_dim == 0 so pre-Phase-2 checkpoints load strictly.
        if span_interior_dim > 0:
            self.interior_proj = nn.Linear(d_h, span_interior_dim)
        # V3.10: ``span_interaction`` picks the block (dense|bottleneck|dwsep); a
        # non-None ``span_bottleneck`` (b192/b256 configs predating the selector)
        # still resolves to SpanBottleneck. "dense" + span_bottleneck=None is
        # byte-identical to V3.0-V3.8 => strict state_dict load of old checkpoints.
        self.interaction = build_span_interaction(
            self.d_span, span_interaction, span_bottleneck)
        self.gelu = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        # Row ``num_dataset_biases`` is the zero "none" row (padding_idx).
        self.dataset_bias = nn.Embedding(
            num_dataset_biases + 1, self.d_span, padding_idx=num_dataset_biases
        )

    def forward(
        self,
        h: torch.Tensor,
        seq_len: torch.Tensor,
        dataset_id: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """h: (B, T, D_h), seq_len: (B,) real token counts.

        Returns (spans (B, T*L_max, D_span), span_mask (B, T*L_max) bool).
        """
        b, t, _ = h.shape
        l = self.l_max
        device = h.device
        grid = h.new_zeros((b, t, l, self.d_span))
        valid = torch.zeros((b, t, l), dtype=torch.bool, device=device)

        len_emb = self.len_emb(torch.arange(1, l + 1, device=device))  # (L, D_len)
        for i in range(l):
            length = i + 1
            n = t - length + 1  # valid starts for this length
            if n <= 0:
                continue
            starts = h[:, :n]  # h_t
            ends = h[:, length - 1:]  # h_{t+L-1}
            grid[:, :n, i, :self.d_span_base] = torch.cat(
                [starts, ends, len_emb[i].view(1, 1, -1).expand(b, n, -1)], dim=-1
            )
            valid[:, :n, i] = True

        # V3.10 Phase 2 — interior span mean-pooling (opt-in, span_interior_dim > 0):
        # exact mean of h[start:start+L] via prefix-sum (interior_span_mean), projected
        # d_h -> interior_dim, appended as the span-feature tail. Cells outside the
        # fill region (t + L > T) are zeroed so the 3x3 interaction never mixes padding
        # into valid spans (matches the h_start/h_end zeroing above).
        if self.span_interior_dim > 0:
            pool = nn.functional.gelu(self.interior_proj(interior_span_mean(h, l)))
            fill = (torch.arange(t, device=device).unsqueeze(1)
                    + torch.arange(l, device=device).unsqueeze(0)) < t  # (T, L): t+i < T
            pool = pool * fill.view(1, t, l, 1).to(pool.dtype)
            grid[:, :, :, self.d_span_base:] = pool

        # A span (t, L) is valid iff its last token (index t+L-1) is a real
        # (non-padding) token: t + L - 1 < seq_len.
        t_idx = torch.arange(t, device=device).view(1, t, 1)  # (1, T, 1)
        len_idx = torch.arange(l, device=device).view(1, 1, l)  # (1, 1, L)
        within_seq = (t_idx + len_idx) < seq_len.view(b, 1, 1)  # (B, T, L)
        valid &= within_seq

        # Local Conv2d interaction over the (T, L_max) grid.
        x = self.interaction(grid.permute(0, 3, 1, 2))  # (B, D, T, L)
        x = self.gelu(x)
        x = x.permute(0, 2, 3, 1).reshape(b, t * l, self.d_span)  # (B, K, D)
        span_mask = valid.reshape(b, t * l)
        x = x * span_mask.unsqueeze(-1)  # zero out invalid candidates

        if dataset_id is not None and self.training:
            x = x + self.dataset_bias(dataset_id).unsqueeze(1)
        return self.dropout(x), span_mask