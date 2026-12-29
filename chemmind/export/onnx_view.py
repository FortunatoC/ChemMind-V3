"""Export-only ONNX view of ChemMindNet (HF bundle, V3.8.0+).

torch 2.16's dynamo ONNX exporter cannot trace dynamic-dim slices, ``index_put``
or dynamically-sized ``F.pad`` — the ops :class:`chemmind.model.spans.BoundedSpanBuilder`
relies on for its per-length fill loop. This module swaps in an ONNX-traceable
span builder with identical eval/float32 semantics (``arange`` + ``index_select``
+ masked ``cat``/``stack``); every other submodule is reused verbatim — the
release's ``embedding_bag``, the Conv1d/GELU/LayerNorm context chain and the
heads all export cleanly (verified bit-exact on the subword encoder).

The training/PyTorch path (``chemmind.model.*``) is NOT modified: this view is
built from a trained ``ChemMindNet`` via :meth:`ExportChemMindNet.from_chemmind`
(identical parameter names, ``strict=True`` load) and exists only for export.

Parity contract: ``max |Δlogit| < 1e-4`` (CPU float32) across variable
batch/seq/subwords/bytes, general and polyabs schemas — enforced by
``tests/unit/test_export_parity.py``.

Graph contract (dynamic axes: ``batch``, ``seq``, ``subwords``, ``bytes``)::

    inputs:  buckets (B,T,S) int64 · byte_ids (B,T,W) int64 · seq_len (B,) int64
             · polyabs_mask (B,) bool
    outputs: span_logits (B,T*l_max,num_classes) float32
             · span_mask (B,T*l_max) bool
             · mention_logits (B,T,1) float32
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from chemmind.config import ModelConfig
from chemmind.model.char_cnn import ByteCharCNN
from chemmind.model.context import DilatedContextCNN, PreLNAttentionBlock
from chemmind.model.heads import MentionnessHead, PolyabsAdapter, SpanClassifier
from chemmind.model.network import ChemMindNet
from chemmind.model.spans import build_span_interaction, interior_span_mean
from chemmind.model.subword import SubwordHashEncoder


class ExportBoundedSpanBuilder(nn.Module):
    """ONNX-traceable stand-in for :class:`chemmind.model.spans.BoundedSpanBuilder`.

    Same parameter names (``len_emb`` / ``interaction`` / ``dataset_bias``) so a
    release state_dict loads strictly; ``dataset_bias`` is registered for
    compatibility but unused at inference (``dataset_id=None``, spec §1 phase 4).

    Forward mirrors the original fill exactly: ``grid[b, t, i]`` is
    ``[h_t, h_{t+i}, len_emb[i+1]]`` for ``t < T - i`` (span fully inside the
    padded sequence) and ALL-ZEROS otherwise — the 3x3 Conv2d interaction mixes
    neighbours before masking, so the pre-conv zeroing must match the original
    fill region cell-for-cell (padding-token cells must not leak into valid
    spans). The original writes that region with dynamic slices + ``index_put``
    (untraced by torch 2.16); here the same region is produced by ``arange`` +
    ``index_select`` + masked ``cat``/``stack``, which the dynamo exporter traces
    with dynamic ``T``.
    """

    def __init__(
        self,
        l_max: int = 12,
        d_h: int = 256,
        len_emb_dim: int = 16,
        num_dataset_biases: int = 8,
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
        # Same projection as the training builder (identical param name => strict load).
        if span_interior_dim > 0:
            self.interior_proj = nn.Linear(d_h, span_interior_dim)
        # Same interaction module as the training builder (shared build_span_interaction
        # => identical parameter names, so a bottleneck/dwsep release loads strict=True).
        self.interaction = build_span_interaction(
            self.d_span, span_interaction, span_bottleneck)
        # Row ``num_dataset_biases`` is the zero "none" row (padding_idx).
        self.dataset_bias = nn.Embedding(
            num_dataset_biases + 1, self.d_span, padding_idx=num_dataset_biases
        )

    def forward(
        self, h: torch.Tensor, seq_len: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """h: (B, T, D_h), seq_len: (B,) real token counts.

        Returns ``(span_feats (B, T*l_max, D_span), span_mask (B, T*l_max) bool)``.
        """
        b, t, _ = h.shape
        l_max = self.l_max
        idx = torch.arange(t, device=h.device)  # (T,) — ONNX Range, dynamic T
        # (L, D_len) — same static arange lookup as the original builder.
        len_emb = self.len_emb(torch.arange(1, l_max + 1, device=h.device))
        feats: list[torch.Tensor] = []
        fills: list[torch.Tensor] = []
        for i in range(l_max):
            pos = idx + i  # (T,) — end-token index of span (t, i+1)
            fill = pos < t  # (T,) — cell fillable: t < T - i (original fill region)
            fill_w = fill.to(h.dtype).unsqueeze(-1)  # (T, 1)
            starts = h * fill_w  # h_t, zeroed outside the fill region
            # pos is clamped only to keep Gather indices in range; inside the
            # fill region (t < T - i) it equals t + i exactly, so the masked
            # result is identical to the original h[:, i:] slice.
            ends = h.index_select(1, pos.clamp(max=t - 1)) * fill_w  # h_{t+i}
            emb = (
                len_emb[i]
                .view(1, 1, -1)
                .expand(b, t, -1)
                * fill_w  # zeroed outside the fill region (original: all-zero cell)
            )
            feats.append(torch.cat([starts, ends, emb], dim=-1))  # (B, T, D_span)
            fills.append(fill)
        grid = torch.stack(feats, dim=2)  # (B, T, L, D_span_base)
        # V3.10 Phase 2 — interior span mean-pooling (opt-in). Same prefix-sum +
        # projection as the training builder; cells outside the fill region (t + L > T)
        # are zeroed so the 3x3 interaction never mixes padding into valid spans.
        if self.span_interior_dim > 0:
            pool = nn.functional.gelu(self.interior_proj(interior_span_mean(h, l_max)))
            fill2d = (idx.unsqueeze(1)
                      + torch.arange(l_max, device=h.device).unsqueeze(0)) < t  # (T, L)
            pool = pool * fill2d.view(1, t, l_max, 1).to(pool.dtype)
            grid = torch.cat([grid, pool], dim=-1)  # (B, T, L, D_span)
        # A span (t, L) is valid iff its last token is real: t + L - 1 < seq_len
        # (original ``within_seq``), AND-ed with the fill region above.
        lengths0 = torch.arange(l_max, device=h.device)  # (L,)
        within = (idx.unsqueeze(1) + lengths0) < seq_len.unsqueeze(1).unsqueeze(2)
        valid = torch.stack(fills, dim=1) & within  # (T, L) & (B, T, L) -> (B, T, L)
        x = self.interaction(grid.permute(0, 3, 1, 2))  # (B, D_span, T, L)
        x = nn.functional.gelu(x)  # exact (erf) GELU, as nn.GELU()
        x = x.permute(0, 2, 3, 1).reshape(b, t * l_max, self.d_span)  # (B, K, D)
        span_mask = valid.reshape(b, t * l_max)
        return x * span_mask.unsqueeze(-1).to(x.dtype), span_mask


class ExportChemMindNet(nn.Module):
    """Inference-only mirror of :class:`chemmind.model.network.ChemMindNet`.

    Parameter names match ``ChemMindNet`` exactly (spans swapped for
    :class:`ExportBoundedSpanBuilder`), so a release state_dict loads with
    ``strict=True``. ``forward`` returns a plain tensor tuple (ONNX-friendly);
    the polyabs adapter runs on ALL rows and its residual is masked by
    ``polyabs_mask`` — numerically identical to the training path's
    ``index_select``/``index_copy`` under eval/no_grad (see the comment in
    ``ChemMindNet.forward``) and keeps the exported graph static (no
    data-dependent branch). All-False mask => general head, bit-comparable.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        if config.use_mhsa:
            raise NotImplementedError(
                "ONNX export view does not support use_mhsa=True (V3.8.0 uses CNN context)"
            )
        self.config = config
        cfg = config
        self.subword = SubwordHashEncoder(cfg.num_buckets, cfg.d_w, cfg.subword_dropout)
        self.char_cnn = ByteCharCNN(cfg.d_c, cfg.max_bytes, cfg.char_dropout, cfg.char_kernels)
        self.context = DilatedContextCNN(cfg.d_in, cfg.d_h, cfg.dilations, cfg.context_dropout)
        self.mhsa = None  # use_mhsa=False asserted above
        # V3.10 Phase 2 — gated Pre-LN MHSA (opt-in, separate slot). Pre-LN
        # attention + FFN export cleanly under dynamo (LayerNorm /
        # MultiheadAttention(need_weights=False) / GELU); the scalar residual
        # gate is a constant Mul at eval. None when mhsa_pre_ln=False (default),
        # so pre-V3.10 export graphs are byte-identical.
        self.mhsa_preln = (
            PreLNAttentionBlock(
                cfg.d_h, cfg.mhsa_heads, cfg.mhsa_dropout,
                ffn_dim=cfg.mhsa_ffn_dim, zero_init_gate=cfg.mhsa_zero_init_gate,
            )
            if cfg.mhsa_pre_ln else None
        )
        self.mention_head = MentionnessHead(cfg.d_h)
        self.spans = ExportBoundedSpanBuilder(
            cfg.l_max, cfg.d_h, cfg.len_emb_dim, cfg.num_dataset_biases,
            span_bottleneck=cfg.span_bottleneck, span_interaction=cfg.span_interaction,
            span_interior_dim=cfg.span_interior_dim,
        )
        self.classifier = SpanClassifier(cfg.d_span, cfg.num_classes, cfg.span_dropout)
        self.polyabs_head = (
            PolyabsAdapter(cfg.d_span, cfg.num_classes, cfg.polyabs_bottleneck, cfg.span_dropout)
            if cfg.use_polyabs_head
            else None
        )

    @classmethod
    def from_chemmind(cls, net: ChemMindNet) -> "ExportChemMindNet":
        """Build the view from a trained ChemMindNet (strict, by parameter name)."""
        view = cls(net.config)
        view.load_state_dict(net.state_dict(), strict=True)
        return view

    def encode(self, buckets: torch.Tensor, byte_ids: torch.Tensor) -> torch.Tensor:
        x_sub = self.subword(buckets)
        x_char = self.char_cnn(byte_ids)
        h = self.context(torch.cat([x_sub, x_char], dim=-1))  # (B, T, D_h)
        if self.mhsa_preln is not None:
            h = self.mhsa_preln(h)  # gated Pre-LN mixing (identity at gate=0)
        return h

    def forward(
        self,
        buckets: torch.Tensor,
        byte_ids: torch.Tensor,
        seq_len: torch.Tensor,
        polyabs_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.encode(buckets, byte_ids)
        mention_logits = self.mention_head(h)  # (B, T, 1)
        span_feats, span_mask = self.spans(h, seq_len)
        span_logits = self.classifier(span_feats)  # (B, K, C)
        if self.polyabs_head is not None:
            resid = self.polyabs_head(span_feats)  # (B, K, C)
            span_logits = (
                span_logits
                + resid * polyabs_mask.view(-1, 1, 1).to(span_logits.dtype)
            )
        return span_logits, span_mask, mention_logits


def example_inputs(
    config: ModelConfig, batch: int = 2, seq: int = 16, subwords: int = 8
) -> tuple[torch.Tensor, ...]:
    """Deterministic export example: one full row + one padded row, mixed polyabs."""
    g = torch.Generator().manual_seed(20261228)
    buckets = torch.randint(1, config.num_buckets, (batch, seq, subwords), generator=g)
    byte_ids = torch.randint(1, 257, (batch, seq, config.max_bytes), generator=g)
    seq_len = torch.tensor([seq, max(1, seq // 2)], dtype=torch.long)
    polyabs_mask = torch.tensor([True] + [False] * (batch - 1), dtype=torch.bool)
    return buckets, byte_ids, seq_len, polyabs_mask


def export_onnx(
    view: ExportChemMindNet,
    path: str | Path,
    *,
    opset_version: int | None = None,
    example: tuple[torch.Tensor, ...] | None = None,
) -> None:
    """Export the view to a single-file ONNX graph with dynamic axes.

    ``external_data=False`` keeps ``model.onnx`` self-contained (the ~70 MB
    float32 payload is far below the protobuf 2 GB limit). Opset defaults to
    the torch 2.16 exporter's choice; record it in the bundle manifest.
    """
    from torch.export import Dim

    if example is None:
        example = example_inputs(view.config)
    dynamic_shapes = {
        "buckets": {0: Dim("batch"), 1: Dim("seq"), 2: Dim("subwords")},
        "byte_ids": {0: Dim("batch"), 1: Dim("seq"), 2: Dim("bytes")},
        "seq_len": {0: Dim("batch")},
        "polyabs_mask": {0: Dim("batch")},
    }
    torch.onnx.export(
        view.eval(),
        example,
        str(path),
        dynamo=True,
        dynamic_shapes=dynamic_shapes,
        input_names=["buckets", "byte_ids", "seq_len", "polyabs_mask"],
        output_names=["span_logits", "span_mask", "mention_logits"],
        external_data=False,
        opset_version=opset_version,
    )