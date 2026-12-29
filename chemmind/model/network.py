"""ChemMindNet — full forward chain (spec §1 phases 1a-5)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from chemmind.config import ModelConfig
from chemmind.model.char_cnn import ByteCharCNN
from chemmind.model.context import (
    DilatedContextCNN,
    PreLNAttentionBlock,
    SelfAttentionBlock,
)
from chemmind.model.heads import MentionnessHead, PolyabsAdapter, SpanClassifier
from chemmind.taxonomy import CLASS_TO_INDEX
from chemmind.model.spans import BoundedSpanBuilder
from chemmind.model.subword import SubwordHashEncoder


@dataclass(frozen=True)
class SpanOutput:
    span_logits: torch.Tensor  # (B, K, C), K = T * L_max
    span_mask: torch.Tensor  # (B, K) bool — valid candidate spans
    mention_logits: torch.Tensor  # (B, T, 1)
    l_max: int
    t: int  # sequence length axis of span_mask/span_logits


class ChemMindNet(nn.Module):
    def __init__(self, config: ModelConfig | None = None):
        super().__init__()
        self.config = config or ModelConfig()
        cfg = self.config
        self.subword = SubwordHashEncoder(cfg.num_buckets, cfg.d_w, cfg.subword_dropout)
        self.char_cnn = ByteCharCNN(cfg.d_c, cfg.max_bytes, cfg.char_dropout, cfg.char_kernels)
        self.context = DilatedContextCNN(cfg.d_in, cfg.d_h, cfg.dilations, cfg.context_dropout)
        # V3.3.0 — one lightweight MHSA layer on the CNN context (h: B, T, D_h),
        # between the ID-CNN blocks and the mention/span heads. Optional so
        # pre-V3.3.0 checkpoints (use_mhsa=False) still load strictly.
        self.mhsa = (
            SelfAttentionBlock(cfg.d_h, cfg.mhsa_heads, cfg.mhsa_dropout)
            if cfg.use_mhsa else None
        )
        # V3.10 Phase 2 — clean Pre-LN MHSA with zero-init residual gate(s), in
        # a SEPARATE state_dict slot (mhsa_preln.*) so it never collides with the
        # Post-LN ``mhsa`` above and pre-V3.10 checkpoints load strictly. gate=0
        # => identity at step 0 (zero shock on an SSL-init backbone).
        self.mhsa_preln = (
            PreLNAttentionBlock(
                cfg.d_h, cfg.mhsa_heads, cfg.mhsa_dropout,
                ffn_dim=cfg.mhsa_ffn_dim, zero_init_gate=cfg.mhsa_zero_init_gate,
            )
            if cfg.mhsa_pre_ln else None
        )
        self.mention_head = MentionnessHead(cfg.d_h)
        self.spans = BoundedSpanBuilder(
            cfg.l_max, cfg.d_h, cfg.len_emb_dim, cfg.num_dataset_biases, cfg.span_dropout,
            span_bottleneck=cfg.span_bottleneck, span_interaction=cfg.span_interaction,
            span_interior_dim=cfg.span_interior_dim,
        )
        self.classifier = SpanClassifier(cfg.d_span, cfg.num_classes, cfg.span_dropout)
        # V3.5 — optional residual ORGANIC adapter (zero-init => identity at
        # init). Absent (None) when use_polyabs_head=False so pre-V3.5
        # checkpoints load strictly.
        self.polyabs_head = (
            PolyabsAdapter(cfg.d_span, cfg.num_classes, cfg.polyabs_bottleneck, cfg.span_dropout)
            if cfg.use_polyabs_head
            else None
        )

    def encode(self, buckets: torch.Tensor, byte_ids: torch.Tensor) -> torch.Tensor:
        """Backbone only: subword + char-CNN + ID-CNN context (+ MHSA) -> h (B, T, D_h).

        Shared by ``forward`` (span/mention heads) and SSL pretraining
        (``scripts/pretrain_ssl.py`` attaches a temporary prediction head on h).
        """
        x_sub = self.subword(buckets)
        x_char = self.char_cnn(byte_ids)
        h = self.context(torch.cat([x_sub, x_char], dim=-1))  # (B, T, D_h)
        if self.mhsa is not None:
            h = self.mhsa(h)  # (B, T, D_h) — global token mixing
        if self.mhsa_preln is not None:
            h = self.mhsa_preln(h)  # (B, T, D_h) — gated Pre-LN global mixing
        return h

    def forward(
        self,
        buckets: torch.Tensor,
        byte_ids: torch.Tensor,
        seq_len: torch.Tensor,
        dataset_id: torch.Tensor | None = None,
        polyabs_mask: torch.Tensor | None = None,
    ) -> SpanOutput:
        """buckets: (B, T, S) long; byte_ids: (B, T, W) long; seq_len: (B,) long.

        polyabs_mask: (B,) bool — True for rows routed through the PolyabsAdapter
        (polymerabstracts + polydb-organic). For those rows the general
        classifier's ORGANIC channel is DETACHED and the adapter residual added,
        so general-ORGANIC (bc5cdr/biomaterials/chemu) and polyabs-ORGANIC never
        share gradients. None / all-False => general head only (V3.4.0 path).
        """
        h = self.encode(buckets, byte_ids)  # (B, T, D_h) backbone
        mention_logits = self.mention_head(h)
        span_feats, span_mask = self.spans(h, seq_len, dataset_id)
        span_logits = self.classifier(span_feats)
        if (
            self.polyabs_head is not None
            and polyabs_mask is not None
            and bool(polyabs_mask.any())
        ):
            org = CLASS_TO_INDEX["ORGANIC"]
            row = polyabs_mask.view(-1, 1, 1)
            # Detach general ORGANIC on polyabs rows: the ORGANIC gradient there
            # flows ONLY to the adapter (decoupling from general-ORGANIC weights).
            gen_org = torch.where(
                row,
                span_logits[..., org : org + 1].detach(),
                span_logits[..., org : org + 1],
            )
            base = torch.cat(
                [span_logits[..., :org], gen_org, span_logits[..., org + 1 :]], dim=-1
            )
            # V3.6 — adapter on POLYABS ROWS ONLY (index_select -> adapter ->
            # scatter into a zero residual). Numerically identical to running the
            # adapter on all rows and masking with ``row`` (the residual was
            # already zeroed there), but the adapter skips general-row compute.
            poly_idx = polyabs_mask.nonzero(as_tuple=True)[0]
            resid_poly = self.polyabs_head(span_feats.index_select(0, poly_idx))
            residual = base.new_zeros(base.shape).index_copy(0, poly_idx, resid_poly)
            span_logits = base + residual
        return SpanOutput(
            span_logits=span_logits,
            span_mask=span_mask,
            mention_logits=mention_logits,
            l_max=self.config.l_max,
            t=h.shape[1],
        )


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())