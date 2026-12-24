"""ChemMindNet — full forward chain (spec §1 phases 1a-5)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from chemmind.config import ModelConfig
from chemmind.model.char_cnn import ByteCharCNN
from chemmind.model.context import DilatedContextCNN, SelfAttentionBlock
from chemmind.model.heads import MentionnessHead, SpanClassifier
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
        self.char_cnn = ByteCharCNN(cfg.d_c, cfg.max_bytes, cfg.char_dropout)
        self.context = DilatedContextCNN(cfg.d_in, cfg.d_h, cfg.dilations, cfg.context_dropout)
        # V3.3.0 — one lightweight MHSA layer on the CNN context (h: B, T, D_h),
        # between the ID-CNN blocks and the mention/span heads. Optional so
        # pre-V3.3.0 checkpoints (use_mhsa=False) still load strictly.
        self.mhsa = (
            SelfAttentionBlock(cfg.d_h, cfg.mhsa_heads, cfg.mhsa_dropout)
            if cfg.use_mhsa else None
        )
        self.mention_head = MentionnessHead(cfg.d_h)
        self.spans = BoundedSpanBuilder(
            cfg.l_max, cfg.d_h, cfg.len_emb_dim, cfg.num_dataset_biases, cfg.span_dropout
        )
        self.classifier = SpanClassifier(cfg.d_span, cfg.num_classes, cfg.span_dropout)

    def forward(
        self,
        buckets: torch.Tensor,
        byte_ids: torch.Tensor,
        seq_len: torch.Tensor,
        dataset_id: torch.Tensor | None = None,
    ) -> SpanOutput:
        """buckets: (B, T, S) long; byte_ids: (B, T, W) long; seq_len: (B,) long."""
        x_sub = self.subword(buckets)
        x_char = self.char_cnn(byte_ids)
        h = self.context(torch.cat([x_sub, x_char], dim=-1))  # (B, T, D_h)
        if self.mhsa is not None:
            h = self.mhsa(h)  # (B, T, D_h) — global token mixing
        mention_logits = self.mention_head(h)
        span_feats, span_mask = self.spans(h, seq_len, dataset_id)
        span_logits = self.classifier(span_feats)
        return SpanOutput(
            span_logits=span_logits,
            span_mask=span_mask,
            mention_logits=mention_logits,
            l_max=self.config.l_max,
            t=h.shape[1],
        )


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())