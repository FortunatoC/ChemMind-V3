"""Central configuration dataclasses (spec §1-§2 dimensions)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from typing import Any


@dataclass(frozen=True)
class ModelConfig:
    """Fixed network dimensions. Explicit spec dims win over the '~1.5-4M params'
    estimate (see docs/pattern-decisions.md ADR-4)."""

    d_w: int = 128  # subword hashing embedding dim
    d_c: int = 128  # byte-level CharCNN dim (V3.8: 96 -> 128; 4 kernels x 32 = 128 exact, Identity proj)
    d_h: int = 256  # dilated context (ID-CNN) hidden dim
    dilations: tuple[int, ...] = (1, 2, 4, 8, 1, 2, 4, 1)  # V3.8: 8 ID-CNN blocks (RF ~47 tokens); V3.2-V3.7 used (1, 2, 4, 1)
    char_kernels: tuple[int, ...] = (2, 3, 4, 5)  # V3.8: 4 Conv1d kernels; emb_dim = d_c // len(kernels); V3.0-V3.7 used (2, 3, 4). Pre-V3.8 dicts backfill (2, 3, 4) in from_dict.
    l_max: int = 12  # max span length (L in 1..L_max); V3.6 raises 8->12 to recover long IUPAC/polymer spans (ChEMU, PolyDB). Stored checkpoints keep their own l_max via from_dict.
    len_emb_dim: int = 16  # span-length embedding dim
    num_buckets: int = 100_000  # fixed subword hash buckets (0 = padding)
    max_bytes: int = 24  # W: max UTF-8 bytes kept per token
    num_classes: int = 4
    num_dataset_biases: int = 8  # dataset-bias rows for training (+1 implicit "none")
    subword_dropout: float = 0.25
    char_dropout: float = 0.2
    context_dropout: float = 0.15
    span_dropout: float = 0.15
    # MHSA layer (V3.3.0 experiment) — OPTIONAL, off by default. The proven
    # default is the V3.2.0 ID-CNN backbone (4 blocks, no MHSA): MHSA Post-LN
    # at lr=2e-3 regressed test macro_f1 (0.6588 vs 0.7195, s10 ablation).
    # Kept available for a future retry with Pre-LN + lower lr.
    use_mhsa: bool = False
    mhsa_heads: int = 4
    mhsa_dropout: float = 0.1
    # V3.10 Phase 2 — clean Pre-LN MHSA alternative to the Post-LN layer above:
    # Pre-LN attention + small FFN with scalar RESIDUAL GATES init to 0
    # (h = h + gate_attn*attn(ln1(h)); h = h + gate_ffn*ffn(ln2(h))). gate=0 makes
    # the block the IDENTITY at step 0, so an SSL-init backbone (which predates
    # this layer) takes zero shock; gradients still flow through the gates so it
    # trains from identity. SEPARATE state_dict slot (mhsa_preln.*) => pre-V3.10
    # checkpoints load strictly. mhsa_ffn_dim: 0 = attention only; >0 = FFN width
    # (4*d_h = 1024 is the ~16.21M / -1.07M-vs-V3.8.0 candidate).
    mhsa_pre_ln: bool = False
    mhsa_zero_init_gate: bool = True
    mhsa_ffn_dim: int = 1024
    # V3.5 — optional residual PolyabsAdapter head (ORGANIC decoupling for
    # polymerabstracts + polydb-organic). Default False => pre-V3.5 checkpoints
    # load strictly (no adapter params); True => a zero-init bottleneck adapter
    # is added and is an identity at init (predictions unchanged until trained).
    use_polyabs_head: bool = False
    polyabs_bottleneck: int = 32
    # V3.10 — optional residual bottleneck for spans.interaction. None keeps the
    # dense Conv2d(528,528,k=3) (byte-identical V3.0-V3.8 => strict load of old
    # checkpoints); an int (e.g. 192) swaps in SpanBottleneck (fewer params/MACs).
    span_bottleneck: int | None = None
    # V3.10 — spans.interaction block selector: "dense" (V3.0-V3.8 default),
    # "bottleneck" (SpanBottleneck, width=span_bottleneck), or "dwsep"
    # (SpanDepthwiseSeparable — depthwise+pointwise, no rank bottleneck). A
    # non-None span_bottleneck (b192/b256 configs predating this field) still
    # resolves to bottleneck, so old configs load strictly.
    span_interaction: str = "dense"
    # V3.10 Phase 2 — optional interior span mean-pooling. 0 (default) keeps the
    # span feature [h_start ; h_end ; emb_L] byte-identical to V3.0-V3.10 (=> strict
    # load of old checkpoints); >0 (e.g. 64) appends
    # GELU(Linear(d_h, D)(mean(h[start:start+L]))) via an ONNX-safe prefix-sum, so
    # d_span = 2*d_h + len_emb_dim + span_interior_dim.
    span_interior_dim: int = 0

    @property
    def d_in(self) -> int:
        return self.d_w + self.d_c

    @property
    def d_span(self) -> int:
        return 2 * self.d_h + self.len_emb_dim + self.span_interior_dim

    def to_dict(self) -> dict[str, Any]:
        d = dict(self.__dict__)
        d["dilations"] = list(self.dilations)
        d["char_kernels"] = list(self.char_kernels)
        return d

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "ModelConfig":
        d = dict(d)
        if "dilations" in d:
            d["dilations"] = tuple(d["dilations"])
        if "char_kernels" in d:
            d["char_kernels"] = tuple(d["char_kernels"])
        known = {f for f in ModelConfig.__dataclass_fields__}  # type: ignore[attr-defined]
        filtered = {k: v for k, v in d.items() if k in known}
        # Backward compat: pre-V3.3.0 checkpoints/manifests carry no `use_mhsa`
        # key -> they predate the MHSA layer, so disable it. This keeps strict
        # state_dict loading of V3.2.0 release weights working (the biomaterials
        # protection pass loads artifacts/releases/current with this code).
        if "use_mhsa" not in d:
            filtered["use_mhsa"] = False
        # Backward compat: pre-V3.6.0 dicts that omit `l_max` (bare state dicts)
        # predate the L_max=12 span builder, so pin the historical L_max=8.
        # An explicit l_max always wins (V3.3-V3.5 releases store 8; V3.6 stores 12).
        if "l_max" not in d:
            filtered["l_max"] = 8
        # Backward compat: pre-V3.8.0 dicts carry no `char_kernels` (the kernel
        # schedule was a module constant) and pre-V3.2.0 bare dicts carry no
        # `dilations`. Pin the historical V3.2-V3.7 backbone shape (3 convs,
        # 4 blocks) so old checkpoints keep loading strictly; d_c/l_max/etc.
        # always come from the dict itself when present.
        if "char_kernels" not in d:
            filtered["char_kernels"] = (2, 3, 4)
        if "dilations" not in d:
            filtered["dilations"] = (1, 2, 4, 1)
        return ModelConfig(**filtered)


def build_model_cfg(no_mhsa: bool = False, dilations: str | None = None,
                    use_polyabs_head: bool = False,
                    span_bottleneck: int | None = None,
                    span_interaction: str = "dense",
                    span_interior_dim: int = 0,
                    mhsa_pre_ln: bool = False,
                    mhsa_ffn_dim: int = 1024) -> ModelConfig:
    """ModelConfig with optional overrides for single-variable architecture ablations.

    No overrides reproduces the V3.8.0 default backbone unchanged (8 ID-CNN
    blocks ``(1, 2, 4, 8, 1, 2, 4, 1)``, CharCNN k=(2, 3, 4, 5), d_c=128, no
    MHSA). ``no_mhsa`` disables the MHSA layer; ``dilations`` (comma-separated
    ints) replaces the ID-CNN schedule, e.g. ``1,2,4,1`` for the V3.2-V3.7
    4-block backbone. Backs ``chemmind-train --no-mhsa --dilations``.
    """
    cfg = ModelConfig()
    if no_mhsa:
        cfg = replace(cfg, use_mhsa=False)
    if dilations:
        cfg = replace(cfg, dilations=tuple(int(x) for x in dilations.split(",") if x.strip()))
    if use_polyabs_head:
        cfg = replace(cfg, use_polyabs_head=True)
    if span_bottleneck is not None:
        cfg = replace(cfg, span_bottleneck=span_bottleneck)
    if span_interaction != "dense":
        cfg = replace(cfg, span_interaction=span_interaction)
    if span_interior_dim:
        cfg = replace(cfg, span_interior_dim=span_interior_dim)
    if mhsa_pre_ln:
        cfg = replace(cfg, mhsa_pre_ln=True, mhsa_ffn_dim=mhsa_ffn_dim)
    return cfg


@dataclass
class TrainConfig:
    batch_size: int = 64
    epochs: int = 10
    lr: float = 2e-3
    ft_lr: float = 2e-4  # fine-tuning restarts in the 1e-4..3e-4 band
    lr_backbone: float | None = None  # V3.8 differential LR: SSL-init backbone (subword./char_cnn./context./mhsa.) trains at this lr while fresh heads use `lr`. None -> single group at `lr` (unchanged V3.6/V3.7 behaviour).
    weight_decay: float = 0.01
    t_max: int = 256  # sentence token cap (spec: T <= 128-256)
    val_ratio: float = 0.2
    seed: int = 42
    save_every_steps: int = 500
    focal_alpha: float = 0.25
    focal_gamma: float = 2.0
    focal_gamma_pos: float | None = None  # asymmetric focal: positive-term exponent (None -> focal_gamma)
    focal_gamma_neg: float | None = None  # asymmetric focal: negative-term exponent (None -> focal_gamma)
    hard_neg_weight: float = 1.0  # scalar multiplier on the negative loss term (pos/neg balance)
    # V3.10 label smoothing for masked_focal_loss: y_s = y*(1-eps) + 0.5*eps.
    # 0.0 = off (default; the V3.10 first run isolates the bottleneck effect).
    label_smoothing: float = 0.0
    mention_loss_weight: float = 0.2
    pos_weight: tuple[float, float, float, float] | None = None  # per-class positive-term weight (focal loss); keep >= 1.0
    class_weight: tuple[float, float, float, float] | None = None  # per-class weight on BOTH loss terms (class rebalancing)
    num_workers: int | None = None  # None -> min(8, cpu_count // 2)
    device: str = "auto"  # auto | cuda | cpu
    early_stopping_patience: int = 7  # stop after this many epochs without val_macro_f1_swept
    # improvement (tie-break: lower val_nll); <= 0 disables early stopping
    ema_decay: float = 0.0  # V3.9 in-run EMA of trainable weights (warmup min(decay,(1+step)/(10+step))); the better of raw-vs-EMA (swept macro-F1, lower NLL) is deployed as best_val.pt. 0.0 = off; V3.9.0 uses 0.998.

    def resolved_num_workers(self) -> int:
        if self.num_workers is not None:
            return self.num_workers
        return max(0, min(8, (os.cpu_count() or 2) // 2))

    def resolved_device(self) -> str:
        if self.device != "auto":
            return self.device
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"

    def to_dict(self) -> dict[str, Any]:
        d = dict(self.__dict__)
        d["pos_weight"] = list(d["pos_weight"]) if d["pos_weight"] is not None else None
        d["class_weight"] = list(d["class_weight"]) if d["class_weight"] is not None else None
        return d

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "TrainConfig":
        d = dict(d)
        if d.get("pos_weight") is not None:
            d["pos_weight"] = tuple(d["pos_weight"])
        if d.get("class_weight") is not None:
            d["class_weight"] = tuple(d["class_weight"])
        known = {f for f in TrainConfig.__dataclass_fields__}  # type: ignore[attr-defined]
        return TrainConfig(**{k: v for k, v in d.items() if k in known})


@dataclass
class DecodeConfig:
    mode: str = "threshold"  # "threshold" (multi-label) | "disjoint" (DP)
    mention_epsilon: float = 0.0  # 0.0 disables inference pruning (eval/predict parity); MentionnessHead stays an auxiliary training loss
    temperature: float = 1.0  # T_c, overridden by calib.json
    thresholds: dict[str, float] | None = None  # per-class tau_c; None -> 0.5

    def threshold_for(self, class_name: str) -> float:
        if self.thresholds and class_name in self.thresholds:
            return float(self.thresholds[class_name])
        return 0.5

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "DecodeConfig":
        known = {f for f in DecodeConfig.__dataclass_fields__}  # type: ignore[attr-defined]
        return DecodeConfig(**{k: v for k, v in d.items() if k in known})


@dataclass
class PipelineConfig:
    t_max: int = 256
    max_bytes: int = 24
    min_subword: int = 3
    max_subword: int = 6
    dedup_threshold: float = 0.8  # MinHash Jaccard threshold
    num_hashes: int = 128
    top_conflicts: int = 20
    chunk_size: int = 5000  # docs per ingestion chunk checkpoint
    val_fraction: float = 0.10  # default validation quota (doc-level hash split)
    val_fraction_overrides: dict[str, float] = field(
        default_factory=lambda: {"polymerabstracts": 0.15, "biomaterials": 0.15}
    )
    test_fraction: float = 0.10  # held-out test quota (doc-level hash split)
    test_fraction_overrides: dict[str, float] = field(
        default_factory=lambda: {"polymerabstracts": 0.15, "biomaterials": 0.15}
    )

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "PipelineConfig":
        known = {f for f in PipelineConfig.__dataclass_fields__}  # type: ignore[attr-defined]
        return PipelineConfig(**{k: v for k, v in d.items() if k in known})