"""Training loop (spec §1 phase 6, §2 checkpointing, §3 retraining).

- bfloat16 autocast wraps forward + loss only (ADR-6); ``backward()`` outside.
- AdamW(fused=True) on CUDA, OneCycleLR per batch.
- ``last_resume.pt`` at epoch end and every ``save_every_steps`` (atomic);
- ``best_val.pt`` on validation improvement: primary = per-class swept
- macro-F1 (each class decoded at its own best threshold), tie-break = lower
- val NLL (V3.2; replaces ``macro_f1 @ tau=0.5``).
- Early stopping: stop after ``early_stopping_patience`` epochs without
- improvement (``val_macro_f1_swept`` / ``val_nll``).
- Resume restores model/optimizer/scheduler/epoch/step/best/RNG (CPU+CUDA).
"""

from __future__ import annotations

import copy
import json
import re
import time
from pathlib import Path

import numpy as np
import torch

from chemmind.checkpoint import atomic_torch_save, torch_load
from chemmind.config import ModelConfig, TrainConfig
from chemmind.determinism import capture_rng_state, restore_rng_state
from chemmind.decoding import decode, logits_to_probs
from chemmind.metrics import bce_nll, span_f1
from chemmind.model.network import ChemMindNet
from chemmind.training.data import ExampleStore, make_dataloader
from chemmind.training.losses import masked_focal_loss, mention_bce_loss

CKPT_FORMAT = "chemmind-ckpt-v1"


def _ema_effective_decay(decay: float, step: int) -> float:
    """V3.9 EMA decay with warmup: ``min(decay, (1 + step) / (10 + step))``.

    Early steps use a lower decay so the EMA tracks current weights instead of
    staying anchored to the random init; converges to ``decay`` as ``step`` grows
    (reaches it near step ~ 1/decay). ``decay <= 0`` -> 0.0 (EMA off).
    """
    if decay <= 0.0:
        return 0.0
    return min(decay, (1.0 + step) / (10.0 + step))


def _pick_best_weights(raw_metrics: dict, ema_metrics: dict | None):
    """Return ``(best_weights, best_metrics)``: the better of raw-vs-EMA by
    (swept macro-F1, lower NLL). EMA off (ema_metrics None) -> raw."""
    if ema_metrics is None:
        return "raw", raw_metrics
    raw_key = (float(raw_metrics["macro_f1_swept"]), -float(raw_metrics["nll"]))
    ema_key = (float(ema_metrics["macro_f1_swept"]), -float(ema_metrics["nll"]))
    return ("ema", ema_metrics) if ema_key > raw_key else ("raw", raw_metrics)

# V3.8 differential-LR parameter-group split: SSL-pretrained backbone vs
# randomly-initialised task heads. Prefixes match scripts/pretrain_ssl.py's
# _BACKBONE_PREFIXES so everything --init-backbone loads lands in group 0.
# V3.10: mhsa_preln. (the zero-init gated Pre-LN layer) joins the conservative
# backbone group too — it is backbone architecture, not a fresh task head.
BACKBONE_PREFIXES = ("subword.", "char_cnn.", "context.", "mhsa.", "mhsa_preln.")

_CONTEXT_BLOCK_RE = re.compile(r"^context\.blocks\.(\d+)\.")


def load_init_backbone(model: torch.nn.Module, backbone_sd: dict,
                       zero_unseen_blocks: bool = True):
    """Partial-load a pretrained backbone ``state_dict`` into ``model``.

    Loads every tensor whose name AND shape match (``strict=False``); tensors the
    backbone lacks (task heads, or ID-CNN blocks deeper than the pretrained depth)
    keep their model init. When ``zero_unseen_blocks`` and the model stacks deeper
    ``context.blocks.*`` than the backbone, the extra blocks' ``conv`` weight+bias
    are zeroed: a :class:`~chemmind.model.context.DilatedBlock` is residual
    (``out = dropout(norm(gelu(conv(h)))) + h``), so ``conv == 0`` gives
    ``gelu(0) = norm(0) = 0`` and ``out == h`` — the extra block is the **identity**
    at step 0, leaving the pretrained backbone undisturbed (a clean "more of the
    same" control when adding ID-CNN depth beyond the SSL depth). Gradients still
    flow (``gelu'(0) = 0.5``), so each extra block trains from identity.

    Returns ``(n_loaded, skipped_keys, zeroed_block_indices)``.
    """
    model_sd = model.state_dict()
    new_sd = {k: v for k, v in backbone_sd.items()
              if k in model_sd and model_sd[k].shape == v.shape}
    skipped = [k for k in backbone_sd if k not in new_sd]
    model.load_state_dict(new_sd, strict=False)

    zeroed: list[int] = []
    if zero_unseen_blocks:
        context = getattr(model, "context", None)
        if context is not None and hasattr(context, "blocks"):
            bb_blocks = {int(m.group(1)) for k in backbone_sd
                         if (m := _CONTEXT_BLOCK_RE.match(k))}
            model_blocks = {int(m.group(1)) for k in model_sd
                            if (m := _CONTEXT_BLOCK_RE.match(k))}
            for i in sorted(model_blocks - bb_blocks):
                if i < len(context.blocks):
                    with torch.no_grad():
                        context.blocks[i].conv.weight.zero_()
                        context.blocks[i].conv.bias.zero_()
                    zeroed.append(i)
    return len(new_sd), skipped, zeroed


def build_optimizer(model: torch.nn.Module, train_cfg, device: str):
    """AdamW; two parameter groups when ``train_cfg.lr_backbone`` is set.

    Group 0 = backbone (``lr_backbone``), group 1 = fresh heads (``lr``), so
    SSL weights keep a conservative LR while the randomly-initialised span/
    mention/polyabs heads converge fast. ``lr_backbone is None`` -> a single
    group at ``lr`` (unchanged V3.6/V3.7 behaviour; old checkpoints resume).
    """
    kwargs = dict(weight_decay=train_cfg.weight_decay, fused=device == "cuda")
    if train_cfg.lr_backbone is None:
        return torch.optim.AdamW(model.parameters(), lr=train_cfg.lr, **kwargs)
    backbone, head = [], []
    for name, param in model.named_parameters():
        (backbone if name.startswith(BACKBONE_PREFIXES) else head).append(param)
    return torch.optim.AdamW(
        [{"params": backbone, "lr": train_cfg.lr_backbone},
         {"params": head, "lr": train_cfg.lr}],
        **kwargs,
    )


def scheduler_max_lr(train_cfg):
    """OneCycleLR max_lr matching the optimizer's parameter-group order."""
    if train_cfg.lr_backbone is None:
        return train_cfg.lr
    return [train_cfg.lr_backbone, train_cfg.lr]

# Per-class validation threshold sweep (V3.2). In threshold-decode mode the
# class-c F1 depends only on tau_c, so one uniform decode per grid value gives
# the whole per-class grid (5 decodes instead of a 5^4 combination search).
SWEEP_THRESHOLDS: tuple[float, ...] = (0.2, 0.35, 0.5, 0.65, 0.8)
_IMPROVE_EPS = 1e-12


class Trainer:
    def __init__(
        self,
        model: ChemMindNet,
        model_cfg: ModelConfig,
        train_cfg: TrainConfig,
        train_store: ExampleStore,
        val_store: ExampleStore,
        dataset_ids: dict[str, int],
        run_dir: str | Path,
        device: str | None = None,
        calib: dict | None = None,
        resume_path: str | Path | None = None,
    ):
        self.model_cfg = model_cfg
        self.train_cfg = train_cfg
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.device = device or train_cfg.resolved_device()
        self.model = model.to(self.device)
        self.dataset_ids = dataset_ids
        self.calib = calib or {}
        self._pos_weight = None
        if train_cfg.pos_weight is not None:
            self._pos_weight = torch.tensor(
                train_cfg.pos_weight, dtype=torch.float32, device=self.device
            )
        self._class_weight = None
        if train_cfg.class_weight is not None:
            self._class_weight = torch.tensor(
                train_cfg.class_weight, dtype=torch.float32, device=self.device
            )
        self.train_loader = make_dataloader(
            train_store, model_cfg, train_cfg, dataset_ids, shuffle=True, seed=train_cfg.seed
        )
        self.val_loader = make_dataloader(
            val_store, model_cfg, train_cfg, dataset_ids, shuffle=False, num_workers=0
        )
        self.optimizer = build_optimizer(model, train_cfg, self.device)
        self.scheduler: torch.optim.lr_scheduler.OneCycleLR | None = None
        self.epoch = 0
        self.step = 0
        self.best_metric = float("-inf")
        self.best_swept = float("-inf")  # V3.2 selection criterion
        self.best_nll = float("inf")     # tie-break for equal swept F1
        self.last_metrics: dict = {}
        # V3.9 in-run EMA of trainable weights (warmup-decayed). Raw and EMA
        # weights are both validated each epoch; the better one (swept macro-F1,
        # lower NLL) is what best_val.pt deploys. Built before resume so
        # _load_resume can restore the EMA shadow.
        self.ema_decay = float(train_cfg.ema_decay)
        self.ema_model = None
        if self.ema_decay > 0:
            self.ema_model = copy.deepcopy(self.model)
            self.ema_model.eval()
            for p in self.ema_model.parameters():
                p.requires_grad_(False)
        if resume_path is not None:
            self._load_resume(resume_path)

    # -- checkpoints ---------------------------------------------------------

    def _checkpoint_payload(
        self, include_optimizer: bool, deploy_ema: bool = False
    ) -> dict:
        # deploy_ema: best_val.pt stores the winning (raw-or-EMA) weights under
        # "model" (the deployable artifact). "raw"/"ema" always carry both
        # shadows when EMA is on, so raw-vs-EMA is comparable from one run.
        model_src = (
            self.ema_model if (deploy_ema and self.ema_model is not None)
            else self.model
        )
        payload = {
            "format": CKPT_FORMAT,
            "model": model_src.state_dict(),
            "config": {"model": self.model_cfg.to_dict(), "train": self.train_cfg.to_dict()},
            "epoch": self.epoch,
            "step": self.step,
            "best_metric": self.best_metric,
            "best_swept": self.best_swept,
            "best_nll": self.best_nll,
            "rng": capture_rng_state(),
        }
        if self.ema_model is not None:
            payload["raw"] = self.model.state_dict()
            payload["ema"] = self.ema_model.state_dict()
        if include_optimizer:
            payload["optimizer"] = self.optimizer.state_dict()
            if self.scheduler is not None:
                payload["scheduler"] = self.scheduler.state_dict()
        return payload

    def _save_resume(self) -> None:
        atomic_torch_save(self._checkpoint_payload(include_optimizer=True),
                          self.run_dir / "last_resume.pt")

    def _save_best(
        self,
        metrics: dict,
        best_weights: str = "raw",
        raw_metrics: dict | None = None,
        ema_metrics: dict | None = None,
    ) -> None:
        payload = self._checkpoint_payload(
            include_optimizer=False, deploy_ema=(best_weights == "ema")
        )
        payload["metrics"] = metrics
        payload["best_weights"] = best_weights
        if raw_metrics is not None:
            payload["raw_metrics"] = {
                k: raw_metrics[k] for k in ("macro_f1", "macro_f1_swept", "nll")
            }
        if ema_metrics is not None:
            payload["ema_metrics"] = {
                k: ema_metrics[k] for k in ("macro_f1", "macro_f1_swept", "nll")
            }
        atomic_torch_save(payload, self.run_dir / "best_val.pt")

    def _log_metrics(
        self,
        metrics: dict,
        raw_metrics: dict | None = None,
        ema_metrics: dict | None = None,
    ) -> None:
        """Append per-epoch metrics (per-class P/R/F1, NLL, wall time) to
        ``metrics.jsonl`` in the run dir for post-hoc reporting. When EMA is on,
        also logs raw-vs-EMA swept F1 / NLL so one run compares both."""
        record = {
            "epoch": metrics["epoch"],
            "macro_f1": round(metrics["macro_f1"], 6),
            "macro_f1_swept": round(metrics["macro_f1_swept"], 6),
            "swept_thresholds": metrics.get("swept_thresholds"),
            "nll": round(metrics["nll"], 6),
            "avg_train_loss": round(metrics["avg_train_loss"], 6),
            "epoch_seconds": metrics["epoch_seconds"],
            "per_class": metrics["per_class"],
            "best_weights": metrics.get("best_weights"),
        }
        if raw_metrics is not None:
            record["raw_macro_f1_swept"] = round(raw_metrics["macro_f1_swept"], 6)
            record["raw_nll"] = round(raw_metrics["nll"], 6)
        if ema_metrics is not None:
            record["ema_macro_f1_swept"] = round(ema_metrics["macro_f1_swept"], 6)
            record["ema_nll"] = round(ema_metrics["nll"], 6)
        with open(self.run_dir / "metrics.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _load_resume(self, path: str | Path) -> None:
        ckpt = torch_load(path)
        if ckpt.get("format") != CKPT_FORMAT:
            raise ValueError(f"unsupported checkpoint format: {ckpt.get('format')!r}")
        self.model.load_state_dict(ckpt["model"])
        if self.ema_model is not None:
            ema_sd = ckpt.get("ema")
            # Pre-V3.9 checkpoints carry no EMA shadow: seed it from the live
            # weights so the next step continues the average.
            self.ema_model.load_state_dict(
                ema_sd if ema_sd is not None else ckpt["model"]
            )
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.epoch = int(ckpt.get("epoch", 0))
        self.step = int(ckpt.get("step", 0))
        self.best_metric = float(ckpt.get("best_metric", float("-inf")))
        # Pre-V3.2 checkpoints carry no swept/NLL bests: start unbounded so the
        # first validation of the resumed run re-establishes best_val.pt.
        self.best_swept = float(ckpt.get("best_swept", float("-inf")))
        self.best_nll = float(ckpt.get("best_nll", float("inf")))
        rng = ckpt.get("rng")
        if rng:
            restore_rng_state(rng)
        sched_state = ckpt.get("scheduler")
        if sched_state is not None:
            # OneCycleLR state is only valid for an identical total_steps plan.
            steps_per_epoch = max(1, len(self.train_loader))
            total = (self.train_cfg.epochs - self.epoch) * steps_per_epoch
            if sched_state.get("total_steps") == total:
                self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
                    self.optimizer, max_lr=scheduler_max_lr(self.train_cfg),
                    total_steps=total,
                )
                self.scheduler.load_state_dict(sched_state)

    # -- one epoch -----------------------------------------------------------

    def _to_device(self, batch: dict) -> dict:
        out = {}
        for key, value in batch.items():
            out[key] = value.to(self.device) if torch.is_tensor(value) else value
        return out

    def _train_epoch(self, epoch: int) -> float:
        self.model.train()
        total_loss = 0.0
        n_batches = 0
        for batch in self.train_loader:
            batch = self._to_device(batch)
            self.optimizer.zero_grad(set_to_none=True)
            autocast_on = self.device == "cuda"
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast_on):
                out = self.model(
                    batch["buckets"], batch["byte_ids"], batch["seq_len"], batch["dataset_id"],
                    polyabs_mask=batch.get("polyabs_mask"),
                )
                span_loss = masked_focal_loss(
                    out.span_logits,
                    batch["span_targets"],
                    out.span_mask & ~batch["span_ignore"],
                    alpha=self.train_cfg.focal_alpha,
                    gamma=self.train_cfg.focal_gamma,
                    gamma_pos=self.train_cfg.focal_gamma_pos,
                    gamma_neg=self.train_cfg.focal_gamma_neg,
                    hard_neg_weight=self.train_cfg.hard_neg_weight,
                    label_smoothing=self.train_cfg.label_smoothing,
                    example_weights=batch["weights"],
                    class_mask=batch["class_mask"],
                    class_weight=self._class_weight,
                    pos_weight=self._pos_weight,
                    span_class_ignore=batch.get("span_class_ignore"),
                )
                mention_loss = mention_bce_loss(
                    out.mention_logits, batch["mention_targets"], batch["mention_mask"]
                )
                loss = span_loss + self.train_cfg.mention_loss_weight * mention_loss
            # backward OUTSIDE autocast (ADR-6)
            loss.backward()
            self.optimizer.step()
            if self.ema_model is not None:
                # V3.9 EMA update on fp32 master weights (no grad, no autocast),
                # warmup-decayed so early epochs track current weights.
                eff = _ema_effective_decay(self.ema_decay, self.step)
                with torch.no_grad():
                    for ema_p, p in zip(
                        self.ema_model.parameters(), self.model.parameters()
                    ):
                        ema_p.mul_(eff).add_(p, alpha=1.0 - eff)
            if self.scheduler is not None:
                self.scheduler.step()
            self.step += 1
            total_loss += float(loss.detach().cpu())
            n_batches += 1
            if self.step % self.train_cfg.save_every_steps == 0:
                self._save_resume()
        return total_loss / max(1, n_batches)

    # -- validation ----------------------------------------------------------

    def _validate(self, model: torch.nn.Module | None = None) -> dict:
        eval_model = model if model is not None else self.model
        eval_model.eval()
        # calib["temperature"] is a scalar or a per-class (C,) list; logits_to_probs
        # handles both. (NLL below is computed on raw logits, i.e. T=1.)
        temperature = self.calib.get("temperature", 1.0)
        thresholds = self.calib.get("thresholds")
        tau = np.full(self.model_cfg.num_classes, 0.5, dtype=np.float32)
        if thresholds:
            from chemmind.taxonomy import CLASS_TO_INDEX

            for cls, value in thresholds.items():
                if cls in CLASS_TO_INDEX:
                    tau[CLASS_TO_INDEX[cls]] = float(value)

        predictions: list[frozenset] = []
        golds: list[frozenset] = []
        class_masks: list = []  # (C,) per example, aligned with predictions
        # V3.2 sweep: predictions at each uniform grid threshold (class-c F1 at
        # tau_c only depends on tau_c in threshold mode, so uniform decodes give
        # the complete per-class grid).
        sweep_preds: dict[float, list[frozenset]] = {t: [] for t in SWEEP_THRESHOLDS}
        sweep_taus = {
            t: np.full(self.model_cfg.num_classes, t, dtype=np.float32)
            for t in SWEEP_THRESHOLDS
        }
        nll_weighted = 0.0
        nll_count = 0
        autocast_on = self.device == "cuda"
        with torch.no_grad():
            for batch in self.val_loader:
                batch = self._to_device(batch)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast_on):
                    out = eval_model(
                        batch["buckets"], batch["byte_ids"], batch["seq_len"], None,
                        polyabs_mask=batch.get("polyabs_mask"),
                    )
                logits_np = out.span_logits.detach().float().cpu().numpy()
                probs = logits_to_probs(out.span_logits, temperature)
                span_mask_np = out.span_mask.cpu().numpy()
                seq_len_np = batch["seq_len"].cpu().numpy()
                entities = decode(
                    probs,
                    span_mask_np,
                    seq_len_np,
                    self.model_cfg.l_max,
                    mode="threshold",
                    thresholds=tau,
                )
                for t in SWEEP_THRESHOLDS:
                    sweep_ents = decode(
                        probs,
                        span_mask_np,
                        seq_len_np,
                        self.model_cfg.l_max,
                        mode="threshold",
                        thresholds=sweep_taus[t],
                    )
                    for ents in sweep_ents:
                        sweep_preds[t].append(
                            frozenset((e.start, e.end, e.label) for e in ents)
                        )
                class_mask_np = batch["class_mask"].cpu().numpy()
                for b_idx, ents in enumerate(entities):
                    predictions.append(
                        frozenset((e.start, e.end, e.label) for e in ents)
                    )
                    golds.append(batch["gold_triples"][b_idx])
                    class_masks.append(class_mask_np[b_idx])
                targets_np = batch["span_targets"].cpu().numpy()
                valid_np = batch["span_valid"].cpu().numpy()
                nll = bce_nll(logits_np, targets_np, valid_np, class_mask=class_mask_np)
                n = int(valid_np.sum())
                if n:
                    nll_weighted += nll * n
                    nll_count += n
        metrics = span_f1(predictions, golds, class_masks)
        metrics["nll"] = nll_weighted / max(1, nll_count)
        # Per-class best threshold: max class F1 over the grid; ties resolve to
        # the threshold closest to 0.5, then the lowest one (deterministic).
        from chemmind.taxonomy import CLASSES

        per_class_by_t = {
            t: span_f1(sweep_preds[t], golds, class_masks)["per_class"]
            for t in SWEEP_THRESHOLDS
        }
        swept_thresholds: dict[str, float] = {}
        swept_per_class: dict[str, float] = {}
        swept_f1s: list[float] = []
        for cls in CLASSES:
            best_key: tuple | None = None
            best_t = SWEEP_THRESHOLDS[0]
            best_f1 = 0.0
            for t in SWEEP_THRESHOLDS:
                f1 = per_class_by_t[t][cls]["f1"]
                key = (-f1, abs(t - 0.5), t)
                if best_key is None or key < best_key:
                    best_key, best_t, best_f1 = key, t, f1
            swept_thresholds[cls] = best_t
            swept_per_class[cls] = best_f1
            swept_f1s.append(best_f1)
        metrics["macro_f1_swept"] = float(np.mean(swept_f1s)) if swept_f1s else 0.0
        metrics["swept_thresholds"] = swept_thresholds
        metrics["swept_per_class"] = swept_per_class
        return metrics

    # -- entry ---------------------------------------------------------------

    def evaluate(self) -> dict:
        """Validation metrics only (used by retrain mode selection)."""
        return self._validate()

    def train(self) -> dict:
        steps_per_epoch = max(1, len(self.train_loader))
        remaining_epochs = self.train_cfg.epochs - self.epoch
        total_steps = max(1, remaining_epochs * steps_per_epoch)
        if self.scheduler is None:
            self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
                self.optimizer, max_lr=scheduler_max_lr(self.train_cfg),
                total_steps=total_steps,
            )
        patience = self.train_cfg.early_stopping_patience
        no_improve = 0
        early_stopped = False
        for epoch in range(self.epoch, self.train_cfg.epochs):
            self.epoch = epoch
            t0 = time.time()
            avg_loss = self._train_epoch(epoch)
            raw_metrics = self._validate(self.model)
            ema_metrics = (
                self._validate(self.ema_model) if self.ema_model is not None else None
            )
            best_weights, metrics = _pick_best_weights(raw_metrics, ema_metrics)
            metrics = dict(metrics)
            metrics["avg_train_loss"] = avg_loss
            metrics["epoch"] = epoch
            metrics["epoch_seconds"] = round(time.time() - t0, 2)
            metrics["best_weights"] = best_weights
            self.last_metrics = metrics
            self._log_metrics(metrics, raw_metrics, ema_metrics)
            # best_val selection (V3.2): primary = per-class swept macro-F1,
            # tie-break = lower val NLL (replaces macro_f1 @ tau=0.5). Applied to
            # the better of raw-vs-EMA weights this epoch.
            swept = float(metrics["macro_f1_swept"])
            nll = float(metrics["nll"])
            improved = swept > self.best_swept + _IMPROVE_EPS or (
                abs(swept - self.best_swept) <= _IMPROVE_EPS
                and nll < self.best_nll - _IMPROVE_EPS
            )
            if improved:
                self.best_swept = swept
                self.best_nll = nll
                self.best_metric = swept
                no_improve = 0
                self._save_best(metrics, best_weights, raw_metrics, ema_metrics)
            else:
                no_improve += 1
            # Checkpoint AFTER the epoch: ``epoch`` stores completed epochs, so
            # resume continues from the next one. Mid-epoch saves keep the
            # previous value (the in-progress epoch restarts from its beginning).
            self.epoch = epoch + 1
            self._save_resume()
            if patience > 0 and no_improve >= patience:
                early_stopped = True
                break
        return {
            "best_metric": self.best_metric,
            "best_swept": self.best_swept,
            "best_nll": self.best_nll,
            "early_stopped": early_stopped,
            "epochs_without_improvement": no_improve,
            "best_val.pt": str(self.run_dir / "best_val.pt"),
            "last_resume.pt": str(self.run_dir / "last_resume.pt"),
            "final": self.last_metrics,
        }