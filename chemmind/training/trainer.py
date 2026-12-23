"""Training loop (spec §1 phase 6, §2 checkpointing, §3 retraining).

- bfloat16 autocast wraps forward + loss only (ADR-6); ``backward()`` outside.
- AdamW(fused=True) on CUDA, OneCycleLR per batch.
- ``last_resume.pt`` at epoch end and every ``save_every_steps`` (atomic);
  ``best_val.pt`` on validation macro-F1 improvement.
- Resume restores model/optimizer/scheduler/epoch/step/best/RNG (CPU+CUDA).
"""

from __future__ import annotations

import json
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
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=train_cfg.lr,
            weight_decay=train_cfg.weight_decay,
            fused=self.device == "cuda",
        )
        self.scheduler: torch.optim.lr_scheduler.OneCycleLR | None = None
        self.epoch = 0
        self.step = 0
        self.best_metric = float("-inf")
        self.last_metrics: dict = {}
        if resume_path is not None:
            self._load_resume(resume_path)

    # -- checkpoints ---------------------------------------------------------

    def _checkpoint_payload(self, include_optimizer: bool) -> dict:
        payload = {
            "format": CKPT_FORMAT,
            "model": self.model.state_dict(),
            "config": {"model": self.model_cfg.to_dict(), "train": self.train_cfg.to_dict()},
            "epoch": self.epoch,
            "step": self.step,
            "best_metric": self.best_metric,
            "rng": capture_rng_state(),
        }
        if include_optimizer:
            payload["optimizer"] = self.optimizer.state_dict()
            if self.scheduler is not None:
                payload["scheduler"] = self.scheduler.state_dict()
        return payload

    def _save_resume(self) -> None:
        atomic_torch_save(self._checkpoint_payload(include_optimizer=True),
                          self.run_dir / "last_resume.pt")

    def _save_best(self, metrics: dict) -> None:
        payload = self._checkpoint_payload(include_optimizer=False)
        payload["metrics"] = metrics
        atomic_torch_save(payload, self.run_dir / "best_val.pt")

    def _log_metrics(self, metrics: dict) -> None:
        """Append per-epoch metrics (per-class P/R/F1, NLL, wall time) to
        ``metrics.jsonl`` in the run dir for post-hoc reporting."""
        record = {
            "epoch": metrics["epoch"],
            "macro_f1": round(metrics["macro_f1"], 6),
            "nll": round(metrics["nll"], 6),
            "avg_train_loss": round(metrics["avg_train_loss"], 6),
            "epoch_seconds": metrics["epoch_seconds"],
            "per_class": metrics["per_class"],
        }
        with open(self.run_dir / "metrics.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _load_resume(self, path: str | Path) -> None:
        ckpt = torch_load(path)
        if ckpt.get("format") != CKPT_FORMAT:
            raise ValueError(f"unsupported checkpoint format: {ckpt.get('format')!r}")
        self.model.load_state_dict(ckpt["model"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.epoch = int(ckpt.get("epoch", 0))
        self.step = int(ckpt.get("step", 0))
        self.best_metric = float(ckpt.get("best_metric", float("-inf")))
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
                    self.optimizer, max_lr=self.train_cfg.lr, total_steps=total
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
                    batch["buckets"], batch["byte_ids"], batch["seq_len"], batch["dataset_id"]
                )
                span_loss = masked_focal_loss(
                    out.span_logits,
                    batch["span_targets"],
                    out.span_mask & ~batch["span_ignore"],
                    alpha=self.train_cfg.focal_alpha,
                    gamma=self.train_cfg.focal_gamma,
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
            if self.scheduler is not None:
                self.scheduler.step()
            self.step += 1
            total_loss += float(loss.detach().cpu())
            n_batches += 1
            if self.step % self.train_cfg.save_every_steps == 0:
                self._save_resume()
        return total_loss / max(1, n_batches)

    # -- validation ----------------------------------------------------------

    def _validate(self) -> dict:
        self.model.eval()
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
        nll_weighted = 0.0
        nll_count = 0
        autocast_on = self.device == "cuda"
        with torch.no_grad():
            for batch in self.val_loader:
                batch = self._to_device(batch)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast_on):
                    out = self.model(
                        batch["buckets"], batch["byte_ids"], batch["seq_len"], None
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
                self.optimizer, max_lr=self.train_cfg.lr, total_steps=total_steps
            )
        for epoch in range(self.epoch, self.train_cfg.epochs):
            self.epoch = epoch
            t0 = time.time()
            avg_loss = self._train_epoch(epoch)
            metrics = self._validate()
            metrics["avg_train_loss"] = avg_loss
            metrics["epoch"] = epoch
            metrics["epoch_seconds"] = round(time.time() - t0, 2)
            self.last_metrics = metrics
            self._log_metrics(metrics)
            if metrics["macro_f1"] > self.best_metric:
                self.best_metric = metrics["macro_f1"]
                self._save_best(metrics)
            # Checkpoint AFTER the epoch: ``epoch`` stores completed epochs, so
            # resume continues from the next one. Mid-epoch saves keep the
            # previous value (the in-progress epoch restarts from its beginning).
            self.epoch = epoch + 1
            self._save_resume()
        return {
            "best_metric": self.best_metric,
            "best_val.pt": str(self.run_dir / "best_val.pt"),
            "last_resume.pt": str(self.run_dir / "last_resume.pt"),
            "final": self.last_metrics,
        }