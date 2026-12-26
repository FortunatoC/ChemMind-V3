"""5-fold doc-level CV on polymerabstracts TRAIN — frozen V3.4.0 backbone,
adapter-only (head) training — to choose the V3.5 adapter's MONOMER policy.

Question: polymerabstracts stamps its MONOMER surfaces (gold CHEM_OR_MAT, e.g.
"styrene", "VBCz", carbazole derivatives) with ORGANIC in ``span_ignored``. For
the polyabs ORGANIC head we can either

  A) "ignored"  — keep ORGANIC ignored on MONOMER spans (no ORGANIC gradient;
                  the current s13 / V3.4.0 behaviour), or
  B) "negative" — drop ORGANIC from span_ignored so MONOMER spans carry an
                  ORGANIC=0 negative gradient (teach "monomer surface != ORGANIC").

Metric: strict ORGANIC span F1 on the held-out fold (an ORGANIC prediction on a
MONOMER span is a false positive — the gold there is CHEM_OR_MAT, not ORGANIC).
T_c/base classifier/backbone are frozen (V3.4.0 release); only the zero-init
PolyabsAdapter trains, so the comparison isolates the MONOMER supervision effect.

Zero test leakage: polymerabstracts TRAIN split only (val/test untouched).

Usage:
    uv run --no-sync python scripts/cv_monomer_policy.py \
        --snapshot data/processed/s13_2026.12.26_1b4dff --device cpu
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np
import torch

from chemmind.checkpoint import torch_load
from chemmind.cli.common import bootstrap
from chemmind.config import ModelConfig
from chemmind.decoding import decode_threshold
from chemmind.ingestion.pipeline import load_examples
from chemmind.metrics import span_f1
from chemmind.model.network import ChemMindNet
from chemmind.taxonomy import CLASS_TO_INDEX, CLASSES
from chemmind.training.data import collate_fn

ORG = CLASS_TO_INDEX["ORGANIC"]
POLICIES = ("ignored", "negative")


# ---------------------------------------------------------------------------
# frozen backbone
# ---------------------------------------------------------------------------
def _frozen_span_feats(net, batch, device):
    """Backbone + classifier forward under no_grad (V3.4.0 weights, frozen).

    Returns ``(span_feats, span_mask, base_logits)`` — the adapter input, the
    candidate-span mask, and the frozen classifier logits (B, K, C).
    """
    buckets = batch["buckets"].to(device)
    byte_ids = batch["byte_ids"].to(device)
    seq_len = batch["seq_len"].to(device)
    ds_id = batch["dataset_id"].to(device) if batch.get("dataset_id") is not None else None
    with torch.no_grad():
        x_sub = net.subword(buckets)
        x_char = net.char_cnn(byte_ids)
        h = net.context(torch.cat([x_sub, x_char], dim=-1))
        if net.mhsa is not None:
            h = net.mhsa(h)
        span_feats, span_mask = net.spans(h, seq_len, ds_id)
        base_logits = net.classifier(span_feats)
    return span_feats, span_mask, base_logits


def _iter_batches(rows, batch_size, cfg, dataset_ids):
    for i in range(0, len(rows), batch_size):
        chunk = rows[i:i + batch_size]
        yield collate_fn(chunk, cfg.l_max, cfg.max_bytes, dataset_ids,
                         cfg.num_dataset_biases)


def _masked_bce(span_logits, targets, valid, class_mask, class_ignore):
    """Mean BCE over valid, supervised, non-ignored spans. ``class_ignore``
    (B, K, C) bool selects which (span, class) cells are skipped — this is the
    lever the MONOMER policy pulls (ignored => ORGANIC cell skipped)."""
    p = torch.sigmoid(span_logits).clamp(1e-7, 1.0 - 1e-7)
    bce = -(targets * torch.log(p) + (1.0 - targets) * torch.log(1.0 - p))
    m = valid.unsqueeze(-1) & (class_mask.unsqueeze(1) > 0.5) & ~class_ignore
    den = m.sum()
    return (bce * m).sum() / den.clamp(min=1), int(den)


# ---------------------------------------------------------------------------
# train adapter-only on one fold, one MONOMER policy
# ---------------------------------------------------------------------------
def _train_adapter(net, train_rows, cfg, device, dataset_ids, policy,
                   epochs, batch_size, lr):
    net.eval()
    net.polyabs_head.train()  # adapter dropout on; backbone stays eval/deterministic
    opt = torch.optim.Adam(net.polyabs_head.parameters(), lr=lr)
    for _epoch in range(epochs):
        for batch in _iter_batches(train_rows, batch_size, cfg, dataset_ids):
            span_feats, _span_mask, base_logits = _frozen_span_feats(net, batch, device)
            class_ignore = batch["span_class_ignore"].to(device).clone()
            if policy == "negative":
                # Activate the ORGANIC=0 negative on MONOMER (ORGANIC-ignored) spans.
                class_ignore[:, :, ORG] = False
            residual = net.polyabs_head(span_feats)
            # every row is polyabs (polymerabstracts) => row mask is all-True, so
            # span_logits = frozen base + adapter residual (base ORGANIC detached
            # in the real model; irrelevant here since the classifier is frozen).
            span_logits = base_logits + residual
            loss, _n = _masked_bce(
                span_logits,
                batch["span_targets"].to(device),
                batch["span_valid"].to(device),
                batch["class_mask"].to(device),
                class_ignore,
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.polyabs_head.parameters(), 1.0)
            opt.step()


# ---------------------------------------------------------------------------
# evaluate strict ORGANIC span F1 on one fold
# ---------------------------------------------------------------------------
@torch.no_grad()
def _eval_organic(net, rows, cfg, device, dataset_ids, tau):
    net.eval()
    preds: list[frozenset] = []
    golds: list[frozenset] = []
    masks: list = []
    for batch in _iter_batches(rows, 256, cfg, dataset_ids):
        span_feats, span_mask, base_logits = _frozen_span_feats(net, batch, device)
        residual = net.polyabs_head(span_feats)
        span_logits = base_logits + residual
        probs = torch.sigmoid(span_logits).cpu().numpy()
        per_example = decode_threshold(
            probs, span_mask.cpu().numpy(), batch["seq_len"].cpu().numpy(),
            cfg.l_max, tau,
        )
        for j, ents in enumerate(per_example):
            preds.append(frozenset((e.start, e.end, e.label) for e in ents))
            golds.append(batch["gold_triples"][j])
            masks.append(batch["class_mask"][j])
    res = span_f1(preds, golds, masks)
    return res["per_class"]["ORGANIC"]


# ---------------------------------------------------------------------------
# doc-level folds
# ---------------------------------------------------------------------------
def _doc_folds(rows, k, seed):
    """Assign polymerabstracts rows to ``k`` folds grouped by document (id field
    2), deterministic shuffle. Returns list of (train_rows, val_rows)."""
    by_doc: dict[str, list] = defaultdict(list)
    for r in rows:
        doc = r["id"].split(":")[2]
        by_doc[doc].append(r)
    docs = sorted(by_doc)
    rng = np.random.default_rng(seed)
    rng.shuffle(docs)
    fold_of = {d: i % k for i, d in enumerate(docs)}
    folds: list[list[list]] = [[] for _ in range(k)]
    for d, rows_d in by_doc.items():
        folds[fold_of[d]].extend(rows_d)
    out = []
    for i in range(k):
        val_rows = folds[i]
        train_rows = [r for j in range(k) if j != i for r in folds[j]]
        out.append((train_rows, val_rows))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="cv_monomer_policy")
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--model", type=Path,
                        default=Path("artifacts/releases/current/model.pt"))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tau", type=float, default=0.5,
                        help="fixed decode threshold for both policies (fair comp)")
    parser.add_argument("--device", default="cpu", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    bootstrap()
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    rows = [r for r in load_examples(args.snapshot)
            if r["dataset"] == "polymerabstracts" and r["split"] == "train"]
    if not rows:
        print("error: no polymerabstracts train rows", file=sys.stderr)
        return 2
    print(f"polymerabstracts train rows: {len(rows)}  device={device}")

    # V3.5 model (adapter) loaded from the V3.4.0 release; adapter stays zero-init.
    cfg = ModelConfig(use_polyabs_head=True)
    net = ChemMindNet(cfg)
    ckpt = torch_load(args.model)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    missing, unexpected = net.load_state_dict(state, strict=False)
    adapter_missing = [k for k in missing if k.startswith("polyabs_head")]
    print(f"loaded V3.4.0 weights: {len(unexpected)} unexpected, "
          f"{len(adapter_missing)} adapter keys initialised fresh (zero-init)")
    # Freeze everything; only the adapter trains.
    for p in net.parameters():
        p.requires_grad_(False)
    for p in net.polyabs_head.parameters():
        p.requires_grad_(True)
    net = net.to(device)

    dataset_ids = {"polymerabstracts": 0}
    tau = np.full(len(CLASSES), args.tau, dtype=np.float32)
    folds = _doc_folds(rows, args.folds, args.seed)

    results: dict[str, dict] = {}
    for policy in POLICIES:
        fold_f1s = []
        for fi, (train_rows, val_rows) in enumerate(folds):
            # reset the adapter to zero-init for each fold/policy (clean start)
            with torch.no_grad():
                torch.nn.init.zeros_(net.polyabs_head.fc2.weight)
                torch.nn.init.zeros_(net.polyabs_head.fc2.bias)
            _train_adapter(net, train_rows, cfg, device, dataset_ids, policy,
                           args.epochs, args.batch_size, args.lr)
            org = _eval_organic(net, val_rows, cfg, device, dataset_ids, tau)
            fold_f1s.append(org["f1"])
            print(f"  [{policy}] fold {fi}: ORGANIC strict F1={org['f1']:.4f} "
                  f"P={org['precision']:.4f} R={org['recall']:.4f} "
                  f"tp={org['tp']} fp={org['fp']} fn={org['fn']}")
        results[policy] = {
            "mean_organic_f1": float(np.mean(fold_f1s)),
            "std_organic_f1": float(np.std(fold_f1s)),
            "fold_f1s": [float(x) for x in fold_f1s],
        }
        print(f"[{policy}] mean ORGANIC strict F1 = {results[policy]['mean_organic_f1']:.4f} "
              f"(+/- {results[policy]['std_organic_f1']:.4f})")

    winner = max(POLICIES, key=lambda p: results[p]["mean_organic_f1"])
    delta = results["negative"]["mean_organic_f1"] - results["ignored"]["mean_organic_f1"]
    print(f"\nWINNER: {winner}  (negative - ignored = {delta:+.4f})")

    report = {
        "snapshot": str(args.snapshot),
        "model": str(args.model),
        "n_train_rows": len(rows),
        "folds": args.folds,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "tau": args.tau,
        "device": device,
        "metric": "strict ORGANIC span F1 (ORGANIC pred on MONOMER span = FP)",
        "results": results,
        "winner": winner,
        "delta_negative_minus_ignored": float(delta),
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.out:
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False),
                            encoding="utf-8")
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())