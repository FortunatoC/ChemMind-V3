"""V3.6+ SSL pre-training — masked subword-bucket prediction on the shared backbone.

Lever 2: lift MatScholar / sofc-exp representation quality by pre-training the
backbone (subword hash embedding + ID-CNN char filters + dilated context) with a
self-supervised masked-subword objective, then DISCARDING the temporary
prediction head and keeping ONLY the backbone weights. ``chemmind-train
--init-backbone <path>`` loads them into the supervised run. The inference
architecture and parameter count are unchanged, so the latency/throughput
profile is identical to a from-scratch run (~3.5ms, same sps).

Task: mask random subword slots (bucket -> 0 = padding), forward the backbone to
h (B, T, d_h), predict each masked slot's ORIGINAL bucket id from its token's h
through a temporary ``Linear(d_h -> num_buckets)`` head; CE loss on the masked
slots. Backbone-only state_dict (keys ``subword.* / char_cnn.* / context.* /
mhsa.*``) is saved to ``--out``.

Data: the snapshot's TRAIN split only (leak-free by construction — the val/test
golden split and golden-200 are never touched; the ingestion-stamped ``split``
column already excludes held-out ``test`` rows).

V3.7 additions:
- ``--amp {auto,off,bf16}`` (default ``auto``: bf16 autocast on CUDA, off on
  CPU) wraps the backbone forward and the chunked head in
  ``torch.autocast(..., dtype=torch.bfloat16)``; CE stays fp32 (chunk logits
  are cast up before ``cross_entropy``) and params/grads stay fp32, so bf16
  is a pure speed/memory lever (bf16 has the fp32 exponent range: no scaler).
- ``--epochs`` default 12 with ``--early-stopping-patience`` (2) /
  ``--plateau-delta`` (0.015): stop when the last ``patience`` consecutive
  epoch-over-epoch TRAIN-loss improvements are all < ``delta``. The plateau
  uses train loss only — no val set is touched, so the leak-free guarantee is
  unchanged.
- the loss curve is always written to ``<out stem>_curve.json`` next to
  ``--out`` (per-epoch loss/seconds/batches + config + stopped_early).

Usage (RTX 4060):
    uv run --no-sync python scripts/pretrain_ssl.py \
        --data data/processed/s14_<...> --device cuda --epochs 12 \
        --batch-size 64 --amp bf16

V3.8 corpus mode (leak-free corpus from scripts/build_ssl_corpus.py):
    uv run --no-sync python scripts/pretrain_ssl.py \
        --corpus data/processed/ssl_v38_corpus.parquet --device cuda \
        --epochs 25 --batch-size 64 --amp bf16

Smoke test on CPU:
    uv run --no-sync python scripts/pretrain_ssl.py --data <snap> \
        --device cpu --epochs 1 --batch-size 8 --num-workers 0 --max-rows 256 \
        --out /tmp/ssl_smoke.pt
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

# Backbone module prefixes kept after SSL (everything else — mention head, span
# builder, classifier, polyabs adapter — is task-specific and discarded).
_BACKBONE_PREFIXES = ("subword.", "char_cnn.", "context.", "mhsa.")


def _mask_subwords(buckets: torch.Tensor, mask_rate: float):
    """Mask ``mask_rate`` of the REAL subword slots (bucket > 0); padding (0)
    stays padding. Returns ``(masked_buckets, mask, targets)`` where ``mask``
    selects the masked slots and ``targets`` their original bucket ids."""
    real = buckets > 0
    if not bool(real.any()):
        return buckets, real, buckets[real]  # empty targets -> batch skipped
    rand = torch.rand(buckets.shape, dtype=torch.float32, device=buckets.device)
    mask = real & (rand < mask_rate)
    targets = buckets[mask]
    masked = buckets.clone()
    masked[mask] = 0
    return masked, mask, targets


# Head+CE chunk size: bounds the transient (chunk, num_buckets) fp32
# logits/log-softmax/grad tensors to ~3 * chunk * num_buckets * 4 B (~2.5 GB at
# chunk=2048) regardless of batch T or subwords-per-token.
_SSL_HEAD_CHUNK = 2048


def ssl_step(net, head, opt, buckets, byte_ids, mask_rate, amp: bool = False):
    """Masked-subword CE with chunked gradient accumulation.

    Returns the global mean CE (float), or None if nothing was masked (caller
    skips ``opt.step()``). One ``backward()`` per head chunk with a single
    ``opt.step()`` by the caller — identical objective to a full-batch CE, but
    the (N, num_buckets) logit/log-softmax/grad tensors are never all live at
    once. N = masked SUBWORD slots (~mask_rate * B * T * subwords/token): at
    B=64, T=150-256 that is thousands of rows, and head(h) over all of them
    (or over all (B, T) tokens) would be multiple GB on an 8 GB GPU (OOM).

    ``amp=True`` runs the backbone forward and each head chunk under
    ``torch.autocast(device_type, dtype=torch.bfloat16)``: matmuls/conv in
    bf16, CE in fp32 (chunk logits cast up before ``cross_entropy``), params
    and grads fp32 (bf16 needs no loss scaler). ``amp=False`` is plain fp32.
    """
    masked, mask, targets = _mask_subwords(buckets, mask_rate)
    n = targets.numel()
    if n == 0:
        return None
    device_type = buckets.device.type
    with torch.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=amp):
        h = net.encode(masked, byte_ids)  # (B, T, d_h)
    b_idx, t_idx, _ = torch.nonzero(mask, as_tuple=True)
    h_masked = h[b_idx, t_idx]  # (N, d_h) — gather BEFORE the 100k-wide head
    opt.zero_grad(set_to_none=True)
    total = 0.0
    for start in range(0, n, _SSL_HEAD_CHUNK):
        end = min(start + _SSL_HEAD_CHUNK, n)
        with torch.autocast(device_type=device_type, dtype=torch.bfloat16,
                            enabled=amp):
            logits = head(h_masked[start:end])
        # CE in fp32: bf16 log-softmax loses precision on 100k-wide logits.
        chunk_loss = F.cross_entropy(logits.float(), targets[start:end])
        scale = (end - start) / n  # chunk mean -> global mean
        # retain_graph keeps the shared backbone alive across chunks; each
        # chunk's head/CE transients are freed by its own backward. Without
        # this, chunk 2+ backward through the freed graph raises RuntimeError.
        (chunk_loss * scale).backward(retain_graph=end < n)
        total += float(chunk_loss.detach()) * (end - start)
    return total / n


def _plateau_reached(losses: list[float], patience: int, delta: float) -> bool:
    """True when the last ``patience`` consecutive epoch-over-epoch improvements
    are all smaller than ``delta`` (train-loss plateau). ``patience <= 0``
    disables early stopping. Uses TRAIN loss only — no val set is touched, so
    the leak-free guarantee is untouched."""
    if patience <= 0 or len(losses) < patience + 1:
        return False
    recent = [losses[i - 1] - losses[i]
              for i in range(len(losses) - patience, len(losses))]
    return all(d < delta for d in recent)


def _write_curve(path: Path, entries: list[dict], stopped_early: bool,
                 args) -> None:
    """Persist the per-epoch loss curve (+ config) as JSON next to --out."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "stopped_early": bool(stopped_early),
        "epochs": entries,
        "config": {
            "data": str(args.data), "corpus": str(args.corpus),
            "out": str(args.out),
            "device": args.device, "epochs": args.epochs,
            "batch_size": args.batch_size, "mask_rate": args.mask_rate,
            "lr": args.lr, "weight_decay": args.weight_decay,
            "seed": args.seed, "amp": args.amp,
            "early_stopping_patience": args.early_stopping_patience,
            "plateau_delta": args.plateau_delta,
        },
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_corpus_rows(path: Path, cfg):
    """V3.8 corpus parquet -> featurized training rows (+ drift-skip count).

    Schema ``{id, source, text, tokens}`` (scripts/build_ssl_corpus.py). Each
    row is re-tokenized and checked against the stored token strings
    (tokenizer-drift guard: a row that no longer tokenizes identically is
    skipped and counted, never silently featurized under a different
    tokenization). ``buckets``/``byte_ids`` are computed here so the parquet
    stays small. Rows carry no gold spans (pure SSL text); ``dataset`` is the
    constant ``ssl-corpus`` (unknown to dataset_ids -> implicit bias row;
    not polyabs; not mention-excluded).
    """
    import pandas as pd

    from chemmind.text import token_features, tokenize

    df = pd.read_parquet(path)
    rows: list[dict] = []
    skipped = 0
    for rec in df.to_dict("records"):
        text = str(rec["text"])
        toks = tokenize(text)
        if [t.text for t in toks] != list(rec["tokens"]):
            skipped += 1
            continue
        buckets, byte_ids = token_features(toks, cfg.num_buckets, cfg.max_bytes)
        rows.append({
            "id": str(rec.get("id", f"ssl:{len(rows)}")),
            "dataset": "ssl-corpus",
            "text": text,
            "tokens": [t.text for t in toks],
            "buckets": buckets,
            "byte_ids": byte_ids,
            "span_starts": [],
            "span_ends": [],
            "span_labels": [],
            "tier_weight": 1.0,
        })
    return rows, skipped


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="pretrain_ssl", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--data", type=Path, default=None,
                    help="snapshot dir (its TRAIN split is used; val/test excluded)")
    ap.add_argument("--corpus", type=Path, default=None,
                    help="V3.8 SSL corpus parquet {id, source, text, tokens} "
                         "(scripts/build_ssl_corpus.py); overrides --data")
    ap.add_argument("--out", type=Path, default=Path("runs/ssl_v36/ssl_backbone.pt"),
                    help="output backbone state_dict path")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--epochs", type=int, default=12,
                    help="max epochs (default 12; early stopping may cut it short)")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--mask-rate", type=float, default=0.15,
                    help="fraction of real subword slots masked per batch")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-rows", type=int, default=0,
                    help="cap train rows for smoke tests (0 = all)")
    ap.add_argument("--amp", default="auto", choices=["auto", "off", "bf16"],
                    help="bf16 autocast for forward+head: auto = bf16 on cuda, "
                         "off on cpu (default); off/bf16 force")
    ap.add_argument("--early-stopping-patience", type=int, default=2,
                    help="stop after this many consecutive epochs with train-loss "
                         "improvement < plateau-delta (0 disables)")
    ap.add_argument("--plateau-delta", type=float, default=0.015,
                    help="train-loss improvement below this counts as plateau")
    args = ap.parse_args(argv)

    torch.manual_seed(args.seed)
    from chemmind.config import ModelConfig, TrainConfig
    from chemmind.ingestion.pipeline import load_examples
    from chemmind.model import ChemMindNet
    from chemmind.training.data import (
        ExampleStore, build_dataset_ids, make_dataloader, split_for_training,
    )

    if bool(args.data) == bool(args.corpus):
        print("error: provide exactly one of --data / --corpus", file=sys.stderr)
        return 2
    # Backbone architecture MUST match chemmind-train defaults so --init-backbone
    # loads cleanly (polyabs is task-side, not a backbone key).
    model_cfg = ModelConfig()
    if args.corpus is not None:
        train_rows, skipped = load_corpus_rows(args.corpus, model_cfg)
        msg = f"corpus: {len(train_rows)} rows from {args.corpus}"
        if skipped:
            msg += f"; {skipped} skipped (tokenization drift)"
        print(msg)
    else:
        rows = load_examples(args.data)
        train_rows, _ = split_for_training(rows, val_ratio=0.0, seed=args.seed)
    if args.max_rows and args.max_rows < len(train_rows):
        train_rows = train_rows[: args.max_rows]
    if not train_rows:
        print("error: no training rows (check --data / --corpus)", file=sys.stderr)
        return 2
    dataset_ids = build_dataset_ids(train_rows)
    store = ExampleStore(train_rows)
    train_cfg = TrainConfig(batch_size=args.batch_size, num_workers=args.num_workers,
                            device=args.device)
    loader = make_dataloader(store, model_cfg, train_cfg, dataset_ids,
                             shuffle=True, seed=args.seed, num_workers=args.num_workers)

    device = train_cfg.resolved_device()
    amp = device.startswith("cuda") if args.amp == "auto" else (args.amp == "bf16")
    net = ChemMindNet(model_cfg).to(device)
    head = nn.Linear(model_cfg.d_h, model_cfg.num_buckets).to(device)
    opt = torch.optim.AdamW(list(net.parameters()) + list(head.parameters()),
                            lr=args.lr, weight_decay=args.weight_decay)

    head_m = sum(p.numel() for p in head.parameters()) / 1e6
    print(f"SSL pretraining | rows={len(train_rows)} device={device} "
          f"epochs={args.epochs} batch={args.batch_size} mask_rate={args.mask_rate} "
          f"amp={'bf16' if amp else 'off'}")
    print(f"backbone d_h={model_cfg.d_h} -> temporary head Linear({model_cfg.d_h}, "
          f"{model_cfg.num_buckets}) = {head_m:.1f}M params (discarded after SSL)")

    curve: list[dict] = []
    losses: list[float] = []
    stopped_early = False
    for epoch in range(1, args.epochs + 1):
        net.train()
        head.train()
        t0 = time.time()
        run_loss = 0.0
        n = 0
        for batch in loader:
            buckets = batch["buckets"].to(device, non_blocking=True)
            byte_ids = batch["byte_ids"].to(device, non_blocking=True)
            loss = ssl_step(net, head, opt, buckets, byte_ids, args.mask_rate,
                            amp=amp)
            if loss is None:
                continue
            opt.step()
            run_loss += loss
            n += 1
        avg = run_loss / max(n, 1)
        seconds = time.time() - t0
        print(f"  epoch {epoch}/{args.epochs}: loss={avg:.4f} "
              f"({n} batches, {seconds:.1f}s)")
        curve.append({"epoch": epoch, "loss": avg, "seconds": seconds,
                      "batches": n})
        losses.append(avg)
        if _plateau_reached(losses, args.early_stopping_patience,
                            args.plateau_delta):
            print(f"  early stop: train-loss plateau "
                  f"(< {args.plateau_delta} for "
                  f"{args.early_stopping_patience} consecutive epochs)")
            stopped_early = True
            break

    curve_path = args.out.with_name(args.out.stem + "_curve.json")
    _write_curve(curve_path, curve, stopped_early, args)
    print(f"loss curve -> {curve_path}")
    backbone_sd = {k: v.cpu() for k, v in net.state_dict().items()
                   if k.startswith(_BACKBONE_PREFIXES)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(backbone_sd, args.out)
    print(f"saved {len(backbone_sd)} backbone tensors -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())