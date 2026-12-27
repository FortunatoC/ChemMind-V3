"""Measure the opt-in IUPAC post-decode merge (V3.7 prep) on ChEMU val + golden-200.

The merge (:func:`chemmind.decoding.merge_iupac_entities`) is a POST-DECODE
reassembly: base tokenization is never touched. Two modes:

  --mode golden200  re-tokenize the golden records (read-only alignment check),
                    map each existing prediction to its char span, apply the
                    merge, and re-score strict / relaxed / mapped-COM before vs
                    after. Reports both "iupac-only" and the realistic chain
                    "merge_adjacent_entities -> merge_iupac_entities".
  --mode chemu-val  run a release model over the snapshot's ChEMU val rows,
                    decode at the calib general tau, and measure per-class /
                    macro span F1 + class-agnostic strict/relaxed before vs
                    after the merge.

Usage:
    uv run --no-sync python scripts/measure_iupac_merge.py \
        --mode golden200 --preds reports/preds_v360_golden200_final.jsonl
    uv run --no-sync python scripts/measure_iupac_merge.py \
        --mode chemu-val --snapshot data/processed/s14_<...> \
        --release artifacts/releases/current --device cpu
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import eval_external_preds as ev  # noqa: E402  (sibling scorer)

from chemmind.checkpoint import read_json  # noqa: E402
from chemmind.decoding import (  # noqa: E402
    Entity,
    decode,
    logits_to_probs,
    merge_adjacent_entities,
    merge_iupac_entities,
)
from chemmind.taxonomy import CLASS_TO_INDEX  # noqa: E402
from chemmind.text import normalize_unicode, token_features, tokenize  # noqa: E402


def _delta(b: float, a: float) -> str:
    return f"{b:.4f} -> {a:.4f} (d={a - b:+.4f})"


def run_golden200(args) -> int:
    golden = ev._load_jsonl(Path(args.golden))
    preds = ev._load_jsonl(Path(args.preds))
    ids = [g for g in golden if g in preds]
    if not ids:
        raise SystemExit("error: no overlapping ids between golden and preds")

    def merged_variant(apply_adjacent: bool):
        out = {}
        n_merge = 0
        skipped = 0
        for gid in ids:
            rec = golden[gid]
            text = normalize_unicode(rec["text"])
            tokens = tokenize(text)
            if [t.text for t in tokens] != rec["tokens"]:
                skipped += 1  # tokenization drifted: leave predictions untouched
                out[gid] = preds[gid]
                continue
            ts_ = [t.start for t in tokens]
            te_ = [t.end for t in tokens]
            ents = [Entity(x["start"], x["end"], x["label"], 1.0)
                    for x in preds[gid]["predictions"]]
            if any(e.end > len(tokens) for e in ents):
                skipped += 1
                out[gid] = preds[gid]
                continue
            if apply_adjacent:
                ents = merge_adjacent_entities(ents)
            spans = [(ts_[e.start], te_[e.end - 1]) for e in ents]
            n_before = len(ents)
            ents = merge_iupac_entities(ents, spans, text)
            n_merge += n_before - len(ents)
            out[gid] = {"id": gid, "predictions": [
                {"start": e.start, "end": e.end, "label": e.label} for e in ents]}
        return out, n_merge, skipped

    print(f"golden-200 merge measurement: {len(ids)} records "
          f"(preds={args.preds})")
    base = ev._score(ids, golden, preds)
    for label, apply_adj in (("iupac-only", False), ("adjacent+iupac", True)):
        mp, n_merge, skipped = merged_variant(apply_adj)
        after = ev._score(ids, golden, mp)
        print(f"\n  [{label}] merges applied: {n_merge} "
              f"(records skipped for tokenization drift: {skipped})")
        for key, name in (("class_agnostic", "strict  "),
                          ("class_agnostic_relaxed", "relaxed")):
            b, a = base[key], after[key]
            print(f"    {name} F1 {_delta(b['f1'], a['f1'])}  "
                  f"tp {b['tp']}->{a['tp']} fp {b['fp']}->{a['fp']} "
                  f"fn {b['fn']}->{a['fn']}")
        b = base["mapped"]["per_class"]["CHEM_OR_MAT"]
        a = after["mapped"]["per_class"]["CHEM_OR_MAT"]
        print(f"    mapped COM F1 {_delta(b['f1'], a['f1'])}")
        print(f"    macro_f1     {_delta(base['macro_f1'], after['macro_f1'])}")
    return 0


def run_chemu_val(args) -> int:
    import torch

    from chemmind.cli.predict import load_model_and_config
    from chemmind.ingestion.pipeline import load_examples
    from chemmind.metrics import span_f1
    from chemmind.training.data import collate_fn

    rows = load_examples(Path(args.snapshot))
    val = [r for r in rows if r["dataset"] == "chemu" and r["split"] == "val"]
    if not val:
        raise SystemExit("error: no chemu val rows in snapshot")

    model, state = load_model_and_config(Path(args.release) / "model.pt")
    cfg = model.config
    model.load_state_dict(state)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()

    calib = read_json(Path(args.release) / "calib.json")
    T = np.asarray(calib["temperature"], dtype=np.float32)
    tau = np.full(len(CLASS_TO_INDEX), 0.5, dtype=np.float32)
    for cls, v in calib.get("thresholds", {}).items():
        tau[CLASS_TO_INDEX[cls]] = float(v)

    preds = {"decode": [], "iupac": [], "chain": []}
    golds: list[frozenset] = []
    masks: list[np.ndarray] = []
    n_merge = 0
    n_skip = 0
    examples = []
    for r in val:
        text = r["text"]
        tokens = tokenize(text)  # Token objects (features need .text/.start/.end)
        if [t.text for t in tokens] != r["tokens"]:
            n_skip += 1  # tokenization drift: snapshot rows must align 1:1
            continue
        ts_ = [t.start for t in tokens]
        te_ = [t.end for t in tokens]
        buckets, byte_ids = token_features(tokens, cfg.num_buckets, cfg.max_bytes)
        row = {
            "id": r["id"], "dataset": r["dataset"], "text": text, "char_offset": 0,
            "tokens": tokens, "token_starts": ts_, "token_ends": te_,
            "buckets": buckets, "byte_ids": byte_ids,
            "span_starts": [], "span_ends": [], "span_labels": [], "tier_weight": 1.0,
        }
        batch = collate_fn([row], cfg.l_max, cfg.max_bytes, {},
                           cfg.num_dataset_biases)
        batch = {k: (v.to(device) if torch.is_tensor(v) else v)
                 for k, v in batch.items()}
        with torch.no_grad():
            out = model(batch["buckets"], batch["byte_ids"], batch["seq_len"], None)
        probs = logits_to_probs(out.span_logits, T)
        span_mask = out.span_mask.cpu().numpy()
        seq_len = batch["seq_len"].cpu().numpy()
        ents = decode(probs, span_mask, seq_len, cfg.l_max,
                      mode="threshold", thresholds=tau)[0]
        spans = [(ts_[e.start], te_[e.end - 1]) for e in ents]
        ents_iupac = merge_iupac_entities(ents, spans, text)
        ents_adj = merge_adjacent_entities(ents)
        spans_adj = [(ts_[e.start], te_[e.end - 1]) for e in ents_adj]
        ents_chain = merge_iupac_entities(ents_adj, spans_adj, text)
        n_merge += len(ents) - len(ents_iupac)
        if len(examples) < 6 and len(ents) != len(ents_iupac):
            examples.append((text, ents, ents_iupac))
        preds["decode"].append(
            frozenset((e.start, e.end, e.label) for e in ents))
        preds["iupac"].append(
            frozenset((e.start, e.end, e.label) for e in ents_iupac))
        preds["chain"].append(
            frozenset((e.start, e.end, e.label) for e in ents_chain))

        ign = r.get("span_ignored")
        if ign is None or len(ign) != len(r["span_starts"]):
            ign = [False] * len(r["span_starts"])
        gold = set()
        for s, e, lbls, ig in zip(r["span_starts"], r["span_ends"],
                                  r["span_labels"], ign):
            if ig:
                continue
            for lbl in lbls:
                gold.add((s, e, lbl))
        golds.append(frozenset(gold))
        masks.append(np.asarray(r["dataset_mask"], dtype=np.float32))

    def score_variant(pl):
        res = span_f1(pl, golds, masks)
        p_ca = [frozenset((s, e) for s, e, _ in p) for p in pl]
        g_ca = [frozenset((s, e) for s, e, _ in g) for g in golds]
        return res, ev._span_f1_agnostic(p_ca, g_ca), \
            ev._span_f1_agnostic_relaxed(p_ca, g_ca)

    print(f"chemu-val merge measurement: {len(val) - n_skip} rows "
          f"({n_skip} skipped for tokenization drift), "
          f"release={args.release}, device={device}, T={list(np.round(T, 3))}, "
          f"tau={dict(zip(CLASS_TO_INDEX, np.round(tau, 2)))}")
    print(f"  gold spans: {sum(len(g) for g in golds)} "
          f"(L>12: {sum(1 for g in golds for (s, e, _) in g if e - s > 12)})")
    results = {name: score_variant(pl) for name, pl in preds.items()}
    for name in ("decode", "iupac", "chain"):
        res, st, rx = results[name]
        com = res["per_class"]["CHEM_OR_MAT"]
        print(f"\n  [{name}]")
        print(f"    COM strict F1 {com['f1']:.4f} "
              f"(P {com['precision']:.4f} R {com['recall']:.4f}, "
              f"tp{com['tp']}/fp{com['fp']}/fn{com['fn']})")
        print(f"    macro_f1       {res['macro_f1']:.4f}")
        print(f"    agnostic strict F1 {st['f1']:.4f} "
              f"(tp{st['tp']}/fp{st['fp']}/fn{st['fn']})")
        print(f"    agnostic relaxed F1 {rx['f1']:.4f} "
              f"(tp{rx['tp']}/fp{rx['fp']}/fn{rx['fn']})")
    # explicit before/after deltas for the merge itself
    b_com = results["decode"][0]["per_class"]["CHEM_OR_MAT"]["f1"]
    i_com = results["iupac"][0]["per_class"]["CHEM_OR_MAT"]["f1"]
    c_com = results["chain"][0]["per_class"]["CHEM_OR_MAT"]["f1"]
    print(f"\n  deltas: COM strict iupac {_delta(b_com, i_com)}, "
          f"chain {_delta(b_com, c_com)}")
    b_rx = results["decode"][2]["f1"]
    i_rx = results["iupac"][2]["f1"]
    c_rx = results["chain"][2]["f1"]
    print(f"          relaxed agnostic iupac {_delta(b_rx, i_rx)}, "
          f"chain {_delta(b_rx, c_rx)}")
    print(f"  iupac merges applied: {n_merge}")
    for text, eb, ea in examples:
        print(f"    e.g. {text[:60]!r}")
        print(f"         before: {[(e.start, e.end, e.label) for e in eb]}")
        print(f"         after:  {[(e.start, e.end, e.label) for e in ea]}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="measure_iupac_merge",
                                 description=__doc__)
    ap.add_argument("--mode", required=True, choices=["golden200", "chemu-val"])
    ap.add_argument("--golden", default=str(REPO / "data" / "benchmarks"
                                               / "pareto_golden_200.jsonl"))
    ap.add_argument("--preds", default=str(REPO / "reports"
                                           / "preds_v360_golden200_final.jsonl"))
    ap.add_argument("--snapshot", default=None)
    ap.add_argument("--release", default=str(REPO / "artifacts" / "releases"
                                             / "current"))
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    args = ap.parse_args(argv)
    if args.mode == "golden200":
        return run_golden200(args)
    if not args.snapshot:
        raise SystemExit("error: --mode chemu-val requires --snapshot")
    return run_chemu_val(args)


if __name__ == "__main__":
    sys.exit(main())