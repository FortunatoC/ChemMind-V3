"""V3.9 point 3 — paired bootstrap (CPU, no training).

Compares V3.6.0, V3.8.0 and the 50/50 probability Ensemble (V3.8.0+V3.8.1,
decoded at V3.8.0 thresholds) on:
  - golden-200: class-agnostic strict, relaxed, per-class macro
  - s14 test: per-class macro on original5 (bc5cdr/chemu/matscholar/
    polymerabstracts/sofc-exp) and overall

Paired bootstrap: 2000 row resamples, 95% CI on the mean delta, two-sided
p-value. Per-row contributions (per-class tp/fp/fn + agnostic strict/relaxed)
are precomputed once, then summed over resamples (F1 is a ratio of pooled sums,
so resampling rows and re-summing is exact).

original5 definition confirmed from scripts/eval_holdout_test.py:
ORIGINAL5_DATASETS = {bc5cdr, chemu, matscholar, polymerabstracts, sofc-exp}.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, ".")
from chemmind.checkpoint import torch_load
from chemmind.config import ModelConfig
from chemmind.decoding import decode, logits_to_probs
from chemmind.ingestion.pipeline import load_examples
from chemmind.model.network import ChemMindNet
from chemmind.taxonomy import (
    CLASSES,
    CLASS_TO_INDEX,
    POLYABS_DATASETS,
    dataset_mask,
    is_polyabs_dataset,
)
from chemmind.text import is_solvent_stopword, normalize_unicode, token_features, tokenize
from chemmind.training.data import collate_fn

DEVICE = "cpu"
L_MAX = 12
MAX_BYTES = 24
N_BOOT = 2000
SEED = 42
C = len(CLASSES)

V360_RUN = "artifacts/releases/current"
V380_RUN = "runs/20261227_174121_full"
V381_RUN = "runs/20261227_185148_full"


def load_model(run_dir: str):
    run = Path(run_dir)
    ck_path = run / "best_val.pt"
    if not ck_path.exists():
        ck_path = run / "model.pt"  # release artifact
    ck = torch_load(ck_path)
    cfg = ModelConfig.from_dict(ck["config"]["model"])
    net = ChemMindNet(cfg)
    net.load_state_dict(ck["model"], strict=True)
    net.to(DEVICE).eval()
    for p in net.parameters():
        p.requires_grad_(False)
    calib = json.loads((run / "calib.json").read_text())
    temp = calib.get("temperature", 1.0)
    tau = np.full(C, 0.5, dtype=np.float32)
    tau_poly = tau.copy()
    for cls, v in calib.get("thresholds", {}).items():
        if cls in CLASS_TO_INDEX:
            tau[CLASS_TO_INDEX[cls]] = float(v)
    for cls, v in calib.get("thresholds_polyabs", {}).items():
        if cls in CLASS_TO_INDEX:
            tau_poly[CLASS_TO_INDEX[cls]] = float(v)
    return net, cfg, temp, tau, tau_poly


def build_row(text: str, rid: str, dataset: str):
    text = normalize_unicode(text)
    tokens = tokenize(text)
    buckets, byte_ids = token_features(tokens, 100_000, MAX_BYTES)
    return {
        "id": rid, "dataset": dataset, "text": text, "char_offset": 0,
        "tokens": [t.text for t in tokens],
        "token_starts": [t.start for t in tokens],
        "token_ends": [t.end for t in tokens],
        "buckets": buckets, "byte_ids": byte_ids,
        "span_starts": [], "span_ends": [], "span_labels": [],
        "span_ignored": [], "tier_weight": 1.0,
        "dataset_mask": dataset_mask(dataset),
    }


@torch.no_grad()
def _forward_probs(rows, net, cfg, temp, polyabs):
    """Collate + forward a homogeneous (all-polyabs or all-general) row group.
    Returns list of per-row (T_i, l_max, C) float32 numpy prob arrays."""
    batch = collate_fn(rows, L_MAX, MAX_BYTES, {}, cfg.num_dataset_biases)
    batch = {k: (v.to(DEVICE) if torch.is_tensor(v) else v) for k, v in batch.items()}
    polyabs_mask = None
    if polyabs and getattr(net, "polyabs_head", None) is not None:
        polyabs_mask = torch.ones(len(rows), dtype=torch.bool, device=DEVICE)
    out = net(batch["buckets"], batch["byte_ids"], batch["seq_len"], None,
              polyabs_mask=polyabs_mask)
    probs = torch.as_tensor(logits_to_probs(out.span_logits, temp), dtype=torch.float32)
    seq_len = batch["seq_len"].cpu()
    res = []
    for i in range(len(rows)):
        T_i = int(seq_len[i].item())
        per = probs[i, : T_i * L_MAX].reshape(T_i, L_MAX, C)
        res.append(per)
    return res


_S_IDX = np.arange(L_MAX)[None, :]  # reused for vectorized span validity


def _valid_span_mask(T: int) -> np.ndarray:
    """(T*L_MAX,) bool: slot (start, ln) valid iff start + (ln+1) <= T."""
    s = np.arange(T)[:, None]
    return (s + _S_IDX + 1 <= T).reshape(-1)


def predict_rows(rows, net, cfg, temp, tau, tau_poly, nets_ens=None, chunk=64):
    """Per-row decoded entity lists [{start,end,label}], grouped by polyabs and
    processed in chunks of ``chunk`` rows (CPU-memory safe). nets_ens: optional
    second (net,temp) for the 50/50 probability ensemble (decoded at THIS
    model's tau/tau_poly)."""
    by_poly: dict[bool, list] = defaultdict(list)
    for r in rows:
        by_poly[is_polyabs_dataset(r["dataset"])].append(r)
    out_rows: list[list] = [[] for _ in rows]
    index = {id(r): i for i, r in enumerate(rows)}
    for poly, group in by_poly.items():
        if not group:
            continue
        use_tau = tau_poly if poly else tau
        for cstart in range(0, len(group), chunk):
            cgroup = group[cstart:cstart + chunk]
            probs_a = _forward_probs(cgroup, net, cfg, temp, poly)
            if nets_ens is not None:
                net2, temp2 = nets_ens
                probs_b = _forward_probs(cgroup, net2, cfg, temp2, poly)
                probs = [(a + b) / 2.0 for a, b in zip(probs_a, probs_b)]
            else:
                probs = probs_a
            for r, p in zip(cgroup, probs):
                T = p.shape[0]
                flat = p.reshape(-1, C)  # (T*l_max, C)
                span_mask = _valid_span_mask(T)
                ents = decode(flat[None], span_mask[None], np.array([T]), L_MAX,
                              mode="threshold", thresholds=use_tau)[0]
                n = len(r["tokens"])
                preds = []
                for ent in ents:
                    if ent.end > n:
                        continue
                    surface = r["text"][r["token_starts"][ent.start]: r["token_ends"][ent.end - 1]]
                    if is_solvent_stopword(surface):
                        continue
                    preds.append({"start": int(ent.start), "end": int(ent.end), "label": ent.label})
                preds.sort(key=lambda e: (e["start"], e["end"], e["label"]))
                out_rows[index[id(r)]] = preds
    return out_rows


# ---------------- per-row contributions ----------------

def _norm_spans(spans):
    """Accept dicts {start,end,label} or tuples (start,end,label)."""
    out = []
    for s in spans:
        if isinstance(s, dict):
            out.append((s["start"], s["end"], s["label"]))
        else:
            out.append((s[0], s[1], s[2]))
    return out


def row_contrib(pred_spans, gold_spans, mask):
    """pred/gold: lists of (start, end, label) or dicts. mask: (C,) 0/1.
    Returns dict with per-class (tp,fp,fn) + agnostic strict + relaxed."""
    pred = set(_norm_spans(pred_spans))
    gold = set(_norm_spans(gold_spans))
    per_class = {}
    for ci, cls in enumerate(CLASSES):
        if float(mask[ci]) == 0.0:
            per_class[cls] = (0, 0, 0)
            continue
        pc = {(s, e) for (s, e, l) in pred if l == cls}
        gc = {(s, e) for (s, e, l) in gold if l == cls}
        per_class[cls] = (len(pc & gc), len(pc - gc), len(gc - pc))
    # agnostic strict
    gold_ca = {(s, e) for (s, e, l) in gold}
    pred_ca = {(s, e) for (s, e, l) in pred}
    strict = (len(pred_ca & gold_ca), len(pred_ca - gold_ca), len(gold_ca - pred_ca))
    # agnostic relaxed (greedy token-overlap, per eval_external_preds)
    tp = 0
    pred_list = sorted(pred_ca)
    used = [False] * len(pred_list)
    for (gs, ge) in sorted(gold_ca):
        for i, (ps, pe) in enumerate(pred_list):
            if used[i]:
                continue
            if ps < ge and gs < pe:
                used[i] = True
                tp += 1
                break
    relaxed = (tp, len(pred_ca) - tp, len(gold_ca) - tp)
    return {"per_class": per_class, "strict": strict, "relaxed": relaxed}


def f1(tp, fp, fn):
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    return 2 * p * r / (p + r) if (p + r) else 0.0


def agg(contribs, idxs):
    """Aggregate contributions over a list of row indices -> metrics dict."""
    tp_c = {cls: 0 for cls in CLASSES}
    fp_c = {cls: 0 for cls in CLASSES}
    fn_c = {cls: 0 for cls in CLASSES}
    s_tp = s_fp = s_fn = 0
    r_tp = r_fp = r_fn = 0
    for i in idxs:
        c = contribs[i]
        for cls in CLASSES:
            a, b, d = c["per_class"][cls]
            tp_c[cls] += a
            fp_c[cls] += b
            fn_c[cls] += d
        s_tp += c["strict"][0]
        s_fp += c["strict"][1]
        s_fn += c["strict"][2]
        r_tp += c["relaxed"][0]
        r_fp += c["relaxed"][1]
        r_fn += c["relaxed"][2]
    f1s = [f1(tp_c[cls], fp_c[cls], fn_c[cls]) for cls in CLASSES]
    return {
        "macro": float(np.mean(f1s)),
        "strict": f1(s_tp, s_fp, s_fn),
        "relaxed": f1(r_tp, r_fp, r_fn),
    }


def main():
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)

    net360, cfg360, temp360, tau360, taup360 = load_model(V360_RUN)
    net380, cfg380, temp380, tau380, taup380 = load_model(V380_RUN)
    net381, cfg381, temp381, tau381, taup381 = load_model(V381_RUN)
    print(f"loaded v360/v380/v381")

    # ---------- golden-200 ----------
    golden = {}
    for line in Path("data/benchmarks/pareto_golden_200.jsonl").read_text().splitlines():
        if line.strip():
            rec = json.loads(line)
            golden[rec["id"]] = rec
    g_rows = []
    g_gold = []
    g_mask = []
    for gid, rec in golden.items():
        g_rows.append(build_row(rec["text"], gid, rec["dataset"]))
        g_gold.append([(s["start"], s["end"], lbl)
                       for s in rec.get("gold_spans", []) for lbl in s.get("labels", [])])
        g_mask.append(np.asarray(dataset_mask(rec["dataset"]), dtype=np.float32))
    print(f"golden-200 rows: {len(g_rows)}")

    def load_pred_file(path):
        d = {}
        for line in Path(path).read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                d[rec["id"]] = rec.get("predictions", rec.get("predicted_spans", []))
        return d

    gids = list(golden.keys())
    pred_files = {
        "v360": load_pred_file("reports/preds_v360_golden200_final.jsonl"),
        "v380": load_pred_file("reports/preds_v38_golden200.jsonl"),
        "v381": load_pred_file("reports/preds_v381_golden200.jsonl"),
    }
    # ensemble on golden-200 (fresh inference, v380+v381 avg probs, v380 tau)
    ens_g = predict_rows(g_rows, net380, cfg380, temp380, tau380, taup380,
                         nets_ens=(net381, temp381))
    pred_golden = {
        "v360": [pred_files["v360"].get(gid, []) for gid in gids],
        "v380": [pred_files["v380"].get(gid, []) for gid in gids],
        "v381": [pred_files["v381"].get(gid, []) for gid in gids],
        "ens": ens_g,
    }
    g_contrib = {
        cfg_name: [row_contrib(pred_golden[cfg_name][i], g_gold[i], g_mask[i])
                   for i in range(len(gids))]
        for cfg_name in pred_golden
    }

    # ---------- s14 test ----------
    rows = load_examples(Path("data/processed/s14_2026.12.26_3142fc"))
    test_rows = [r for r in rows if r.get("split") == "test"]
    t_gold = [[(s, e, lbl) for s, e, lbls in zip(r["span_starts"], r["span_ends"], r["span_labels"])
               for lbl in lbls] for r in test_rows]
    t_mask = [np.asarray(r.get("dataset_mask", dataset_mask(r["dataset"])), dtype=np.float32)
              for r in test_rows]
    t_datasets = [r["dataset"] for r in test_rows]
    o5_idx = [i for i, ds in enumerate(t_datasets)
              if ds in {"bc5cdr", "chemu", "matscholar", "polymerabstracts", "sofc-exp"}]
    print(f"test rows: {len(test_rows)} | original5: {len(o5_idx)}")

    def test_preds(net, cfg, temp, tau, taup, ens_net=None, ens_temp=None):
        preds = predict_rows(test_rows, net, cfg, temp, tau, taup,
                             nets_ens=(ens_net, ens_temp) if ens_net else None)
        return [[(e["start"], e["end"], e["label"]) for e in pr] for pr in preds]

    t_pred = {
        "v360": test_preds(net360, cfg360, temp360, tau360, taup360),
        "v380": test_preds(net380, cfg380, temp380, tau380, taup380),
        "ens": test_preds(net380, cfg380, temp380, tau380, taup380,
                          ens_net=net381, ens_temp=temp381),
    }
    t_contrib = {
        cfg_name: [row_contrib(t_pred[cfg_name][i], t_gold[i], t_mask[i])
                   for i in range(len(test_rows))]
        for cfg_name in t_pred
    }

    # ---------- numpy contribution matrices ----------
    # Each row -> 18 features: per-class (tp,fp,fn) x4 classes (cols 0..11),
    # agnostic strict (tp,fp,fn) cols 12..14, relaxed cols 15..17.
    def contribs_to_np(contribs):
        arr = np.zeros((len(contribs), 18), dtype=np.float64)
        for i, c in enumerate(contribs):
            col = 0
            for cls in CLASSES:
                tp, fp, fn = c["per_class"][cls]
                arr[i, col:col + 3] = (tp, fp, fn)
                col += 3
            arr[i, 12:15] = c["strict"]
            arr[i, 15:18] = c["relaxed"]
        return arr

    def sums_to_metrics(sums):
        f1s = [f1(sums[ci * 3], sums[ci * 3 + 1], sums[ci * 3 + 2]) for ci in range(C)]
        return (float(np.mean(f1s)),                       # macro
                f1(sums[12], sums[13], sums[14]),          # strict
                f1(sums[15], sums[16], sums[17]))          # relaxed

    g_np = {c: contribs_to_np(g_contrib[c]) for c in g_contrib}
    t_np = {c: contribs_to_np(t_contrib[c]) for c in t_contrib}

    # ---------- point estimates ----------
    print("\n=== POINT ESTIMATES ===")
    all_idx = list(range(len(gids)))
    for cfg_name in ["v360", "v380", "ens"]:
        macro, strict, relaxed = sums_to_metrics(g_np[cfg_name][all_idx].sum(axis=0))
        print(f"golden-200 {cfg_name:5s}: strict={strict:.4f} relaxed={relaxed:.4f} macro={macro:.4f}")
    for cfg_name in ["v360", "v380", "ens"]:
        m_o5 = sums_to_metrics(t_np[cfg_name][o5_idx].sum(axis=0))
        m_all = sums_to_metrics(t_np[cfg_name].sum(axis=0))
        print(f"test {cfg_name:5s}: original5 macro={m_o5[0]:.4f}  overall macro={m_all[0]:.4f}")

    # ---------- paired bootstrap (vectorized) ----------
    METRIC_COL = {"macro": 0, "strict": 1, "relaxed": 2}

    def bootstrap_np(np_arrs, idxs):
        n = len(idxs)
        subs = {c: np_arrs[c][idxs] for c in np_arrs}  # (n, 18)
        out = {c: np.zeros((N_BOOT, 3)) for c in np_arrs}
        for b in range(N_BOOT):
            sample = rng.integers(0, n, size=n)
            for c in np_arrs:
                out[c][b] = sums_to_metrics(subs[c][sample].sum(axis=0))
        return out  # cfg -> (N_BOOT, 3) columns [macro, strict, relaxed]

    def paired_delta(a, b):
        d = a - b
        lo, hi = np.percentile(d, [2.5, 97.5])
        mean = d.mean()
        p = float((np.abs(d - mean) >= abs(mean)).mean())  # two-sided, centered null
        return mean, lo, hi, p

    print("\n=== PAIRED BOOTSTRAP (2000 resamples, 95% CI) ===")
    g_boot = bootstrap_np(g_np, all_idx)
    for metric, label in [("strict", "golden strict"), ("relaxed", "golden relaxed"),
                          ("macro", "golden macro")]:
        col = METRIC_COL[metric]
        print(f"\n-- {label} --")
        for a, b in [("ens", "v360"), ("v380", "v360"), ("ens", "v380")]:
            mean, lo, hi, p = paired_delta(g_boot[a][:, col], g_boot[b][:, col])
            print(f"  D({a}-{b}): mean={mean:+.4f}  CI95=[{lo:+.4f},{hi:+.4f}]  p={p:.4f}")
    t_boot_o5 = bootstrap_np(t_np, o5_idx)
    t_boot_all = bootstrap_np(t_np, list(range(len(test_rows))))
    for boot, label in [(t_boot_o5, "test original5 macro"),
                        (t_boot_all, "test overall macro")]:
        col = METRIC_COL["macro"]
        print(f"\n-- {label} --")
        for a, b in [("ens", "v360"), ("v380", "v360"), ("ens", "v380")]:
            mean, lo, hi, p = paired_delta(boot[a][:, col], boot[b][:, col])
            print(f"  D({a}-{b}): mean={mean:+.4f}  CI95=[{lo:+.4f},{hi:+.4f}]  p={p:.4f}")


if __name__ == "__main__":
    main()