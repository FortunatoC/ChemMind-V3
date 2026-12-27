"""Pareto benchmark: quality + latency + resources across ChemMind releases.

For every release under ``artifacts/releases/<ver>`` this script measures, on
the same hardware and the same pure ``s11`` test split:

* **Quality** — ``original5`` macro-F1 (silver ``biomaterials`` excluded),
  per-dataset CHEM_OR_MAT F1 (bc5cdr / chemu / matscholar / sofc-exp), the
  polymerabstracts ORGANIC strict/lenient dual metric, the overall macro-F1,
  and entity predictions on the 6 control sentences.
* **Latency / throughput** — end-to-end (tokenize + subword hash + CharCNN +
  ID-CNN + Numba threshold decode): batch=1 p50/p95/mean ms per sentence and
  batch=64 sentences/sec + doc/sec. Warmup excluded from every timer.
* **Resources** — parameter count (backbone + hash table), ``model.pt`` size,
  process peak RSS, and a local-energy vs LLM-API cost estimate per 100k
  abstracts (assumptions are recorded in the JSON and the report).

Everything here is ``[MEASURED]`` on this machine — no literature numbers. The
JSON blob is consumed by ``reports/pareto_v3.3.0.{md,json}``.

Usage:
    uv run --no-sync python scripts/bench_pareto.py --device cpu
    uv run --no-sync python scripts/bench_pareto.py --device cpu \
        --releases v3.3.0+d20261225.01 v3.2.0+d20261224.01 \
        --out reports/pareto_v3.3.0.json
"""

from __future__ import annotations

import argparse
import json
import os
import random
import resource
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import torch

from chemmind.checkpoint import read_json, torch_load
from chemmind.cli.common import bootstrap
from chemmind.config import ModelConfig, TrainConfig
from chemmind.decoding import decode_threshold
from chemmind.ingestion.pipeline import load_examples
from chemmind.metrics import span_f1
from chemmind.model.network import ChemMindNet
from chemmind.text import tokenize, token_features
from chemmind.training.data import ExampleStore, make_dataloader, collate_fn
from chemmind.taxonomy import CLASS_TO_INDEX, CLASSES

RELEASES_DIR = REPO / "artifacts" / "releases"
CONTROL_PATH = REPO / "data" / "control_sentences.jsonl"
DEFAULT_SNAPSHOT = "data/processed/s11_2026.12.25_45e86d"
LATENCY_N = 200          # sentences used for the latency/throughput probe
# Batch size for the throughput probe. Env-overridable so a shared GPU (another
# process holding VRAM) can run a reduced-batch probe without editing the
# methodology; default 64 keeps the canonical number.
BATCH_THROUGHPUT = int(os.environ.get("CHEMMIND_BENCH_BATCH_THROUGHPUT", "64"))
WARMUP = 8               # warmup iterations excluded from the timers
SENTENCES_PER_ABSTRACT = 8
KWH_PRICE_EUR = 0.30     # Italian residential electricity, rough 2026 average
CPU_POWER_W = 35.0       # rough sustained draw for CPU inference on this box
GPU_POWER_W = 115.0      # rough sustained draw for RTX 4060 inference (TDP)
LLM_API_EUR_PER_1M = 1.0  # rough 2026 mid-tier LLM API price per 1M tokens
AVG_TOKENS_PER_SENTENCE = 50


# --------------------------------------------------------------------------
# held-out evaluation (mirrors scripts/eval_holdout_test.py, read-only)
# --------------------------------------------------------------------------
def _org_ignored_spans(row):
    """Token spans whose ORGANIC label is withheld for this example (drives the
    polymerabstracts lenient metric)."""
    ign = row.get("span_ignored") or []
    out = set()
    for j, (ts, te) in enumerate(zip(row["span_starts"], row["span_ends"])):
        if j < len(ign) and "ORGANIC" in ign[j]:
            out.add((int(ts), int(te)))
    return out


def _collect_tagged(model, loader, device, rows):
    """Forward ``loader`` once; keep per-example logits/golds/masks + dataset tag."""
    model.eval()
    items: list[dict] = []
    idx = 0
    with torch.no_grad():
        for batch in loader:
            n = len(batch["gold_triples"])
            moved = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                out = model(moved["buckets"], moved["byte_ids"], moved["seq_len"], None)
            items.append({
                "logits": out.span_logits.detach().float().cpu().numpy(),
                "span_mask": out.span_mask.cpu().numpy(),
                "seq_len": moved["seq_len"].cpu().numpy(),
                "golds": moved["gold_triples"],
                "class_mask": moved["class_mask"].cpu().numpy(),
                "datasets": [rows[idx + j]["dataset"] for j in range(n)],
                "org_ignored": [_org_ignored_spans(rows[idx + j]) for j in range(n)],
            })
            idx += n
    if idx != len(rows):
        raise RuntimeError(f"loader yielded {idx} examples, expected {len(rows)}")
    return items


def _probs(logits, temperature):
    t = np.asarray(temperature, dtype=np.float32)
    x = np.clip(logits / t, np.float32(-50.0), np.float32(50.0))
    return (1.0 / (1.0 + np.exp(-x))).astype(np.float32)


def _decode_tagged(items, temperature, tau, l_max):
    tagged: list[tuple[str, frozenset, object, np.ndarray]] = []
    for item in items:
        probs = _probs(item["logits"], temperature)
        per_example = decode_threshold(probs, item["span_mask"], item["seq_len"], l_max, tau)
        for j, ents in enumerate(per_example):
            tagged.append((
                item["datasets"][j],
                frozenset((e.start, e.end, e.label) for e in ents),
                item["golds"][j],
                item["class_mask"][j],
            ))
    return tagged


def _f1_of(tagged):
    return span_f1([t[1] for t in tagged], [t[2] for t in tagged], [t[3] for t in tagged])


def _prf1(d):
    p = d["tp"] / (d["tp"] + d["fp"]) if (d["tp"] + d["fp"]) else 0.0
    r = d["tp"] / (d["tp"] + d["fn"]) if (d["tp"] + d["fn"]) else 0.0
    f = 2 * p * r / (p + r) if (p + r) else 0.0
    return {"precision": p, "recall": r, "f1": f, **d}


def evaluate_quality(model, model_cfg, device, test_rows, temperature, tau, batch_size):
    """Per-dataset + original5 + overall + polymerabstracts dual metric on test."""
    dataset_ids = {ds: i for i, ds in enumerate(sorted({r["dataset"] for r in test_rows}))}
    train_cfg = TrainConfig(batch_size=batch_size, num_workers=0, device=device)
    loader = make_dataloader(ExampleStore(test_rows), model_cfg, train_cfg, dataset_ids,
                             shuffle=False, num_workers=0)
    items = _collect_tagged(model, loader, device, test_rows)
    tagged = _decode_tagged(items, temperature, tau, model_cfg.l_max)

    overall = _f1_of(tagged)
    original5 = _f1_of([r for r in tagged if r[0] != "biomaterials"])
    groups: dict[str, list] = defaultdict(list)
    for rec in tagged:
        groups[rec[0]].append(rec)
    per_dataset = {ds: _f1_of(recs) for ds, recs in sorted(groups.items())}

    # polymerabstracts ORGANIC dual metric (MONOMER spans withhold ORGANIC).
    org_i = CLASS_TO_INDEX["ORGANIC"]
    org_ignored_flat = [oi for item in items for oi in item["org_ignored"]]
    strict = {"tp": 0, "fp": 0, "fn": 0}
    lenient = {"tp": 0, "fp": 0, "fn": 0}
    for rec, org_ign in zip(tagged, org_ignored_flat):
        if rec[0] != "polymerabstracts" or float(rec[3][org_i]) != 1.0:
            continue
        gold_o = {(s, e) for (s, e, lbl) in rec[2] if lbl == "ORGANIC"}
        pred_strict = {(s, e) for (s, e, lbl) in rec[1] if lbl == "ORGANIC"}
        pred_lenient = {se for se in pred_strict if se not in org_ign}
        strict["tp"] += len(pred_strict & gold_o)
        strict["fp"] += len(pred_strict - gold_o)
        strict["fn"] += len(gold_o - pred_strict)
        lenient["tp"] += len(pred_lenient & gold_o)
        lenient["fp"] += len(pred_lenient - gold_o)
        lenient["fn"] += len(gold_o - pred_lenient)

    return {
        "n_test": len(test_rows),
        "overall": overall,
        "original5": original5,
        "per_dataset": per_dataset,
        "polymerabstracts_organic_strict": _prf1(strict),
        "polymerabstracts_organic_lenient": _prf1(lenient),
    }


# --------------------------------------------------------------------------
# end-to-end latency / throughput
# --------------------------------------------------------------------------
def _preprocess_row(text, model_cfg):
    tokens = tokenize(text)
    if not tokens:
        return None
    buckets, byte_ids = token_features(tokens, model_cfg.num_buckets, model_cfg.max_bytes)
    return {
        "id": "bench", "dataset": "bench", "text": text, "char_offset": 0,
        "tokens": [t.text for t in tokens],
        "token_starts": [t.start for t in tokens],
        "token_ends": [t.end for t in tokens],
        "buckets": buckets, "byte_ids": byte_ids,
        "span_starts": [], "span_ends": [], "span_labels": [], "tier_weight": 1.0,
    }


def _run_pipeline(model, model_cfg, device, temperature, tau, rows):
    batch = collate_fn(rows, model_cfg.l_max, model_cfg.max_bytes, {},
                       model_cfg.num_dataset_biases)
    batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
    with torch.no_grad():
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            out = model(batch["buckets"], batch["byte_ids"], batch["seq_len"], None)
    if device == "cuda":
        torch.cuda.synchronize()
    probs = _probs(out.span_logits.detach().float().cpu().numpy(), temperature)
    return decode_threshold(probs, out.span_mask.cpu().numpy(),
                            batch["seq_len"].cpu().numpy(), model_cfg.l_max, tau)


def measure_latency(model, model_cfg, device, temperature, tau, texts):
    """batch=1 p50/p95/mean ms/sentence + batch=64 sentences/sec + doc/sec."""
    model.eval()
    rows = [r for r in (_preprocess_row(t, model_cfg) for t in texts) if r is not None]
    if not rows:
        return {}

    # batch=1: full per-sentence pipeline (preprocess + collate + forward + decode).
    b1_ms: list[float] = []
    for i, r in enumerate(rows):
        t0 = time.perf_counter()
        _run_pipeline(model, model_cfg, device, temperature, tau, [r])
        if i >= WARMUP:
            b1_ms.append((time.perf_counter() - t0) * 1000.0)
    b1 = np.asarray(b1_ms, dtype=np.float64)

    # batch=64: throughput over whole batches (preprocess included). The last
    # chunk may be smaller than the batch size, so accumulate sentences and
    # seconds separately rather than assuming every batch is full.
    thr_pairs: list[tuple[int, float]] = []
    bs = BATCH_THROUGHPUT
    chunks = [rows[i:i + bs] for i in range(0, len(rows), bs)]
    for ci, chunk in enumerate(chunks):
        t0 = time.perf_counter()
        _run_pipeline(model, model_cfg, device, temperature, tau, chunk)
        dt = time.perf_counter() - t0
        if ci >= 1:  # first batch is warmup
            thr_pairs.append((len(chunk), dt))
    total_n = sum(n for n, _ in thr_pairs)
    total_t = sum(t for _, t in thr_pairs)
    sps = total_n / total_t if total_t > 0 else 0.0

    return {
        "n_sentences": len(rows),
        "batch1_ms": {
            "p50": float(np.percentile(b1, 50)),
            "p95": float(np.percentile(b1, 95)),
            "mean": float(b1.mean()),
            "min": float(b1.min()),
            "max": float(b1.max()),
        },
        "batch64": {
            "batch_size": bs,
            "n_timed_sentences": total_n,
            "seconds_total": round(total_t, 3),
            "sentences_per_sec": round(sps, 2),
            "docs_per_sec": round(sps / SENTENCES_PER_ABSTRACT, 2),
        },
    }


# --------------------------------------------------------------------------
# resources + cost
# --------------------------------------------------------------------------
def measure_resources(model, model_path):
    n_params = sum(p.numel() for p in model.parameters())
    size_mb = model_path.stat().st_size / 1e6
    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0  # Linux: KB
    return {"n_params": int(n_params), "model_pt_mb": round(size_mb, 2),
            "peak_rss_mb": round(peak_rss_mb, 1)}


def estimate_cost_eur(throughput_sps, device="cpu"):
    """Local energy vs LLM-API cost per 100k abstracts. Rough, assumption-backed."""
    n_sentences = 100_000 * SENTENCES_PER_ABSTRACT
    power_w = GPU_POWER_W if device == "cuda" else CPU_POWER_W
    if throughput_sps > 0:
        local_seconds = n_sentences / throughput_sps
        local_kwh = (local_seconds / 3600.0) * power_w / 1000.0
        local_eur = local_kwh * KWH_PRICE_EUR
    else:
        local_eur = 0.0
    n_tokens = n_sentences * AVG_TOKENS_PER_SENTENCE
    llm_eur = (n_tokens / 1e6) * LLM_API_EUR_PER_1M
    assumptions = {
        "sentences_per_abstract": SENTENCES_PER_ABSTRACT,
        "kwh_price_eur": KWH_PRICE_EUR,
        "llm_api_eur_per_1m_tokens": LLM_API_EUR_PER_1M,
        "avg_tokens_per_sentence": AVG_TOKENS_PER_SENTENCE,
    }
    if device == "cuda":
        assumptions["gpu_power_w"] = GPU_POWER_W
    else:
        assumptions["cpu_power_w"] = CPU_POWER_W
    return {
        "assumptions": assumptions,
        "local_energy_eur_per_100k": round(local_eur, 3),
        "llm_api_eur_per_100k": round(llm_eur, 2),
    }


# --------------------------------------------------------------------------
# control sentences
# --------------------------------------------------------------------------
def predict_control(model, model_cfg, device, temperature, tau):
    if not CONTROL_PATH.exists():
        return []
    out = []
    for line in CONTROL_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        text = json.loads(line)["text"]
        row = _preprocess_row(text, model_cfg)
        if row is None:
            continue
        ents = _run_pipeline(model, model_cfg, device, temperature, tau, [row])
        ents_list = ents[0] if ents else []
        entities = []
        for e in ents_list:
            cs = row["token_starts"][e.start]
            ce = row["token_ends"][e.end - 1]
            entities.append({
                "start": e.start, "end": e.end, "surface": text[cs:ce],
                "label": e.label, "score": round(float(e.score), 4),
            })
        out.append({"text": text, "n_entities": len(entities), "entities": entities})
    return out


# --------------------------------------------------------------------------
# release loading
# --------------------------------------------------------------------------
def load_release(release_dir: Path, device):
    ckpt = torch_load(release_dir / "model.pt")
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    cfg_dict = (ckpt.get("config", {}) or {}).get("model", {}) if isinstance(ckpt, dict) else {}
    model_cfg = ModelConfig.from_dict(cfg_dict or {})
    model = ChemMindNet(model_cfg)
    model.load_state_dict(state)
    model = model.to(device)

    calib = read_json(release_dir / "calib.json")
    temperature = calib.get("temperature", 1.0)
    tau = np.zeros(len(CLASSES), dtype=np.float32)
    for cls, value in calib.get("thresholds", {}).items():
        if cls in CLASS_TO_INDEX:
            tau[CLASS_TO_INDEX[cls]] = float(value)
    manifest = read_json(release_dir / "manifest.json")
    return model, model_cfg, temperature, tau, manifest


def discover_releases(releases_arg):
    if releases_arg:
        names = list(releases_arg)
    else:
        names = sorted(d.name for d in RELEASES_DIR.iterdir()
                       if d.is_dir() and not d.is_symlink() and d.name.startswith("v"))
    out = []
    for name in names:
        d = RELEASES_DIR / name
        if (d / "model.pt").exists():
            out.append(d)
        else:
            print(f"warning: skipping {name} (no model.pt)")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="bench_pareto")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"])
    parser.add_argument("--releases", nargs="*", default=None,
                        help="release dir names under artifacts/releases (default: all v*)")
    parser.add_argument("--snapshot", default=DEFAULT_SNAPSHOT)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--latency-n", type=int, default=LATENCY_N)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    bootstrap()
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    releases = discover_releases(args.releases)
    if not releases:
        raise SystemExit("error: no releases found under artifacts/releases")
    print(f"device={device}  releases={[r.name for r in releases]}")

    rows = load_examples(Path(args.snapshot))
    test_rows = [r for r in rows if r.get("split") == "test"]
    orig5_rows = [r for r in test_rows if r["dataset"] != "biomaterials"]
    print(f"snapshot={args.snapshot}  test={len(test_rows)}  original5={len(orig5_rows)}")

    # Latency probe sentences: a deterministic sample of the original5 test split.
    rng = random.Random(42)
    lat_rows = rng.sample(orig5_rows, min(args.latency_n, len(orig5_rows)))
    lat_texts = [r["text"] for r in lat_rows]

    results = {"device": device, "snapshot": args.snapshot, "generated": time.strftime(
        "%Y-%m-%dT%H:%M:%S"), "releases": []}
    for rel in releases:
        print(f"\n=== {rel.name} ===")
        model, model_cfg, temperature, tau, manifest = load_release(rel, device)
        quality = evaluate_quality(model, model_cfg, device, test_rows, temperature, tau,
                                   args.batch_size)
        latency = measure_latency(model, model_cfg, device, temperature, tau, lat_texts)
        resources = measure_resources(model, rel / "model.pt")
        cost = estimate_cost_eur(latency.get("batch64", {}).get("sentences_per_sec", 0.0),
                                 device=device)
        control = predict_control(model, model_cfg, device, temperature, tau)
        results["releases"].append({
            "release": rel.name,
            "code_version": manifest.get("code_version"),
            "git_commit": manifest.get("git_commit"),
            "release_commit": manifest.get("release_commit"),
            "quality": quality,
            "latency": latency,
            "resources": resources,
            "cost_eur": cost,
            "control6": control,
        })
        print(f"  original5 macro_f1={quality['original5']['macro_f1']:.4f}  "
              f"overall={quality['overall']['macro_f1']:.4f}  "
              f"p50={latency['batch1_ms']['p50']:.1f}ms  "
              f"sps={latency['batch64']['sentences_per_sec']:.1f}")
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    if args.out:
        out_path = args.out if args.out.is_absolute() else REPO / args.out
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nwrote {out_path}")
    else:
        print(json.dumps(results, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())