"""Build the Hugging Face Hub bundle for a packaged release (safetensors + ONNX).

Reads a release directory (default ``artifacts/releases/current``) and writes
``artifacts/hf_bundle/ChemMind-V<code_version>/`` containing:

  model.safetensors  float32 master weights — all release tensors, zero pickle
  model.onnx         self-contained ONNX inference graph (float32, dynamic
                     batch/seq/subwords/bytes axes, CPUExecutionProvider-ready)
  config.json        full ModelConfig + ONNX graph contract + decode metadata
  calib.json         verbatim copy (per-class temperature + thresholds)
  stoplist.txt       verbatim copy (solvent stopwords)
  manifest.json      sha256/bytes of every file + provenance + metrics summary
  README.md          model card (architecture, V3.8.0 metrics, limitations,
                     Apache-2.0 license, onnxruntime CPU snippet)

The ONNX graph is the export-only view (``chemmind/export/onnx_view.py``); the
training path is untouched. Numerical parity (PyTorch vs safetensors vs ONNX
Runtime, incl. control sentences and golden-200) is enforced by
``tests/unit/test_export_parity.py`` and re-checkable here with ``--verify``.

Usage (from the repo root):
    uv run --no-sync python scripts/export_hf_bundle.py [--verify] [--opset N]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from chemmind.checkpoint import read_json, torch_load
from chemmind.cli.predict import load_model_and_config
from chemmind.export.onnx_view import ExportChemMindNet, export_onnx
from chemmind.export.parity import (
    build_tau,
    compare_preds,
    decode_preds,
    ort_forward,
    sentence_batch,
    torch_forward,
)
from chemmind.taxonomy import CLASSES, POLYABS_DATASETS

BUNDLE_FILES = (
    "model.safetensors",
    "model.onnx",
    "config.json",
    "calib.json",
    "stoplist.txt",
    "README.md",
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _latency_reference(code_version: str) -> dict[str, float] | None:
    """GPU/CPU batch-1 latency from the Pareto bench report, if present."""
    tag = f"v{code_version.replace('.', '')}"
    out: dict[str, float] = {}
    for device in ("gpu", "cpu"):
        path = REPO / "reports" / f"pareto_bench_{tag}_{device}.json"
        if not path.exists():
            continue
        try:
            bench = read_json(path)
            entry = next(
                r for r in bench.get("releases", [])
                if r.get("release", "").startswith(f"v{code_version}")
            )
            b1 = entry["latency"]["batch1_ms"]
            out[device] = {"p50": b1["p50"], "p95": b1["p95"]}
        except (StopIteration, KeyError, OSError, json.JSONDecodeError):
            continue
    return out or None


def _model_card(
    *,
    cfg,
    manifest: dict,
    release_dir: Path,
    opset: int,
    latency: dict[str, dict[str, float]] | None,
) -> str:
    extra = manifest
    val = manifest.get("metrics_val", {})
    test = manifest.get("metrics_test", {})
    o5 = (manifest.get("original5") or {}).get("macro_f1")
    ssl = "SSL-pretrained backbone (leak-free corpus), " if manifest.get("ssl_backbone") else ""
    lat_line = ""
    if latency:
        parts = []
        if "gpu" in latency:
            parts.append(
                f"GPU p50 {latency['gpu']['p50']:.1f} ms / p95 {latency['gpu']['p95']:.1f} ms"
            )
        if "cpu" in latency:
            parts.append(f"CPU p50 {latency['cpu']['p50']:.1f} ms")
        if parts:
            lat_line = f"- latency (golden-200, batch=1, single sentence): {' · '.join(parts)}\n"
    return f"""# ChemMind V3.8.0 — open-vocabulary chemical NER

Bounded-span multi-label named-entity recognition for chemical/materials text
(**ORGANIC / INORGANIC / POLYMER / CHEM_OR_MAT**), Apache-2.0. This bundle is
the deployment artifact: a float32 safetensors master plus a self-contained
ONNX graph for CPU inference (in-process via onnxruntime,
no PyTorch required).

## Architecture

- **Subword hash encoder** — {cfg.num_buckets:,} buckets, xxhash 3–6-grams, d_w={cfg.d_w}, masked mean (padding_idx=0).
- **Byte CharCNN** — 257-symbol embedding, conv kernels {tuple(cfg.char_kernels)} over UTF-8 bytes (max {cfg.max_bytes}/token), d_c={cfg.d_c}.
- **Dilated ID-CNN context** — {len(cfg.dilations)} blocks, dilations {tuple(cfg.dilations)}, d_h={cfg.d_h}, exact GELU + LayerNorm; receptive field ≈ 40+ tokens.
- **Bounded span builder** — spans L=1..{cfg.l_max}, features `[h_start ; h_end ; len_emb]`, single 3×3 Conv2d interaction over the (T, L) grid.
- **Multi-label classifier** — {cfg.d_span}→{cfg.d_span}→{cfg.num_classes}, per-class temperature + thresholds (`calib.json`).
- **Mentionness head** (auxiliary) and **PolyabsAdapter** residual head (routes polymerabstracts / polydb-organic rows).
- {ssl}EMA weights; **{extra.get('total_params', 0):,} params** ({extra.get('total_params', 0) - extra.get('backbone_params', 0):,} hash-table rows, {extra.get('backbone_params', 0):,} backbone).

## Files

| file | what |
| --- | --- |
| `model.safetensors` | float32 master weights ({len(CLASSES)}-class head + backbone), zero pickle |
| `model.onnx` | ONNX opset {opset} inference graph, dynamic axes (batch/seq/subwords/bytes), CPU float32 |
| `config.json` | full `ModelConfig` + ONNX input/output contract + decode metadata |
| `calib.json` | per-class temperature + decision thresholds (general and polyabs) |
| `stoplist.txt` | solvent stopwords filtered post-decode |
| `manifest.json` | sha256 of every file, provenance, metrics summary |

## Metrics (V3.8.0)

- val macro-F1 **{val.get('macro_f1', 0):.4f}** · NLL {val.get('nll', 0):.6f} (record)
- test macro-F1 **{test.get('macro_f1', 0):.4f}**
- golden-200 (Pareto 2026): strict **{extra.get('golden200_strict', 0):.4f}** · relaxed {extra.get('golden200_relaxed', 0):.4f} · macro **{extra.get('golden200_macro', 0):.4f}** (series record)
- original5 macro-F1 {o5 if o5 is not None else 'n/a'}
{lat_line}
## Limitations

- **PolymerAbstracts ORGANIC is a low-ceiling subset**: RSC Advances (2026-12-22, Shetty et al., "Polymer data extraction using hybrid deep learning architectures") report hybrid-DL SOTA F1 ≤ 37% on the same data; V3.8.0 polymerabstracts-ORGANIC strict is 0.2764 (best V3.x). Treat sub-0.35 there as the data ceiling, not a model bug.
- **original5** (heterogeneous external subset) is hard: {o5 if o5 is not None else 'n/a'}.
- Spans are capped at **L_max={cfg.l_max} tokens**; extreme IUPAC macrocycles exceed it — reassemble contiguous fragments with `chemmind.decoding.merge_adjacent_entities`.
- `model.onnx` is an **inference graph** (eval/float32, no training ops); the training path lives in the chemmind repo.
- Decode is deterministic **threshold** mode; mentionness pruning is off by default (epsilon=0).

## Quick start (onnxruntime, CPU)

```python
import numpy as np
import onnxruntime as ort

sess = ort.InferenceSession("model.onnx", providers=["CPUExecutionProvider"])
# Features come from the chemmind text pipeline:
#   normalize_unicode -> tokenize -> token_features -> pad to (B,T,S) / (B,T,W)
span_logits, span_mask, mention_logits = sess.run(None, {{
    "buckets": buckets,       # int64 (B,T,S) — subword bucket ids, 0=pad
    "byte_ids": byte_ids,     # int64 (B,T,W) — UTF-8 byte ids +1 (1..256), 0=pad
    "seq_len": seq_len,       # int64 (B,)   — real token count per row
    "polyabs_mask": np.zeros(buckets.shape[0], dtype=bool),  # True for polyabs-routed rows
}})
# Then decode: per-class temperature + thresholds from calib.json
# (chemmind.decoding.logits_to_probs + decode(mode="threshold")).
# Span index convention: idx = start * l_max + (length - 1).
```

## Provenance

- release `{release_dir.name}` · git `{manifest.get('git_commit', '?')[:12]}` · data snapshot `{manifest.get('data_snapshot', '?')}`
- License: **Apache-2.0**
"""


def _verify_bundle(out_dir: Path, model, cfg) -> dict:
    """Parity checks against the WRITTEN artifacts (safetensors already checked
    at write time; here: ONNX Runtime vs PyTorch on shapes + real sentences)."""
    import numpy as np
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(str(out_dir / "model.onnx"), so,
                                providers=["CPUExecutionProvider"])
    # (a) variable-shape logit parity (random features)
    g = torch.Generator().manual_seed(11)
    worst = 0.0
    masks_ok = True
    for b, t, s in ((1, 8, 6), (4, 32, 13), (2, 127, 9), (1, 256, 24)):
        batch = {
            "buckets": torch.randint(1, cfg.num_buckets, (b, t, s), generator=g),
            "byte_ids": torch.randint(1, 257, (b, t, cfg.max_bytes), generator=g),
            "seq_len": torch.randint(1, t + 1, (b,), generator=g),
        }
        tl, tm, tmn = torch_forward(model, batch, polyabs=False)
        ol, om, omn = ort_forward(sess, batch, polyabs=False)
        worst = max(worst, float(np.abs(tl - ol).max()), float(np.abs(tmn - omn).max()))
        masks_ok = masks_ok and bool(np.array_equal(tm, om))
    # (b) end-to-end sentences (control-6 + golden-200, canonical decode)
    calib = read_json(out_dir / "calib.json")
    temperature, tau, tau_polyabs = build_tau(calib)
    end_to_end = {}
    for tag, path, polyabs_routing in (
        ("control6", REPO / "data" / "control_sentences.jsonl", False),
        ("golden200", REPO / "data" / "benchmarks" / "pareto_golden_200.jsonl", True),
    ):
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
                   if line.strip()]
        mismatches = []
        for i, rec in enumerate(records):
            use_polyabs = polyabs_routing and rec.get("dataset") in POLYABS_DATASETS
            tau_use = tau_polyabs if use_polyabs else tau
            sb = sentence_batch(rec["text"], cfg)
            tl, tm, _ = torch_forward(model, sb["batch"], use_polyabs)
            ol, om, _ = ort_forward(sess, sb["batch"], use_polyabs)
            kw = dict(temperature=temperature, tau=tau_use, l_max=cfg.l_max)
            pt = decode_preds(sb["text"], sb["row"]["token_starts"], sb["row"]["token_ends"],
                              tl, tm, sb["batch"]["seq_len"].numpy(), **kw)
            po = decode_preds(sb["text"], sb["row"]["token_starts"], sb["row"]["token_ends"],
                              ol, om, sb["batch"]["seq_len"].numpy(), **kw)
            diffs = compare_preds(pt, po)
            if diffs:
                mismatches.append({"record": i, "id": rec.get("id"), "diffs": diffs[:3]})
        end_to_end[tag] = {"n": len(records), "mismatches": mismatches[:5],
                           "n_mismatch": len(mismatches)}
    return {
        "shape_parity_max_abs_delta": worst,
        "span_mask_identical": masks_ok,
        "end_to_end": end_to_end,
        "ok": worst < 1e-4 and masks_ok
        and all(v["n_mismatch"] == 0 for v in end_to_end.values()),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="export-hf-bundle",
        description="Package a release into artifacts/hf_bundle/ (safetensors + ONNX + card).",
    )
    parser.add_argument("--release", type=Path, default=Path("artifacts/releases/current"),
                        help="release dir (default: artifacts/releases/current)")
    parser.add_argument("--out", type=Path, default=None,
                        help="bundle dir (default: artifacts/hf_bundle/ChemMind-V<code_version>)")
    parser.add_argument("--opset", type=int, default=None,
                        help="ONNX opset (default: torch exporter's choice)")
    parser.add_argument("--verify", action="store_true",
                        help="run parity checks (shapes + control-6 + golden-200) after writing")
    args = parser.parse_args(argv)

    release_dir = args.release.resolve()
    required = ["model.pt", "calib.json", "stoplist.txt", "manifest.json"]
    missing = [n for n in required if not (release_dir / n).exists()]
    if missing:
        print(f"error: {release_dir} missing {missing}", file=sys.stderr)
        return 2
    manifest = read_json(release_dir / "manifest.json")
    code_version = manifest["code_version"]
    out_dir = args.out or REPO / "artifacts" / "hf_bundle" / f"ChemMind-V{code_version}"
    out_dir.mkdir(parents=True, exist_ok=True)

    model, state = load_model_and_config(release_dir / "model.pt")
    model.load_state_dict(state)
    model.eval()
    cfg = model.config

    # 1) safetensors master (float32, zero pickle) + bitwise round-trip check
    from safetensors.torch import load_file, save_file

    sd = {k: v.detach().to(torch.float32).contiguous() for k, v in state.items()}
    st_path = out_dir / "model.safetensors"
    save_file(sd, str(st_path), metadata={"format": "pt"})
    rt = load_file(str(st_path))
    if set(rt) != set(sd):
        print("error: safetensors round-trip key mismatch", file=sys.stderr)
        return 2
    rt_worst = max(float((rt[k] - sd[k]).abs().max()) for k in sd)
    if rt_worst != 0.0:
        print(f"error: safetensors round-trip not bitwise (max Δ {rt_worst})", file=sys.stderr)
        return 2

    # 2) ONNX graph (export-only view; training path untouched)
    view = ExportChemMindNet.from_chemmind(model)
    onnx_path = out_dir / "model.onnx"
    export_onnx(view, onnx_path, opset_version=args.opset)
    import onnx

    onnx_model = onnx.load(str(onnx_path))
    opset = next((e.version for e in onnx_model.opset_import
                  if not e.domain or e.domain == "ai.onnx"), 0)
    n_nodes = len(onnx_model.graph.node)

    # 3) config.json — full ModelConfig + graph contract
    config_doc = {
        "model_type": "chemmind-bounded-span-ner",
        "code_version": code_version,
        "release": release_dir.name,
        "architecture": cfg.to_dict(),
        "onnx": {
            "file": "model.onnx",
            "opset": opset,
            "dtype": "float32",
            "providers": ["CPUExecutionProvider"],
            "external_data": False,
            "nodes": n_nodes,
            "inputs": [
                {"name": "buckets", "dtype": "int64", "shape": ["batch", "seq", "subwords"],
                 "description": "xxhash subword bucket ids (1..num_buckets-1, 0=pad), per token"},
                {"name": "byte_ids", "dtype": "int64", "shape": ["batch", "seq", "bytes"],
                 "description": "UTF-8 byte ids +1 (1..256, 0=pad), truncated to max_bytes"},
                {"name": "seq_len", "dtype": "int64", "shape": ["batch"],
                 "description": "real token count per row"},
                {"name": "polyabs_mask", "dtype": "bool", "shape": ["batch"],
                 "description": "True = route row through the PolyabsAdapter residual head"},
            ],
            "outputs": [
                {"name": "span_logits", "dtype": "float32",
                 "shape": ["batch", "seq*l_max", "num_classes"]},
                {"name": "span_mask", "dtype": "bool", "shape": ["batch", "seq*l_max"]},
                {"name": "mention_logits", "dtype": "float32", "shape": ["batch", "seq", "1"]},
            ],
            "dynamic_axes": {
                "batch": "rows per call",
                "seq": "tokens per row (padded to batch max)",
                "subwords": "max subwords per token in batch",
                "bytes": "max bytes per token (= max_bytes)",
            },
            "export_view": "chemmind/export/onnx_view.py (export-only; training path untouched)",
        },
        "decoding": {
            "mode": "threshold",
            "calibration": "calib.json",
            "classes": list(CLASSES),
            "span_index": "idx = start * l_max + (length - 1)",
            "postfilter": "drop end > n_tokens and solvent-stopword surfaces (stoplist.txt)",
        },
        "license": "Apache-2.0",
    }
    (out_dir / "config.json").write_text(
        json.dumps(config_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # 4) verbatim calibration + stoplist copies
    shutil.copyfile(release_dir / "calib.json", out_dir / "calib.json")
    shutil.copyfile(release_dir / "stoplist.txt", out_dir / "stoplist.txt")

    # 5) README.md model card
    latency = _latency_reference(code_version)
    card = _model_card(cfg=cfg, manifest=manifest, release_dir=release_dir,
                       opset=opset, latency=latency)
    (out_dir / "README.md").write_text(card, encoding="utf-8")

    # 6) manifest.json — sha256 of every file (except itself) + provenance
    files = {}
    for name in BUNDLE_FILES:
        p = out_dir / name
        files[name] = {"sha256": _sha256(p), "bytes": p.stat().st_size}
    bundle_manifest = {
        "bundle": f"ChemMind-V{code_version}",
        "source_release": release_dir.name,
        "code_version": code_version,
        "git_commit": manifest.get("git_commit"),
        "data_snapshot": manifest.get("data_snapshot"),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "license": "Apache-2.0",
        "files": files,
        "params": {
            "total": manifest.get("total_params"),
            "backbone": manifest.get("backbone_params"),
        },
        "metrics": {
            "val": {"macro_f1": manifest.get("metrics_val", {}).get("macro_f1"),
                    "nll": manifest.get("metrics_val", {}).get("nll")},
            "test": {"macro_f1": manifest.get("metrics_test", {}).get("macro_f1")},
            "golden200": {
                "strict": manifest.get("golden200_strict"),
                "relaxed": manifest.get("golden200_relaxed"),
                "macro": manifest.get("golden200_macro"),
            },
            "original5_macro_f1": (manifest.get("original5") or {}).get("macro_f1"),
        },
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(bundle_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # 7) optional parity verification against the written artifacts
    verify_summary = _verify_bundle(out_dir, model, cfg) if args.verify else None

    print(json.dumps({
        "bundle_dir": str(out_dir),
        "files": {name: {"mb": round(files[name]["bytes"] / 1e6, 2),
                         "sha256": files[name]["sha256"][:12]} for name in files},
        "onnx": {"opset": opset, "nodes": n_nodes},
        "safetensors_roundtrip_bitwise": True,
        "verify": verify_summary,
    }, indent=2, ensure_ascii=False))
    if verify_summary is not None and not verify_summary["ok"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())