# ChemMind

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

ChemMind is an open-vocabulary chemical named-entity recognition model for
biomedical and materials-science text. It extracts chemical entities as spans
of 1–12 tokens with multi-label classification (`ORGANIC`, `INORGANIC`,
`POLYMER`, `CHEM_OR_MAT`), calibrated per-class thresholds, and deterministic
decoding — no generative decoding, no prompt engineering.

**Pretrained weights (torch-free):** [huggingface.co/FortunatoC/ChemMind-V3](https://huggingface.co/FortunatoC/ChemMind-V3) — `model.onnx` + standalone `inference.py` for CPU inference from raw text, no PyTorch, no GitHub clone.

The deployed release (**V3.10.0**) is a single 15.4M-parameter model (EMA
weights, SSL-pretrained backbone, span-bottleneck **b192int**) with
**auto-calibrated** thresholds (val-conditioned rare-class fallback, polyabs
ORGANIC τ=0.80, no manual override). It reaches `original5` macro-F1 of
**0.5875** (best of the series) and holdout overall **0.8304**, in a 61.7 MB
`model.pt`. Full benchmarks and the V3.8.0 → V3.10.0 trade-off analysis:
[reports/pareto_v3.10.0.md](reports/pareto_v3.10.0.md).

## Highlights

- **Open-vocabulary span extraction** — L = 1..12 token spans, multi-label,
  deterministic decoding (threshold + disjoint modes); no beam search, no sampling.
- **Best `original5` macro-F1 (0.5875)** — highest of the ChemMind series on
  the heterogeneous external subset (+0.032 vs V3.8.0); holdout overall 0.8304.
- **Auto-calibrated, threshold-controlled** — per-class temperature + thresholds
  (`calib.json`) chosen automatically (val-conditioned rare-class fallback, no
  manual override), schema routing (`general` / `polyabs`), recall/precision
  tunable via F-beta at calibration time.
- **Compact** — 15.4M params (2.6M backbone excluding the 12.8M subword
  hash table), 61.7 MB release `model.pt`; ~11% fewer params than V3.8.0.
  Measured CPU p50 **≈9 ms** / **86 sent/s** batch-64 and GPU p50 **≈5 ms** /
  **686 sent/s** batch-64 (RTX 4060, same-session benchmarks).
- **Reproducible** — pinned `uv` environment (hashed lockfile), leak-free SSL
  pretraining corpus, deterministic seeds, acceptance gates in
  [GATES.md](GATES.md).

## Quick Start

> Requires Python 3.12–3.13 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run chemmind-predict \
  --text "We synthesized graphene oxide nanoparticles via the Hummers method and characterized them by X-ray diffraction." \
  --device cpu
```

Expected output (default release model + calibration):

```json
{
  "n_entities": 1,
  "entities": [
    {
      "start": 15,
      "end": 43,
      "surface": "graphene oxide nanoparticles",
      "label": "CHEM_OR_MAT",
      "score": 0.535852
    }
  ]
}
```

No `--model`/`--calib` needed: `chemmind-predict` defaults to
`artifacts/releases/current/{model.pt,calib.json}`.

## Usage

### Batch inference

`--input` reads JSONL (one `{"text": ...}` object or a plain string per
line); results are printed as JSON on **stdout** (redirect to save):

```bash
uv run chemmind-predict --input data/abstracts.jsonl --device cuda > preds.json
```

### Schemas and decoding modes

| Flag | Values | Effect |
|---|---|---|
| `--schema` | `general` (default) | shared SpanClassifier over all 4 classes |
| | `polyabs` | routes through the PolyabsAdapter head (needs a checkpoint trained with `--use-polyabs-head`) + `thresholds_polyabs` |
| `--mode` | `threshold` (default) | per-class τ, multi-label |
| | `disjoint` | non-overlapping spans (NMS) |
| `--temperature` | float | overrides `T_c` from `calib.json` |

## Reproducing the training pipeline

| Step | Command |
|---|---|
| 1. Ingest annotated sources | `chemmind-ingest --source DATASET:FMT:PATH --out data/processed/<snapshot>` (repeatable; FMT: `brat`, `bioc`, `conll`, `matscholar_json`, `jsonl_ner`, `parquet`) |
| 2. Train | `chemmind-train --data <snapshot> --mode full` — V3.10 levers: `--init-backbone runs/ssl_v38/ssl_backbone.pt --lr-backbone 1e-3 --ema-decay 0.998 --oversample polymerabstracts=3,biomaterials=2,matscholar=2 --span-bottleneck 192 --span-interior-dim 64` |
| 3. Calibrate | `chemmind-calibrate --run runs/<ts> --balance-datasets --f-beta 1.0` |
| 4. Package release | `python scripts/package_release.py --run runs/<ts> --ssl-backbone --golden200-strict <f1> --golden200-macro <f1> --release-note "..."` |
| (optional) drift-gated retrain | `chemmind-retrain --data <snapshot> --tol-f1 0.02 --tol-nll 0.002` |

`HF_TOKEN` is only needed for HF-dataset ingestion and `network`-marked
tests: copy `.env.example` → `.env`, then launch via
`uv run --env-file .env chemmind-<action> ...`.

## Tests

```bash
uv run pytest -m "unit or integration" -W error::RuntimeWarning  # CPU, no network (dev gate)
uv run pytest -m gpu              # NVIDIA GPU: bfloat16 + determinism
uv run pytest -m "not network"   # pre-deploy
```

### HF/ONNX export bundle

The optional `export` dependency group packages a release into
`artifacts/hf_bundle/ChemMind-V<ver>/`: float32 safetensors master (zero
pickle), a single-file ONNX graph with dynamic axes (batch/seq/subwords/bytes)
for CPU inference without PyTorch (via onnxruntime), model card,
calibration and sha256 manifest. PyTorch ↔ ONNX Runtime parity is enforced by
`tests/unit/test_export_parity.py` (skipped without the group or a release):

```bash
uv sync --group export
uv run --no-sync python scripts/export_hf_bundle.py --verify
```

## Layout

```
chemmind/
  model/        ChemMindNet: subword hash, char-CNN, dilated context, spans, heads
  training/     trainer (EMA, differential LR, oversampling, replay), data, losses
  decoding/     span resolution, threshold/disjoint decoding
  ingestion/    dataset adapters, PolyDB, weak bridge, MinHash dedup
  text/         tokenization, normalization, hashing, features
  cli/          ingest, train, calibrate, retrain, predict
  release.py    release build + deployed-checkpoint stripping (EMA-only model.pt)
  calibration.py · metrics.py · retrain.py · determinism.py · taxonomy.py · config.py
tests/          unit / integration / gpu / slow / network
scripts/        package_release.py · export_hf_bundle.py · bench_pareto.py · build_ssl_corpus.py
docs/           pattern-decisions.md · spec-traceability.md
GATES.md        acceptance ledger
LICENSE         Apache-2.0
```

Data snapshots (`data/processed/`), runs (`runs/`) and releases
(`artifacts/releases/`) are machine-local and gitignored.

## Documentation

- [docs/pattern-decisions.md](docs/pattern-decisions.md) — architecture decisions: forces, rejected alternatives
- [docs/spec-traceability.md](docs/spec-traceability.md) — spec → implementation traceability
- [GATES.md](GATES.md) — acceptance gates ledger
- [reports/pareto_v3.10.0.md](reports/pareto_v3.10.0.md) — V3.10.0 benchmark report (vs V3.8.0, auto-calibration, b192int trade-off, lineage; historical V3.3.0–V3.8.0 + external-model comparisons in [pareto_v3.8.0.md](reports/pareto_v3.8.0.md))

## License

Released under the [Apache License 2.0](LICENSE): permissive use, modification
and distribution (including commercial), with an express patent grant and
warranty/liability disclaimers. Dependency licenses are permissive
(BSD/MIT/Apache; tqdm is MPL-2.0, a file-level weak copyleft that imposes no
obligation on this project).