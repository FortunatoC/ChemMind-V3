# ChemMind V3
# ChemMind

Open-vocabulary biomedical & materials chemical named-entity recognition.
Span-based (L = 1..6), multi-label (`ORGANIC`, `INORGANIC`, `POLYMER`, `CHEM_OR_MAT`),
deterministic decoding, reproducible `uv` environment.
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

ChemMind is an open-vocabulary chemical named-entity recognition model for
biomedical and materials-science text. It extracts chemical entities as spans
of 1–12 tokens with multi-label classification (`ORGANIC`, `INORGANIC`,
`POLYMER`, `CHEM_OR_MAT`), calibrated per-class thresholds, and deterministic
decoding — no generative decoding, no prompt engineering.

## Setup
The deployed release (**V3.8.0**) is a single 17.3M-parameter model (EMA
weights, SSL-pretrained backbone) that reaches a record golden-200 macro-F1
of **0.6583** and `original5` macro-F1 of **0.5553**, at ≈5 ms p50 latency
per document on an RTX 4060. Full benchmarks against V3.3.0–V3.6.0 and
external models (DeepSeek, PolymerNER, Gemini, GLiNER, Qwen):
[reports/pareto_v3.8.0.md](reports/pareto_v3.8.0.md).

## Highlights

- **Open-vocabulary span extraction** — L = 1..12 token spans, multi-label,
  deterministic decoding (threshold + disjoint modes); no beam search, no sampling.
- **Record golden-200 macro-F1 (0.6583)** — best of the ChemMind series on
  human-curated benchmarks; beats every external model evaluated on macro-F1.
- **Calibrated and threshold-controlled** — per-class temperature + thresholds
  (`calib.json`), schema routing (`general` / `polyabs`), recall/precision
  tunable via F-beta at calibration time.
- **Small and fast** — 17.3M params (4.5M backbone excluding the 12.8M subword
  hash table), 69 MB release `model.pt`, ≈5 ms p50 GPU / ≈13 ms CPU per document.
- **Reproducible** — pinned `uv` environment (hashed lockfile), leak-free SSL
  pretraining corpus, deterministic seeds, acceptance gates in
  [GATES.md](GATES.md).

## Quick Start

> Requires Python 3.12–3.13 and [uv](https://docs.astral.sh/uv/).

```bash
uv python pin 3.12
uv venv
uv sync --frozen            # exact versions + hashes from uv.lock
cp .env.example .env        # add HF_TOKEN, then: chmod 600 .env
uv sync
uv run chemmind-predict \
  --text "We synthesized graphene oxide nanoparticles via the Hummers method and characterized them by X-ray diffraction." \
  --device cpu
```

All CLI commands run through the env file so `HF_TOKEN` is set before imports:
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
      "score": 0.542005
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
uv run --env-file .env chemmind-ingest   --help
uv run --env-file .env chemmind-train   --help
uv run --env-file .env chemmind-calibrate --help
uv run --env-file .env chemmind-retrain --help
uv run --env-file .env chemmind-predict --help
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
| 2. Train | `chemmind-train --data <snapshot> --mode full` — V3.8 levers: `--init-backbone runs/ssl_v38/ssl_backbone.pt --lr-backbone 1e-3 --ema-decay 0.998 --oversample polymerabstracts=3,biomaterials=2,matscholar=2` |
| 3. Calibrate | `chemmind-calibrate --run runs/<ts> --balance-datasets --f-beta 1.0` |
| 4. Package release | `python scripts/package_release.py --run runs/<ts> --ssl-backbone --golden200-strict <f1> --golden200-macro <f1> --release-note "..."` |
| (optional) drift-gated retrain | `chemmind-retrain --data <snapshot> --tol-f1 0.02 --tol-nll 0.002` |

`HF_TOKEN` is only needed for HF-dataset ingestion and `network`-marked
tests: copy `.env.example` → `.env`, then launch via
`uv run --env-file .env chemmind-<action> ...`.

## Tests

```bash
uv run pytest -m "unit or integration"     # local dev (CPU, no network)
uv run pytest -m gpu                       # RTX 4060: bfloat16 + determinism
uv run pytest -m "not network"             # pre-deploy
uv run pytest -m "unit or integration" -W error::RuntimeWarning  # CPU, no network (dev gate)
uv run pytest -m gpu              # NVIDIA GPU: bfloat16 + determinism
uv run pytest -m "not network"   # pre-deploy
```

## Layout

- `chemmind/` — package (ingestion, model, decoding, training, calibration, retrain, CLI)
- `tests/{fixtures,unit,integration,gpu}/` — test suite by speed/hardware
- `docs/pattern-decisions.md` — architecture decisions (forces, rejected alternatives)
- `GATES.md` — acceptance ledger (unlazy)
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
scripts/        package_release.py · bench_pareto.py · build_ssl_corpus.py
docs/           pattern-decisions.md · spec-traceability.md
GATES.md        acceptance ledger
LICENSE         Apache-2.0
```

Data snapshots (`data/processed/s<schema>_<date>_<hash>/`), runs (`runs/<ts>_<mode>/`) and
releases (`artifacts/releases/v<semver>+d<date>.<seq>/`) are machine-local and gitignored.
Data snapshots (`data/processed/`), runs (`runs/`) and releases
(`artifacts/releases/`) are machine-local and gitignored.

## Documentation

- [docs/pattern-decisions.md](docs/pattern-decisions.md) — architecture decisions: forces, rejected alternatives
- [docs/spec-traceability.md](docs/spec-traceability.md) — spec → implementation traceability
- [GATES.md](GATES.md) — acceptance gates ledger
- [reports/pareto_v3.8.0.md](reports/pareto_v3.8.0.md) — V3.8.0 benchmark report (vs V3.3.0–V3.6.0, external models, paired bootstrap, EMA-vs-ensemble, GPU/CPU benchmarks)

## License

Released under the [Apache License 2.0](LICENSE): permissive use, modification
and distribution (including commercial), with an express patent grant and
warranty/liability disclaimers. Dependency licenses are permissive
(BSD/MIT/Apache; tqdm is MPL-2.0, a file-level weak copyleft that imposes no
obligation on this project).