# ChemMind V3

Open-vocabulary biomedical & materials chemical named-entity recognition.
Span-based (L = 1..6), multi-label (`ORGANIC`, `INORGANIC`, `POLYMER`, `CHEM_OR_MAT`),
deterministic decoding, reproducible `uv` environment.

## Setup

```bash
uv python pin 3.12
uv venv
uv sync --frozen            # exact versions + hashes from uv.lock
cp .env.example .env        # add HF_TOKEN, then: chmod 600 .env
```

All CLI commands run through the env file so `HF_TOKEN` is set before imports:

```bash
uv run --env-file .env chemmind-ingest   --help
uv run --env-file .env chemmind-train   --help
uv run --env-file .env chemmind-calibrate --help
uv run --env-file .env chemmind-retrain --help
uv run --env-file .env chemmind-predict --help
```

## Tests

```bash
uv run pytest -m "unit or integration"     # local dev (CPU, no network)
uv run pytest -m gpu                       # RTX 4060: bfloat16 + determinism
uv run pytest -m "not network"             # pre-deploy
```

## Layout

- `chemmind/` — package (ingestion, model, decoding, training, calibration, retrain, CLI)
- `tests/{fixtures,unit,integration,gpu}/` — test suite by speed/hardware
- `docs/pattern-decisions.md` — architecture decisions (forces, rejected alternatives)
- `GATES.md` — acceptance ledger (unlazy)

Data snapshots (`data/processed/s<schema>_<date>_<hash>/`), runs (`runs/<ts>_<mode>/`) and
releases (`artifacts/releases/v<semver>+d<date>.<seq>/`) are machine-local and gitignored.