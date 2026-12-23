# Spec → Implementation Traceability

Maps every mandate of the ChemMind V3 spec to the implementing file(s).
Review statement: each row was checked against the code on 2026-12-23; the
GATES.md ledger (G0–G6) records the verification commands and their results.

## Phase 0–2: model pipeline

| Spec mandate | Implementation |
|---|---|
| Unicode normalisation (sub/superscript digits, charge signs), NO lowercasing | `chemmind/text/normalize.py` (`normalize_unicode`) |
| Sentence splitting with absolute char offsets, cap T ≤ 256 | `chemmind/text/normalize.py` (`split_sentences`), cap in `chemmind/config.py` (`ModelConfig.max_seq_len`) |
| Chemical tokenizer: formulas as single tokens (`TiO2`, `Fe3O4`, `(NH4)2SO4`, `SO4^2-`, `Ca2+`), no case folding, hyphenated words intact | `chemmind/text/tokenize.py` (`tokenize`, `_SEQUENCE`/`_GROUP`/charge patterns with `(?![a-z])` lookahead) |
| Solvent stoplist | `chemmind/text/tokenize.py` (`SOLVENT_STOPWORDS`, `is_solvent_stopword`); applied at ingestion (`chemmind/ingestion/pipeline.py`) and at predict (`chemmind/cli/predict.py`) |
| Subword hashing: n-grams 3–6, xxh64 → 100k buckets, 0 = pad | `chemmind/text/hashing.py` (`subwords`, `hash_subword`, `token_buckets`), `ModelConfig.num_buckets=100_000` |
| Byte indices: 257 (0 = pad, 1..256 = UTF-8), W = 24 max bytes/token | `chemmind/text/hashing.py` (`token_to_byte_ids`), `ModelConfig.max_bytes=24` |
| Byte CharCNN: Embedding(257), 3× Conv1d k=2/3/4, global max-pool → one vector/token; deterministic (no AdaptiveMaxPool1d) | `chemmind/model/char_cnn.py` |
| Subword encoder: masked mean over hashed subwords, D_w = 128 | `chemmind/model/subword.py`, `ModelConfig.d_w=128` |
| Dilated ID-CNN: dilations [1, 2, 4, 1], L_max = 6, D_h = 256 | `chemmind/model/context.py` (`DilatedBlock`), `ModelConfig.l_max=8` (raised from spec 6 for ChEMU long IUPAC spans; truncated spans protected via `span_ignore`/`mention_mask`), `ModelConfig.d_h=256` |
| Bounded-span grid (B, T, L_max, d_span); features [h_t; h_{t+L-1}; emb_L]; Conv2d 3×3 interaction | `chemmind/model/spans.py` (`BoundedSpanBuilder`) |
| Span index convention `idx = start·L_max + (length−1)` shared by model, collate, decoder | `chemmind/model/spans.py`, `chemmind/training/data.py` (`collate_fn`), `chemmind/decoding/resolver.py` |
| Mentionness head + per-class span classifier | `chemmind/model/heads.py` (`MentionnessHead`, `SpanClassifier`) |
| Dataset bias (train-only, none-row for unknown datasets) | `chemmind/model/spans.py` (`dataset_bias`, guarded by `self.training`), `ModelConfig.num_dataset_biases` |
| Span validity `t + L − 1 < seq_len`; invalid spans zeroed | `chemmind/model/spans.py` |
| Param budget note: explicit spec dims yield 16.46M params (stale "~1.5–4M" estimate overruled) | ADR-4 in `docs/pattern-decisions.md`; bound asserted in `tests/unit/test_model_shapes.py` |

## Phase 3: deterministic decoding

| Spec mandate | Implementation |
|---|---|
| Numba `@njit(nogil=True, parallel=True, cache=True)` | `chemmind/decoding/resolver.py` (`_dp_disjoint_kernel`, `_threshold_kernel`, `prune_spans_by_mention`) |
| Threshold decoder: per-class τ_c, greedy by (score desc, start asc, length asc), class-wise occupancy | `chemmind/decoding/resolver.py` (`decode_threshold`, numpy lexsort ordering) |
| Disjoint DP decoder: O(L_max·T), exact ties → skip, shorter wins | `chemmind/decoding/resolver.py` (`decode_disjoint`), pure-python oracle `dp_disjoint_reference` (parity tested in `tests/unit/test_span_dp_decoder.py`) |
| Mentionness pruning ε before decoding | `chemmind/decoding/resolver.py` (`prune_spans_by_mention`), wired in `chemmind/cli/predict.py` |
| Determinism: `torch.use_deterministic_algorithms(True)`, `cudnn.deterministic`, CUBLAS workspace before CUDA init | `chemmind/determinism.py` (`enable_determinism`), called by every CLI via `chemmind/cli/common.py` (`bootstrap`) |

## Phase 4: training (RTX 4060)

| Spec mandate | Implementation |
|---|---|
| AdamW fused, lr = 2e-3; OneCycleLR; batch 64–128 | `chemmind/training/trainer.py`, `chemmind/config.py` (`TrainConfig.lr=2e-3`, `batch_size=64`) |
| bf16 autocast wrapping forward + loss ONLY (backward outside) | `chemmind/training/trainer.py` (`_train_epoch`), ADR-6 in `docs/pattern-decisions.md` |
| DataLoader: `num_workers=min(8, cpu//2)`, spawn, persistent_workers, pin_memory, prefetch 2, `torch.set_num_threads(1)` per worker, seeded sampler | `chemmind/training/data.py` (`make_dataloader`) |
| Masked focal loss (α/γ) + example (tier) weights; mention BCE | `chemmind/training/losses.py` |
| Tier weights T1 = 1.0 (polymerabstracts, matscholar), T2 = 0.5 (chemu), T3 = 0.25 (bc5cdr), default 0.2 | `chemmind/taxonomy.py` (`tier_weight`), applied in `chemmind/ingestion/pipeline.py` |
| Taxonomy: ORGANIC / INORGANIC / POLYMER / CHEM_OR_MAT | `chemmind/taxonomy.py` (`CLASSES`, `CLASS_TO_INDEX`) |
| Metrics: span F1 (exact triples, per-class + macro), masked BCE NLL | `chemmind/metrics.py` |

## Phase 5: checkpoints & calibration

| Spec mandate | Implementation |
|---|---|
| Ingestion checkpoints: `chunk_XXX.parquet` + `.done` per chunk, `_dataset.done` per dataset, resume skip | `chemmind/ingestion/pipeline.py` (`_write_dataset_chunks`, `dataset_complete`) |
| `last_resume.pt` (model/optimizer/scheduler/epoch/step/best_metric/RNG CPU+CUDA) at epoch end + every N steps; atomic tmp→`os.replace` | `chemmind/training/trainer.py` (`_save_resume`), `chemmind/checkpoint.py` (`atomic_torch_save`) |
| `best_val.pt` on metric improvement | `chemmind/training/trainer.py` (`_save_best`) |
| `calib.json` (T_c, τ_c) atomic | `chemmind/calibration.py` (`write_calibration`) |
| Calibration: T grid geomspace(0.5, 4, 15), τ grid 0.05..0.95, coordinate ascent, deterministic tie-breaking | `chemmind/calibration.py` |
| Snapshot naming `s1_<YYYY.MM.DD>_<hash6>` | `chemmind/ingestion/pipeline.py` (`snapshot_name`) |

## Phase 6: retrain, quality gate, release

| Spec mandate | Implementation |
|---|---|
| Retrain pipeline: mode trigger (full / fine-tune), train, calibrate, gate, deploy | `chemmind/cli/retrain.py`, `chemmind/retrain.py` (`decide_mode`) |
| Fine-tune = weights-only from best/release model, fresh optimizer, ft_lr | `chemmind/cli/retrain.py`, `chemmind/cli/train.py` |
| Quality gate: F1_val ≥ F1_prev − tol AND NLL_val ≤ NLL_prev + tol | `chemmind/retrain.py` (`quality_gate`), `RetrainPolicy` defaults 0.01 / 0.05 / streak 3 |
| Experience replay 70/30, seeded | `chemmind/training/replay.py` |
| Atomic releases `artifacts/releases/v<semver>+d<YYYYMMDD>.<seq>/` with model.pt, calib.json, stoplist.txt, manifest.json (code_version, git_commit, uv_lock_sha256, data_snapshot, taxonomy, metrics_val, deterministic) + atomic `current` symlink | `chemmind/release.py` (`build_release`, `next_release_name`) |
| Five CLI entrypoints `chemmind-{ingest,train,calibrate,retrain,predict}`, `uv run --env-file .env ...` | `chemmind/cli/*.py`, `[project.scripts]` in `pyproject.toml` |

## Ingestion sources

| Spec mandate | Implementation |
|---|---|
| BRAT / BioC / CoNLL / Matscholar / Parquet adapters | `chemmind/ingestion/adapters.py` (`ADAPTERS` registry) |
| Exact + MinHash dedup (blocked base, deterministic families), tier-order first-kept | `chemmind/ingestion/dedup.py` |
| Composite multi-label merge + conflicts.json top-N | `chemmind/ingestion/pipeline.py` (`aggregate_conflicts`) |
| Processed example schema (13 columns) → parquet chunks | `chemmind/ingestion/pipeline.py` (`EXAMPLE_SCHEMA`) |

## Conventions

| Spec mandate | Implementation |
|---|---|
| Package `chemmind` v3.0.0, SemVer | `pyproject.toml`, `chemmind/__init__.py` |
| uv-managed reproducible env, Python 3.12 | `pyproject.toml`, `.python-version`, `uv.lock` (tracked), `.venv` gitignored |
| Runs `runs/<ts>_<mode>/` with fixed internal names; `meta.json` | `chemmind/cli/train.py`, `chemmind/cli/retrain.py` |
| Tests `tests/{fixtures,unit,integration,gpu}/`, markers unit/integration/gpu/slow/network, `--strict-markers` | `tests/`, `pyproject.toml` (`[tool.pytest.ini_options]`) |
| `.env` gitignored (HF_TOKEN), `.env.example` tracked | `.gitignore`, `.env`, `.env.example` |