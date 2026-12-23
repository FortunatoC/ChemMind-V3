# Pattern Decisions — ChemMind V3

Triage: **ARCHITECTURAL** (new publishable package, multiple bounded modules, decisions
every later module lives with). Stack manifest: `pyproject.toml`; no web framework —
the `references/idioms/` files (django/flask/fastapi/…) do not apply, so decisions follow
plain-package + PyTorch idioms. Existing codebase convention: none (greenfield) — defaults
to the spec's own mandates.

```mermaid
flowchart LR
  subgraph Ingestion [Ingestion - CPU multiprocessing]
    A[Adapters BRAT/BioC/CoNLL/JSON/Parquet] --> D[Dedup MinHash + exact]
    D --> S[Sentence split + chemical tokenizer]
    S --> H[Subword xxhash + byte ids precompute]
    H --> P[(chunk .parquet + .done)]
  end
  P --> T[Training - GPU bfloat16]
  T --> C[Checkpoint last_resume/best_val atomic]
  C --> K[Calibration T_c/tau_c -> calib.json]
  K --> Q{Quality gate}
  Q -->|pass| R[(release vSemVer+dDate.Seq + current symlink)]
  Q -->|fail| X[keep previous current]
  R --> I[Predict - Numba nogil decode]
```

## ADR-1 — Adapter registry for source formats (not inheritance, not if/elif)

- **Placement:** `chemmind/ingestion/adapters.py`; parsers are plain functions registered in
  a dict `{format: callable}`; the pipeline looks up by name.
- **Force:** source formats vary per dataset and are forced by each dataset's license and
  distribution (BRAT for ChEMU, BioC for BC5CDR, JSON/CoNLL for Matscholar, Parquet for
  PolymerAbstracts). New formats are a named, recurring source of variation.
- **Pattern:** simple registry (Adapter in the PoEAA sense) — one function per format,
  uniform `RawDoc` output contract.
- **Rejected:** class hierarchy (`BaseParser` + subclasses) — four leaf parsers share no
  state or behavior beyond the signature; an ABC would be ceremony. Rejected: if/elif in
  the pipeline — would keep growing at one call site (Shotgun Surgery).
- **YAGNI gate:** rule of three satisfied (4 formats today, ChEMU/BC5CDR/Matscholar/Polymer
  named in the spec as future sources).

## ADR-2 — Numba `nogil` DP decoder as the default; C++/OpenMP only as deploy alternative

- **Placement:** `chemmind/decoding/resolver.py`; `@njit(nogil=True, parallel=True, cache=True)`
  with `prange` over the batch; a pure-numpy reference implementation exists only as a
  test oracle.
- **Force:** decoding policy (threshold multi-label vs disjoint DP) is fixed by deployment
  mode, chosen once per run — two plain functions, no Strategy interface (rule of three:
  two modes exist, a third is not foreseen; the seam is the shared `Entity` output type).
- **Pattern:** NONE at the interface level; direct functions. Numba buys GIL-free CPU
  parallelism without a C++ toolchain (spec: Strada A default).
- **Rejected:** C++ PyTorch extension + OpenMP today — extra build complexity for zero
  runtime gain here; kept as the documented deploy-only alternative (Strada B).
- **Determinism:** strict-float comparisons in fixed iteration order, stable tie-break
  (earlier start, then shorter span, then lower class index), `.float().cpu()` before
  decode, `torch.use_deterministic_algorithms(True)` + `cudnn.deterministic` at entry.

## ADR-3 — Span grid `(T, L_max)` with one local Conv2d interaction layer

- **Placement:** `chemmind/model/spans.py`.
- **Force:** candidate spans (start × length ≤ 6) vary with sequence length; the interaction
  mechanism could be Conv2d or cross-attention (spec offers both).
- **Choice:** Conv2d(3×3) over the `(T, L_max)` grid. Fixed K = T·L_max, O(K) memory,
  deterministic, no attention mask bookkeeping. Span index convention
  `idx = start·L_max + (len−1)` used identically by model, collate, and decoder.
- **Rejected:** cross-attention over K — O(K²) at T=256 (1536² ≈ 2.4M pairs/batch),
  nondeterminism risk in some kernels, no benefit at this span locality.

## ADR-4 — Precomputed deterministic subword hashing in ingestion

- **Placement:** `chemmind/text/hashing.py` + ingestion pipeline (`num_proc` workers).
- **Force:** open-vocabulary requirement forbids a learned tokenizer vocab; hashing params
  (bucket count, subword range) are schema-defining (data snapshot `s1`).
- **Choice:** xxh64 over 3–6 char subwords → 100k fixed buckets (bucket 0 reserved for
  padding), computed offline in ingestion, stored as parquet list columns. xxh64 is stable
  across processes/platforms, so cached features never drift.
- **Rejected:** learned BPE/WordPiece vocab — violates open-vocabulary and would change the
  schema on every corpus update.
- **Note:** the spec's "~1.5–4M parametri" estimate is inconsistent with its own explicit
  dims (100k×128 embedding alone is 12.8M). Explicit dims win; total ≈ 16.6M params, still
  trivial for 8 GB VRAM. Recorded here as a known spec discrepancy.

## ADR-5 — Atomic writes everywhere; run dirs with fixed internal names

- **Placement:** `chemmind/checkpoint.py` (`atomic_save` / `atomic_save_json`: tmp file →
  `os.replace`); run dirs `runs/<ts>_<mode>/` with fixed `last_resume.pt`, `best_val.pt`,
  `calib.json`; releases via `artifacts/releases/<name>/` + atomic `current` symlink
  (tmp symlink → `os.replace`).
- **Force:** crashes/OOM mid-write must never corrupt state; resume must be automatic.
- **Pattern:** Delivery-pattern "atomic deploy"; no abstraction needed beyond one helper.

## ADR-6 — bfloat16 autocast scoped to forward + loss only

- **Placement:** `chemmind/training/trainer.py`; `torch.autocast("cuda", bfloat16)` wraps
  `model(...)` and the loss call; `backward()` runs outside the context. No `GradScaler`
  (Ada Lovelace native bf16). CPU runs stay fp32.
- **Force:** precision varies by device; the training loop must not change.

## ADR-7 — Dataset-tier weighting and experience replay as data concerns, not model concerns

- **Placement:** `chemmind/taxonomy.py` (tier weights per source), `chemmind/training/replay.py`
  (ring buffer of past examples); the trainer only sees per-example scalar weights.
- **Force:** source quality varies (Tier 1.0/0.5/0.25) and retraining must mix 70% new +
  30% history; both change independently of model architecture.
- **Pattern:** NONE — weights are a column, replay is a sampler. Rejected: loss-side tier
  logic (would couple taxonomy to the loss function).

## ADR-8 — CLI entrypoints over a programmatic API

- **Placement:** `chemmind/cli/*.py`, one `main(argv)` per action, registered in
  `[project.scripts]`; `scripts/verify_e2e.py` drives the same entrypoints end-to-end.
- **Force:** five operational actions (ingest/train/calibrate/retrain/predict) must be
  scriptable and testable; a REPL/SDK surface is not required.
- **Choice:** argparse mains returning exit codes; the library stays importable and
  testable without subprocesses.