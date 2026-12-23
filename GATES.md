# Gates: ChemMind-V3 full build

OWNS: chemmind/**, tests/**, scripts/**, docs/**, pyproject.toml, uv.lock, .python-version, .gitignore, .env.example, README.md, GATES.md

Scope: Build ChemMind V3 from scratch per spec — reproducible uv environment, ingestion
adapters (BRAT/BioC/CoNLL/Matscholar-JSON/Parquet) with `.parquet`+`.done` checkpoints,
bounded-span model (subword hashing 100k, byte CharCNN, dilated ID-CNN, spans L=1..6,
multi-label classifier), Numba nogil deterministic decoder, training with bfloat16 autocast
and atomic checkpoints, calibration (T_c, tau_c), retrain with quality gate and atomic
release packages, five CLI entrypoints, and unit/integration/gpu test suites.

- [x] G0: this ledger states outcomes that can fail
  CHECK: node skills/unlazy/scripts/gate-lint.mjs GATES.md
  EXPECT: LINT OK
  EVIDENCE: automatic-evidence=v1; definition-sha256=3a361adda31c8e04574cba56a33d195a346ee7f7025fa3a8e5a41ed5ed1e6429; exit=0; EXPECT=matched; output-sha256=e46a6fcbf8022cd8a4039bfe3a4853e82591f9fbff8bb5ab9c4ce236312da674; output-bytes=320; shell=/bin/sh; cwd=/home/pc/Documenti/Workspace/ChemMind-V3; path=ccfeed727287/18 entries

- [x] G1: frozen environment installs and imports every runtime dependency plus the package
  CHECK: uv sync --frozen && uv run python -c "import chemmind, torch, numba, datasets, xxhash, pyarrow; print('CHEMMIND-G1-ENV-OK')"
  EXPECT: CHEMMIND-G1-ENV-OK
  EVIDENCE: automatic-evidence=v1; definition-sha256=cd8890f4f0ad7b9151f2dd660d4ad43062b52cfa0bd8b5436cc9e5148603e128; exit=0; EXPECT=matched; output-sha256=6d6c85d151bd2f4b02f7f45d65aa208de3d24a5807638211179a4750a8750ace; output-bytes=48; shell=/bin/sh; cwd=/home/pc/Documenti/Workspace/ChemMind-V3; path=ccfeed727287/18 entries

- [x] G2: unit suite (CPU, local fixtures only, no network) passes
  CHECK: uv run pytest tests/unit -q -p no:cacheprovider && echo CHEMMIND-G2-UNIT-OK
  EXPECT: CHEMMIND-G2-UNIT-OK
  EVIDENCE: automatic-evidence=v1; definition-sha256=90fbd904c3175b7d530922e475d6e4e104f686999f5d57d2b8a55c4190919b16; exit=0; EXPECT=matched; output-sha256=fc976a692527842a3e5dffe6b7bd35cbb45eef0c5808fb52ed259b59202fe193; output-bytes=199; shell=/bin/sh; cwd=/home/pc/Documenti/Workspace/ChemMind-V3; path=ccfeed727287/18 entries

- [x] G3: integration suite (ingest → train → calibrate → predict pipeline on local fixtures) passes
  CHECK: uv run pytest tests/integration -q -p no:cacheprovider && echo CHEMMIND-G3-INTEGRATION-OK
  EXPECT: CHEMMIND-G3-INTEGRATION-OK
  EVIDENCE: automatic-evidence=v1; definition-sha256=b2771d20f4ca2e999f5c859d2f3523775dac02683e077e49c86cb105d6ae6eea; exit=0; EXPECT=matched; output-sha256=719a0b880727c351e2cf6706f6ce9c46f4a9491e672dae75decbfb2e0633fbc6; output-bytes=125; shell=/bin/sh; cwd=/home/pc/Documenti/Workspace/ChemMind-V3; path=ccfeed727287/18 entries

- [x] G4: gpu suite passes on the RTX 4060 (bfloat16 autocast forward/loss + bit-exact training determinism)
  CHECK: uv run pytest tests/gpu -q -p no:cacheprovider && echo CHEMMIND-G4-GPU-OK
  EXPECT: CHEMMIND-G4-GPU-OK
  EVIDENCE: automatic-evidence=v1; definition-sha256=2de3e5f2b1a88903d7e99b8fd4f9bc277e15d56919ba31cb28e9c7d9d1984d37; exit=0; EXPECT=matched; output-sha256=24f65a5d933c8b8a83104806153daf4a46a79486f795a9931c79682d49ca4c42; output-bytes=117; shell=/bin/sh; cwd=/home/pc/Documenti/Workspace/ChemMind-V3; path=14e2ca18ff68/19 entries

- [x] G5: CLI pipeline end-to-end on local fixtures produces a released package (ingest → train → calibrate → retrain/deploy → predict)
  CHECK: uv run python scripts/verify_e2e.py
  EXPECT: CHEMMIND-G5-E2E-OK
  EVIDENCE: automatic-evidence=v1; definition-sha256=cb83104e7f9640da63081e088e658d44e5a5b1046ec0333dcb74363deb88622a; exit=0; EXPECT=matched; output-sha256=3bfaa2f58ddacd1ad186495e8b9aa99e64b010e0ea9df771745aa125f4ee4a06; output-bytes=1219; shell=/bin/sh; cwd=/home/pc/Documenti/Workspace/ChemMind-V3; path=ccfeed727287/18 entries

- [x] G6: every spec phase (0–6) and convention row maps to a concrete implementation counterpart
  EVIDENCE: manual-evidence=v1 (reviewed 2026-12-23); docs/spec-traceability.md maps every
  spec table row (phases 0–6; hardware/parallelism; taxonomy; checkpoints; retrain pipeline;
  conventions; ingestion sources) to concrete implementation files — the table itself is the
  measurement for the title's scope claim; automated verification of the mapped behaviour is
  recorded in this ledger's G0–G5 evidence. G4 was deferred to the cloud RTX 4060
  (VRAM occupied locally) and subsequently verified there on 2026-12-23 — see G4's
  automatic-evidence entry (output sha256 24f65a5d…, 117 bytes).