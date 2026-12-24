# Gates: ChemMind V3.2.0 — snapshot s8 (organic expansion, biomaterials, swept validation)

OWNS: chemmind/**, tests/**, scripts/**, GATES-s8.md

Scope: the four user-specified interventions before V3.2.0 training: (1) replace the
`macro_f1 @ tau=0.5` best_val criterion with a per-class validation threshold sweep
(`val_macro_f1_swept`, tie-break lower `val_nll`) plus `--early-stopping-patience`
(default 7); (2) weak-bridge expansion — `-ite` mineral inorganics and safe organic-acid
roots / pharma stems / bioactives, TRAIN-only, with the metal / `-platin` / `-mab` /
inorganic-`-ate`-salt guards preserved; (3) token-direct biomaterials adapter
(`lamm-mit/bio-materials-text-60K`, tier 0.5, deterministic SHA-256 70/15/15 split,
control-sentence exclusion, V3.1.0 false-negative protection via all-class
`span_ignored`); (4) schema s7 -> s8 + unit tests + pre-training diagnostic report.
GPU training is out of scope (user-run).

- [x] G1: Trainer selects best_val by per-class swept macro-F1 (tie-break lower val NLL) and early-stops after `early_stopping_patience` epochs without improvement
  CHECK: uv run --env-file .env --no-sync pytest tests/unit/test_trainer_sweep.py -q -p no:cacheprovider && echo CHEMMIND-G1-SWEEP-OK
  EXPECT: CHEMMIND-G1-SWEEP-OK
  EVIDENCE: automatic-evidence=v1; definition-sha256=22eda29a067f0a9fe2b3c272841f6ac56e2343930fc6e0c3907916c4b832e9d0; exit=0; EXPECT=matched; output-sha256=ffaba5690e4f2fe11f673fdfd2333a61da9d08cd59668bc6969c3514ae20620e; output-bytes=119; shell=/bin/sh; cwd=/home/pc/Documenti/Workspace/ChemMind-V3; path=ccfeed727287/18 entries

- [x] G2: Weak-bridge s8 rules classify new `-ite` minerals and organic-acid roots / pharma stems / bioactives, while metal / `-platin` / `-mab` / inorganic `-ate` guards and the train-only invariant hold
  CHECK: uv run --env-file .env --no-sync pytest tests/unit/test_weak_bridge.py -q -p no:cacheprovider && echo CHEMMIND-G2-WB-OK
  EXPECT: CHEMMIND-G2-WB-OK
  EVIDENCE: automatic-evidence=v1; definition-sha256=301cd3638aab38bd876e5d9aa47c0e97f5c0e9310d1f8b0a1df1d4359f2d35ba; exit=0; EXPECT=matched; output-sha256=ee6b989c9e268505f4e8529b825b6ba6dcbecea2fcadc5a0d4a2ecc25fdfcf19; output-bytes=198; shell=/bin/sh; cwd=/home/pc/Documenti/Workspace/ChemMind-V3; path=ccfeed727287/18 entries

- [x] G3: collate_fn applies `span_ignored` to empty-label (hard-negative) spans so V3.1-protected spans get zero gradient, and pre-existing hard negatives are unchanged
  CHECK: uv run --env-file .env --no-sync pytest tests/unit/test_collate.py -q -p no:cacheprovider && echo CHEMMIND-G3-COLLATE-OK
  EXPECT: CHEMMIND-G3-COLLATE-OK
  EVIDENCE: automatic-evidence=v1; definition-sha256=e1949fb9414845644a26b5b9d1de7f7dda66e684b56e7249e67ecffe4aadd092; exit=0; EXPECT=matched; output-sha256=74f0d050772e574460d9002b90357916870eaebc30417f0bee50952e1ad177fe; output-bytes=122; shell=/bin/sh; cwd=/home/pc/Documenti/Workspace/ChemMind-V3; path=ccfeed727287/18 entries

- [x] G4: The biomaterials adapter emits token-direct rows (exact token indices), curated per-category labels, deterministic 70/15/15 hash split, control-sentence exclusion, T<=256 filter, and all-class `span_ignored` on non-dictionary V3.1.0 predictions scoring >= 0.45
  CHECK: uv run --env-file .env --no-sync pytest tests/unit/test_biomaterials.py -q -p no:cacheprovider && echo CHEMMIND-G4-BIO-OK
  EXPECT: CHEMMIND-G4-BIO-OK
  EVIDENCE: automatic-evidence=v1; definition-sha256=09bde88c08d97a0fe2d56d002be62bcf840cd40a48428c2976646c80d6e520d3; exit=0; EXPECT=matched; output-sha256=fccfa9654de3e53bccd334b4be71bb3eb7c17c4726d2fc13306c9a69d9fbe882; output-bytes=118; shell=/bin/sh; cwd=/home/pc/Documenti/Workspace/ChemMind-V3; path=ccfeed727287/18 entries

- [x] G5: Schema s8: snapshot name and metadata carry schema 8, biomaterials is tier 0.5 with mask (1,1,1,1), and resume safety rejects an s7 checkpoint on an s8 snapshot
  CHECK: uv run --env-file .env --no-sync pytest tests/unit/test_taxonomy_v32.py tests/unit/test_resume_safety.py tests/integration/test_ingest_pipeline.py -q -p no:cacheprovider && echo CHEMMIND-G5-SCHEMA-OK
  EXPECT: CHEMMIND-G5-SCHEMA-OK
  EVIDENCE: automatic-evidence=v1; definition-sha256=0d0f9b37c326ddc096f7d2596428e9a2cbcdaeeb18cc78aa52c3862ebc530288; exit=0; EXPECT=matched; output-sha256=befe831c9b9d837a06ab68867a1c477f7be77c73233e7d63718082c02a047517; output-bytes=121; shell=/bin/sh; cwd=/home/pc/Documenti/Workspace/ChemMind-V3; path=ccfeed727287/18 entries

- [x] G6: Full unit + integration suite (CPU, local fixtures) is green on the s8 code
  CHECK: uv run --env-file .env --no-sync pytest -m "unit or integration" -q -p no:cacheprovider && echo CHEMMIND-G6-SUITE-OK
  EXPECT: CHEMMIND-G6-SUITE-OK
  EVIDENCE: automatic-evidence=v1; definition-sha256=65b248aec16ee4e2e5c27fddf59ee2d9b6a8e3debfc34cb6c999e0dd228bee80; exit=0; EXPECT=matched; output-sha256=7f71726006cb176d65c84415d13a483c0a7373090bcfcac6acc010cce18dfde3; output-bytes=455; shell=/bin/sh; cwd=/home/pc/Documenti/Workspace/ChemMind-V3; path=ccfeed727287/18 entries

- [x] G7: The s8 snapshot on disk is complete and valid: schema 8, every dataset (incl. biomaterials) checkpointed, per-split counts non-degenerate, weak-bridge train-only invariant intact
  CHECK: uv run --no-sync python scripts/verify_s8.py && echo CHEMMIND-G7-S8-OK
  EXPECT: CHEMMIND-G7-S8-OK
  EVIDENCE: automatic-evidence=v1; definition-sha256=8b0e9a76e04f2c786e67e5eacedd138eb7b46d15cd63b31c529a9a527012dc4f; exit=0; EXPECT=matched; output-sha256=f807be2de0f267d230be61d8995bbd3a311443e500faa89195960d2851158b27; output-bytes=1621; shell=/bin/sh; cwd=/home/pc/Documenti/Workspace/ChemMind-V3; path=ccfeed727287/18 entries

- [x] G8: The four pre-training diagnostics are printed for the user report — Top-50 ambiguous bc5cdr/chemu before/after weak-bridge expansion, per-dataset/split/class counts of s8, 10 real biomaterials examples with spans/classes/span_ignored, class_weight + oversample suggestion — and training is NOT launched (GPU training is user-run)
  EVIDENCE: manual, 2026-12-24, snapshot s8_2026.12.24_75392c (CPU only; scripts/verify_s8.py + /tmp/diag_s8.py, outputs reviewed in session).
  (1) Ambiguous bc5cdr/chemu TRAIN under s8 rules: organic 2574 / ambiguous 6638 / inorganic 1655 of 10867 spans (s7 pre-change: 1570/7617/1680); s7 top surface "ethyl acetate" (312) resolved ORGANIC and left the Top-50; Top-50 printed.
  (2) s8 counts: 22651 rows / 6 datasets (biomaterials 2000: 1406/300/294); train positives CHEM_OR_MAT 18659, INORGANIC 5058, ORGANIC 2957 (+53% vs s7), POLYMER 3992 (+50%); val/test of the 5 s7 datasets byte-identical.
  (3) 10 biomaterials examples printed with token spans, labels, span_ignored — dictionary positives (hydroxyapatite, collagen, cellulose, dexamethasone, SiO2, calcium phosphate) and V3.1.0-protection hard negatives with zero gradient (iron, fluoride, magnesium, polypropylene, polyethylene, NaClO, silicon dioxide); 755 protected spans total.
  (4) class_weight s8 = 1.323,1.012,1.139,0.527 (s7 run used 1.412,0.907,1.204,0.500 + oversample polymerabstracts=3); recommendation: drop the oversample (POLYMER/ORGANIC no longer rare) or keep <= 2.
  Training NOT launched: no chemmind-train process started; GPU training remains user-run. Italian report delivered in chat.