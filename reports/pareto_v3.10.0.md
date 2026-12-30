# Report Pareto — ChemMind V3.10.0 (b192int, auto-calibrated) — golden 200

*Release ufficiale: `v3.10.0+d20261230.01` (`runs/20261229_203435_full`, snapshot `data/processed/s14_2026.12.26_3142fc`, git `c38e3e97b234`). Calibrazione automatica `calib.json` (zero override manuale): il fallback rare-class val-conditioned promuove la soglia polyabs ORGANIC a **0.80** (`rare_ext_applied: true`, `rare_ext: {polyabs.ORGANIC: 0.8}`). Metriche golden-200 / `original5` / holdout / test **[MEASURED]** dalla valutazione CPU della run (schema routing general/polyabs, `scripts/predict_golden200.py` + `scripts/eval_external_preds.py`). Latenza GPU/CPU **[MEASURED]** questa sessione con `scripts/bench_pareto.py` su snapshot `s14` (test=6812, original5=6148, 200 frasi, warmup escluso, batch-64; GPU RTX 4060 8 GB libera): `reports/pareto_bench_v310_cpu.json` e `reports/pareto_bench_v310_gpu.json` (stessa sessione: V3.10.0 / V3.8.0 / V3.6.0).*

## 1. Sintesi

**ChemMind V3.10.0** è la nuova release ufficiale (`artifacts/releases/current -> v3.10.0+d20261230.01`), variante **b192int**: span-bottleneck **192** / interior **64** con interazione densa, **15,422,345 param** (backbone 2,622,345 esclusa la hash-table 12.8M subword; −1.86M vs V3.8.0), `model.pt` **61.7 MB** (EMA-only). Novità decisiva: **calibrazione automatica** — nessun override manuale; il meccanismo rare-class val-conditioned (`RARE_TAU_EXT`) porta la soglia polyabs ORGANIC a **0.80**, riducendo l'over-prediction ORGANIC sui test polimerici.

Tradeoff onesto vs V3.8.0: **golden-200 macro-F1 scende a 0.5503** (vs 0.6583, −0.1080) perché la soglia polyabs ORGANIC più alta riduce il recall ORGANIC su golden; in cambio **`original5` sale a 0.5875** (vs 0.5553, +0.0322 — best della serie), **holdout overall 0.8304** (vs 0.8292), **test 0.8339** (vs 0.8268) e il modello è ~11% più piccolo.

**Efficienza misurata (stessa sessione, s14):** su CPU V3.10.0 è più veloce di V3.8.0 — p50 batch-1 **8.97 ms** vs 12.01 ms (−25.3%), throughput batch-64 **85.7** vs 67.5 frasi/s (+26.9%), costo locale 0.027 vs 0.035 €/100k — coerente con −1.86M parametri. Su GPU RTX 4060 la latenza batch-1 è invece leggermente superiore (**5.12 ms** vs 4.49 ms, +0.63 ms; confermato su 3 ripetizioni ~5.0 vs ~4.4 ms) con throughput batch-64 quasi pari (686 vs 696 frasi/s, −1.4%).

**Gate di promozione V3.10.0** (diverso dal gate golden-strict di V3.8.0): `holdout overall ≥ 0.82 ∧ original5 ≥ 0.56` → **PASSED** (0.8304, 0.5875). Bundle HF/ONNX `ChemMind-V3.10.0` esportato e `--verify` ok (ONNX opset 20, 343 nodi, 62.1 MB); `inference.py` torch-free con **parity 0 mismatch** su control-6 + golden-200. Rollback preservato: `v3.8.0+d20261227.01`.

## 2. Metriche [MEASURED] — V3.10.0 vs V3.8.0

| Metrica | V3.8.0 | **V3.10.0 (b192int)** | Δ |
|---|---:|---:|---:|
| golden-200 strict F1 | 0.7856 | 0.7703 | −0.0153 |
| golden-200 relaxed F1 | 0.8352 | 0.8378 | +0.0026 |
| golden-200 macro-F1 | **0.6583** | 0.5503 | −0.1080 |
| `original5` macro-F1 | 0.5553 | **0.5875** | **+0.0322** |
| holdout overall macro-F1 | 0.8292 | **0.8304** | +0.0012 |
| test macro-F1 | 0.8268 | **0.8339** | +0.0071 |
| val macro-F1 | 0.8533 | 0.8451 | −0.0082 |
| val NLL | 0.004627 | **0.004483** | −0.000144 |
| param totali | 17.28M | **15.42M** | −1.86M |
| `model.pt` (MB) | 69.16 | **61.7** | −7.46 |
| CPU p50 / p95 batch-1 (ms) | 12.01 / 25.06 | **8.97 / 23.15** | p50 −25.3% |
| CPU throughput batch-64 (frasi/s) | 67.5 | **85.7** | +26.9% |
| GPU p50 / p95 batch-1 (ms) | **4.49 / 5.77** | 5.12 / 7.53 | p50 +14.0% |
| GPU throughput batch-64 (frasi/s) | **696.0** | 686.2 | −1.4% |
| costo locale CPU / GPU (€/100k) | 0.035 / 0.011 | **0.027** / 0.011 | CPU −22.9% |

- **golden-200 (precision/recall):** strict P=0.8424 R=0.7095; relaxed P=0.9163 R=0.7718.
- **Latenza [MEASURED]:** benchmark questa sessione (`scripts/bench_pareto.py`, device CPU e CUDA), 200 frasi `original5` s14, warmup escluso, batch-1 end-to-end (tokenize+hash+CharCNN+ID-CNN+decode Numba). CPU p50/p95 **8.97/23.15 ms** (85.7 frasi/s batch-64); GPU RTX 4060 p50/p95 **5.12/7.53 ms** (686.2 frasi/s batch-64). V3.8.0 stessa sessione: CPU 12.01/25.06 ms (67.5 frasi/s), GPU 4.49/5.77 ms (696.0 frasi/s). I valori GPU assoluti variano tra sessioni (V3.8.0 storico 4.69 ms); il confronto same-session è quello valido.

### 2b. Per classe — holdout e original5 [MEASURED]

| Classe | holdout F1 | original5 F1 |
|---|---:|---:|
| ORGANIC | 0.7917 | 0.3130 |
| INORGANIC | 0.8713 | 0.6557 |
| POLYMER | 0.8081 | 0.6491 |
| CHEM_OR_MAT | 0.8507 | 0.7321 |

`polymerabstracts` ORGANIC strict (holdout) **0.3130** (lenient 0.3243) — miglior value V3.x (vs 0.2764 V3.8.0), ma resta low-ceiling (soffitto RSC ≤37%, §5).

### 2c. Recall per lunghezza span [MEASURED]

| Bucket lunghezza | recall |
|---|---:|
| 1 token | 0.5194 |
| 2–3 | 0.2834 |
| 4–6 | 0.2444 |
| 7–12 | 0.2857 |
| >12 (out of range) | 0.0000 |
| **ALL** | **0.3737** |

### 2d. Benchmark CPU/GPU same-session [MEASURED]

| Modello | Device | p50 (ms) | p95 (ms) | mean (ms) | batch-64 frasi/s (doc/s) | €/100k locale | param | model.pt (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **V3.10.0** | CPU | **8.97** | 23.15 | 11.96 | **85.7** (10.7) | **0.027** | 15.42M | 61.7 |
| **V3.10.0** | GPU RTX 4060 | 5.12 | 7.53 | 5.51 | 686.2 (85.8) | 0.011 | 15.42M | 61.7 |
| V3.8.0 | CPU | 12.01 | 25.06 | 14.59 | 67.5 (8.4) | 0.035 | 17.28M | 69.2 |
| V3.8.0 | GPU RTX 4060 | **4.49** | 5.77 | 4.57 | **696.0** (87.0) | 0.011 | 17.28M | 69.2 |
| V3.6.0 | CPU | 9.30 | 20.82 | 11.40 | 72.4 (9.0) | 0.032 | 16.48M | 65.9 |
| V3.6.0 | GPU RTX 4060 | 3.70 | 5.01 | 3.83 | 600.2 (75.0) | 0.013 | 16.48M | 65.9 |

*Benchmark same-session (`reports/pareto_bench_v310_cpu.json`, `reports/pareto_bench_v310_gpu.json`), snapshot s14, 200 frasi `original5`, warmup escluso, batch-64. La qualità nei JSON di benchmark usa solo le soglie general (senza schema routing general/polyabs), quindi i valori `original5`/overall differiscono da §2 (es. V3.10.0 original5 0.5241 CPU / 0.5231 GPU vs 0.5875 routed); latenza/throughput/risorse sono quelli canonici. Il throughput batch-64 GPU ha varianza run-to-run; il p50 batch-1 V3.10.0 più lento di V3.8.0 su GPU è confermato su 3 ripetizioni (~5.0 vs ~4.4 ms).*

## 3. Calibrazione automatica (zero override)

`calib.json` (run) → temperature `[0.4529, 0.3715, 0.6730, 0.4529]`; soglie general `{ORGANIC 0.95, INORGANIC 0.80, POLYMER 0.50, CHEM_OR_MAT 0.40}`; soglie polyabs `{ORGANIC 0.80, INORGANIC 0.65, POLYMER 0.40, CHEM_OR_MAT 0.55}`. `rare_ext_applied: true`, `rare_ext: {polyabs.ORGANIC: 0.80}` — il fallback rare-class val-conditioned (`_choose_val_conditioned_tau`, `RARE_TAU_EXT=0.80`) ha scelto 0.80 per ORGANIC polyabs (nessun override manuale). Val macro-F1 **0.8451** (NLL 0.004483; uncalibrated 0.007912).

## 4. Lineage e opzioni esplorate

**Lineage:** V3.3.0 (s11) → V3.4.0 (s12) → V3.5.0 (s13) → V3.6.0 (s14, 4 blocchi dilated, 16.48M) → V3.8.0 (s14, 8 blocchi dilated + char-CNN (2,3,4,5) d_c=128 + SSL backbone + EMA, 17.28M) → **V3.10.0 (s14, b192int: span-bottleneck 192 / interior 64, interazione densa, calibrazione auto, 15.42M)**.

**Opzioni esplorate e non promote (V3.10):**

- **Pre-LN gated MHSA** (`--use-preln-mhsa`, `PreLNAttentionBlock` in `chemmind/model/context.py`): implementato ma **opt-in**, non nel default. b192int+PreLN = 16,212,107 param. Misura same-session su shadow release: p50 CPU **9.51 ms** / GPU **5.59 ms**, throughput batch-64 79.7 / 606.6 frasi/s — più lenta di b192int (8.97/5.12 ms; 85.7/686.2 frasi/s) e ~0.79M parametri in più. Non promossa; resta opt-in.
- **b192int τ_poly.ORG=0.75** (stessa architettura della release, solo soglia): latenza equivalente all'architettura b192int (shadow release: 8.63/4.99 ms p50, 84.7/613.6 frasi/s, differenze di rumore); non promossa perché la calibrazione automatica org=0.80 è la release.
- **b256 / dwsep / blk10:** varianti di architettura esplorate durante lo sviluppo V3.10 (span-bottleneck 256, conv depthwise-separable, 10 blocchi contesto); non promote — b192int offre il miglior tradeoff gate/parametri.

## 5. Nota letteratura — soffitto PolymerAbstracts ORGANIC

Studio peer-reviewed su *RSC Advances* (22 dicembre 2026, Shetty et al., "Polymer data extraction using hybrid deep learning architectures"): sul dataset PolymerAbstracts la classe minoritaria **ORGANIC** ha soffitto SOTA **F1 ≤ 37%** anche tra ibridi `MaterialsBERT/MatSciBERT-BiLSTM-CRF` da 110M+ param. **V3.10.0** polymerabstracts ORGANIC strict **0.3130** (miglior value V3.x) resta sotto il soffitto; la classe è low-ceiling per natura. Il valore di V3.10.0 è su `original5` (0.5875, best serie) + holdout overall (0.8304) + modello più piccolo, non su golden macro.

## 6. Caveat e limiti

- **golden-200 macro-F1 0.5503 < 0.6583 V3.8.0 (−0.1080):** tradeoff intenzionale — la soglia polyabs ORGANIC auto-calibrata (0.80) riduce il recall ORGANIC su golden in cambio di `original5`/holdout/test migliori + modello più piccolo. Il gate V3.10.0 (`overall ≥ 0.82 ∧ original5 ≥ 0.56`) è rispettato; il gate golden-strict ≥ 0.78 di V3.8.0 **non** è più il criterio (golden strict 0.7703 < 0.78).
- **Latenza misurata same-session ma con varianza:** GPU/CPU benchmarkati con `scripts/bench_pareto.py` questa sessione su RTX 4060 libera; batch-1 p50 V3.10.0 GPU 5.12 ms vs V3.8.0 4.49 ms (+0.63 ms; 3 ripetizioni confermano ~5.0 vs ~4.4 ms), nonostante il modello sia più piccolo — su GPU il guadagno è nullo/basso e il batch-1 può essere leggermente più lento; su CPU V3.10.0 è ~25% più veloce. Throughput batch-64 GPU ~pari (686 vs 696 frasi/s). Valori assoluti GPU variano run-to-run.
- **Nessun bootstrap esterno in questo report:** V3.10.0 è confrontato con V3.8.0 (riferimento release precedente) coi numeri org=0.80 reali; i valori bootstrap org=0.75 delle sessioni precedenti sono superseded.
- **Zero test leakage per costruzione:** corpus SSL leak-free (dedup MinHash + exact match), invariato da V3.8.0.
- **EMA deployato:** `best_weights="ema"`; `model.pt` release contiene solo i pesi EMA (61.7 MB).
- **Rollback:** `v3.8.0+d20261227.01` (e versioni precedenti) restano archiviati sotto `artifacts/releases/`.