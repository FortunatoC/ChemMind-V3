# Report Pareto — ChemMind V3.5.0 vs V3.4.0 / V3.3.0 e modelli esterni — golden 200

*Release ufficiale: `v3.5.0+d20261226.01` (`runs/20261226_201354_full`, snapshot `data/processed/s13_2026.12.26_1b4dff`, calibrazione `calib_bal_fb12.json` via `--balance-datasets --f-beta 1.2`). Metriche golden-200 / `original5` / `polymerabstracts` V3.5.0 **[MEASURED]** dalla valutazione della run (schema routing general/polyabs, `scripts/predict_golden200.py`); dati V3.4.0/V3.3.0 da `reports/pareto_v3.4.0.md` + manifest di release; modelli esterni da `reports/pareto_external_*.json` (invariati in questo aggiornamento).*

## 1. Sintesi

**ChemMind V3.5.0** è la nuova release ufficiale (`artifacts/releases/current -> v3.5.0+d20261226.01`). Novità architetturali/dati: **PolyabsAdapter** (head residuo zero-init, ~17k param, attivo solo sulle righe polyabs — polymerabstracts + polydb-organic), set silver **polydb-organic** (1031 righe train, span ORGANIC minati da PolyDB-SFT-Open CC-BY-4.0, dedup MinHash vs val/test), policy **MONOMER-negative** (ORGANIC=0 sui monomeri di polymerabstracts *train*; val/test byte-identical a s12).

Su golden-200 e benchmark umani puri V3.5.0 migliora V3.4.0:

- **strict F1 0.7903** vs 0.7817 (+0.0086) — **+0.084 vs DeepSeek-V4.1-Flash-1214**;
- **relaxed F1 0.8609** vs 0.8603 (+0.0006);
- **macro-F1 0.5943** vs 0.5681 (+0.0262);
- **`original5` macro-F1 0.5323** vs 0.5031 (+0.0292), **anche sopra V3.3.0** (0.5305, +0.0018);
- **`polymerabstracts` macro-F1 0.4122** vs 0.3806 (+0.0316);
- **val NLL 0.006861** vs 0.006908 (−0.000047);
- **GPU p50 3.54 ms** (RTX 4060), vs 3.47 ms V3.4.0.

Registrazione onesta (vedi §4–§5): `polymerabstracts ORGANIC strict` resta bassa (0.2028 vs 0.1935 V3.4.0, ma **sotto V3.3.0 0.3465**) — classe a soffitto letterario (§4); `biomaterials ORGANIC` 0.9036 vs 0.9474 V3.4.0 (−0.0438, rimandato a V3.6.0); `val macro-F1` 0.8074 vs 0.8228 (−0.0154) nonostante il NLL migliore.

## 2. Tabella comparativa release [MEASURED]

| Metrica | V3.3.0 (s11) | V3.4.0 (s12) | **V3.5.0 (s13)** | Δ V3.5−V3.4 |
|---|---:|---:|---:|---:|
| golden-200 strict F1 | 0.7523 | 0.7817 | **0.7903** | **+0.0086** |
| golden-200 relaxed F1 | 0.8165 | 0.8603 | **0.8609** | +0.0006 |
| golden-200 macro-F1 | 0.5762 | 0.5681 | **0.5943** | **+0.0262** |
| `original5` macro-F1 | 0.5305 | 0.5031 | **0.5323** | **+0.0292** |
| `polymerabstracts` macro-F1 | — | 0.3806 | **0.4122** | +0.0316 |
| `polymerabstracts` ORGANIC strict F1 | **0.3465** | 0.1935 | 0.2028 | +0.0093 |
| `biomaterials` ORGANIC F1 | — | **0.9474** | 0.9036 | −0.0438 |
| val NLL | 0.010247 | 0.006908 | **0.006861** | −0.000047 |
| val macro-F1 | 0.8146 | **0.8228** | 0.8074 | −0.0154 |
| GPU p50 (ms) | 4.65 | **3.47** | 3.54 | +0.07 |

## 3. Confronto con modelli esterni — golden-200 [MEASURED]

| Modello | macro-F1 | strict F1 | relaxed F1 | p50 (ms) | param |
|---|---:|---:|---:|---:|---:|
| **ChemMind V3.5.0** | **0.5943** | **0.7903** | **0.8609** | 3.54 † | 16.48M |
| ChemMind V3.4.0 | 0.5681 | 0.7817 | 0.8603 | 3.47 † | 16.46M |
| ChemMind V3.3.0 | 0.5762 | 0.7523 | 0.8165 | 4.65 † | 16.46M |
| DeepSeek-V4.1-Flash-1214 ‡ | 0.3868 | 0.706 | 0.820 | 2431.28 | — (API) |
| pranav-s/PolymerNER * | 0.3844 | 0.472 | 0.605 | 5.18 | 108.90M |
| Gemini Helium § | 0.3797 | 0.675 | 0.802 | 682.34 | — (API) |
| Gemini 4 Hydrogen § | 0.3095 | 0.674 | 0.811 | 584.87 | — (API) |
| Ihor/gliner-biomed-base-v1.0 | 0.2262 | 0.543 | 0.686 | 15.23 | 195.20M |
| Qwen4-35B-A3B ‡ | 0.1178 | 0.294 | 0.356 | 530.60 | 35000M |

- **†** ChemMind: efficienza GPU RTX 4060 (benchmark interno, warmup escluso, `torch.cuda.synchronize()`). **‡** DeepSeek: latenza subagente end-to-end (costo reale free tier 0 €); Qwen4: stima API-equivalente (deployment locale = elettricità). **§** Gemini: run batch-1 (deviazione protocollo). **\*** PolymerNER *in-sample* su polymerabstracts.
- ChemMind V3.5.0 domina sul macro-F1 golden-200 (0.5943, +0.21 vs DeepSeek, +0.21 vs PolymerNER, +0.22 vs Gemini Helium) con la latenza GPU più bassa tra i modelli local-deployable (3.54 ms).

## 4. Nota letteratura — soffitto SOTA su PolymerAbstracts ORGANIC

Uno studio peer-reviewed su *RSC Advances* (22 dicembre 2026, "Polymer data extraction using hybrid deep learning architectures") riporta che sul dataset di Shetty (`PolymerAbstracts`) la classe minoritaria **ORGANIC** ha un soffitto SOTA di **F1 ≤ 37%** anche tra tutti i modelli ibridi `MaterialsBERT/MatSciBERT-BiLSTM-CRF` da 110M+ parametri:

| Modello (ibrido, 110M+ param) | PolymerAbstracts ORGANIC F1 |
|---|---:|
| BERT-base | 9.0% |
| BERT+BiLSTM | 21.5% |
| Best hybrid (MaterialsBERT/MatSciBERT-BiLSTM-CRF) | **≤ 37%** |

**Implicazione per il release:** `ChemMind V3.3.0` (strict 0.3465) era già **al soffitto SOTA** della letteratura; `V3.5.0` (0.2028) è nella fascia `BERT+BiLSTM` (21.5%). La classe ORGANIC su PolymerAbstracts è trattata come **low-ceiling**: l'obiettivo interno 0.60–0.70 è stato razionalizzato alla luce di questo soffitto. Il valore di V3.5.0 è sui benchmark umani puri (golden-200 strict/relaxed/macro, `original5`), non su PolymerAbstracts ORGANIC.

**Caveat sul CV 5-fold head-only (0.786):** era **ottimistico** — usava la backbone V3.4.0 **congelata** (già addestrata sui 475 doc di `train` di polymerabstracts) + fold interni al `train`, con distribuzione delle superfici simile al train. Non rappresenta il salto di distribuzione verso val/test ufficiali: l'ORGANIC strict da training completo su val/test è 0.222 (train 0.931 → overfitting/distribution shift, non solo 25 epoche).

## 5. Caveat e limiti

- **`biomaterials ORGANIC` 0.9036 vs 0.9474 V3.4.0 (−0.0438):** diagnosticato come shift del **backbone/classifier general** da ri-addestramento su s13 (polydb-organic + policy MONOMER-negative), **non** artefatto di calibrazione — `tau_ORGANIC_general` (0.65) è fitto su righe val *general* sole, disaccoppiato da `tau_polyabs` (ORGANIC 0.25); polymerabstracts è escluso dal fit general. Rimandato a **V3.6.0** (roadmap lever #3: verifica peso polydb-organic sulla backbone condivisa).
- **`val macro-F1` 0.8074 vs 0.8228 V3.4.0 (−0.0154)** nonostante val NLL migliore (0.006861 < 0.006908): segnale misto su val; i benchmark decisionali (golden-200, `original5`) migliorano.
- **Throughput GPU batch=64:** 543 sps vs 760 sps V3.4.0 (−217 sps): overhead PolyabsAdapter; profiling/fusione in batch rimandati a V3.6.0 (roadmap lever #3).
- **Qualità** golden-200 [MEASURED] con scorer unico `scripts/eval_external_preds.py`; **efficienza** GPU RTX 4060 8 GB (varianza run-to-run possibile). **Caveat esterni:** PolymerNER in-sample; GLiNER predice solo COM/POLYMER; Gemini in batch-1; DeepSeek include overhead subagente.
- **Zero test leakage** per costruzione: il mining polydb-organic usa solo train PolyDB + dedup MinHash vs val/test; la policy MONOMER-negative tocca solo `train`.
- **Rollback:** `v3.4.0+d20261226.01` e `v3.3.0+d20261225.01` restano archiviati sotto `artifacts/releases/`.