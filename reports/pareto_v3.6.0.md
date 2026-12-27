# Report Pareto — ChemMind V3.6.0 vs V3.5.0 / V3.4.0 / V3.3.0 e modelli esterni — golden 200

*Release ufficiale: `v3.6.0+d20261227.01` (`runs/20261227_010150_full`, snapshot `data/processed/s14_2026.12.26_3142fc`, calibrazione `calib_bal_fb10.json` via `--balance-datasets --f-beta 1.0` + override val-driven `thresholds_polyabs.ORGANIC=0.65`). Metriche golden-200 / `original5` / `polymerabstracts` / `biomaterials` V3.6.0 **[MEASURED]** dalla valutazione della run con calib finale (schema routing general/polyabs, `scripts/predict_golden200.py` + `scripts/eval_external_preds.py`); dati V3.5.0/V3.4.0/V3.3.0 da `reports/pareto_v3.5.0.md` + manifest di release; modelli esterni da `reports/pareto_external_*.json` (invariati).*

## 1. Sintesi

**ChemMind V3.6.0** è la nuova release ufficiale (`artifacts/releases/current -> v3.6.0+d20261227.01`). Novità: **`L_max` 8→12** (recupero span lunghi, lever 1), **backbone pre-addestrato SSL** masked-subword su split *train* solo (lever 2, leak-free), **PolyabsAdapter vettorializzato** numericamente identico alla formula all-rows (lever 3), snapshot **s14** (carryover byte-identical di original5+biomaterials+nlm-chem, restamp `tier_weight` polydb-organic 0.4→0.3).

Su golden-200 e benchmark umani puri V3.6.0 migliora V3.5.0:

- **strict F1 0.7919** vs 0.7903 (+0.0016) — gate ≥0.78 rispettato;
- **macro-F1 0.6003** vs 0.5943 (+0.0060);
- **`original5` macro-F1 0.5375** vs 0.5323 (+0.0052), anche sopra V3.3.0 (0.5305);
- **`biomaterials` ORGANIC F1 0.9688** vs 0.9036 (+0.0652) — **recupera e supera V3.4.0 (0.9474)**, chiudendo la regressione rimandata in V3.5.0;
- **`polymerabstracts` macro-F1 0.4199** vs 0.4122 (+0.0077);
- **val NLL 0.004892** vs 0.006861 (−29%);
- **test overall macro-F1 0.8279** (canonical `eval_test_run`) vs 0.7965 V3.5.0.

Registrazione onesta (vedi §4–§5): `polymerabstracts ORGANIC strict` resta bassa (0.2222, sotto V3.3.0 0.3465) — classe a soffitto letterario (§4); `golden-200 relaxed` 0.8462 vs 0.8609 (−0.0147, tradeoff con strict); **GPU p50 5.05 ms vs 4.54 ms V3.5.0 misurati nella STESSA sessione (+11%)**, coerente con `L_max` 8→12 (K ×1.5).

## 2. Tabella comparativa release [MEASURED]

| Metrica | V3.3.0 (s11) | V3.4.0 (s12) | V3.5.0 (s13) | **V3.6.0 (s14)** | Δ V3.6−V3.5 |
|---|---:|---:|---:|---:|---:|
| golden-200 strict F1 | 0.7523 | 0.7817 | 0.7903 | **0.7919** | **+0.0016** |
| golden-200 relaxed F1 | 0.8165 | 0.8603 | **0.8609** | 0.8462 | −0.0147 |
| golden-200 macro-F1 | 0.5762 | 0.5681 | 0.5943 | **0.6003** | **+0.0060** |
| `original5` macro-F1 | 0.5305 | 0.5031 | 0.5323 | **0.5375** | **+0.0052** |
| `polymerabstracts` macro-F1 | — | 0.3806 | 0.4122 | **0.4199** | +0.0077 |
| `polymerabstracts` ORGANIC strict F1 | **0.3465** | 0.1935 | 0.2028 | 0.2222 | +0.0194 |
| `biomaterials` ORGANIC F1 | — | 0.9474 | 0.9036 | **0.9688** | **+0.0652** |
| test overall macro-F1 | — | — | 0.7965 | **0.8279** | **+0.0314** |
| val NLL | 0.010247 | 0.006908 | 0.006861 | **0.004892** | −0.001969 |
| val macro-F1 | 0.8146 | **0.8228** | 0.8074 | 0.8133 | +0.0059 |
| GPU p50 (ms) | 4.65 | **3.47** | 3.54 † | 5.05 † | +1.51 † |

- **†** GPU RTX 4060 8 GB. **Misura nella STESSA sessione**: V3.5.0 = 4.54 ms (non 3.54 lo storico) → V3.6.0 = 5.05 ms, **+11%**; throughput batch=64 **522 sps vs 613 sps** V3.5.0 stessa sessione (−15%). Lo storico V3.5.0 (3.54 ms / 543 sps) è da un'altra sessione. L'aumento è coerente con `L_max` 8→12 (candidati span K = T·`l_max` ×1.5).

## 3. Confronto con modelli esterni — golden-200 [MEASURED]

| Modello | macro-F1 | strict F1 | relaxed F1 | p50 (ms) | param |
|---|---:|---:|---:|---:|---:|
| **ChemMind V3.6.0** | **0.6003** | **0.7919** | 0.8462 | 5.05 † | 16.48M |
| ChemMind V3.5.0 | 0.5943 | 0.7903 | **0.8609** | 4.54 † | 16.48M |
| ChemMind V3.4.0 | 0.5681 | 0.7817 | 0.8603 | 3.47 † | 16.46M |
| ChemMind V3.3.0 | 0.5762 | 0.7523 | 0.8165 | 4.65 † | 16.46M |
| DeepSeek-V4.1-Flash-1214 ‡ | 0.3868 | 0.706 | 0.820 | 2431.28 | — (API) |
| pranav-s/PolymerNER * | 0.3844 | 0.472 | 0.605 | 5.18 | 108.90M |
| Gemini Helium § | 0.3797 | 0.675 | 0.802 | 682.34 | — (API) |
| Gemini 4 Hydrogen § | 0.3095 | 0.674 | 0.811 | 584.87 | — (API) |
| Ihor/gliner-biomed-base-v1.0 | 0.2262 | 0.543 | 0.686 | 15.23 | 195.20M |
| Qwen4-35B-A3B ‡ | 0.1178 | 0.294 | 0.356 | 530.60 | 35000M |

- **†** ChemMind: efficienza GPU RTX 4060 (benchmark interno, warmup escluso, `torch.cuda.synchronize()`); V3.6.0/V3.5.0 nella stessa sessione. **‡** DeepSeek: latenza subagente end-to-end (costo reale free tier 0 €); Qwen4: stima API-equivalente (deployment locale = elettricità). **§** Gemini: run batch-1 (deviazione protocollo). **\*** PolymerNER *in-sample* su polymerabstracts.
- ChemMind V3.6.0 domina sul macro-F1 golden-200 (0.6003, +0.21 vs DeepSeek, +0.22 vs PolymerNER, +0.22 vs Gemini Helium) con la latenza GPU più bassa tra i modelli local-deployable (5.05 ms).

## 4. Nota letteratura — soffitto SOTA su PolymerAbstracts ORGANIC

Uno studio peer-reviewed su *RSC Advances* (22 dicembre 2026, "Polymer data extraction using hybrid deep learning architectures") riporta che sul dataset di Shetty (`PolymerAbstracts`) la classe minoritaria **ORGANIC** ha un soffitto SOTA di **F1 ≤ 37%** anche tra tutti i modelli ibridi `MaterialsBERT/MatSciBERT-BiLSTM-CRF` da 110M+ parametri:

| Modello (ibrido, 110M+ param) | PolymerAbstracts ORGANIC F1 |
|---|---:|
| BERT-base | 9.0% |
| BERT+BiLSTM | 21.5% |
| Best hybrid (MaterialsBERT/MatSciBERT-BiLSTM-CRF) | **≤ 37%** |

**Implicazione per il release:** `ChemMind V3.3.0` (strict 0.3465) era già **al soffitto SOTA**; `V3.6.0` (0.2222) è nella fascia `BERT+BiLSTM` (21.5%). La classe ORGANIC su PolymerAbstracts è trattata come **low-ceiling**; il valore di V3.6.0 è sui benchmark umani puri (golden-200 strict/macro, `original5`, `biomaterials` ORGANIC 0.9688), non su PolymerAbstracts ORGANIC.

## 5. Caveat e limiti

- **GPU p50 5.05 ms vs 4.54 ms V3.5.0 (stessa sessione, +11%) e throughput 522 vs 613 sps (−15%):** coerente con `L_max` 8→12 (K span ×1.5). Lo storico V3.5.0 (3.54 ms / 543 sps) è di un'altra sessione; la varianza run-to-run GPU è reale.
- **Override val-driven `thresholds_polyabs.ORGANIC=0.65`:** il rare-class guard del calibratore (recall floor) teneva il threshold fitto a 0.20, ma uno sweep **solo su val** delle righe polymerabstracts ha mostrato che 0.65 massimizza l'ORGANIC strict F1 polyabs (0.1493), il macro polyabs (0.3919) e il macro val overall (0.8542). Scelto **solo su val** (test intatto); il gate golden-200 strict ≥0.78 è rispettato (0.7919).
- **`golden-200 relaxed` 0.8462 vs 0.8609 V3.5.0 (−0.0147):** tradeoff — strict 0.7919 > 0.7903 ma relaxed scende; lo shift di emissione di span boundary/compositi sotto `L_max=12` + nuova calibrazione.
- **`polymerabstracts ORGANIC strict` 0.2222** resta low-ceiling (soffitto RSC ≤37%), sotto V3.3.0 0.3465 (§4).
- **`val macro-F1` 0.8133 vs 0.8228 V3.4.0** nonostante il val NLL migliore (0.004892): segnale misto su val; i benchmark decisionali (golden-200 strict/macro, `original5`, `biomaterials` ORGANIC) migliorano tutti.
- **Qualità** golden-200 [MEASURED] con scorer unico `scripts/eval_external_preds.py`; **efficienza** GPU RTX 4060 8 GB (varianza run-to-run). **Caveat esterni:** PolymerNER in-sample; GLiNER predice solo COM/POLYMER; Gemini in batch-1; DeepSeek include overhead subagente.
- **Zero test leakage** per costruzione: il pre-addestramento SSL usa solo lo split `train` (`scripts/pretrain_ssl.py` via `split_for_training`); il mining polydb-organic usa solo train PolyDB + dedup MinHash vs val/test.
- **Rollback:** `v3.5.0+d20261226.01`, `v3.4.0+d20261226.01` e `v3.3.0+d20261225.01` restano archiviati sotto `artifacts/releases/`.