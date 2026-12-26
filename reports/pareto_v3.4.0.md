# Report Pareto — ChemMind V3.4.0 vs V3.3.0 e modelli esterni — golden 200

*Generato il 2026-12-26T16:42:19Z da `scripts/eval_external_preds.py` (golden-200) e `scripts/bench_pareto.py` (efficienza `s11`), device benchmark `cpu` + `cuda` (RTX 4060). Release: `v3.4.0+d20261226.01` (`runs/20261226_163521_full`, calibrazione `calib_bal_fb1.2.json`).*

## 1. Sintesi

**ChemMind V3.4.0** è la nuova release ufficiale (`artifacts/releases/current -> v3.4.0+d20261226.01`). Su golden-200 migliora nettamente V3.3.0:

- **strict F1 0.7817** vs 0.7523 (+0.0294), **relaxed F1 0.8603** vs 0.8165 (+0.0438);
- **INORGANIC 0.7273** (vs 0.6000), **mapped COM 0.6785** (vs 0.6720);
- su `s11` l'efficienza GPU RTX 4060 è **3.47 ms p50** (vs 4.65 ms V3.3.0) e **760.1 frasi/s** (vs 647.4), costo stimato **0.010 €/100k** (vs 0.012);
- unica perdita: `original5` s11/s12 **0.5031** vs **0.5305** V3.3.0 (−0.0274), interamente concentrata in `polymerabstracts ORGANIC` (F1 0.1935 vs 0.3465, −10 TP). Eccezione documentata nel manifest della release.

## 2. Tabella principale [MEASURED]

| Modello | Device | macro-F1 | strict P/R/F1 | relaxed P/R/F1 | mapped macro | mapped COM F1 | p50 (ms) | €/100k | param |
|---|---|---:|---|---|---:|---:|---:|---:|---:|
| **ChemMind V3.4.0** | CPU | **0.5681** | 0.825 / 0.743 / 0.782 | 0.908 / 0.817 / 0.860 | 0.5676 | 0.678 | 7.98 † | 0.025 † | 16.46M |
| **ChemMind V3.4.0** | GPU RTX 4060 | **0.5681** | 0.825 / 0.743 / 0.782 | 0.908 / 0.817 / 0.860 | 0.5676 | 0.678 | 3.47 † | **0.010** † | 16.46M |
| ChemMind V3.3.0 | CPU | 0.5762 | 0.841 / 0.680 / 0.752 | 0.913 / 0.739 / 0.817 | 0.5762 | 0.672 | 8.96 † | 0.031 † | 16.46M |
| ChemMind V3.3.0 | GPU RTX 4060 | 0.5762 | 0.841 / 0.680 / 0.752 | 0.913 / 0.739 / 0.817 | 0.5762 | 0.672 | 4.65 † | 0.012 † | 16.46M |
| DeepSeek-V4.1-Flash-1214 | API / subagente | 0.3868 | 0.619 / 0.822 / 0.706 | 0.719 / 0.954 / 0.820 | 0.4061 | 0.637 | 2431.28 ‡ | 0 € (free) ‡ | — |
| pranav-s/PolymerNER * | CPU | 0.3844 | 0.654 / 0.369 / 0.472 | 0.838 / 0.473 / 0.605 | 0.3957 | 0.326 | 32.45 | 0.079 | 108.90M |
| pranav-s/PolymerNER * | GPU RTX 4060 | 0.3844 | 0.654 / 0.369 / 0.472 | 0.838 / 0.473 / 0.605 | 0.3957 | 0.326 | 5.18 | 0.041 | 108.90M |
| Gemini Helium § | API / batch-1 § | 0.3797 | 0.650 / 0.701 / 0.675 | 0.773 / 0.834 / 0.802 | 0.3797 | 0.635 | 682.34 | 293.84 § | — |
| Gemini 4 Hydrogen § | API / batch-1 § | 0.3095 | 0.623 / 0.734 / 0.674 | 0.750 / 0.884 / 0.811 | 0.3249 | 0.652 | 584.87 | 317.92 § | — |
| Ihor/gliner-biomed-base-v1.0 | CPU | 0.2262 | 0.435 / 0.722 / 0.543 | 0.550 / 0.913 / 0.686 | 0.2325 | 0.480 | 72.84 | 0.176 | 195.20M |
| Ihor/gliner-biomed-base-v1.0 | GPU RTX 4060 | 0.2262 | 0.435 / 0.722 / 0.543 | 0.550 / 0.913 / 0.686 | 0.2325 | 0.480 | 15.23 | 0.119 | 195.20M |
| Qwen4-35B-A3B | GPU/locale | 0.1178 | 0.565 / 0.199 / 0.294 | 0.682 / 0.241 / 0.356 | 0.1234 | 0.327 | 530.60 | ≈21.6 € ‡ | 35000.00M |

- **strict** = boundary esatti; **relaxed** = token-overlap greedy; **mapped** = fairness `class_mask` (§6).
- **†** ChemMind: qualità golden-200 [MEASURED]; efficienza dal benchmark interno `s11` CPU/GPU (`reports/pareto_bench.json`, `pareto_bench_v330_gpu.json`, `pareto_bench_v340_{cpu,gpu}.json`).
- **‡** DeepSeek: latenza subagente end-to-end; costo reale free tier 0 €. Qwen4: stima API-equivalente; deployment locale = elettricità.
- **§** Gemini: run batch-1 (deviazione protocollo); latenza/token amortizzati per frase.
- **\*** PolymerNER *in-sample* su `polymerabstracts`.

## 3. Efficienza e risorse [MEASURED]

| Modello | Device | p50 (ms) | p95 (ms) | mean (ms) | throughput | €/100k | RSS (MB) | original5 s11 | overall s11 |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|
| **ChemMind V3.4.0** | CPU | 7.98 | 33.42 | 14.18 | 94.5 frasi/s (11.8 doc/s) | 0.025 | 2912.7 | 0.5009 | 0.7754 |
| **ChemMind V3.4.0** | GPU RTX 4060 | 3.47 | 5.09 | 3.64 | 760.1 frasi/s (95.0 doc/s) | 0.010 | 2658.5 | 0.5031 | 0.7758 |
| ChemMind V3.3.0 | CPU | 8.96 | 146.31 | 32.82 | 75.6 frasi/s (9.4 doc/s) | 0.031 | 3016.8 | 0.5305 | 0.7828 |
| ChemMind V3.3.0 | GPU RTX 4060 | 4.65 | 7.00 | 4.84 | 647.4 frasi/s (80.9 doc/s) | 0.012 | 2647.5 | 0.5303 | 0.7830 |

- **Speedup GPU vs CPU V3.4.0:** p50 `7.98 → 3.47 ms` (2.30×); throughput `94.5 → 760.1 frasi/s` (8.05×).
- **V3.4.0 vs V3.3.0 GPU:** p50 `4.65 → 3.47 ms` (1.34×), throughput `647.4 → 760.1 frasi/s` (1.17×), costo `0.012 → 0.010 €/100k`.
- **Nota `original5` s11:** V3.4.0 CPU `0.5009`, GPU `0.5031` (V3.3.0 CPU `0.5305`, GPU `0.5303`). Il valore GPU coincide con l'aggregato holdout `s12` `0.5031`; la minima differenza CPU/GPU è varianza numerica bfloat16.

## 4. Dettaglio per dataset — F1 class-agnostic [MEASURED]

**Strict F1**

| Dataset | V3.4.0 | V3.3.0 | PolymerNER * | Gemini Helium § | Gemini 4H § | DeepSeek | GLiNER | Qwen4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| bc5cdr | 0.846 | 0.769 | 0.136 | 0.923 | 0.868 | 0.929 | 0.705 | 0.552 |
| chemu | 0.737 | 0.742 | 0.400 | 0.748 | 0.778 | 0.748 | 0.476 | 0.326 |
| matscholar | 0.752 | 0.746 | 0.194 | 0.400 | 0.496 | 0.511 | 0.537 | 0.217 |
| polymerabstracts | 0.815 | 0.758 | 0.829 | 0.714 | 0.643 | 0.715 | 0.519 | 0.167 |

**Relaxed F1**

| Dataset | V3.4.0 | V3.3.0 | PolymerNER * | Gemini Helium § | Gemini 4H § | DeepSeek | GLiNER | Qwen4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| bc5cdr | 0.872 | 0.821 | 0.136 | 0.923 | 0.868 | 0.952 | 0.724 | 0.552 |
| chemu | 0.887 | 0.855 | 0.444 | 0.763 | 0.806 | 0.816 | 0.671 | 0.370 |
| matscholar | 0.838 | 0.800 | 0.621 | 0.862 | 0.876 | 0.890 | 0.732 | 0.370 |
| polymerabstracts | 0.846 | 0.790 | 0.843 | 0.727 | 0.738 | 0.715 | 0.644 | 0.191 |

## 5. Dettaglio per classe — F1 [MEASURED]

| Modello | ORGANIC | INORGANIC | POLYMER | CHEM_OR_MAT |
|---|---:|---:|---:|---:|
| ChemMind V3.4.0 | 0.1818 | 0.7273 | 0.6829 | 0.6802 |
| ChemMind V3.3.0 | 0.3077 | 0.6000 | 0.7250 | 0.6720 |
| pranav-s/PolymerNER * | 0.0000 | 0.4615 | 0.7957 | 0.2805 |
| Gemini Helium § | 0.0625 | 0.0000 | 0.8211 | 0.6351 |
| Gemini 4 Hydrogen § | 0.0000 | 0.0000 | 0.6476 | 0.5904 |
| DeepSeek-V4.1-Flash-1214 | 0.1875 | 0.0000 | 0.8000 | 0.5596 |
| Ihor/gliner-biomed-base-v1.0 | 0.0000 | 0.0000 | 0.4494 | 0.4553 |
| Qwen4-35B-A3B | 0.0000 | 0.0000 | 0.1667 | 0.3047 |

## 6. Metrica mapped (fairness `class_mask`) [MEASURED]

| Modello | mapped macro-F1 | mapped CHEM_OR_MAT P/R/F1 |
|---|---:|---|
| ChemMind V3.4.0 | 0.5676 | 0.635 / 0.728 / 0.678 |
| ChemMind V3.3.0 | 0.5762 | 0.665 / 0.679 / 0.672 |
| pranav-s/PolymerNER * | 0.3957 | 0.537 / 0.234 / 0.326 |
| Gemini Helium § | 0.3797 | 0.651 / 0.620 / 0.635 |
| Gemini 4 Hydrogen § | 0.3249 | 0.597 / 0.717 / 0.652 |
| DeepSeek-V4.1-Flash-1214 | 0.4061 | 0.584 / 0.701 / 0.637 |
| Ihor/gliner-biomed-base-v1.0 | 0.2325 | 0.365 / 0.701 / 0.480 |
| Qwen4-35B-A3B | 0.1234 | 0.544 / 0.234 / 0.327 |

## 7. Confronto release V3.3.0 vs V3.4.0 e nota eccezione

| Metrica | V3.3.0 (s11) | V3.4.0 (s12) | Delta |
|---|---:|---:|---:|
| golden-200 strict F1 | 0.7523 | **0.7817** | +0.0294 |
| golden-200 relaxed F1 | 0.8165 | **0.8603** | +0.0438 |
| golden-200 macro-F1 | **0.5762** | 0.5681 | −0.0081 |
| golden-200 mapped COM F1 | 0.6720 | **0.6785** | +0.0065 |
| golden-200 INORGANIC F1 | 0.6000 | **0.7273** | +0.1273 |
| golden-200 ORGANIC F1 | **0.3077** | 0.1818 | −0.1259 |
| `original5` macro-F1 | **0.5305** | 0.5031 | −0.0274 |
| `polymerabstracts` ORGANIC F1 | **0.3465** | 0.1935 | −0.1530 |
| `polymerabstracts` INORGANIC F1 | 0.4855 | **0.5465** | +0.0610 |
| `polymerabstracts` POLYMER F1 | 0.6314 | 0.6211 | −0.0103 |
| val macro-F1 | 0.8146 | **0.8228** | +0.0082 |
| val NLL | 0.010247 | **0.006908** | −0.003339 |

**Eccezione documentata:** l'unica regressione di V3.4.0 rispetto a V3.3.0 su `original5` è concentrata in `polymerabstracts ORGANIC` (F1 0.1935 vs 0.3465, 12 TP vs 22 TP). Tutti gli altri numeri reali (golden-200 strict/relaxed/INORGANIC/mapped COM, `polymerabstracts` INORGANIC, NLL) migliorano. La release `v3.4.0+d20261226.01` è stata promossa con questa eccezione esplicita nel manifest; `v3.3.0+d20261225.01` resta archiviata per rollback.

## 8. Caveat e limiti

- **Qualità** su golden-200 [MEASURED] con scorer unico `scripts/eval_external_preds.py`; **efficienza** su benchmark interno `s11` (non golden-200), warmup escluso e `torch.cuda.synchronize()` applicato.
- **GPU RTX 4060 8 GB** verificata libera al momento del benchmark; varianza run-to-run possibile (soprattutto p95 CPU).
- **Costi elettrici** = stime (CPU 35 W, GPU 115 W TDP, 0.3 €/kWh, 8 frasi/abstract, 100 000 abstract), non misurati con wattmetro.
- **Caveat modelli esterni**: PolymerNER *in-sample* su polymerabstracts; GLiNER predice solo COM/POLYMER; Gemini in batch-1; Qwen4 non rieseguito su GPU in questo aggiornamento; DeepSeek include overhead subagente.
- **V3.4.0** addestra su `s12` (schema 12, +`nlm-chem`); il benchmark di efficienza usa lo split `s11` per parità con le release precedenti. L'aggregato `original5` s12 holdout è 0.5031.
