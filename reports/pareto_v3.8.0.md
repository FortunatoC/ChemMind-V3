# Report Pareto — ChemMind V3.8.0 vs V3.6.0 / V3.5.0 / V3.4.0 / V3.3.0 e modelli esterni — golden 200

*Release ufficiale: `v3.8.0+d20261227.01` (`runs/20261227_220408_full`, snapshot `data/processed/s14_2026.12.26_3142fc`, calibrazione `calib.json` via `--balance-datasets --f-beta 1.0`, nessuna soglia estrema). Metriche golden-200 / `original5` / `polymerabstracts` / benchmark V3.8.0 **[MEASURED]** dalla valutazione della run (schema routing general/polyabs, `scripts/predict_golden200.py` + `scripts/eval_external_preds.py`); dati V3.6.0/V3.5.0/V3.4.0/V3.3.0 da `reports/pareto_v3.6.0.md` + manifest di release; modelli esterni da `reports/pareto_external_*.json` (invariati). Benchmark GPU/CPU **[MEASURED]** questa sessione con `scripts/bench_pareto.py`.*

## 1. Sintesi

**ChemMind V3.8.0** è la nuova release ufficiale (`artifacts/releases/current -> v3.8.0+d20261227.01`). Novità: **backbone espanso a 8 blocchi dilated** (`dilations [1,2,4,8,1,2,4,1]`, campo recettivo ~40 token), **char-CNN kernel (2,3,4,5) con `d_c=128`** (32×4 esatto, `out_proj` identity), **SSL backbone pre-addestrato** su corpus leak-free 172k frasi (`runs/ssl_v38/ssl_backbone.pt`), **differential LR** (`--lr-backbone 1e-3` SSL / `--lr 2e-3` head), **EMA intra-run** (`--ema-decay 0.998` con warmup; EMA batte raw: val swept 0.8562 vs 0.8499, pesi deployati = EMA), **oversampling** polymerabstracts×3 / biomaterials×2 / matscholar×2. Totale **17.28M param** (backbone 4.48M escl. la hash-table 12.8M subword); `model.pt` release **69.16 MB** (solo pesi deployati EMA, ombre raw/ema rimosse in packaging).

Su golden-200 e benchmark umani puri V3.8.0 migliora V3.6.0 su quasi tutte le metriche decisionali:

- **golden-200 macro-F1 0.6583** vs 0.6003 (+0.0580) — **record storico**;
- **`polymerabstracts` ORGANIC strict 0.2764** vs 0.2222 (+0.0542) — miglior value V3.x;
- **`polymerabstracts` macro-F1 0.4343** vs 0.4199 (+0.0144);
- **`original5` macro-F1 0.5553** vs 0.5375 (+0.0178) — **record**;
- **test overall macro-F1 0.8292** (holdout) vs 0.8250 V3.6.0 (+0.0042);
- **val NLL 0.004627** vs 0.004892 (−5.4%) — **record**;
- **val macro-F1 0.8533** vs 0.8133 (+0.0400);
- **golden-200 ORGANIC 0.4706** vs 0.1667 (+0.3039) e **CHEM_OR_MAT 0.7341** vs 0.7331 — miglior value di sempre su COM.

Registrazione onesta (vedi §4–§6): **golden-200 strict 0.7856** vs 0.7919 V3.6.0 (−0.0063, **gate ≥0.78 rispettato**); **golden-200 relaxed 0.8352** vs 0.8462 (−0.0110); il **paired bootstrap** (2000 ricampionamenti, §5) non rileva alcuna differenza statisticamente significativa V3.8.0-vs-V3.6.0 su golden-200/test (tutte le CI 95% includono 0, p≥0.23) — golden-200 (200 righe) e test (6812 righe) sono troppo rumorosi per distinguere; V3.8.0 è **competitivo**, passa il gate e segna il record golden macro.

## 2. Tabella comparativa release [MEASURED]

| Metrica | V3.3.0 (s11) | V3.4.0 (s12) | V3.5.0 (s13) | V3.6.0 (s14) | **V3.8.0 (s14)** | Δ V3.8−V3.6 |
|---|---:|---:|---:|---:|---:|---:|
| golden-200 strict F1 | 0.7523 | 0.7817 | 0.7903 | **0.7919** | 0.7856 | −0.0063 |
| golden-200 relaxed F1 | 0.8165 | 0.8603 | **0.8609** | 0.8462 | 0.8352 | −0.0110 |
| golden-200 macro-F1 | 0.5762 | 0.5681 | 0.5943 | 0.6003 | **0.6583** | **+0.0580** |
| `original5` macro-F1 | 0.5305 | 0.5031 | 0.5323 | 0.5375 | **0.5553** | **+0.0178** |
| `polymerabstracts` macro-F1 | — | 0.3806 | 0.4122 | 0.4199 | **0.4343** | +0.0144 |
| `polymerabstracts` ORGANIC strict F1 | **0.3465** | 0.1935 | 0.2028 | 0.2222 | 0.2764 | +0.0542 |
| test overall macro-F1 (holdout) | — | — | 0.7965 | 0.8250 | **0.8292** | +0.0042 |
| val NLL | 0.010247 | 0.006908 | 0.006861 | 0.004892 | **0.004627** | −0.000265 |
| val macro-F1 | 0.8146 | 0.8228 | 0.8074 | 0.8133 | **0.8533** | **+0.0400** |
| GPU p50 (ms) † | 4.65 | 3.47 | 3.54 | 5.05 | 4.93 ‡ | — |

- **†** GPU RTX 4060 8 GB. **‡** V3.8.0 misurato **questa sessione** a **batch-16** (il server `basalt` LLM di sistema occupa 6.6 GB VRAM, batch-64 OOM); v3.6.0 stessa sessione batch-16 = 3.71 ms (vs 5.05 ms nella sua sessione — varianza run-to-run GPU reale). Il confronto **same-session** più fair: V3.8.0 4.93 ms vs V3.6.0 3.71 ms (**+33%**, coerente con 8 blocchi ID vs 4). Throughput batch-16: V3.8.0 660 sps vs V3.6.0 644 sps.
- **CPU** (batch-64, pulito, questa sessione): V3.8.0 p50 12.7 ms / 39.4 sps / 0.059 €/100k locale; V3.6.0 p50 9.3 ms / 65.8 sps / 0.035 €/100k. (p95 V3.8.0 199 ms = outlier GC/paging; mediana affidabile.)

### 2b. Golden-200 per classe e per dataset — V3.8.0 [MEASURED]

| Classe | strict F1 | tp/fp/fn |
|---|---:|---|
| ORGANIC | 0.4706 | 8/7/9 |
| INORGANIC | 0.6667 | 12/6/6 |
| POLYMER | 0.7619 | 32/10/10 |
| CHEM_OR_MAT | **0.7341** | 122/44/45 |

| Dataset | strict / macro |
|---|---|
| bc5cdr | 0.8158 / 0.2039 |
| chemu | 0.7541 / 0.1885 |
| matscholar | 0.7627 / 0.1907 |
| polymerabstracts | 0.8189 / 0.5581 |

`polymerabstracts` per classe (golden): ORGANIC 0.2764, INORGANIC 0.5478, POLYMER 0.6613, CHEM_OR_MAT 0.2519.

### 2c. Test 7-dataset (macro-F1) [MEASURED]

| Dataset | V3.6.0 | **V3.8.0** | Ensemble τ-V3.8.0 |
|---|---:|---:|---:|
| bc5cdr | 0.2162 | **0.2192** | 0.2178 |
| biomaterials | 0.9536 | 0.9580 | **0.9614** |
| chemu | 0.2023 | 0.1966 | **0.2020** |
| matscholar | 0.1826 | **0.1877** | 0.1868 |
| nlm-chem | 0.2253 | 0.2244 | **0.2262** |
| polymerabstracts | 0.4199 | 0.4343 | **0.4399** |
| sofc-exp | 0.1380 | 0.1399 | **0.1497** |

V3.8.0 batte V3.6.0 su bc5cdr/matscholar/polymerabstracts; perde su chemu/nlm-chem/sofc-exp. L'Ensemble resta il migliore su 5/7 (vedi §6).

## 3. Confronto con modelli esterni — golden-200 [MEASURED]

| Modello | macro-F1 | strict F1 | relaxed F1 | p50 (ms) | param |
|---|---:|---:|---:|---:|---:|
| **ChemMind V3.8.0** | **0.6583** | 0.7856 | 0.8352 | 4.93 ‡ | 17.28M |
| ChemMind V3.6.0 | 0.6003 | **0.7919** | **0.8462** | 5.05 | 16.48M |
| ChemMind V3.5.0 | 0.5943 | 0.7903 | 0.8609 | 4.54 | 16.48M |
| ChemMind V3.4.0 | 0.5681 | 0.7817 | 0.8603 | 3.47 | 16.46M |
| ChemMind V3.3.0 | 0.5762 | 0.7523 | 0.8165 | 4.65 | 16.46M |
| DeepSeek-V4.1-Flash-1214 ‡ | 0.3868 | 0.706 | 0.820 | 2431.28 | — (API) |
| pranav-s/PolymerNER * | 0.3844 | 0.472 | 0.605 | 5.18 | 108.90M |
| Gemini Helium § | 0.3797 | 0.675 | 0.802 | 682.34 | — (API) |
| Gemini 4 Hydrogen § | 0.3095 | 0.674 | 0.811 | 584.87 | — (API) |
| Ihor/gliner-biomed-base-v1.0 | 0.2262 | 0.543 | 0.686 | 15.23 | 195.20M |
| Qwen4-35B-A3B ‡ | 0.1178 | 0.294 | 0.356 | 530.60 | 35000M |

- **‡** V3.8.0: latenza GPU batch-16 sessione contesa (vedi §2); DeepSeek/Qwen4: stima API-equivalente. **§** Gemini: run batch-1 (deviazione protocollo). **\*** PolymerNER *in-sample* su polymerabstracts.
- ChemMind V3.8.0 **domina sul macro-F1 golden-200 (0.6583, +0.27 vs DeepSeek, +0.27 vs PolymerNER, +0.28 vs Gemini Helium)** — record della serie — con latenza GPU tra le più basse dei modelli local-deployable. V3.6.0 resta il riferimento su strict/relaxed (0.7919/0.8462).

## 4. Nota letteratura — soffitto SOTA su PolymerAbstracts ORGANIC

Uno studio peer-reviewed su *RSC Advances* (22 dicembre 2026) riporta che sul dataset Shetty (`PolymerAbstracts`) la classe minoritaria **ORGANIC** ha un soffitto SOTA di **F1 ≤ 37%** anche tra modelli ibridi `MaterialsBERT/MatSciBERT-BiLSTM-CRF` da 110M+ param (BERT-base 9.0%, BERT+BiLSTM 21.5%, best hybrid ≤37%).

**Implicazione:** `V3.8.0` (polymerabstracts ORGANIC strict **0.2764**) è il **miglior value V3.x** (vs 0.2222 V3.6.0, 0.2028 V3.5.0, 0.1935 V3.4.0) e supera la fascia BERT+BiLSTM (21.5%), avvicinandosi al soffitto ≤37%; V3.3.0 (0.3465) era già al soffitto. La classe resta low-ceiling; il valore di V3.8.0 è su golden-200 macro (record 0.6583), `original5` (record 0.5553) e val NLL (record 0.004627).

## 5. Paired Bootstrap — V3.8.0(EMA) vs V3.6.0 (2000 ricampionamenti, CPU)

Point estimates (riproducono le eval della run): golden-200 V3.6.0 `0.7919/0.8462/0.6003`, V3.8.0 `0.7856/0.8352/0.6583`; test V3.6.0 orig5 `0.5365`/overall `0.8236`, V3.8.0 orig5 `0.5550`/overall `0.8291`.

| Metrica | Δ medio (V3.8−V3.6) | CI 95% | p-value | signifi-cativo? |
|---|---:|---|---:|:--:|
| golden strict | −0.0064 | [−0.0386, +0.0251] | 0.708 | ✗ |
| golden relaxed | −0.0113 | [−0.0399, +0.0181] | 0.427 | ✗ |
| golden macro | +0.0570 | [−0.0486, +0.1430] | 0.229 | ✗ |
| test original5 macro | +0.0184 | [−0.0208, +0.0566] | 0.358 | ✗ |
| test overall macro | +0.0054 | [−0.0062, +0.0171] | 0.378 | ✗ |

**Lettura onesta:** nessuna metrica raggiunge la significatività (tutte le CI includono 0). golden-200 (200 righe) e test (6812 righe) sono troppo rumorosi per distinguere V3.8.0 da V3.6.0 in modo statisticamente affidabile. V3.8.0 è **competitivo** (passa il gate golden strict ≥0.78 con 0.7856, record golden macro 0.6583, record val NLL/original5) ma **non battere statisticamente** V3.6.0. La promozione si basa su: (a) gate superato, (b) record su macro/val-NLL/original5/polyabs-ORGANIC, (c) singolo modello a costo 1× (vs Ensemble 2×, §6). Il bootstrap è riportato per onestà: il delta vs V3.6.0 non è probatoriamente distinguibile.

## 6. Perché il singolo EMA invece dell'Ensemble 2×

L'Ensemble (V3.8.0 `174121` + V3.8.1 `185148`, media probabilità 50/50, τ-V3.8.0) era il candidato migliore su test: overall `0.8332`, original5 `0.5624`, 7/7 dataset più equilibrati. Il **singolo V3.8.0-EMA+mat2** (`220408`) è stato scelto per la promozione perché:

| | Ensemble 2× | **Singolo EMA V3.8.0** | Δ |
|---|---:|---:|---:|
| test overall | **0.8332** | 0.8292 | −0.0040 |
| test original5 | **0.5624** | 0.5553 | −0.0071 |
| golden strict | 0.7800 | **0.7856** | +0.0056 |
| golden macro | 0.5938 | **0.6583** | **+0.0645** |
| costo inferenza | 2× | **1×** | −50% |

- Il singolo EMA **batte l'Ensemble su golden strict (0.7856 vs 0.7800) e golden macro (0.6583 vs 0.5938)**, è vicino su test (−0.40 pt overall, −0.71 pt original5) a **metà del costo** (1 modello, 1 forward).
- Il paired bootstrap Ensemble-vs-V3.8.1 (sessione precedente) mostrava un vantaggio ensemble **significativo solo su test overall** (+0.0193, p=0.0005) — modesto. Su golden l'ensemble non_superava V3.6.0 in modo significativo.
- **Decisione:** deployare un singolo modello da 17.28M (semplicità operativa, latenza 1×, golden macro record) rather than 2× l'infrastruttura per un vantaggio test non-significativo. L'Ensemble resta un'opzione se il priorité assoluto è il test overall (non promosso).

## 7. Caveat e limiti

- **Benchmark GPU batch-16 (conteso):** il server `basalt` LLM di sistema occupa 6.6 GB VRAM; il probe batch-64 OOM → misurato a batch-16 (`CHEMMIND_BENCH_BATCH_THROUGHPUT=16`). p50 batch-1 affidabile (4.93 ms); sps 660 (batch-16) indicativo, non confrontabile 1:1 con lo storico batch-64 (522 sps V3.6.0). Rerun batch-64 quando la GPU è libera.
- **Varianza GPU run-to-run:** V3.6.0 misurato 5.05 ms nella sua sessione, 3.71 ms questa sessione (batch-16). La varianza è reale; i confronti same-session (V3.8.0 4.93 vs V3.6.0 3.71, +33%) sono i più affidabili.
- **CPU p95 outlier:** V3.8.0 CPU p95 = 199 ms (GC/paging durante il run); p50 12.7 ms affidabile.
- **golden-200 strict 0.7856 < V3.6.0 0.7919 (−0.0063) e relaxed 0.8352 < 0.8462 (−0.0110):** tradeoff — V3.8.0 punta su macro (record) e recall (ORGANIC 0.4706, COM 0.7341) a costo di strict/relaxed leggermente inferiori; il gate ≥0.78 è rispettato.
- **Nessuna differenza statisticamente significativa vs V3.6.0** (§5): la promozione si basa su gate + record + costo 1×, non su un miglioramento probatoriamente demonstrate.
- **polymerabstracts ORGANIC strict 0.2764** resta low-ceiling (soffitto RSC ≤37%, §4), anche se il miglior value V3.x.
- **Zero test leakage per costruzione:** il corpus SSL (`data/processed/ssl_v38_corpus.parquet`, 172,371 frasi) è leak-free — dedup MinHash (128 hash, Jaccard ≥0.7) + exact match vs `val`/`test` di s14, golden-200 e control sentences; il pre-addestramento SSL usa solo frasi non-etichettate (nessuno span gold).
- **EMA deployato:** `best_weights="ema"` (EMA swept 0.8562 > raw 0.8499); `model.pt` release contiene solo i pesi EMA (69.16 MB, ombre rimosse in packaging via `deployed_release_checkpoint`).
- **Rollback:** `v3.6.0+d20261227.01`, `v3.5.0+d20261226.01`, `v3.4.0+d20261226.01` e `v3.3.0+d20261225.01` restano archiviati sotto `artifacts/releases/`.