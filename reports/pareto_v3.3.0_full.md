# Report Pareto — ChemMind V3.3.0 vs modelli esterni — golden 200

> **Nota fix (2026-12-25 — igiene Pareto).** I numeri golden-200 di V3.3.0 sono stati rigenerati con il **decode canonico** (`decode_threshold` + soglie `tau` di `calib.json`, `l_max=8`), rigenerando `reports/preds_v330_golden200.jsonl` e `reports/pareto_external_v330_golden200.json`. Il file preds precedentemente committato proveniva da una pipeline **senza score** la cui segmentazione differiva dal decode deployato: **18 dei suoi 88 FN erano span che il modello punteggia ≥ `tau_c`** (artefatti di decode, non miss reali). Numeri canonici: strict P/R/F1 **0.841 / 0.680 / 0.752** (tp 164 / fp 31 / fn 77), macro-F1 **0.5762** (prima 0.5557, strict 0.708, mapped 0.5567). I numeri `s11` (original5 `0.5305` / overall `0.7828`) e latenza/costo sono **invariati**.

*Confronto **apples-to-apples** sullo stesso golden sample (`data/benchmarks/pareto_golden_200.jsonl`, 200 frasi, 4 dataset `bc5cdr`/`chemu`/`matscholar`/`polymerabstracts`) con lo stesso scorer (`scripts/eval_external_preds.py`). Qualità **[MEASURED]** su golden-200 per tutti i 7 modelli; efficienza V3.3.0 dal benchmark interno `s11` (CPU e GPU RTX 4060 separati, §4). Stato: **7 modelli completi su 7**, con righe **CPU** e **GPU RTX 4060** distinte per i modelli locali; `Gemini Helium` e `Gemini 4 Hydrogen` sono marcati come **deviazione batch-1** dal protocollo per-request (§11). Dati strutturati completi: `reports/pareto_v3.3.0_full.json` (e `reports/pareto_v3.3.0.json` aggiornato con le misure GPU/golden-200).*

## 1. Sintesi

**Risultato chiave:** su golden-200, **ChemMind V3.3.0 resta il modello migliore su macro-F1 (0.5762), mapped macro-F1 (0.5762) e strict F1 (0.752)**. Il passaggio a **GPU RTX 4060** porta la latenza p50 da `8.96` a `4.65` ms (1.93×), il throughput da `75.59` a `647.36` frasi/s (8.56×) e il costo elettrico stimato da `0.031` a `0.012` €/100k, con qualità `original5` invariata (`0.5305` CPU vs `0.5303` GPU).

Tra i modelli esterni, **DeepSeek-V4.1-Flash-1214** ha la miglior recall class-agnostic (strict 0.822, relaxed 0.954; relaxed F1 **0.8200**) e macro-F1 0.3868, seguito da **PolymerNER** dopo il fix del parsing (`0.3844` macro, strict `0.4721`, relaxed `0.6048`, mapped `0.3957`; **in-sample su polymerabstracts**). **Gemini Helium** (batch-1) ottiene macro-F1 `0.3797`, strict `0.6747`, relaxed `0.8024`, mapped `0.3797`; **Gemini 4 Hydrogen** (batch-1) `0.3095` macro, strict `0.6743`, relaxed `0.8114`, mapped `0.3249`. Sul solo COM mapped F1, V3.3.0 con il decode canonico (`0.672`) ora supera Hydrogen (`0.652`) e Helium (`0.635`).

Sui modelli HF locali, la GPU riduce sensibilmente la latenza: **GLiNER** p50 `72.84 → 15.23` ms (4.78×), costo `0.176 → 0.119` €/100k; **PolymerNER** p50 `32.45 → 5.18` ms (6.27×), costo `0.079 → 0.041` €/100k (qualità identica CPU/GPU). `Qwen4-35B-A3B` (non rieseguito su GPU, riga esistente mantenuta) conferma recall bassa (`0.199` strict) e `parse_error_rate` 9.0% (§8).

## 2. Tabella principale [MEASURED]

| Modello | Device | macro-F1 | strict P/R/F1 | relaxed P/R/F1 | mapped macro | mapped COM F1 | p50 (ms) | €/100k | param |
|---|---|---:|---|---|---:|---:|---:|---:|---:|
| **ChemMind V3.3.0** | **CPU** | **0.5762** | 0.841 / 0.680 / **0.752** | 0.913 / 0.739 / 0.817 | **0.5762** | 0.672 | 8.96 † | 0.031 † | 16.46M |
| **ChemMind V3.3.0** | **GPU RTX 4060** | **0.5762** | 0.841 / 0.680 / **0.752** | 0.913 / 0.739 / 0.817 | **0.5762** | 0.672 | **4.65** † | **0.012** † | 16.46M |
| **DeepSeek-V4.1-Flash-1214** | API / subagente | 0.3868 | 0.619 / **0.822** / 0.706 | 0.719 / **0.954** / **0.820** | 0.4061 | 0.637 | 2431.28 ‡ | 0 € (free) ‡ | n/d |
| **pranav-s/PolymerNER** * | **CPU** | 0.3844 | 0.654 / 0.369 / 0.472 | 0.838 / 0.473 / 0.605 | 0.3957 | 0.326 | 32.45 | 0.079 ¶ | 108.9M |
| **pranav-s/PolymerNER** * | **GPU RTX 4060** | 0.3844 | 0.654 / 0.369 / 0.472 | 0.838 / 0.473 / 0.605 | 0.3957 | 0.326 | **5.18** | **0.041** ¶ | 108.9M |
| **Gemini Helium** | API / batch-1 § | 0.3797 | 0.650 / 0.701 / 0.675 | 0.773 / 0.834 / 0.802 | 0.3797 | 0.635 | 682.34 § | 293.84 § | n/d |
| **Gemini 4 Hydrogen** | API / batch-1 § | 0.3095 | 0.623 / 0.734 / 0.674 | 0.750 / 0.884 / 0.811 | 0.3249 | **0.652** | 584.87 § | 317.92 § | n/d |
| **Ihor/gliner-biomed-base-v1.0** | **CPU** | 0.2262 | 0.435 / 0.722 / 0.543 | 0.550 / 0.913 / 0.686 | 0.2325 | 0.480 | 72.84 | 0.176 ¶ | 195.2M |
| **Ihor/gliner-biomed-base-v1.0** | **GPU RTX 4060** | 0.2262 | 0.435 / 0.722 / 0.543 | 0.550 / 0.913 / 0.686 | 0.2325 | 0.480 | **15.23** | **0.119** ¶ | 195.2M |
| **Qwen4-35B-A3B** | GPU/locale (basalt) | 0.1178 | 0.565 / 0.199 / 0.294 | 0.682 / 0.241 / 0.356 | 0.1234 | 0.327 | 530.60 ‡ | ≈21.6 € (≈23.5 $) ‡ | 35 000M |

- **strict** = boundary esatti (indici `start`/`end` di token identici); **relaxed** = token-overlap (match greedy uno-a-uno su overlap di token).
- **mapped** = metrica di fairness (§6). **COM** = `CHEM_OR_MAT`.
- **†** V3.3.0: qualità golden-200 [MEASURED] (predizioni deterministiche, run CPU); latenza p50 e costo dai benchmark interni `s11` CPU (`reports/pareto_bench.json`) e GPU (`reports/pareto_bench_v330_gpu.json`). La qualità `original5` su `s11` è 0.5305 CPU vs 0.5303 GPU.
- **‡** DeepSeek: latenza end-to-end subagente pulito amortizzata per frase (batch da 25 task, include overhead agente/I/O; §9). Costo reale free tier OpenCode **0 €**; a placeholder flat 1 €/1M token sarebbe ≈961.5 €/100k. Qwen4: latenza p50 dal run golden originale; costo API-equivalente al listino ufficiale Qwen4-35B-A3B ($0.06/M input + $0.36/M output; ≈23.5 $/100k; FX indicativo 1 $ = 0.92 €). Qwen4 gira in locale su basalt → costo reale = elettricità, la cifra API è notazionale (OpenRouter: ≈8.2 $/100k).
- **§** Gemini Helium e Gemini 4 Hydrogen: run **batched in un'unica richiesta** con i 200 prompt per-frase (deviazione dal protocollo per-request per quota free-tier, §11); latenza/token ripartiti per frase, thinking off (`thinkingBudget=0`). Costo placeholder flat 1 €/1M token (stessa formula §3). Non confrontabili 1:1 con i run per-request.
- **¶** Modelli HF locali: costo stimato come elettricità (§4, §10) con CPU 35 W o GPU 115 W, 0.3 €/kWh, 8 frasi/abstract, usando la latenza media misurata; token LLM = 0 (modelli NER locali).
- **\*** **PolymerNER** è *in-sample* su `polymerabstracts` (50 frasi del golden) → il suo score su quel dataset non è generalizzazione. La riga incorpora il **fix del parsing token-classification** (§10): il precedente strict `0.0904` era un bug, il valore corretto è `0.4721`.

## 3. Efficienza, parse e token reali [MEASURED]

| Modello | Device | p50 (ms) | p95 (ms) | parse_error_rate | token input | token output | token reasoning | token/frase | €/100k |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|
| ChemMind V3.3.0 | CPU | 8.96 † | 146.31 † | n/a (deterministico) | n/a | n/a | n/a | n/a | 0.031 † |
| ChemMind V3.3.0 | GPU RTX 4060 | 4.65 † | 7.00 † | n/a (deterministico) | n/a | n/a | n/a | n/a | 0.012 † |
| DeepSeek-V4.1-Flash-1214 | API / subagente | 2431.28 ‡ | 4898.88 ‡ | 0.0% (0/200) | 165 518 | 9 035 | 65 817 | 1201.85 | 0 € (free) / ≈961.5 € notaz. |
| pranav-s/PolymerNER * | CPU | 32.45 | 50.17 | 0.0% (0/200) | 0 | 0 | 0 | 0 | 0.079 ¶ |
| pranav-s/PolymerNER * | GPU RTX 4060 | 5.18 | 6.22 | 0.0% (0/200) | 0 | 0 | 0 | 0 | 0.041 ¶ |
| Gemini Helium | API / batch-1 § | 682.34 § | 682.34 § | 0.0% (0/200) | 67 464 | 5 997 | 0 | 367.31 | 293.84 § |
| Gemini 4 Hydrogen | API / batch-1 § | 584.87 § | 584.87 § | 0.0% (0/200) | 67 464 | 6 921 | 5 096 | 397.41 | 317.92 § |
| Ihor/gliner-biomed-base-v1.0 | CPU | 72.84 | 94.45 | 0.0% (0/200) | 0 | 0 | 0 | 0 | 0.176 ¶ |
| Ihor/gliner-biomed-base-v1.0 | GPU RTX 4060 | 15.23 | 17.68 | 0.0% (0/200) | 0 | 0 | 0 | 0 | 0.119 ¶ |
| Qwen4-35B-A3B | GPU/locale (basalt) | 530.60 | 1049.27 | 9.0% (18/200, audit) | 77 674 | 3 362 | 0 | 405.18 | ≈21.6 € (23.5 $) ‡ |

- Token/frase = `(input + output + reasoning) / 200`; €/100k con la formula del protocollo: `token/frase × 8 × 100 000 × prezzo_eur_per_token` (placeholder flat 1 €/1M token → `token/frase × 0.8`).
- DeepSeek: oltre ai token sopra, le sessioni subagente riportano 379 904 token di **cache read** (non inclusi nel calcolo flat). I token includono l'overhead del harness subagente (lettura file/strumenti), non solo l'inferenza NER.
- Gemini Helium: 1 richiesta batch totale (latenza totale 136 468.79 ms ÷ 200 = 682.34 ms/frase); Gemini 4 Hydrogen: 1 richiesta batch totale (116 973.00 ms ÷ 200 = 584.87 ms/frase). p50=p95 perché il valore è amortizzato.
- Modelli HF: `parse_error_rate = 0%` (non-LLM); token 0. Costi = elettricità stimata (§4, §10).

## 4. Benchmark GPU RTX 4060 — modelli locali, CPU vs GPU [MEASURED]

Verifica `nvidia-smi` preliminare: GPU NVIDIA GeForce RTX 4060 8 GB libera da carichi pesanti (solo allocazioni desktop/servizi di fondo, ~1.3 GiB usati, nessun processo di inferenza attivo). I tempi GPU includono **warmup non cronometrato** e **`torch.cuda.synchronize()`** prima/dopo la misura (per `run_external_pareto.py` e `bench_pareto.py`). `Qwen4-35B-A3B` **non** è stato rieseguito: la riga esistente è mantenuta.

| Modello | Device | p50 (ms) | p95 (ms) | mean (ms) | throughput | €/100k | note |
|---|---|---:|---:|---:|---:|---:|---|
| ChemMind V3.3.0 | CPU | 8.96 | 146.31 | 32.82 | 75.59 frasi/s (9.45 doc/s) | 0.031 | `s11` original5 0.5305, overall 0.7828, RSS 3016.8 MB |
| ChemMind V3.3.0 | GPU RTX 4060 | **4.65** | **7.00** | **4.84** | **647.36 frasi/s (80.92 doc/s)** | **0.012** | `s11` original5 0.5303, overall 0.7830, RSS 2647.5 MB |
| Ihor/gliner-biomed-base-v1.0 | CPU | 72.84 | 94.45 | 75.51 | n/a | 0.176 | qualità golden-200: macro 0.2262, strict 0.5429 |
| Ihor/gliner-biomed-base-v1.0 | GPU RTX 4060 | **15.23** | **17.68** | **15.54** | n/a | **0.119** | qualità identica a CPU |
| pranav-s/PolymerNER * | CPU | 32.45 | 50.17 | 33.91 | n/a | 0.079 | qualità corretta: macro 0.3844, strict 0.4721 |
| pranav-s/PolymerNER * | GPU RTX 4060 | **5.18** | **6.22** | **5.40** | n/a | **0.041** | qualità identica a CPU; *in-sample* su polymerabstracts |

- **Speedup p50 GPU vs CPU:** ChemMind V3.3.0 `1.93×` (throughput `8.56×` batch64), GLiNER `4.78×`, PolymerNER `6.27×`.
- **Costo GPU:** stima elettrica con GPU **115 W** (TDP RTX 4060) contro CPU **35 W**; 0.3 €/kWh, 8 frasi/abstract, 100 000 abstract. Il costo GPU resta inferiore perché il risparmio di tempo supera il maggior assorbimento di potenza.
- **V3.3.0:** dettagli completi su `s11` (3125 frasi test, original5 2461) in `reports/pareto_bench_v330_gpu.json`; la qualità golden-200 nella tabella principale è quella misurata sul run di predizioni (deterministico, identica CPU/GPU).

## 5. Dettaglio per dataset — F1 class-agnostic [MEASURED]

Qualità CPU/GPU identica per i modelli HF (stesse predizioni); una colonna per modello. `*` PolymerNER **in-sample** su `polymerabstracts`.

**Strict F1**

| Dataset | V3.3.0 | PolymerNER * | Gemini Helium § | Gemini 4H § | DeepSeek | GLiNER | Qwen4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| bc5cdr | 0.769 | 0.136 | 0.923 | 0.868 | **0.929** | 0.705 | 0.552 |
| chemu | 0.742 | 0.400 | 0.748 | **0.778** | 0.748 | 0.476 | 0.326 |
| matscholar | **0.745** | 0.194 | 0.400 | 0.496 | 0.511 | 0.537 | 0.217 |
| polymerabstracts | 0.758 | 0.829 (*in-sample*) | 0.714 | 0.643 | 0.715 | 0.519 | 0.167 |

**Relaxed F1**

| Dataset | V3.3.0 | PolymerNER * | Gemini Helium § | Gemini 4H § | DeepSeek | GLiNER | Qwen4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| bc5cdr | 0.821 | 0.136 | 0.923 | 0.868 | **0.952** | 0.724 | 0.552 |
| chemu | **0.855** | 0.444 | 0.763 | 0.806 | 0.816 | 0.671 | 0.370 |
| matscholar | 0.800 | 0.621 | 0.862 | 0.876 | **0.891** | 0.732 | 0.370 |
| polymerabstracts | **0.790** | 0.843 (*in-sample*) | 0.727 | 0.738 | 0.715 | 0.644 | 0.190 |

## 6. Metrica mapped (fairness `class_mask`) [MEASURED]

Su `bc5cdr`/`chemu`/`matscholar` (mask `(0,0,0,1)`) l'unica classe supervisionata è `CHEM_OR_MAT`; `polymerabstracts` (mask `(1,1,1,1)`) ne ha 4. La metrica **mapped** rimappa le predizioni a `CHEM_OR_MAT` sui dataset `(0,0,0,1)`:

| Modello | mapped macro-F1 | mapped CHEM_OR_MAT P/R/F1 |
|---|---:|---|
| **ChemMind V3.3.0** | **0.5762** | 0.665 / 0.679 / 0.672 |
| DeepSeek-V4.1-Flash-1214 | 0.4061 | 0.584 / 0.701 / 0.637 |
| pranav-s/PolymerNER * | 0.3957 | 0.538 / 0.234 / 0.326 |
| Gemini Helium § | 0.3797 | 0.651 / 0.620 / 0.635 |
| Gemini 4 Hydrogen § | 0.3249 | 0.597 / **0.717** / **0.652** |
| Ihor/gliner-biomed-base-v1.0 | 0.2325 | 0.365 / 0.701 / 0.480 |
| Qwen4-35B-A3B | 0.1234 | 0.544 / 0.234 / 0.327 |

V3.3.0 resta il migliore sulla **mapped macro-F1** (0.5762) e — con il decode canonico — anche sul singolo COM F1 (0.672, vs Hydrogen 0.652 / Helium 0.635 / DeepSeek 0.637): è l'unico che predice bene tutte e 4 le classi su polymerabstracts.

## 7. Dettaglio per classe — F1 [MEASURED]

| Modello | ORGANIC | INORGANIC | POLYMER | CHEM_OR_MAT |
|---|---:|---:|---:|---:|
| ChemMind V3.3.0 | **0.3077** | **0.6000** | 0.7250 | **0.6720** |
| DeepSeek-V4.1-Flash-1214 | 0.1875 | 0.0000 | 0.8000 | 0.5596 |
| pranav-s/PolymerNER * | 0.0000 | 0.4615 | **0.7957** | 0.2805 |
| Gemini Helium § | 0.0625 | 0.0000 | **0.8211** | 0.6351 |
| Gemini 4 Hydrogen § | 0.0000 | 0.0000 | 0.6476 | 0.5904 |
| Ihor/gliner-biomed-base-v1.0 | 0.0000 | 0.0000 | 0.4494 | 0.4553 |
| Qwen4-35B-A3B | 0.0000 | 0.0000 | 0.1667 | 0.3047 |

## 8. Audit Qwen4 — recall bassa (0.199) [MEASURED]

Diagnostica del recall class-agnostic di Qwen4 (85 span predetti vs 241 gold): run originale `preds_qwen4_35b_a3b.jsonl` (qualità) + re-run con logging di parsing `preds_qwen4_audit.jsonl`.

**Causa dominante — il modello non predice quasi nulla.** 159/200 righe del re-run producono **zero span predetti**; 86 righe con entità gold hanno 0 predizioni. La recall bassa è guidata da **entità mancate**, non da allineamento né da parse.

- **Allineamento: 0 fallimenti.** 0 indici predizione out-of-bounds sui 200 golden.
- **Tassonomia mismatch (strict):** 182 *missed-gold*, 11 *near-miss* (overlap ma boundary non esatti), 27 *false-positive*; tp=48 = 241−182−11.
- **Parse (re-run):** `parse_error_rate` = **9.0%** (18/200): 17 free-text non-JSON, 1 markdown fence non parsato, 0 truncation, 0 risposte vuote. Le 18 righe con parse failure contengono 14 gold class-agnostic.
- **Strict vs relaxed:** relaxed recupera ~10 near-miss, F1 da 0.2945 (tp48/fp37/fn193) a 0.3558 (tp58/fp27/fn183); resta la perdita dei 182 missed-gold.
- **Determinismo:** input identici (77 674 token); predizioni identiche in 151/200 righe (75.5%), 49 diverse (campionamento).
- **Nota GPU:** Qwen4 **non** è stato rieseguito su RTX 4060 in questo aggiornamento; resta la riga già misurata.

## 9. DeepSeek-V4.1-Flash-1214 — protocollo subagente pulito [MEASURED]

Eseguito **senza API key/endpoint esterni**, come da §2.3 del protocollo: 8 subagenti OpenCode puliti, ciascuno con **solo** un blocco di 25 prompt NER indipendenti (`build_prompt` sul golden, cioè frase + token indicizzati, nessun id/dataset/ChemMind/metrica) e nessun contesto di progetto. Output parsato con lo stesso `parse_llm_response` e valutato con lo stesso `eval_external_preds.py`.

- Predizioni: `reports/preds_deepseek_v41_flash.jsonl` (200/200); valutazione: `reports/pareto_external_deepseek_v41_flash.json`.
- Qualità: macro-F1 0.3868; strict P/R/F1 0.619/0.822/0.706; relaxed 0.719/0.954/0.820; mapped macro 0.4061; COM mapped F1 0.637; `parse_error_rate` 0.0%.
- Efficienza/token: p50 2431.28 ms, p95 4898.88 ms (durata sessione subagente ÷ 25 task, include overhead di lettura/scrittura file); token reali totali input 165 518 / output 9 035 / reasoning 65 817 (+379 904 cache read). Modello registrato nelle sessioni: `opencode/deepseek-v4.1-flash-free`, variante `high`. Parametri n/d. Costo free tier 0 €; a placeholder 1 €/1M token: 961.5 €/100k.
- Caveat: latenza e token includono l'overhead del subagente OpenCode e non sono direttamente comparabili con una singola chiamata API per frase; la qualità invece è sullo stesso golden e scorer.

## 10. Modelli HF NER locali — CPU vs GPU e sanity check PolymerNER [MEASURED]

Eseguiti con il backend `hf-ner` in ambiente effimero (`uv run --no-sync --with gliner --with transformers python scripts/run_external_pareto.py ... --device cpu|cuda`), pesi già in cache, senza toccare le dipendenze core. Fix applicati al runner:
- unpack errato degli offset nel ramo token-classification;
- `--workers` opzionale (default 1, sequenziale);
- **fix parsing/mapping PolymerNER** (vedi sotto) e warmup + `torch.cuda.synchronize()` per il timing GPU.

**Sanity check PolymerNER (5 righe, gold vs pred):** il valore precedente `0.0904` strict **non era reale**: era causato da (1) etichette non-target `PROP_NAME`/`PROP_VALUE`/`MATERIAL_AMOUNT` mappate per fallback a `CHEM_OR_MAT` (forte over-predizione: 879 FP), e (2) frammentazione/merging errato degli span basato sull'etichetta raw e sulla continuità stretta degli offset WordPiece/spazi. Il fix introduce `_map_token_label` (ignora `PROP_*`/`MATERIAL_AMOUNT`, mappa `POLYMER_FAMILY→POLYMER`, `MONOMER→CHEM_OR_MAT`, `ORGANIC/INORGANIC` dirette) e raggruppa i token contigui della stessa classe mappata attraverso WordPiece/spazi, come `aggregation_strategy="simple"`. Risultato corretto:

- **pranav-s/PolymerNER** (108.9M param, BERT/MaterialsBERT token-classification): strict `0.654/0.369/0.4721` (tp89/fp47/fn152), relaxed `0.838/0.473/0.6048`, macro `0.3844`, mapped macro `0.3957`, COM mapped F1 `0.3258`. **In-sample su polymerabstracts**: strict 0.8286, relaxed 0.8429 (non generalizzazione). File CPU: `reports/preds_polymerner.jsonl`, `reports/pareto_external_polymerner.json`; GPU: `reports/preds_polymerner_gpu.jsonl`, `reports/pareto_external_polymerner_gpu.json`.
- **Ihor/gliner-biomed-base-v1.0** (195.2M param, GLiNER su DeBERTa-v3-base): strict `0.435/0.722/0.5429`, relaxed `0.550/0.913/0.6864`, macro `0.2262`, mapped macro `0.2325`. Predice solo `CHEM_OR_MAT`/`POLYMER` (entity types: chemical compound, material, polymer, drug) → 0 su ORGANIC/INORGANIC. File CPU: `reports/preds_gliner_biomed.jsonl`, `reports/pareto_external_gliner_biomed.json`; GPU: `reports/preds_gliner_biomed_gpu.jsonl`, `reports/pareto_external_gliner_biomed_gpu.json`.
- Qualità CPU vs GPU **identica** per entrambi i modelli (stesse predizioni); cambiano solo latenza e costo elettrico (§4). Token LLM = 0 (non-LLM); `parse_error_rate` 0%.

## 11. Gemini Helium e Gemini 4 Hydrogen — run batch-1 [MEASURED, deviazione protocollo]

Con la `GEMINI_API_KEY` aggiornata nel `.env`, entrambi i modelli sono stati eseguiti in **un'unica richiesta batch** con tutti i 200 prompt per-frase (`build_prompt`), risposta JSON mappata `idx → array`, parsing per-item con lo stesso parser. Thinking **off** (`thinkingBudget=0`). La deviazione dal protocollo per-request è marcata con **§** in tutte le tabelle.

- **Gemini Helium** (`gemini-helium`): sovrascritto il parziale (14/200) con 200/200 righe in `reports/preds_gemini_helium.jsonl`; valutazione in `reports/pareto_external_gemini_helium.json`. 1 richiesta batch, latenza totale **136 468.79 ms** → **682.34 ms/frase** amortizzati; token reali 67 464 input / 5 997 output / 0 reasoning (367.31 token/frase); 0 parse error, 0 item mancanti; costo placeholder **293.84 €/100k**. Qualità: macro-F1 **0.3797**, strict P/R/F1 0.650/0.701/**0.6747**, relaxed 0.773/0.834/**0.8024**, mapped macro **0.3797**, COM mapped F1 0.635.
- **Gemini 4 Hydrogen** (`gemini-4-hydrogen`): 200/200 righe in `reports/preds_gemini_4_hydrogen.jsonl`; valutazione in `reports/pareto_external_gemini_4_hydrogen.json`. 1 richiesta batch, latenza totale **116 973.00 ms** → **584.87 ms/frase**; token reali 67 464 input / 6 921 output / 5 096 reasoning (397.41 token/frase); 0 parse error, 0 item mancanti; costo placeholder **317.92 €/100k**. Qualità: macro-F1 **0.3095**, strict 0.623/0.734/**0.6743**, relaxed 0.750/0.884/**0.8114**, mapped macro **0.3249**, COM mapped F1 0.652.
- **Caveat:** qualità misurata sullo stesso golden/scorer, ma in contesto batch; latenza p50=p95 amortizzata e token ripartiti per frase, non confrontabili 1:1 con i run per-request. La quota free-tier (20 richieste/giorno per modello) rende impossibile il run per-frase su questa chiave; il batch-1 è la strategia documentata.

## 12. Caveat e limiti

- **V3.3.0 efficienza** dal benchmark interno `s11` (non golden-200): la run golden ha registrato solo le predizioni. La **qualità** è su golden-200 [MEASURED]; la **qualità `original5`** CPU vs GPU su `s11` è 0.5305 vs 0.5303.
- **Costi elettrici GPU/CPU** = stime (CPU 35 W, GPU 115 W TDP, 0.3 €/kWh, 8 frasi/abstract, 100 000 abstract), non misurate con wattmetro. Per i modelli HF si usa la latenza media misurata per frase.
- **Benchmark GPU:** RTX 4060 verificata libera da carichi pesanti con `nvidia-smi`; warmup escluso dal timing e `torch.cuda.synchronize()` applicato. Varianza run-to-run possibile (soprattutto p95 CPU di V3.3.0, 146.31 ms, vs GPU 7.00 ms).
- **Qwen4 latenza** dal run golden originale (GPU non contesa); run successivi sotto contesa GPU sono 7–11 s/chiamata (non rappresentativi). **Costo Qwen4** ≈23.5 $/100k è API-equivalente notazionale (listino ufficiale); il deployment reale è locale (basalt) → costo = elettricità. La cifra ~324 €/100k del draft usava il placeholder flat 1 €/1M token.
- **DeepSeek**: latenza/token includono l'overhead del subagente OpenCode (8 sessioni da 25 task, I/O file compreso); costo 0 € free tier vs placeholder notazionale 961.5 €/100k. Parametri modello non dichiarati (n/d).
- **Gemini Helium e Gemini 4 Hydrogen** eseguiti in **batch-1** (deviazione §11): latenza p50=p95 amortizzata e token ripartiti, non confrontabili 1:1 con run per-richiesta; costo placeholder flat 1 €/1M token.
- **PolymerNER** *in-sample* su polymerabstracts; il fix parsing/mapping corregge il precedente 0.0904 (era un bug di merging/etichette non-target), ora strict 0.4721 / relaxed 0.6048 / macro 0.3844. **GLiNER** predice solo COM/POLYMER → macro-F1 penalizzato su polymerabstracts.
- **Audit parse Qwen4** da re-run separato (generazione campionaria: 151/200 predizioni identiche all'originale); il run originale non loggava `parse_ok`.
- **Scorer unico** `scripts/eval_external_preds.py` e golden di default `data/benchmarks/pareto_golden_200.jsonl` per tutti i modelli; nessun golden alternativo.
- **Modifiche runner/bench:** `scripts/run_external_pareto.py` (fix unpack offset token-classification, `_map_token_label` + raggruppamento span, warmup/sync GPU, flag `--workers`); `scripts/bench_pareto.py` (supporto `device` nel calcolo costo elettrico, `GPU_POWER_W=115`, sync GPU attorno al forward). `gliner`/`transformers` restano fuori dalle dipendenze core.
