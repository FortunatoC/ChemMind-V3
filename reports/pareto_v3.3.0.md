# Report Pareto — ChemMind V3.3.0

*Generato da `scripts/gen_pareto_report.py` su `reports/pareto_bench.json` — dispositivo `cpu`, snapshot test `s11_2026.12.25_45e86d`, timestamp `2026-12-25T13:11:37`.*

## 1. Sintesi

Confronto sulla frontiera **Qualità vs Efficienza/Costo** delle release interne ChemMind (V3.0.0 → V3.3.0) e dei modelli esterni (BERT ~110M + LLM 2026). Tutte le release interne sono valutate sullo **stesso test `s11`** (split puro, `original5` = 5 dataset, silver `biomaterials` escluso); i numeri esterni sono di letteratura (`[LITERATURE]`), single-task su split propri, quindi **non direttamente confrontabili** con l'`original5` multi-task.

**Risultato chiave:** `V3.3.0` è la release Pareto-efficient — macro-F1 `original5` più alto (0.5305) a parità di backbone (stessi parametri, stesso costo locale). Le release precedenti sono dominate.

## 2. Release interne `[MEASURED]`

Qualità su test `s11` puro; latenza end-to-end (tokenize+hash+CharCNN+IDCNN+decode Numba) su CPU, 200 frasi `original5`, warmup escluso.

| Release | original5 F1 | overall F1 | COM bc5cdr | COM chemu | COM matsch | COM sofc | ORG strict | ORG lenient | p50 ms | sent/s | doc/s | param | model.pt MB | RSS MB | €/100k locale |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **V3.0.0** | 0.4905 | 0.3942 | 15.1% | 78.2% | 71.9% | 10.8% | 16.7% | 22.1% | 14.7 | 66.8 | 8.3 | 16.46M | 65.9 | 2866 | 0.035 |
| **V3.1.0** | 0.5029 | 0.4310 | 84.9% | 78.3% | 67.8% | 44.2% | 22.0% | 26.7% | 15.5 | 61.3 | 7.7 | 16.46M | 65.9 | 3017 | 0.038 |
| **V3.2.0** | 0.4968 | 0.6769 | 84.2% | 77.5% | 71.8% | 44.1% | 15.3% | 17.8% | 15.5 | 59.8 | 7.5 | 16.46M | 65.9 | 3017 | 0.039 |
| **V3.3.0** | 0.5305 | 0.7828 | 86.0% | 76.9% | 70.1% | 49.1% | 34.6% | 40.0% | 9.0 | 75.6 | 9.4 | 16.46M | 65.9 | 3017 | 0.031 |

*COM = F1 classe `CHEM_OR_MAT` (unica classe supervisionata su bc5cdr/chemu/matscholar/sofc-exp). ORG strict/lenient = doppio metrico ORGANIC su polymerabstracts (span MONOMER con ORGANIC deliberatamente non supervisionato). LLM API €/100k ≈ 40 (stima, vedi §6).*

## 3. Modelli esterni `[LITERATURE]`

Numeri pubblicati, **single-task** su split/tassonomie proprie. Non misurati qui; non confrontabili 1:1 con l'`original5` multi-task di §2.

| Modello | Param | Dim. | Dataset | Metrica | Valore | Task |
|---|---|---|---|---|---|---|
| PubMedBERT | 110M | 440 MB | BC5CDR (chemical) | F1 | 92.5–93.3 | single-task chemical NER |
| BioBERT | 110M | 440 MB | BC5CDR / ChEMU | F1 | 88.9–95.8 | single-task biomedical NER (+CRF/BANNER) |
| MaterialsBERT | 110M | 440 MB | PolymerAbstracts | overall F1 | 66.4 | single-task polymer NER |
| MatSciBERT / MatScholar BiLSTM-CRF | 110M | 440 MB | MatScholar | F1 | 87.0–89.6 | single-task materials NER |
| 2026 LLMs (zero/few-shot) | — | — | BC5CDR | F1 | 26–65 | prompted extraction, ~0.5–3 s/call, API cost |

*Ref: PubMedBERT (Alsaied/Yu et al., 2020) + BioBERT lineage; BioBERT (Lee et al., 2019); BANNER-CRF ChEMU line; MaterialsBERT (2021) polymer corpus pretraining; MatSciBERT (2021); MatScholar BiLSTM-CRF baselines; GPT/Claude/Llama-class prompted NER, 2025–2026 evals.*

## 4. Analisi Pareto (efficient vs dominated)

Asse qualità = macro-F1 `original5`; asse efficienza = throughput misurato (sent/s). Tutte le release condividono lo stesso backbone (stessi parametri/costo locale), quindi la **qualità è l'asse robusto**; il throughput ha varianza run-to-run (§6).

| Release | original5 F1 | sent/s | Stato Pareto |
|---|---|---|---|
| V3.0.0 | 0.4905 | 66.8 | dominated da V3.3.0 |
| V3.1.0 | 0.5029 | 61.3 | dominated da V3.3.0 |
| V3.2.0 | 0.4968 | 59.8 | dominated da V3.1.0, V3.3.0 |
| V3.3.0 | 0.5305 | 75.6 | **efficient** |

**Pareto-efficient:** V3.3.0. Le release dominate sono battute su qualità (e su throughput misurato) da V3.3.0.

**Lato esterno:** i BERT ~110M dominano la qualità *sul proprio task* (es. PubMedBERT ~93% su BC5CDR-chem) ma sono **single-task** e ~440 MB; le LLM 2026 sono zero/few-shot (26–65% F1) con costo API e latenza ~0.5–3 s/chiamata. ChemMind è **multi-task** (4 release + 6 dataset, `original5`/`biomaterials`) a 16.5M param e ~0.03 €/100k locali — occupa un punto diverso della frontiera, non comparabile punto-a-punto.

## 5. Agganciare `scripts/eval_external_preds.py`

Per valutare un modello esterno sul **golden sample** (200 frasi, 4 dataset literature-comparable) e produrre la riga Pareto:

```bash
# 1. esporta le predizioni del modello esterno in JSONL, una riga per id del golden:
#    {"id": <id>, "predictions": [{"start": <tok>, "end": <tok>, "label": "CHEM_OR_MAT"}, ...]}
#    start/end = indici di token (end esclusivo) in `tokens`; label ∈ ORGANIC/INORGANIC/POLYMER/CHEM_OR_MAT.
# 2. valuta + dichiara latenza/costo/parametri:
uv run --no-sync python scripts/eval_external_preds.py \
    --preds /tmp/my_model_preds.jsonl --name "my-model" \
    --latency-ms 12 --cost-eur-per-100k 0.05 --params-m 110 \
    --out reports/pareto_external_my_model.json
```

Output: P/R/F1 per classe, macro-F1, `original5` (aggregate sul golden) + i parametri dichiarati. La riga si unisce alla tabella §2/§3 per il confronto sulla frontiera.

## 6. Caveat e limiti

- **Release pre-V3.2 valutate su `s11`, non sui loro snapshot home.** V3.0.0/V3.1.0 sono state addestrate su `s4`/`s7` (test senza `biomaterials`/`sofc-exp`, bc5cdr 454 vs 455). Valutarle su `s11` (scelta: confronto equo sullo stesso test) introduce un mismatch di distribuzione — es. V3.0.0 COM bc5cdr 15.1% riflette in parte questo, non solo la sua qualità.
- **Latenza/throughput misurati su CPU condivisa, con varianza.** Stesso backbone → stessa architettura; le differenze p50/sent-s tra release hanno componente di rumore (ordine di esecuzione, frequenza CPU). La qualità è l'asse robusto del confronto.
- **Costo €/100k = stima.** Assunzioni in `pareto_bench.json` (`cost_eur.assumptions`): 8 frasi/abstract, 0.30 €/kWh, 35 W CPU, 1 €/1M token per le LLM, ~50 token/frase. Da ricalibrare sul hardware/prezzi reali.
- **Numeri esterni `[LITERATURE]`** non riverificati qui; single-task su split propri. Usare `eval_external_preds.py` per misure proprie comparabili sul golden sample.
