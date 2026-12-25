# Protocollo benchmark Pareto — golden 200 (OpenCode)

*Istruzioni operative per OpenCode: valutare **tutti i 7 modelli** sullo **stesso** golden sample (`data/benchmarks/pareto_golden_200.jsonl`, 200 frasi, 4 dataset `bc5cdr`/`chemu`/`matscholar`/`polymerabstracts`) con lo **stesso** scorer (`scripts/eval_external_preds.py`). Le predizioni per i modelli API/HF sono generate con lo **stesso** runner (`scripts/run_external_pareto.py`); **DeepSeek-V4.1-Flash-1214** invece — essendo **nativo di OpenCode** — usa un **subagente pulito senza contesto** (§2.3), senza nessuna API key o endpoint esterno. Metriche obbligatorie per modello: `parse_error_rate`, latenza `p50`/`p95`, token reali (input/output/reasoning), €/100k abstract.*

## 0. Prerequisiti

```bash
cd /home/pc/Documenti/Workspace/ChemMind-V3
# verifica che runner + scorer rispondano:
uv run --no-sync python scripts/run_external_pareto.py --help
uv run --no-sync python scripts/eval_external_preds.py  --help
```

Variabili d'ambiente (`.env`):

| Variabile | Stato | Serve per |
|---|---|---|
| `HF_TOKEN` | già impostata | download modelli HF (opzionale se già in cache) |
| `GEMINI_API_KEY` | **vuota — da impostare** | modelli Gemini (§2.4, §2.5) |

> **DeepSeek-V4.1-Flash-1214** (§2.3): **non** richiede `DEEPSEEK_API_KEY` né endpoint esterno — il modello è **nativo di OpenCode** (subagente pulito senza contesto, nessuna chiamata API).

Backend `hf-ner` (§2.6, §2.7): richiede `gliner` + `transformers`. I pesi dei due modelli HF sono già in cache su disco.

> ⚠️ **`gliner` + `transformers` servono SOLO al benchmark Pareto** (HF NER, §2.6/§2.7) — **NON vanno unite alle dipendenze core di ChemMind**. Mai un `uv add gliner transformers` "nudo": finirebbe in `[project].dependencies`. Questo setup HF è **a parte** + **usa-e-getta**, utile **solo** al fine Pareto.

**Opzione A — extra opzionale (flag `--optional`)**, consigliata:

```bash
uv add --optional hf-ner gliner transformers   # crea l'extra [project.optional-dependencies] hf-ner — NON le dipendenze core
uv sync --extra hf-ner                          # installa SOLO l'extra hf-ner
```

Poi il runner si esegue normalmente: `uv run --no-sync python scripts/run_external_pareto.py --backend hf-ner ...`. Usa sempre `--extra hf-ner` (mai `--all-extras`). Restano un extra **opzionale** (fuori dalle core) ma installato nell'ambiente di progetto — per averli *del tutto* separati (nemmeno nel `.venv` di ChemMind) usa l'Opzione B.

**Opzione B — venv uv separato dal principale** (isolamento massimo, fuori anche dall'ambiente di progetto):

```bash
uv venv .venv-pareto
source .venv-pareto/bin/activate
uv pip install -e . gliner transformers          # SOLO dentro .venv-pareto; NON nel .venv core
python scripts/run_external_pareto.py --backend hf-ner --model <MODEL> --device cpu --out reports/preds_<slug>.jsonl
deactivate
```

Con questo venv usa `python` direttamente (non `uv run`, che aprirebbe l'ambiente di progetto).

> Alternativa zero-footprint (nulla installato): `uv run --with gliner --with transformers python scripts/run_external_pareto.py --backend hf-ner ...`.

> ⚠️ **Stato attuale (verificato 2026-12-25)**: `gliner` e `transformers` **NON** sono installati nell'ambiente (solo `torch` 2.16.0+cu132 lo è). §2.6/§2.7 falliranno (`ModuleNotFoundError`) finché non esegui uno dei due setup sopra (Opzione A o B) — i pesi sono in cache, manca solo la libreria.

## 1. Protocollo comune (identico per ogni modello)

Ogni modello segue **gli stessi due passi**; nessuno scorer alternativo.

**Passo A — genera le predizioni** (runner → JSONL + summary su stdout):

```bash
uv run --no-sync python scripts/run_external_pareto.py \
    --backend <BACKEND> --model <MODEL> [flag specifici] \
    --out reports/preds_<slug>.jsonl
```

Il summary (stdout) contiene i campi efficienza/costo:
`mean_latency_ms`, `latency_p50_ms`, `latency_p95_ms`, `n_parse_errors`, `parse_error_rate`, `total_input_tokens`, `total_output_tokens`, `total_reasoning_tokens`.

**Passo B — valuta** (scorer identico → JSON qualità):

```bash
uv run --no-sync python scripts/eval_external_preds.py \
    --preds reports/preds_<slug>.jsonl --name "<MODEL>" \
    --latency-ms <p50 dal summary> \
    --cost-eur-per-100k <vedi §4> \
    --params-m <parametri in milioni> \
    --out reports/pareto_external_<slug>.json
```

`--latency-ms` / `--cost-eur-per-100k` / `--params-m` sono **dichiarati** (non è calcolato automaticamente): usa il `latency_p50_ms` del runner, la formula €/100k del §4, e la dimensione del modello.

> `--golden` è impostato di default a `data/benchmarks/pareto_golden_200.jsonl` in entrambi gli script: **non** sovrascriverlo, così tutti i modelli restano sullo stesso golden.

## 2. Comandi per modello

### 2.1 ChemMind V3.3.0 — ✅ già eseguito (riferimento)

Modello **interno**: non passa dal runner esterno. Già valutato su `reports/preds_v330_golden200.jsonl` + `reports/pareto_external_v330_golden200.json`. Metodo: `load_release(artifacts/releases/current, "cpu")` (release `v3.3.0+d20261225.01`), predict sui `tokens` del golden; allineamento `tokenize` verificato 200/200, 285 span in-range. Per ri-produrre: pipeline interna ChemMind (niente runner `run_external_pareto.py`).

### 2.2 Qwen4-35B-A3B UD-IQ4_XS MTP — ✅ già eseguito (basalt)

```bash
uv run --no-sync python scripts/run_external_pareto.py \
    --backend openai-compat --base-url http://127.0.0.1:8084/v1 \
    --model "Qwen4-35B-A3B UD-IQ4_XS MTP" --thinking off \
    --out reports/preds_qwen4_35b_a3b.jsonl
```

### 2.3 DeepSeek-V4.1-Flash-1214 — subagente nativo OpenCode

DeepSeek-V4.1-Flash-1214 è **nativo di OpenCode**: **nessuna API key esterna né endpoint** (niente `DEEPSEEK_API_KEY`, niente `--base-url`). NON passare dal runner per questo modello.

**Procedura — istruisci OpenCode a:**

1. Lanciare un **subagente pulito, senza contesto**: passargli **esclusivamente** i 200 prompt di `data/benchmarks/pareto_golden_200.jsonl` (il `text` + i `tokens` della frase), con **zero informazioni** su ChemMind, sugli split dei dati o sulle metriche di valutazione (evita contaminazione/bias).
2. Eseguire la NER sulle 200 frasi; salvare le predizioni in `reports/preds_deepseek_v41_flash.jsonl` con lo schema compatibile con lo scorer (`id` + `predictions` con span a indici di token), registrando il **cronometraggio reale** per frase (`latency_ms`) e i token se disponibili.
3. Valutare con lo **stesso** scorer (nessuno alternativo):

```bash
uv run --no-sync python scripts/eval_external_preds.py \
    --preds reports/preds_deepseek_v41_flash.jsonl \
    --name "DeepSeek-V4.1-Flash-1214" \
    --latency-ms <p50 reale> --cost-eur-per-100k <vedi §4> --params-m <parametri in M> \
    --out reports/pareto_external_deepseek_v41_flash.json
```

   Stesso scoring: class-agnostic **strict** / **relaxed**, **mapped** macro_f1, `parse_error_rate`.

> **Orchestrazione**: dopo questo passo, lo **stesso** agente OpenCode (DeepSeek) eseguirà anche le inferenze sui modelli restanti (§2.4–§2.7: Gemini con `GEMINI_API_KEY` dal `.env`; HF NER con install isolato) e aggiornerà la tabella finale in `reports/pareto_v3.3.0_full.md`.

### 2.4 Gemini Helium

```bash
uv run --no-sync python scripts/run_external_pareto.py \
    --backend gemini --model gemini-helium --thinking off \
    --out reports/preds_gemini_helium.jsonl
```

⚠️ **Gap setup**: richiede `GEMINI_API_KEY` (ora vuota in `.env`). ID modello `gemini-helium` (confermato).

### 2.5 Gemini 4 Hydrogen

```bash
uv run --no-sync python scripts/run_external_pareto.py \
    --backend gemini --model gemini-4-hydrogen --thinking off \
    --out reports/preds_gemini_4_hydrogen.jsonl
```

⚠️ **Gap setup**: richiede `GEMINI_API_KEY` (ora vuota in `.env`). ID modello `gemini-4-hydrogen` (confermato).

### 2.6 pranav-s/PolymerNER — ⚠️ *in-sample* su polymerabstracts

```bash
uv run --no-sync python scripts/run_external_pareto.py \
    --backend hf-ner --model pranav-s/PolymerNER --device cpu \
    --out reports/preds_polymerner.jsonl
```

⚠️ PolymerNER è **addestrato su PolymerAbstracts**: lo score su `polymerabstracts` è *in-sample*, non generalizzazione. Marcare `[MEASURED in-sample]` nel report.

### 2.7 Ihor/gliner-biomed-base-v1.0

```bash
uv run --no-sync python scripts/run_external_pareto.py \
    --backend hf-ner --model Ihor/gliner-biomed-base-v1.0 --device cpu \
    --out reports/preds_gliner_biomed.jsonl
```

## 3. Metriche da riportare (per modello)

| Metrica | Fonte | Campo |
|---|---|---|
| macro-F1 (4 classi) | eval | `overall.macro_f1` |
| P/R/F1 class-agnostic **strict** (boundary esatti) | eval | `overall.class_agnostic` |
| P/R/F1 class-agnostic **relaxed** (token-overlap) | eval | `overall.class_agnostic_relaxed` |
| P/R/F1 **mapped** (corretto per fairness `class_mask`) | eval | `overall.mapped` |
| P/R/F1 per classe + per dataset | eval | `per_class`, `per_dataset` |
| `parse_error_rate` | runner summary | `parse_error_rate` |
| latenza p50/p95 (ms) | runner summary | `latency_p50_ms`, `latency_p95_ms` |
| token reali input/output/reasoning | runner summary | `total_*_tokens` |
| €/100k abstract | derivato | §4 |

> **Mapped (Point 3)**: su `bc5cdr`/`chemu`/`matscholar`/`sofc-exp` (mask `(0,0,0,1)`) le predizioni sono rimappate a `CHEM_OR_MAT` prima del punteggio, perché su quei dataset l'unica classe supervisionata è `CHEM_OR_MAT`; `polymerabstracts` (mask `(1,1,1,1)`) tiene le etichette reali. È la metrica **equa** per confrontare modelli esterni (che di fatto predicono solo `CHEM_OR_MAT`) con ChemMind multi-classe.

## 4. €/100k abstract

Assunzioni (da `pareto_bench.json` → `cost_eur.assumptions`): **8 frasi/abstract**, **1 €/1M token** per le LLM, costo flat su input+output+reasoning.

```
token_per_frase = (total_input_tokens + total_output_tokens + total_reasoning_tokens) / n_examples
euro_per_100k   = token_per_frase * 8 * 100000 * prezzo_eur_per_token
               = token_per_frase * 0.8          # con prezzo = 1 €/1M token = 1e-6 €/token
```

Esempio (Qwen4, thinking off): `(77674 + 3362 + 0) / 200 = 405.2` token/frase. Con l'assunzione placeholder flat di **1 €/1M token**: `405.2 × 0.8 ≈` 324 €/100k. **Tuttavia** il listino reale di **Qwen4-35B-A3B** (Alibaba Cloud / Qwen) è **$0.06/M input + $0.36/M output** (OpenRouter: $0.02/M + $0.15/M; verificato 2026-12-25): a quel prezzo il costo API-equivalente è **≈23.5 $/100k** (listino ufficiale) o **≈8.2 $/100k** (OpenRouter) — dominato dall'input (~388 token input + ~17 output/frase).

Per modelli con listino API reale (input≠output≠reasoning) usa il prezzo effettivo e riparti da `token_per_frase`. Passare il risultato a `--cost-eur-per-100k` dello scorer.

> Confronto: V3.3.0 locale ≈ **0.031 €/100k** (elettricità). Qwen4-35B-A3B è servito **in locale** (basalt) → il suo costo *reale* è elettricità; ≈23.5 $/100k (listino ufficiale Qwen4-35B-A3B) o ≈324 €/100k (placeholder flat 1 €/1M) sono figure **notazionali "API-equivalent"**. I prompt golden includono l'intera lista token (~388 token input/frase), quindi il costo è dominato dall'input.

## 5. Caveat e limiti

- **GPU contesa**: il backend `openai-compat` (basalt, `127.0.0.1:8084`) è lento sotto contesa GPU (7–11 s/chiamata). Usa `--resume` per riprendere: il flush per riga rende il file *kill-safe* (riprende dagli `id` già presenti).
- **Gemini**: `GEMINI_API_KEY` vuota → i modelli Gemini **non girano** finché la key non è impostata (env o `.env`).
- **DeepSeek**: **nativo di OpenCode** — subagente pulito senza contesto con i soli 200 prompt golden (§2.3); nessuna API key o endpoint esterno.
- **PolymerNER**: *in-sample* su polymerabstracts (§2.6) — non confrontabile 1:1 con gli out-of-sample.
- **V3.3.0**: modello interno, pipeline propria (non runner esterno); già valutato (§2.1).
- **Latenza**: `--latency-ms` dello scorer è un valore **dichiarato** (uno solo); usa il `latency_p50_ms` del runner. `p95` resta solo nel summary del runner.