# Roadmap ChemMind V3.6.0 (pianificazione — NON implementare)

*Stilata il 2026-12-26 dopo la promozione di V3.5.0 (`v3.5.0+d20261226.01`). **Solo pianificazione:** nessun lever qui è implementato in V3.5.0. Obiettivi V3.6.0: recuperare `biomaterials ORGANIC` + throughput, affrontare span lunghi e terminologia OOV su `sofc-exp`/`MatScholar`, chiudere gli edge case.*

## Lever 1 — Span lunghi oltre `L_max = 8` (chunking / atomizzazione IUPAC)

**Problema.** `L_max = 8` limita la lunghezza degli span predicibili. Il **21.3%** dei gold di `ChEMU` sono macrocicli IUPAC; nomi come `poly(lactic-co-glycolic acid)` / `poly(ethylene glycol) diacrylate` eccedono 8 token → span troncati o persi (FP/FN su nomi polimerici lunghi).

**Approccio (opzioni):**
- **(a) Chunking/atomizzazione IUPAC:** segmentare i nomi IUPAC in sub-unit chimiche, predire per sub-unit, ricombinare post-decode.
- **(b) `L_max` maggiore:** alzare `L_max` (es. 12/16). Costato: più candidate span (`K = T · L_max`) → latenza/memoria.
- **(c) Merge post-decode:** unire span adiacenti predicati con lo stesso label (union-find su span contigui).

**Impatto atteso.** `ChEMU` strict F1 (21.3% dei gold sono macrocicli); nomi polimerici lunghi.
**Sforzo/rischio.** (b) è il più diretto ma minaccia la latenza (p50 ~3.5 ms da preservare); (a)/(c) più chirurgici.

## Lever 2 — Pre-training self-supervised per OOV (`sofc-exp` ~0.51, `MatScholar` ~0.74–0.75)

**Problema.** `sofc-exp` (~0.51) e `MatScholar` (~0.74–0.75) soffrono su terminologia OOV (nomi di materiali/solfuri/chelianti non visti in training).

**Approccio.** Breve **pre-training self-supervised** (MLM / span-corruption) su testi materiali/chimici **non etichettati`: `bio-materials`, `NLM-Chem`, `PolyDB` (+ eventuale `SuperMat`/`MatSci-NLP`). Migliora le rappresentazioni OOV **a zero ms extra** (il backbone è invariato; cambiano solo i pesi di init).

**Impatto atteso.** `sofc-exp`/`MatScholar` OOV F1 ↑; **nessun costo a inferenza**.
**Sforzo/rischio.** Medio (corpus + loop di pre-training); rischio inferenza nullo. Validare che golden-200 / original5 non degradino.

## Lever 3 — Recovery `biomaterials ORGANIC` (0.904 → 0.947+) + throughput (543 → 760 sps)

**Problema.**
- **(i)** `biomaterials ORGANIC` F1 **0.9036 vs 0.9474** V3.4.0 (−0.0438): shift del **backbone condiviso** da ri-addestramento su s13 (polydb-organic + policy MONOMER-negative). *Non* è un fix di calibrazione: `tau_ORGANIC_general` (0.65) è già disaccoppiato da `tau_polyabs` (ORGANIC 0.25), fitto su righe val general sole.
- **(ii)** Throughput GPU batch=64 **543 sps vs 760** V3.4.0 (−217): overhead PolyabsAdapter.

**Approccio.**
- **(i) Verifica peso polydb-organic sulla backbone condivisa:** l'adapter + polydb-organic spostano le rappresentazioni del backbone a svantaggio di biomaterials ORGANIC? Considerare: bilanciamento del sampling polydb-organic, congelamento parziale della backbone per i dataset general, o un loss che protegga biomaterials ORGANIC. Richiede ri-training per validare.
- **(ii) Profiling/fusione PolyabsAdapter in batch:** l'adapter (fc1→GELU→fc2, ~17k param) è skippato quando `polyabs_mask.any()` è False, ma sulle righe polyabs aggiunge overhead. Profilarne il costo; fondere in batch / kernel fused per recuperare throughput.

**Impatto atteso.** `biomaterials ORGANIC` ≥ 0.947; throughput ≥ 760 sps; p50 ≤ 3.5 ms.
**Sforzo/rischio.** (i) medio (richiede ri-training); (ii) basso-medio (profiling + ottimizzazione).

## Lever 4 — Edge case sulle 6 frasi d'oro

**Problema.** Casi limite notati (golden-200 / frasi di controllo):
- `cisplatin` → predetto **POLYMER** (atteso INORGANIC / CHEM_OR_MAT);
- `collagen-hydroxyapatite` multi-label → manca il label **INORGANIC** atteso;
- `Curcumin-loaded alginate` → span composti/carichi (curcumin loaded in alginate).

**Approccio.** Analizzare le 6 frasi; correzioni mirate (regole/dictionary per `cisplatin`, multi-label per `collagen-hydroxyapatite`, handling span composti per `Curcumin-loaded alginate`). Distinguere errori di **labeling** da errori del **modello**.

**Impatto atteso.** golden-200 strict ↑ (casi limite); robustezza.
**Sforzo/rischio.** Basso (casi isolated), ma attenzione a **non over-adattare su 6 frasi** (rule overfitting); preferire fix generici (es. dizionario Inorganici) a patch ad-hoc.

## Note trasversali

- **Vincoli V3.5.0 da preservare in V3.6.0:** golden-200 ≥ 0.78; GPU p50 ~3.5 ms; carryover original5+biomaterials+nlm-chem val/test **byte-identical**; **zero test leakage** (mining solo su train + dedup vs val/test).
- **Nessun lever è implementato in V3.5.0** — questo file è solo pianificazione.
- **Ordine suggerito:** Lever 3 (recovery regressione + throughput) → Lever 1 (long span) → Lever 2 (pre-training OOV) → Lever 4 (edge case).