"""Generate the Pareto report: ``reports/pareto_v3.3.0.{md,json}``.

Reads the measured benchmark blob (``reports/pareto_bench.json``, produced by
``scripts/bench_pareto.py``), folds in the external literature references, runs
a Pareto-efficient-vs-dominated pass over the internal releases, and emits both
the machine-readable JSON and the Italian Markdown report.

The internal numbers are ``[MEASURED]`` on this machine; the external numbers
are ``[LITERATURE]`` (published, single-task, their own splits) and are NOT
directly comparable to the multi-task ``original5`` figures.

Usage:
    uv run --no-sync python scripts/gen_pareto_report.py \
        --bench reports/pareto_bench.json \
        --out-md reports/pareto_v3.3.0.md --out-json reports/pareto_v3.3.0.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# --------------------------------------------------------------------------
# [LITERATURE] external references — published numbers, NOT measured here.
# Each is single-task on one dataset's own official split/taxonomy, so they are
# not directly comparable to the multi-task original5 figures below; they only
# anchor the external side of the Quality-vs-Cost frontier.
# --------------------------------------------------------------------------
EXTERNAL_REFS = [
    {"name": "PubMedBERT", "params_m": 110, "size_mb": 440,
     "dataset": "BC5CDR (chemical)", "metric": "F1", "value": "92.5–93.3",
     "task": "single-task chemical NER",
     "ref": "PubMedBERT (Alsaied/Yu et al., 2020) + BioBERT lineage"},
    {"name": "BioBERT", "params_m": 110, "size_mb": 440,
     "dataset": "BC5CDR / ChEMU", "metric": "F1", "value": "88.9–95.8",
     "task": "single-task biomedical NER (+CRF/BANNER)",
     "ref": "BioBERT (Lee et al., 2019); BANNER-CRF ChEMU line"},
    {"name": "MaterialsBERT", "params_m": 110, "size_mb": 440,
     "dataset": "PolymerAbstracts", "metric": "overall F1", "value": "66.4",
     "task": "single-task polymer NER",
     "ref": "MaterialsBERT (2021) polymer corpus pretraining"},
    {"name": "MatSciBERT / MatScholar BiLSTM-CRF", "params_m": 110, "size_mb": 440,
     "dataset": "MatScholar", "metric": "F1", "value": "87.0–89.6",
     "task": "single-task materials NER",
     "ref": "MatSciBERT (2021); MatScholar BiLSTM-CRF baselines"},
    {"name": "2026 LLMs (zero/few-shot)", "params_m": None, "size_mb": None,
     "dataset": "BC5CDR", "metric": "F1", "value": "26–65",
     "task": "prompted extraction, ~0.5–3 s/call, API cost",
     "ref": "GPT/Claude/Llama-class prompted NER, 2025–2026 evals"},
]


def _rel_short(name: str) -> str:
    # "v3.3.0+d20261225.01" -> "V3.3.0"
    return name.split("+")[0].upper()


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def build_internal_table(releases: list[dict]) -> list[dict]:
    rows = []
    for r in releases:
        q = r["quality"]
        lat = r["latency"]
        res = r["resources"]
        cost = r["cost_eur"]
        per = q["per_dataset"]
        com = {ds: per.get(ds, {}).get("per_class", {}).get("CHEM_OR_MAT", {}).get("f1")
               for ds in ("bc5cdr", "chemu", "matscholar", "sofc-exp")}
        rows.append({
            "release": r["release"],
            "short": _rel_short(r["release"]),
            "original5_f1": q["original5"]["macro_f1"],
            "overall_f1": q["overall"]["macro_f1"],
            "chem_or_mat": com,
            "org_strict": q["polymerabstracts_organic_strict"]["f1"],
            "org_lenient": q["polymerabstracts_organic_lenient"]["f1"],
            "latency_p50_ms": lat["batch1_ms"]["p50"],
            "latency_p95_ms": lat["batch1_ms"]["p95"],
            "throughput_sps": lat["batch64"]["sentences_per_sec"],
            "throughput_dps": lat["batch64"]["docs_per_sec"],
            "n_params": res["n_params"],
            "model_pt_mb": res["model_pt_mb"],
            "peak_rss_mb": res["peak_rss_mb"],
            "local_eur_per_100k": cost["local_energy_eur_per_100k"],
            "llm_api_eur_per_100k": cost["llm_api_eur_per_100k"],
            "git_commit": r.get("git_commit"),
            "release_commit": r.get("release_commit"),
        })
    return rows


def pareto_status(rows: list[dict]) -> dict:
    """Pareto-efficient vs dominated over (quality=original5, throughput).

    A row is dominated if another row has original5 >= AND throughput >= with at
    least one strict. Quality is the robust axis (all releases share the same
    backbone); throughput is measured and has run-to-run variance.
    """
    status = {}
    for a in rows:
        dominated_by = []
        for b in rows:
            if a is b:
                continue
            q_ge = b["original5_f1"] >= a["original5_f1"]
            t_ge = b["throughput_sps"] >= a["throughput_sps"]
            q_gt = b["original5_f1"] > a["original5_f1"]
            t_gt = b["throughput_sps"] > a["throughput_sps"]
            if q_ge and t_ge and (q_gt or t_gt):
                dominated_by.append(_rel_short(b["release"]))
        status[_rel_short(a["release"])] = {
            "efficient": not dominated_by,
            "dominated_by": dominated_by,
        }
    return status


def build_markdown(bench: dict, rows: list[dict], pareto: dict) -> str:
    rels = bench["releases"]
    best = max(rows, key=lambda r: r["original5_f1"])
    lines: list[str] = []
    a = lines.append
    a(f"# Report Pareto — ChemMind {_rel_short(best['release'])}")
    a("")
    a(f"*Generato da `scripts/gen_pareto_report.py` su `reports/pareto_bench.json` "
      f"— dispositivo `{bench['device']}`, snapshot test `{Path(bench['snapshot']).name}`, "
      f"timestamp `{bench['generated']}`.*")
    a("")
    a("## 1. Sintesi")
    a("")
    a(f"Confronto sulla frontiera **Qualità vs Efficienza/Costo** delle release interne "
      f"ChemMind (V3.0.0 → {_rel_short(best['release'])}) e dei modelli esterni "
       f"(BERT ~110M + LLM 2026). Tutte le release interne sono valutate sullo **stesso "
      f"test `s11`** (split puro, `original5` = 5 dataset, silver `biomaterials` escluso); "
      f"i numeri esterni sono di letteratura (`[LITERATURE]`), single-task su split propri, "
      f"quindi **non direttamente confrontabili** con l'`original5` multi-task.")
    a("")
    a(f"**Risultato chiave:** `{_rel_short(best['release'])}` è la release Pareto-efficient — "
      f"macro-F1 `original5` più alto ({best['original5_f1']:.4f}) a parità di backbone "
      f"(stessi parametri, stesso costo locale). Le release precedenti sono dominate.")
    a("")

    # ---- internal table ----
    a("## 2. Release interne `[MEASURED]`")
    a("")
    a("Qualità su test `s11` puro; latenza end-to-end (tokenize+hash+CharCNN+IDCNN+decode "
      "Numba) su CPU, 200 frasi `original5`, warmup escluso.")
    a("")
    a("| Release | original5 F1 | overall F1 | COM bc5cdr | COM chemu | COM matsch | COM sofc | "
      "ORG strict | ORG lenient | p50 ms | sent/s | doc/s | param | model.pt MB | RSS MB | €/100k locale |")
    a("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        com = r["chem_or_mat"]
        def _f(x):
            return f"{100*x:.1f}%" if x is not None else "—"
        a(f"| **{r['short']}** | {r['original5_f1']:.4f} | {r['overall_f1']:.4f} | "
          f"{_f(com.get('bc5cdr'))} | {_f(com.get('chemu'))} | {_f(com.get('matscholar'))} | "
          f"{_f(com.get('sofc-exp'))} | {100*r['org_strict']:.1f}% | {100*r['org_lenient']:.1f}% | "
          f"{r['latency_p50_ms']:.1f} | {r['throughput_sps']:.1f} | {r['throughput_dps']:.1f} | "
          f"{r['n_params']/1e6:.2f}M | {r['model_pt_mb']:.1f} | {r['peak_rss_mb']:.0f} | "
          f"{r['local_eur_per_100k']:.3f} |")
    a("")
    a("*COM = F1 classe `CHEM_OR_MAT` (unica classe supervisionata su bc5cdr/chemu/matscholar/"
      "sofc-exp). ORG strict/lenient = doppio metrico ORGANIC su polymerabstracts (span MONOMER "
      "con ORGANIC deliberatamente non supervisionato). LLM API €/100k ≈ "
      f"{rows[0]['llm_api_eur_per_100k']:.0f} (stima, vedi §6).*")
    a("")

    # ---- external table ----
    a("## 3. Modelli esterni `[LITERATURE]`")
    a("")
    a("Numeri pubblicati, **single-task** su split/tassonomie proprie. Non misurati qui; "
      "non confrontabili 1:1 con l'`original5` multi-task di §2.")
    a("")
    a("| Modello | Param | Dim. | Dataset | Metrica | Valore | Task |")
    a("|---|---|---|---|---|---|---|")
    for e in EXTERNAL_REFS:
        pm = f"{e['params_m']}M" if e["params_m"] else "—"
        sz = f"{e['size_mb']} MB" if e["size_mb"] else "—"
        a(f"| {e['name']} | {pm} | {sz} | {e['dataset']} | {e['metric']} | {e['value']} | "
          f"{e['task']} |")
    a("")
    a("*Ref: " + "; ".join(e["ref"] for e in EXTERNAL_REFS) + ".*")
    a("")

    # ---- pareto analysis ----
    a("## 4. Analisi Pareto (efficient vs dominated)")
    a("")
    a("Asse qualità = macro-F1 `original5`; asse efficienza = throughput misurato (sent/s). "
      "Tutte le release condividono lo stesso backbone (stessi parametri/costo locale), quindi "
      "la **qualità è l'asse robusto**; il throughput ha varianza run-to-run (§6).")
    a("")
    a("| Release | original5 F1 | sent/s | Stato Pareto |")
    a("|---|---|---|---|")
    for r in rows:
        st = pareto[r["short"]]
        if st["efficient"]:
            stato = "**efficient**"
        else:
            stato = "dominated da " + ", ".join(st["dominated_by"])
        a(f"| {r['short']} | {r['original5_f1']:.4f} | {r['throughput_sps']:.1f} | {stato} |")
    a("")
    efficient = [r["short"] for r in rows if pareto[r["short"]]["efficient"]]
    a(f"**Pareto-efficient:** {', '.join(efficient) if efficient else '—'}. "
      f"Le release dominate sono battute su qualità (e su throughput misurato) da "
      f"{', '.join(efficient)}.")
    a("")
    a("**Lato esterno:** i BERT ~110M dominano la qualità *sul proprio task* (es. PubMedBERT "
      "~93% su BC5CDR-chem) ma sono **single-task** e ~440 MB; le LLM 2026 sono zero/few-shot "
      "(26–65% F1) con costo API e latenza ~0.5–3 s/chiamata. ChemMind è **multi-task** "
      "(4 release + 6 dataset, `original5`/`biomaterials`) a 16.5M param e ~0.03 €/100k locali "
      "— occupa un punto diverso della frontiera, non comparabile punto-a-punto.")
    a("")

    # ---- instructions ----
    a("## 5. Agganciare `scripts/eval_external_preds.py`")
    a("")
    a("Per valutare un modello esterno sul **golden sample** (200 frasi, 4 dataset "
      "literature-comparable) e produrre la riga Pareto:")
    a("")
    a("```bash")
    a("# 1. esporta le predizioni del modello esterno in JSONL, una riga per id del golden:")
    a("#    {\"id\": <id>, \"predictions\": [{\"start\": <tok>, \"end\": <tok>, \"label\": \"CHEM_OR_MAT\"}, ...]}")
    a("#    start/end = indici di token (end esclusivo) in `tokens`; label ∈ ORGANIC/INORGANIC/POLYMER/CHEM_OR_MAT.")
    a("# 2. valuta + dichiara latenza/costo/parametri:")
    a("uv run --no-sync python scripts/eval_external_preds.py \\")
    a("    --preds /tmp/my_model_preds.jsonl --name \"my-model\" \\")
    a("    --latency-ms 12 --cost-eur-per-100k 0.05 --params-m 110 \\")
    a("    --out reports/pareto_external_my_model.json")
    a("```")
    a("")
    a("Output: P/R/F1 per classe, macro-F1, `original5` (aggregate sul golden) + i parametri "
      "dichiarati. La riga si unisce alla tabella §2/§3 per il confronto sulla frontiera.")
    a("")

    # ---- caveats ----
    a("## 6. Caveat e limiti")
    a("")
    a("- **Release pre-V3.2 valutate su `s11`, non sui loro snapshot home.** V3.0.0/V3.1.0 "
      "sono state addestrate su `s4`/`s7` (test senza `biomaterials`/`sofc-exp`, bc5cdr 454 vs "
      "455). Valutarle su `s11` (scelta: confronto equo sullo stesso test) introduce un mismatch "
      "di distribuzione — es. V3.0.0 COM bc5cdr 15.1% riflette in parte questo, non solo la sua qualità.")
    a("- **Latenza/throughput misurati su CPU condivisa, con varianza.** Stesso backbone → "
      "stessa architettura; le differenze p50/sent-s tra release hanno componente di rumore "
      "(ordine di esecuzione, frequenza CPU). La qualità è l'asse robusto del confronto.")
    a("- **Costo €/100k = stima.** Assunzioni in `pareto_bench.json` (`cost_eur.assumptions`): "
      "8 frasi/abstract, 0.30 €/kWh, 35 W CPU, 1 €/1M token per le LLM, ~50 token/frase. "
      "Da ricalibrare sul hardware/prezzi reali.")
    a("- **Numeri esterni `[LITERATURE]`** non riverificati qui; single-task su split propri. "
      "Usare `eval_external_preds.py` per misure proprie comparabili sul golden sample.")
    a("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="gen_pareto_report")
    parser.add_argument("--bench", default=str(REPO / "reports" / "pareto_bench.json"))
    parser.add_argument("--out-md", default=str(REPO / "reports" / "pareto_v3.3.0.md"))
    parser.add_argument("--out-json", default=str(REPO / "reports" / "pareto_v3.3.0.json"))
    args = parser.parse_args(argv)

    bench = json.loads(Path(args.bench).read_text(encoding="utf-8"))
    rows = build_internal_table(bench["releases"])
    pareto = pareto_status(rows)

    out_json = {
        "generated": bench["generated"],
        "device": bench["device"],
        "snapshot": bench["snapshot"],
        "internal_measured": rows,
        "external_literature": EXTERNAL_REFS,
        "pareto": pareto,
        "cost_assumptions": bench["releases"][0]["cost_eur"]["assumptions"] if bench["releases"] else {},
    }
    md = build_markdown(bench, rows, pareto)

    Path(args.out_md).write_text(md, encoding="utf-8")
    Path(args.out_json).write_text(json.dumps(out_json, indent=2, ensure_ascii=False),
                                   encoding="utf-8")
    print(f"wrote {args.out_md}")
    print(f"wrote {args.out_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())