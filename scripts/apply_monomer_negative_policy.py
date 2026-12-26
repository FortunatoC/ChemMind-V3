"""Apply the CV-informed MONOMER-negative policy to an s13 snapshot.

The 5-fold head-only CV (reports/cv_monomer_policy.json) showed that teaching
the PolyabsAdapter ORGANIC=0 on monomer / CHEM_OR_MAT spans — instead of leaving
ORGANIC ignored there — lifts strict ORGANIC span F1 from 0.537 to 0.786
(+0.249, precision 0.22-0.54 -> 0.77-0.92). Ignoring ORGANIC on those spans
under-supervises the adapter: it never learns "monomer surface != ORGANIC", so
it over-predicts ORGANIC (low precision).

This un-ignores ORGANIC on polymerabstracts TRAIN rows only:
  * val/test rows are untouched -> the byte-identical-to-s12 invariant holds;
  * the general head is unaffected: polymerabstracts rows are polyabs rows, so
    the classifier's ORGANIC channel is detached for them (adapter-only
    supervision), keeping the V3.4.0 strict-safe behaviour on the general head;
  * class weights are unchanged (they are computed from gold ``span_labels``,
    not from ``span_ignored``).

Idempotent: re-running on an already-patched snapshot is a no-op.
"""
import json
import sys
from pathlib import Path

REPO = Path("/home/pc/Documenti/Workspace/ChemMind-V3")
sys.path.insert(0, str(REPO))
from chemmind.config import PipelineConfig
from chemmind.ingestion.pipeline import _write_dataset_chunks, load_examples


def _org_ignored(rows):
    return sum(
        1 for r in rows for ign in (r.get("span_ignored") or []) if "ORGANIC" in ign
    )


def _sig(rows):
    return sorted(
        json.dumps({k: r[k] for k in sorted(r)}, sort_keys=True, default=str)
        for r in rows
    )


def apply(snapshot: Path, dataset: str = "polymerabstracts") -> None:
    ds_dir = snapshot / dataset
    pipe_cfg = PipelineConfig()

    rows = load_examples(ds_dir)
    train = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "val"]
    test = [r for r in rows if r["split"] == "test"]
    val_sig_before, test_sig_before = _sig(val), _sig(test)
    print(
        f"[before] train ORGANIC-ignored={_org_ignored(train)} "
        f"val={_org_ignored(val)} test={_org_ignored(test)}",
        flush=True,
    )

    n_un = 0
    for r in rows:
        if r.get("split") != "train":
            continue
        si = r.get("span_ignored")
        if not si:
            continue
        n_un += sum(1 for ign in si if "ORGANIC" in ign)
        r["span_ignored"] = [[c for c in ign if c != "ORGANIC"] for ign in si]
    print(f"[patch] un-ignored ORGANIC on {n_un} train spans", flush=True)

    done = ds_dir / "_dataset.done"
    if done.exists():
        done.unlink()  # _write_dataset_chunks skips complete datasets
    n = _write_dataset_chunks(rows, dataset, ds_dir, pipe_cfg.chunk_size)
    print(f"[write] rewrote {n} rows", flush=True)

    after = load_examples(ds_dir)
    a_train = [r for r in after if r["split"] == "train"]
    a_val = [r for r in after if r["split"] == "val"]
    a_test = [r for r in after if r["split"] == "test"]
    print(
        f"[after]  train ORGANIC-ignored={_org_ignored(a_train)} "
        f"val={_org_ignored(a_val)} test={_org_ignored(a_test)}",
        flush=True,
    )
    assert _sig(a_val) == val_sig_before, "val rows changed!"
    assert _sig(a_test) == test_sig_before, "test rows changed!"
    assert _org_ignored(a_train) == 0, "train still has ORGANIC-ignored spans!"
    print("[verify] val/test byte-identical, train ORGANIC fully un-ignored: OK",
          flush=True)


if __name__ == "__main__":
    snap = Path(sys.argv[1]) if len(sys.argv) > 1 else (
        REPO / "data/processed/s13_2026.12.26_1b4dff"
    )
    apply(snap)