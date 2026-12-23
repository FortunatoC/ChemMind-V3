#!/usr/bin/env python3
"""End-to-end acceptance check for GATES.md G5.

Drives the five console-script entrypoints over the local BRAT fixture in a
temporary workspace: ingest -> train -> calibrate -> retrain/deploy -> predict.
Prints ``CHEMMIND-G5-E2E-OK`` only after every assertion passes.

Run with: ``uv run python scripts/verify_e2e.py``
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FIXTURES = REPO / "tests" / "fixtures"


def run(cmd: list[str]) -> str:
    print("+", " ".join(str(c) for c in cmd), flush=True)
    result = subprocess.run(cmd, capture_output=True, text=True, cwd=REPO)
    if result.returncode != 0:
        sys.stderr.write(result.stdout)
        sys.stderr.write(result.stderr)
        raise SystemExit(f"FAILED: {' '.join(str(c) for c in cmd)}")
    return result.stdout


def main() -> int:
    venv_bin = Path(sys.executable).parent
    work = Path(tempfile.mkdtemp(prefix="chemmind-e2e-"))
    try:
        data = work / "data"
        runs = work / "runs"
        artifacts = work / "artifacts"

        # 1. Ingest (BRAT fixture, chunked checkpoints).
        out = run([
            venv_bin / "chemmind-ingest",
            "--source", f"bratfix:brat:{FIXTURES / 'brat'}",
            "--out", str(data),
            "--n-proc", "1",
            "--chunk-size", "2",
        ])
        report = json.loads(out)
        assert report["n_examples"] > 0, report
        assert (data / "bratfix" / "_dataset.done").exists(), "missing _dataset.done"
        assert list((data / "bratfix").glob("chunk_*.parquet")), "missing chunks"
        assert list((data / "bratfix").glob("chunk_*.done")), "missing chunk .done"
        assert (data / "conflicts.json").exists(), "missing conflicts.json"
        assert (data / "snapshot_meta.json").exists(), "missing snapshot_meta.json"

        # 2. Train (CPU, deterministic, 1 epoch).
        out = run([
            venv_bin / "chemmind-train",
            "--data", str(data),
            "--run-root", str(runs),
            "--mode", "full",
            "--epochs", "1",
            "--batch-size", "4",
            "--device", "cpu",
            "--num-workers", "0",
            "--save-every", "2",
        ])
        train_report = json.loads(out)
        run_dir = Path(train_report["run_dir"])
        assert (run_dir / "last_resume.pt").exists(), "missing last_resume.pt"
        assert (run_dir / "best_val.pt").exists(), "missing best_val.pt"
        assert (run_dir / "meta.json").exists(), "missing meta.json"

        # 3. Calibrate.
        out = run([
            venv_bin / "chemmind-calibrate",
            "--run", str(run_dir),
            "--data", str(data),
            "--device", "cpu",
        ])
        calib = json.loads(out)
        assert (run_dir / "calib.json").exists(), "missing calib.json"
        assert "temperature" in calib and "thresholds" in calib, calib

        # 4. Retrain full cycle with deploy (first release promotes unconditionally).
        out = run([
            venv_bin / "chemmind-retrain",
            "--data", str(data),
            "--run-root", str(runs),
            "--artifacts", str(artifacts),
            "--mode", "full",
            "--epochs", "1",
            "--batch-size", "4",
            "--device", "cpu",
            "--num-workers", "0",
        ])
        retrain_report = json.loads(out)
        assert retrain_report["deployed"], retrain_report
        releases = artifacts / "releases"
        current = releases / "current"
        assert current.is_symlink(), "current symlink missing"
        manifest = json.loads((current / "manifest.json").read_text())
        for field in ("code_version", "git_commit", "uv_lock_sha256", "data_snapshot",
                      "taxonomy", "metrics_val", "deterministic"):
            assert field in manifest, f"manifest missing {field}"
        assert manifest["deterministic"] is True
        assert manifest["taxonomy"] == ["ORGANIC", "INORGANIC", "POLYMER", "CHEM_OR_MAT"]
        assert (current / "model.pt").exists() and (current / "calib.json").exists()
        assert (current / "stoplist.txt").exists()

        # 5. Predict through the released package.
        out = run([
            venv_bin / "chemmind-predict",
            "--model", str(current / "model.pt"),
            "--calib", str(current / "calib.json"),
            "--text", "TiO2 and Fe3O4 nanoparticles with polystyrene; ethanol as solvent.",
            "--device", "cpu",
        ])
        prediction = json.loads(out)
        assert isinstance(prediction["entities"], list), prediction
        for ent in prediction["entities"]:
            assert set(ent) == {"start", "end", "surface", "label", "score"}, ent
            assert ent["surface"].lower() != "ethanol", "stopword leaked into output"

        print("CHEMMIND-G5-E2E-OK")
        return 0
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())