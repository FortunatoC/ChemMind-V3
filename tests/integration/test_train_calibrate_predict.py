"""Integration: full train -> calibrate -> retrain/deploy -> predict loop,
in-process via the CLI mains (no subprocess, no GPU)."""

import io
import json
import contextlib
from pathlib import Path

import pytest
import torch

from chemmind.calibration import calibrate, write_calibration
from chemmind.config import ModelConfig, PipelineConfig, TrainConfig
from chemmind.determinism import enable_determinism
from chemmind.ingestion import SourceSpec, ingest, load_examples
from chemmind.model.network import ChemMindNet
from chemmind.training.data import (
    ExampleStore,
    build_dataset_ids,
    make_dataloader,
    split_rows,
)
from chemmind.training.trainer import Trainer

pytestmark = pytest.mark.integration

FIX = Path(__file__).resolve().parents[1] / "fixtures"


def _ingest_fixture(tmp_path) -> list[dict]:
    out = tmp_path / "snap"
    ingest(
        [SourceSpec("bratfix", "brat", path=str(FIX / "brat"))],
        out, PipelineConfig(), n_proc=1,
    )
    return load_examples(out)


def _train_one(tmp_path, run_name: str, rows: list[dict]) -> dict:
    train_rows, val_rows = split_rows(rows, 0.34, 42)  # 3 rows -> 2 train / 1 val
    dataset_ids = build_dataset_ids(rows)
    cfg = TrainConfig(batch_size=4, epochs=1, num_workers=0, device="cpu",
                      save_every_steps=2)
    torch.manual_seed(42)
    model = ChemMindNet()
    trainer = Trainer(
        model, ModelConfig(), cfg,
        ExampleStore(train_rows), ExampleStore(val_rows),
        dataset_ids, tmp_path / run_name,
    )
    return trainer.train()


def test_training_is_bit_exact_and_resume_restores_state(tmp_path):
    enable_determinism(42)
    rows = _ingest_fixture(tmp_path)
    m1 = _train_one(tmp_path, "run1", rows)
    m2 = _train_one(tmp_path, "run2", rows)
    assert m1["final"]["macro_f1"] == m2["final"]["macro_f1"]
    assert m1["final"]["nll"] == m2["final"]["nll"]
    assert m1["final"]["avg_train_loss"] == m2["final"]["avg_train_loss"]
    assert (tmp_path / "run1" / "last_resume.pt").exists()
    assert (tmp_path / "run1" / "best_val.pt").exists()

    # Resume: completed epochs are restored; nothing left to train.
    from chemmind.checkpoint import torch_load
    ckpt = torch_load(tmp_path / "run1" / "last_resume.pt")
    assert ckpt["epoch"] == 1
    assert ckpt["step"] >= 1
    trainer = Trainer(
        ChemMindNet(), ModelConfig(),
        TrainConfig(batch_size=4, epochs=1, num_workers=0, device="cpu"),
        ExampleStore([]), ExampleStore([]), {}, tmp_path / "run3",
        resume_path=tmp_path / "run1" / "last_resume.pt",
    )
    result = trainer.train()
    assert trainer.epoch == 1
    assert result["best_metric"] == ckpt["best_metric"]


def test_calibrate_writes_json(tmp_path):
    enable_determinism(42)
    rows = _ingest_fixture(tmp_path)
    train_rows, val_rows = split_rows(rows, 0.34, 42)
    dataset_ids = build_dataset_ids(rows)
    torch.manual_seed(42)
    model = ChemMindNet()
    cfg = TrainConfig(batch_size=4, epochs=1, num_workers=0, device="cpu")
    trainer = Trainer(
        model, ModelConfig(), cfg,
        ExampleStore(train_rows), ExampleStore(val_rows),
        dataset_ids, tmp_path / "run",
    )
    trainer.train()
    loader = make_dataloader(
        ExampleStore(val_rows), ModelConfig(), cfg, dataset_ids,
        shuffle=False, num_workers=0,
    )
    calib = calibrate(trainer.model, ModelConfig(), loader, "cpu", max_examples=8)
    p = write_calibration(calib, tmp_path / "run" / "calib.json")
    payload = json.loads(p.read_text())
    assert payload["temperature"] > 0
    assert set(payload["thresholds"]) == {"ORGANIC", "INORGANIC", "POLYMER", "CHEM_OR_MAT"}


def test_cli_end_to_end_in_process(tmp_path):
    """ingest -> train -> calibrate -> retrain(deploy) -> predict, via CLI mains."""
    from chemmind.cli import calibrate as calibrate_cli
    from chemmind.cli import ingest as ingest_cli
    from chemmind.cli import predict as predict_cli
    from chemmind.cli import retrain as retrain_cli
    from chemmind.cli import train as train_cli

    data = tmp_path / "snap"
    runs = tmp_path / "runs"
    artifacts = tmp_path / "artifacts"

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = ingest_cli.main([
            "--source", f"bratfix:brat:{FIX / 'brat'}",
            "--out", str(data), "--n-proc", "1", "--chunk-size", "4",
        ])
    assert rc == 0
    report = json.loads(buf.getvalue())
    assert report["n_examples"] > 0

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = train_cli.main([
            "--data", str(data), "--run-root", str(runs), "--mode", "full",
            "--epochs", "1", "--batch-size", "4", "--device", "cpu",
            "--num-workers", "0", "--save-every", "2",
            "--val-ratio", "0.34",  # fixture = 1 doc; stamped split would starve val
        ])
    assert rc == 0
    run_dir = Path(json.loads(buf.getvalue())["run_dir"])
    assert (run_dir / "last_resume.pt").exists()
    assert (run_dir / "best_val.pt").exists()

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = calibrate_cli.main([
            "--run", str(run_dir), "--data", str(data), "--device", "cpu",
        ])
    assert rc == 0
    calib = json.loads(buf.getvalue())
    assert "temperature" in calib and "thresholds" in calib
    assert (run_dir / "calib.json").exists()

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = retrain_cli.main([
            "--data", str(data), "--run-root", str(runs), "--artifacts", str(artifacts),
            "--mode", "full", "--epochs", "1", "--batch-size", "4",
            "--device", "cpu", "--num-workers", "0",
            "--val-ratio", "0.34",
        ])
    assert rc == 0
    retrain_report = json.loads(buf.getvalue())
    assert retrain_report["deployed"] is True
    current = artifacts / "releases" / "current"
    assert current.is_symlink()
    manifest = json.loads((current / "manifest.json").read_text())
    for field in ("code_version", "git_commit", "uv_lock_sha256", "data_snapshot",
                  "taxonomy", "metrics_val", "deterministic"):
        assert field in manifest
    assert manifest["deterministic"] is True
    assert (current / "stoplist.txt").read_text().splitlines()[0] == "acetone"

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = predict_cli.main([
            "--model", str(current / "model.pt"),
            "--calib", str(current / "calib.json"),
            "--text", "TiO2 nanoparticles with Ethanol solvent.",
            "--device", "cpu",
        ])
    assert rc == 0
    prediction = json.loads(buf.getvalue())
    assert isinstance(prediction["entities"], list)
    for ent in prediction["entities"]:
        assert set(ent) == {"start", "end", "surface", "label", "score"}
        assert ent["surface"].lower() != "ethanol"  # stoplist applied


def test_console_scripts_registered():
    from importlib.metadata import entry_points

    names = {ep.name for ep in entry_points(group="console_scripts")}
    assert {
        "chemmind-ingest", "chemmind-train", "chemmind-calibrate",
        "chemmind-retrain", "chemmind-predict",
    } <= names