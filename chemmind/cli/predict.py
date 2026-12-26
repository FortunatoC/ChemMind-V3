"""``chemmind-predict`` — entity extraction over raw text with calibrated decoding."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from chemmind.checkpoint import read_json, torch_load
from chemmind.cli.common import bootstrap
from chemmind.config import ModelConfig
from chemmind.decoding import decode, logits_to_probs, prune_spans_by_mention
from chemmind.model.network import ChemMindNet
from chemmind.taxonomy import CLASS_TO_INDEX
from chemmind.text import (
    is_solvent_stopword,
    normalize_unicode,
    split_sentences,
    token_features,
    tokenize,
)
from chemmind.training.data import collate_fn


def load_model_and_config(model_path: Path):
    ckpt = torch_load(model_path)
    if isinstance(ckpt, dict) and "model" in ckpt:
        state = ckpt["model"]
        cfg_dict = ckpt.get("config", {}).get("model", {})
    else:  # bare state dict
        state = ckpt
        cfg_dict = {}
    return ChemMindNet(ModelConfig.from_dict(cfg_dict)), state


def predict_text(text: str, model, model_cfg: ModelConfig, device: str, temperature: float,
                 tau: np.ndarray, mode: str, epsilon: float | None,
                 polyabs: bool = False) -> list[dict]:
    import torch

    norm = normalize_unicode(text)
    sentences = split_sentences(norm)
    rows: list[dict] = []
    active_sentences: list = []
    for sent in sentences:
        tokens = tokenize(sent.text)
        if not tokens:
            continue
        active_sentences.append(sent)
        buckets, byte_ids = token_features(tokens, model_cfg.num_buckets, model_cfg.max_bytes)
        rows.append(
            {
                "id": "predict",
                "dataset": "predict",
                "text": sent.text,
                "char_offset": sent.char_offset,
                "tokens": [t.text for t in tokens],
                "token_starts": [t.start for t in tokens],
                "token_ends": [t.end for t in tokens],
                "buckets": buckets,
                "byte_ids": byte_ids,
                "span_starts": [],
                "span_ends": [],
                "span_labels": [],
                "tier_weight": 1.0,
            }
        )
    if not rows:
        return []
    batch = collate_fn(
        rows, model_cfg.l_max, model_cfg.max_bytes, {}, model_cfg.num_dataset_biases
    )
    batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
    model.eval()
    # V3.5: --schema polyabs routes every sentence through the PolyabsAdapter
    # (adapter trained on polymer-abstract ORGANIC); general keeps the shared
    # SpanClassifier (V3.4.0 path).
    polyabs_mask = None
    if polyabs and getattr(model, "polyabs_head", None) is not None:
        polyabs_mask = torch.ones(len(rows), dtype=torch.bool, device=device)
    with torch.no_grad():
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            out = model(batch["buckets"], batch["byte_ids"], batch["seq_len"], None,
                        polyabs_mask=polyabs_mask)
    probs = logits_to_probs(out.span_logits, temperature)
    span_mask = out.span_mask.cpu().numpy()
    if epsilon is not None and epsilon > 0:
        # epsilon == 0.0 (default) disables pruning: validation/calibration never
        # prune, so predict must not either (eval/predict parity). MentionnessHead
        # stays an auxiliary training loss.
        mention_probs = torch.sigmoid(out.mention_logits).squeeze(-1).cpu().numpy()
        span_mask = prune_spans_by_mention(span_mask, mention_probs, model_cfg.l_max, epsilon)
    entities = decode(
        probs, span_mask, batch["seq_len"].cpu().numpy(), model_cfg.l_max, mode=mode,
        thresholds=tau if mode == "threshold" else None,
    )

    results: list[dict] = []
    for sent_i, ents in enumerate(entities):
        sent = active_sentences[sent_i]
        row = rows[sent_i]
        for ent in ents:
            if ent.start >= len(row["tokens"]) or ent.end > len(row["tokens"]):
                continue
            cs = sent.char_offset + row["token_starts"][ent.start]
            ce = sent.char_offset + row["token_ends"][ent.end - 1]
            surface = norm[cs:ce]
            if is_solvent_stopword(surface):
                continue
            results.append(
                {"start": cs, "end": ce, "surface": surface, "label": ent.label,
                 "score": round(ent.score, 6)}
            )
    results.sort(key=lambda e: (e["start"], e["end"], e["label"]))
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="chemmind-predict",
        description="Predict chemical entities from text (JSON on stdout).",
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--text", help="single text to analyse")
    group.add_argument("--input", type=Path,
                       help="JSONL file; each line {\"text\": ...} or a plain string")
    parser.add_argument("--model", type=Path, default=None,
                        help="checkpoint or release model.pt (default: "
                            "artifacts/releases/current/model.pt)")
    parser.add_argument("--calib", type=Path, default=None,
                        help="calib.json (default: with the release model, "
                            "artifacts/releases/current/calib.json; else none -> "
                            "T=1.0, tau=0.5)")
    parser.add_argument("--mode", choices=["threshold", "disjoint"], default="threshold")
    parser.add_argument("--schema", choices=["general", "polyabs"], default="general",
                        help="general: shared SpanClassifier (V3.4.0 path). polyabs: route "
                             "through the PolyabsAdapter (needs use_polyabs_head=True) and "
                             "use calib thresholds_polyabs.")
    parser.add_argument("--epsilon", type=float, default=0.0,
                        help="mentionness pruning threshold; 0.0 (default) disables "
                            "pruning for eval/predict parity (never 0.5: it nullifies "
                            "bc5cdr recall, dropping ~94pct of its gold tokens)")
    parser.add_argument("--temperature", type=float, default=None,
                        help="override T_c from calib")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    args = parser.parse_args(argv)

    bootstrap()
    import torch

    device = args.device if args.device != "auto" else (
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    model_path = args.model
    calib_path = args.calib
    if model_path is None:
        # Default to the deployed release for deterministic calibrated inference.
        model_path = Path("artifacts") / "releases" / "current" / "model.pt"
        if calib_path is None:
            release_calib = Path("artifacts") / "releases" / "current" / "calib.json"
            if release_calib.exists():
                calib_path = release_calib
    if not model_path.exists():
        print(f"error: no model at {model_path}; pass --model or build a release "
              "under artifacts/releases/current", file=sys.stderr)
        return 2
    model, state = load_model_and_config(model_path)
    model_cfg = model.config
    model.load_state_dict(state)
    model.to(device)

    temperature = args.temperature
    tau = np.full(len(CLASS_TO_INDEX), 0.5, dtype=np.float32)
    if args.schema == "polyabs" and getattr(model, "polyabs_head", None) is None:
        print("error: --schema polyabs requires a model trained with "
              "use_polyabs_head=True (this checkpoint has no PolyabsAdapter)",
              file=sys.stderr)
        return 2
    if calib_path is not None:
        calib = read_json(calib_path)
        if temperature is None:
            # calib["temperature"] may be a scalar or a per-class (C,) list.
            temperature = calib.get("temperature", 1.0)
        thresholds = calib.get("thresholds", {})
        if args.schema == "polyabs":
            thresholds = calib.get("thresholds_polyabs", thresholds)
        for cls, value in thresholds.items():
            if cls in CLASS_TO_INDEX:
                tau[CLASS_TO_INDEX[cls]] = float(value)
    if temperature is None:
        temperature = 1.0

    if args.text is not None:
        texts = [args.text]
    else:
        texts = []
        for line in args.input.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
                texts.append(payload["text"] if isinstance(payload, dict) else str(payload))
            except json.JSONDecodeError:
                texts.append(line)

    all_entities: list[dict] = []
    for text in texts:
        all_entities.extend(
            predict_text(
                text, model, model_cfg, device, temperature, tau, args.mode,
                None if args.epsilon < 0 else args.epsilon,
                polyabs=(args.schema == "polyabs"),
            )
        )
    print(json.dumps({"n_entities": len(all_entities), "entities": all_entities},
                     indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())