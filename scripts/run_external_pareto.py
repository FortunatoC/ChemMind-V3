"""Run external models over the Pareto golden sample and emit eval-ready predictions.

Reads ``data/benchmarks/pareto_golden_200.jsonl``, queries an external model
(LLM via an OpenAI-compatible / Gemini endpoint, or a local Hugging Face NER
model) on every sentence, and writes a JSONL that ``scripts/eval_external_preds.py`
consumes directly. Per sentence the runner records the *measured* end-to-end
``latency_ms`` plus the token accounting returned by the backend
(``input_tokens`` / ``output_tokens`` / ``reasoning_tokens``); the eval script
ignores those extra keys, so one file serves both quality and efficiency.

Backends
--------
openai-compat
    Any ``/chat/completions`` endpoint (llama.cpp server, vLLM, OpenRouter, ...).
    ``temperature=0``; ``--thinking low|off`` toggles reasoning effort.
gemini
    Google AI Studio ``generateContent``. Reads ``GEMINI_API_KEY`` from the repo
    ``.env``; ``--thinking low|off`` sets the thinking budget; retries with
    exponential backoff on 429/503 (free-tier rate limits).
hf-ner
    Local Hugging Face NER model on CPU/CUDA (``--device``). GLiNER models use
    the ``gliner`` library; other models run as token-classification. NOTE:
    ``pranav-s/PolymerNER`` was trained on polymerabstracts, so its
    polymerabstracts rows are *in-sample* — mark it as such in the report.

The prompt is a self-contained zero-shot NER task: it carries no ChemMind,
split, or metric context, so a clean subagent (``--export-prompt``) can execute
it without project contamination.

Usage:
    uv run --no-sync python scripts/run_external_pareto.py \
        --backend openai-compat --base-url http://localhost:8080/v1 \
        --model qwen4-35b-a3b --out /tmp/qwen_preds.jsonl
    uv run --no-sync python scripts/run_external_pareto.py \
        --backend gemini --model gemini-helium --out /tmp/gemini_preds.jsonl
    uv run --no-sync python scripts/run_external_pareto.py \
        --backend hf-ner --model pranav-s/PolymerNER --device cpu \
        --out /tmp/polymerner_preds.jsonl
    # export the 200 clean prompts for a context-free subagent (no model call):
    uv run --no-sync python scripts/run_external_pareto.py \
        --backend openai-compat --export-prompt /tmp/prompts.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

GOLDEN_DEFAULT = REPO / "data" / "benchmarks" / "pareto_golden_200.jsonl"
ENV_PATH = REPO / ".env"

# LLM free-text type -> ChemMind class. CHEM_OR_MAT is the umbrella for
# chemical/material entities (the only supervised class on bc5cdr/chemu/
# matscholar); unknown types fall back to it.
_LABEL_MAP = {
    "chemical": "CHEM_OR_MAT", "chem": "CHEM_OR_MAT", "compound": "CHEM_OR_MAT",
    "drug": "CHEM_OR_MAT", "molecule": "CHEM_OR_MAT", "material": "CHEM_OR_MAT",
    "polymer": "POLYMER", "organic": "ORGANIC", "inorganic": "INORGANIC",
}
_DEFAULT_LABEL = "CHEM_OR_MAT"

NER_SYSTEM = (
    "You are a precise named-entity recognition system for chemistry and "
    "materials science. You reply with a single JSON array and nothing else."
)


def _map_label(raw: str) -> str:
    return _LABEL_MAP.get(str(raw).strip().lower(), _DEFAULT_LABEL)


def _map_token_label(raw: str) -> str | None:
    """Map a token-classification label to ChemMind, or None to ignore it.

    Handles BIO/BIOES prefixes and model-specific non-target classes (e.g.
    PolymerNER ``PROP_NAME``/``PROP_VALUE``/``MATERIAL_AMOUNT``, which are not
    chemical/material entities and must not be folded into CHEM_OR_MAT).
    """
    label = str(raw).strip().lower()
    if label in ("", "o", "0", "_"):
        return None
    for prefix in ("b-", "i-", "s-", "e-", "b_", "i_", "s_", "e_"):
        if label.startswith(prefix):
            label = label[len(prefix):]
            break
    if label in ("", "o", "0", "_", "prop_name", "prop_value", "material_amount"):
        return None
    if label in ("polymer", "polymer_family"):
        return "POLYMER"
    if label == "organic":
        return "ORGANIC"
    if label == "inorganic":
        return "INORGANIC"
    if label == "monomer":
        return "CHEM_OR_MAT"
    return _map_label(label)


def build_prompt(record: dict) -> str:
    """Self-contained zero-shot NER prompt (no ChemMind/split/metric context)."""
    tokens = record.get("tokens") or record["text"].split()
    token_lines = "\n".join(f"[{i}] {t}" for i, t in enumerate(tokens))
    return (
        "Identify every chemical compound, drug, material, or polymer in the "
        "sentence below. The sentence is pre-tokenized; each token is shown with "
        "its 0-based index in brackets.\n\n"
        f"Sentence: {record['text']}\n\n"
        f"Tokens:\n{token_lines}\n\n"
        "Reply with ONLY a JSON array (no prose, no code fences). Each element "
        'is an object {"start": <first token index>, "end": <one past the last '
        'token index>, "type": "<label>"} where <label> is one of: chemical, '
        "material, polymer, organic, inorganic. If there are no such entities, "
        "reply with []"
    )


def parse_llm_response(text: str) -> list[dict]:
    """Extract the JSON array from a model reply and map labels to ChemMind classes."""
    start = text.find("[")
    end = text.rfind("]")
    if start == -1 or end <= start:
        return []
    try:
        arr = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return []
    spans: list[dict] = []
    if not isinstance(arr, list):
        return spans
    for item in arr:
        if not isinstance(item, dict):
            continue
        try:
            s = int(item["start"])
            e = int(item["end"])
        except (KeyError, TypeError, ValueError):
            continue
        raw = item.get("type", item.get("label", item.get("entity", "")))
        spans.append({"start": s, "end": e, "label": _map_label(raw)})
    return spans


def _parse_status(text: str) -> tuple[bool, bool]:
    """Whether ``text`` held a parseable JSON array, and whether it had a fence.

    Mirrors ``parse_llm_response``'s first-'[' … last-']' slicing so the runner's
    parse-error accounting agrees with the spans it actually extracts.
    """
    had_fence = "```" in text
    start = text.find("[")
    end = text.rfind("]")
    if start == -1 or end <= start:
        return False, had_fence
    try:
        json.loads(text[start:end + 1])
        return True, had_fence
    except json.JSONDecodeError:
        return False, had_fence


def _http_post_json(url: str, headers: dict, payload: dict, timeout: float = 120.0) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _post_with_backoff(url: str, headers: dict, payload: dict, timeout: float,
                       max_retries: int = 4,
                       retry_statuses: tuple = (429, 500, 502, 503, 504),
                       max_delay: float = 30.0) -> tuple[dict, float]:
    """POST JSON with exponential backoff on transient errors.

    Returns ``(response, elapsed_seconds)``; ``elapsed`` is the *successful*
    attempt's wall time, so transient retries do not inflate the measured
    latency. Raises ``RuntimeError`` if every attempt fails.
    """
    delay = 2.0
    last_err: Exception | None = None
    for _ in range(max_retries):
        t0 = time.perf_counter()
        try:
            resp = _http_post_json(url, headers, payload, timeout)
            return resp, time.perf_counter() - t0
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code not in retry_statuses:
                raise
        except OSError as exc:  # URLError, socket timeout, connection reset
            last_err = exc
        time.sleep(delay)
        delay = min(delay * 2, max_delay)
    raise RuntimeError(f"request failed after {max_retries} attempts: {last_err}")


def load_dotenv(path: Path = ENV_PATH) -> dict:
    """Parse a simple KEY=VALUE .env file (no interpolation, no export)."""
    env: dict = {}
    if not path.exists():
        return env
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        env[key.strip()] = val.strip().strip('"').strip("'")
    return env


class OpenAICompatBackend:
    """Any OpenAI-compatible /chat/completions endpoint, temperature=0."""

    name = "openai-compat"

    def __init__(self, base_url: str, model: str, api_key_env: str | None = None,
                 temperature: float = 0.0, thinking: str = "off", timeout: float = 120.0,
                 max_retries: int = 4):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.thinking = thinking
        self.timeout = timeout
        self.max_retries = max_retries
        self.api_key = os.environ.get(api_key_env, "") if api_key_env else ""

    def predict(self, record: dict) -> tuple[list[dict], dict]:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": NER_SYSTEM},
                {"role": "user", "content": build_prompt(record)},
            ],
            "temperature": self.temperature,
        }
        # Reasoning effort in the endpoint's vocabulary (basalt/vLLM: none/low).
        # Providers that ignore an unsupported value still work.
        payload["reasoning_effort"] = "low" if self.thinking == "low" else "none"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        resp, elapsed = _post_with_backoff(
            f"{self.base_url}/chat/completions", headers, payload,
            self.timeout, max_retries=self.max_retries)
        latency_ms = elapsed * 1000.0
        choice = (resp.get("choices") or [{}])[0]
        content = (choice.get("message") or {}).get("content", "") or ""
        usage = resp.get("usage") or {}
        details = usage.get("completion_tokens_details") or {}
        parse_ok, had_fence = _parse_status(content)
        return parse_llm_response(content), {
            "latency_ms": round(latency_ms, 2),
            "input_tokens": usage.get("prompt_tokens"),
            "output_tokens": usage.get("completion_tokens"),
            "reasoning_tokens": details.get("reasoning_tokens"),
            "finish_reason": choice.get("finish_reason"),
            "parse_ok": parse_ok,
            "had_fence": had_fence,
            "n_raw_chars": len(content),
        }


class GeminiBackend:
    """Google AI Studio generateContent with free-tier retry/backoff."""

    name = "gemini"
    _THINKING_BUDGET = {"off": 0, "low": 1024}

    def __init__(self, model: str, api_key: str, thinking: str = "off",
                 max_retries: int = 6, timeout: float = 120.0):
        self.model = model
        self.api_key = api_key
        self.thinking = thinking
        self.max_retries = max_retries
        self.timeout = timeout

    def predict(self, record: dict) -> tuple[list[dict], dict]:
        url = (f"https://generativelanguage.googleapis.com/v1beta/models/"
               f"{self.model}:generateContent")
        gen_cfg = {"temperature": 0.0}
        budget = self._THINKING_BUDGET.get(self.thinking, 0)
        if budget is not None:
            gen_cfg["thinkingConfig"] = {"thinkingBudget": budget}
        payload = {
            "contents": [{"role": "user", "parts": [{"text": build_prompt(record)}]}],
            "systemInstruction": {"parts": [{"text": NER_SYSTEM}]},
            "generationConfig": gen_cfg,
        }
        headers = {"Content-Type": "application/json", "x-goog-api-key": self.api_key}
        resp, elapsed = _post_with_backoff(url, headers, payload, self.timeout,
                                           max_retries=self.max_retries,
                                           retry_statuses=(429, 503), max_delay=60.0)
        latency_ms = elapsed * 1000.0
        cand = (resp.get("candidates") or [{}])[0]
        parts = (cand.get("content") or {}).get("parts") or []
        content = "".join(p.get("text", "") for p in parts)
        meta = resp.get("usageMetadata") or {}
        parse_ok, had_fence = _parse_status(content)
        return parse_llm_response(content), {
            "latency_ms": round(latency_ms, 2),
            "input_tokens": meta.get("promptTokenCount"),
            "output_tokens": meta.get("candidatesTokenCount"),
            "reasoning_tokens": meta.get("thoughtsTokenCount"),
            "finish_reason": cand.get("finishReason"),
            "parse_ok": parse_ok,
            "had_fence": had_fence,
            "n_raw_chars": len(content),
        }


class HFNERBackend:
    """Local Hugging Face NER model (GLiNER or token-classification) on CPU/CUDA."""

    name = "hf-ner"

    def __init__(self, model: str, device: str = "cpu"):
        self.model = model
        self.device = device
        self._is_gliner = "gliner" in model.lower()
        # Lazily loaded by the optional hf-ner extra (gliner / transformers);
        # typed Any because the concrete class depends on the model.
        self._model: Any = None
        self._tokenizer: Any = None
        self._warmed = False
        # GLiNER zero-shot entity types for chemistry/materials/polymer NER.
        self.entity_types = ["chemical compound", "material", "polymer", "drug"]

    def _load(self) -> None:
        if self._model is not None:
            return
        if self._is_gliner:
            from gliner import GLiNER
            self._model = GLiNER.from_pretrained(self.model)
        else:
            from transformers import AutoModelForTokenClassification, AutoTokenizer
            self._tokenizer = AutoTokenizer.from_pretrained(self.model)
            self._model = AutoModelForTokenClassification.from_pretrained(self.model)
        if hasattr(self._model, "to"):
            self._model = self._model.to(self.device)
        self._model.eval()

    def _predict(self, record: dict) -> list[dict]:
        if self._is_gliner:
            return self._predict_gliner(record)
        return self._predict_token_classification(record)

    def predict(self, record: dict) -> tuple[list[dict], dict]:
        self._load()
        use_cuda = self.device == "cuda"
        if use_cuda:
            import torch
            if not self._warmed:
                # Untimed warmup (kernel/allocator init excluded from latency).
                self._predict(record)
                torch.cuda.synchronize()
                self._warmed = True
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        spans = self._predict(record)
        if use_cuda:
            torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return spans, {
            "latency_ms": round(latency_ms, 2),
            "input_tokens": None, "output_tokens": None, "reasoning_tokens": None,
            "finish_reason": None, "parse_ok": True, "had_fence": False,
            "n_raw_chars": 0,
        }

    def _predict_gliner(self, record: dict) -> list[dict]:
        spans = self._model.predict_entities(record["text"], self.entity_types)
        out = []
        for sp in spans:
            tok_span = _char_span_to_token_span(record, sp["start"], sp["end"])
            if tok_span is not None:
                out.append({"start": tok_span[0], "end": tok_span[1],
                            "label": _map_label(sp.get("label", ""))})
        return out

    def _predict_token_classification(self, record: dict) -> list[dict]:
        import torch
        enc = self._tokenizer(record["text"], return_offsets_mapping=True,
                              return_tensors="pt")
        offset_map = enc.pop("offset_mapping")[0].tolist()
        enc = {k: (v.to(self.device) if torch.is_tensor(v) else v)
               for k, v in enc.items()}
        with torch.no_grad():
            logits = self._model(**enc).logits[0]
        pred_ids = logits.argmax(dim=-1).tolist()
        id2label = self._model.config.id2label
        # Group consecutive tokens of the same mapped class into one span,
        # across whitespace/WordPiece boundaries (aggregation_strategy="simple").
        spans: list[dict] = []
        cur = None
        for pred_id, (os_, oe) in zip(pred_ids, offset_map):
            if oe <= os_:  # special/padding token
                if cur is not None:
                    spans.append(cur)
                    cur = None
                continue
            label = _map_token_label(id2label.get(pred_id, "O"))
            if label is not None:
                if cur is not None and cur["label"] == label:
                    cur["char_end"] = max(cur["char_end"], oe)
                else:
                    if cur is not None:
                        spans.append(cur)
                    cur = {"label": label, "char_start": os_, "char_end": oe}
            elif cur is not None:
                spans.append(cur)
                cur = None
        if cur is not None:
            spans.append(cur)
        out = []
        for sp in spans:
            tok_span = _char_span_to_token_span(record, sp["char_start"], sp["char_end"])
            if tok_span is not None:
                out.append({"start": tok_span[0], "end": tok_span[1],
                            "label": sp["label"]})
        return out


def _golden_token_char_offsets(record: dict) -> list[tuple[int, int] | None]:
    """Character (start, end) offsets of each pre-tokenized token in ``text``.

    Tokens are located sequentially; a token not found yields None (its span is
    then unmappable and skipped).
    """
    text = record["text"]
    tokens = record.get("tokens") or []
    offsets: list[tuple[int, int] | None] = []
    pos = 0
    for tok in tokens:
        idx = text.find(tok, pos)
        if idx == -1:
            offsets.append(None)
        else:
            offsets.append((idx, idx + len(tok)))
            pos = idx + len(tok)
    return offsets


def _char_span_to_token_span(record: dict, char_start: int, char_end: int):
    """Map a character span to the (first, last+1) golden-token indices it covers."""
    offsets = _golden_token_char_offsets(record)
    first = last = None
    for i, off in enumerate(offsets):
        if off is None:
            continue
        ts, te = off
        # Overlap (touching counts) between the token and the char span.
        if ts < char_end and char_start < te:
            if first is None:
                first = i
            last = i
    if first is None or last is None:
        return None
    return first, last + 1


def load_golden(path: Path) -> list[dict]:
    records = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            records.append(json.loads(line))
    return records


def export_prompts(records: list[dict], out_path: Path) -> None:
    """Write the clean zero-shot prompts (id + prompt) for a context-free runner."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps({"id": rec["id"], "prompt": build_prompt(rec)},
                                ensure_ascii=False) + "\n")
    print(f"wrote {len(records)} prompts to {out_path}")


def run_golden(records: list[dict], backend, out_path: Path, resume: bool = False,
               workers: int = 1) -> dict:
    """Query ``backend`` on every record; write eval-ready JSONL + a summary.

    With ``resume``, ids already present in ``out_path`` are kept verbatim and
    only the remaining records are queried; the file is rewritten with the old
    plus the new rows. ``workers`` > 1 issues independent per-sentence requests
    concurrently (each row keeps its own measured latency/token usage); rows are
    appended as they complete and flushed per row. The summary aggregates the
    whole file.
    """
    done_ids: set[str] = set()
    existing_lines: list[str] = []
    if resume and out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    done_ids.add(json.loads(line)["id"])
                except (json.JSONDecodeError, KeyError):
                    continue
                existing_lines.append(line)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    new_count = 0

    def _query(rec: dict) -> dict:
        spans, usage = backend.predict(rec)
        row = {"id": rec["id"], "predictions": spans}
        row.update({k: usage.get(k) for k in
                    ("latency_ms", "input_tokens", "output_tokens", "reasoning_tokens",
                     "finish_reason", "parse_ok", "had_fence", "n_raw_chars")})
        return row

    remaining = [rec for rec in records if rec["id"] not in done_ids]
    with out_path.open("w", encoding="utf-8") as fh:
        for line in existing_lines:
            fh.write(line + "\n")
        fh.flush()
        if workers > 1:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = {pool.submit(_query, rec): rec for rec in remaining}
                for fut in as_completed(futures):
                    row = fut.result()
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    fh.flush()
                    new_count += 1
        else:
            for rec in remaining:
                row = _query(rec)
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()
                new_count += 1
    all_rows = [json.loads(line) for line in
                out_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    latencies = sorted(r["latency_ms"] for r in all_rows
                       if r.get("latency_ms") is not None)

    def _pct(p: float):
        if not latencies:
            return None
        k = (len(latencies) - 1) * p
        f = int(k)
        c = min(f + 1, len(latencies) - 1)
        if f == c:
            return round(latencies[f], 2)
        return round(latencies[f] * (c - k) + latencies[c] * (k - f), 2)

    n_parse_tracked = sum(1 for r in all_rows if r.get("parse_ok") is not None)
    n_parse_errors = sum(1 for r in all_rows if r.get("parse_ok") is False)
    summary = {
        "backend": getattr(backend, "name", type(backend).__name__),
        "n_examples": len(all_rows),
        "resumed": len(done_ids),
        "new_this_run": new_count,
        "mean_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else None,
        "latency_p50_ms": _pct(0.50),
        "latency_p95_ms": _pct(0.95),
        "n_parse_errors": n_parse_errors,
        "parse_error_rate": (round(n_parse_errors / n_parse_tracked, 4)
                             if n_parse_tracked else None),
        "total_input_tokens": sum(r.get("input_tokens") or 0 for r in all_rows),
        "total_output_tokens": sum(r.get("output_tokens") or 0 for r in all_rows),
        "total_reasoning_tokens": sum(r.get("reasoning_tokens") or 0 for r in all_rows),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def make_backend(args) -> object:
    if args.backend == "openai-compat":
        if not args.base_url:
            raise SystemExit("error: --backend openai-compat requires --base-url")
        return OpenAICompatBackend(
            base_url=args.base_url, model=args.model, api_key_env=args.api_key_env,
            temperature=args.temperature, thinking=args.thinking,
        )
    if args.backend == "gemini":
        api_key = os.environ.get("GEMINI_API_KEY") or load_dotenv().get("GEMINI_API_KEY", "")
        if not api_key:
            raise SystemExit("error: GEMINI_API_KEY not set (env or .env)")
        return GeminiBackend(model=args.model, api_key=api_key, thinking=args.thinking)
    if args.backend == "hf-ner":
        return HFNERBackend(model=args.model, device=args.device)
    raise SystemExit(f"error: unknown backend {args.backend!r}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="run_external_pareto")
    parser.add_argument("--golden", default=str(GOLDEN_DEFAULT),
                        help="golden sample JSONL (default: pareto_golden_200.jsonl)")
    parser.add_argument("--backend", required=True,
                        choices=["openai-compat", "gemini", "hf-ner"])
    parser.add_argument("--model", required=True, help="model name / endpoint id")
    parser.add_argument("--out", default=None, help="predictions JSONL output")
    parser.add_argument("--resume", action="store_true",
                        help="keep ids already in --out and query only the remaining ones")
    parser.add_argument("--workers", type=int, default=1,
                        help="concurrent per-sentence requests (default 1, sequential)")
    parser.add_argument("--export-prompt", default=None,
                        help="write the clean prompts to this path and exit (no model call)")
    # openai-compat
    parser.add_argument("--base-url", default=None, help="OpenAI-compatible base URL")
    parser.add_argument("--api-key-env", default=None,
                        help="env var holding the API key (openai-compat)")
    parser.add_argument("--temperature", type=float, default=0.0)
    # shared reasoning/thinking control
    parser.add_argument("--thinking", default="off", choices=["low", "off"],
                        help="reasoning/thinking effort (openai-compat, gemini)")
    # gemini
    # (key read from GEMINI_API_KEY env or .env)
    # hf-ner
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    args = parser.parse_args(argv)

    records = load_golden(Path(args.golden))
    if not records:
        raise SystemExit(f"error: no records in {args.golden}")

    if args.export_prompt:
        export_prompts(records, Path(args.export_prompt))
        return 0

    if not args.out:
        raise SystemExit("error: --out is required unless --export-prompt is given")
    backend = make_backend(args)
    run_golden(records, backend, Path(args.out), resume=args.resume,
               workers=max(1, args.workers))
    return 0


if __name__ == "__main__":
    sys.exit(main())