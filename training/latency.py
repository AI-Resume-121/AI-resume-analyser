"""Per-document latency and INR per document: tagger, rule baseline, LLM.

    python training/latency.py

Validation documents only; prints timings and costs, never text.

* **Tagger** - the real inference path per document: tokenise, chunk (200
  word-pieces, 40 overlap), one forward pass over that document's chunks,
  decode BIO, merge overlaps. Measured with ``distilbert-base-uncased`` and a
  freshly initialised 3-label head: latency depends on the architecture and
  input length, not on the weights, so this times exactly what a trained
  checkpoint would do without retraining one. Same precision as evaluation
  (fp32 under ``no_grad``). The first 5 documents warm the GPU and are excluded.
* **Rule baseline** - the post-D25 union baseline, ``predict()`` per document
  on CPU. The one-off index build is reported separately.
* **LLM** - read from ``llm_zeroshot_v2_val.json``: wall-clock time of each
  paid call, and the ledger cost divided by documents.

INR per document is API spend only. Local GPU and CPU time is reported as
INR 0.00 marginal: electricity and hardware are not costed, and that is stated
rather than hidden.
"""

from __future__ import annotations

import json
import platform
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import torch  # noqa: E402

from app.core.config import PROJECT_ROOT  # noqa: E402
from app.skills.normalizer import load_alias_map  # noqa: E402
from app.skills.rule_baseline import RuleBaseline  # noqa: E402
from app.skills.taxonomy import load_taxonomy  # noqa: E402
from data.gen.instruct_schema import read_jsonl  # noqa: E402
from training.bio_dataset import LABELS, chunk_document, label_document  # noqa: E402
from training.eval_bio import merge_overlapping  # noqa: E402
from training.train_bio import collate, decode_spans  # noqa: E402

VAL_PATH = PROJECT_ROOT / "data" / "instruct" / "splits" / "val.jsonl"
LLM_RESULT = PROJECT_ROOT / "training" / "results" / "llm_zeroshot_v2_val.json"
OUT = PROJECT_ROOT / "training" / "results" / "latency_val.json"
MODEL = "distilbert-base-uncased"
WARMUP = 5


def summary(seconds: list[float]) -> dict[str, float]:
    """Summarize per-document inference time."""
    return {"mean_s": statistics.fmean(seconds), "median_s": statistics.median(seconds),
            "max_s": max(seconds), "documents": len(seconds)}


def time_tagger(rows) -> list[float]:
    """Per-document wall clock of the full tagger inference path."""
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForTokenClassification.from_pretrained(
        MODEL, num_labels=len(LABELS)
    ).to(device).eval()

    def infer(row) -> set[tuple[int, int]]:
        """Tokenize, batch, and run model inference for one document."""
        ids, offsets, labels, _ = label_document(row.input, [], tokenizer)
        chunks = chunk_document(row.id, ids, offsets, labels, tokenizer)
        batch = collate(chunks, tokenizer.pad_token_id)
        with torch.no_grad():
            logits = model(input_ids=batch["input_ids"].to(device),
                           attention_mask=batch["attention_mask"].to(device)).logits
        predicted = logits.argmax(-1).cpu().tolist()
        spans: set[tuple[int, int]] = set()
        for chunk, row_labels in zip(chunks, predicted):
            spans |= decode_spans(row_labels[: len(chunk.labels)], chunk.offsets)
        return merge_overlapping(spans)

    for row in rows[:WARMUP]:
        infer(row)
    seconds = []
    for row in rows:
        if device == "cuda":
            torch.cuda.synchronize()
        began = time.perf_counter()
        infer(row)
        if device == "cuda":
            torch.cuda.synchronize()
        seconds.append(time.perf_counter() - began)
    return seconds


def main() -> int:
    """Measure and print. Returns an exit code."""
    rows = read_jsonl(VAL_PATH)
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    print(f"hardware: GPU {gpu}; CPU {platform.processor() or platform.machine()}")
    print(f"documents: {len(rows)} validation")

    tagger = time_tagger(rows)

    began = time.perf_counter()
    baseline = RuleBaseline(load_taxonomy(), load_alias_map())
    build_s = time.perf_counter() - began
    base = []
    for row in rows:
        began = time.perf_counter()
        baseline.predict_ids(row.input)
        base.append(time.perf_counter() - began)

    table = {
        "tagger (DistilBERT, GPU)": {**summary(tagger), "inr_per_document": "0.00"},
        "rule baseline (CPU)": {**summary(base), "inr_per_document": "0.00",
                                "one_off_index_build_s": build_s},
    }
    if LLM_RESULT.exists():
        llm = json.loads(LLM_RESULT.read_text(encoding="utf-8"))
        if llm.get("latency_seconds"):
            table["LLM zero-shot v2 (DeepSeek API)"] = {
                **summary(llm["latency_seconds"]),
                "inr_per_document": llm["inr_per_document"],
            }

    print()
    print(f"  {'system':34} {'docs':>5} {'mean s':>9} {'median s':>9} {'max s':>8} "
          f"{'INR/doc':>9}")
    for name, row in table.items():
        print(f"  {name:34} {row['documents']:5} {row['mean_s']:9.4f} "
              f"{row['median_s']:9.4f} {row['max_s']:8.4f} "
              f"{float(row['inr_per_document']):9.4f}")
    print(f"\n  rule baseline one-off index build: {build_s:.1f} s")
    print("  INR/doc is API spend only; local GPU/CPU time is not costed.")
    print(f"  tagger latency excludes {WARMUP} warm-up documents; weights do not "
          "affect it.")
    OUT.write_text(json.dumps({"hardware": {"gpu": gpu}, "systems": table}, indent=2),
                   encoding="utf-8")
    print(f"\nwrote {OUT.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
