"""CPU latency for the deployment target (a free Hugging Face Space).

    python training/cpu_latency.py

1. Trains the seed-11 tagger once (GPU, the frozen D26 configuration) and saves
   it to ``training/runs/tagger_seed11/checkpoint-final/`` - gitignored and
   dockerignored, never committed. Skipped if the checkpoint already exists.
2. Starts a **fresh process with CUDA hidden** for each thread setting, so the
   load-time figures include nothing cached by this process:
   * all logical cores of this machine;
   * **2 threads**, approximating the free Space's 2 vCPU. This is an
     approximation on a different CPU, not a measurement on the Space.
3. In each worker: time to import torch + transformers, time to load the
   tokenizer and model from disk, then per-document latency over the 90
   validation documents including tokenisation and chunking (first 5 excluded
   as warm-up). The skill-set F1 of the CPU predictions is printed as a sanity
   check that the timed path is the real trained model.
4. Rule baseline: taxonomy load, alias load and index build, timed separately.
5. LLM v2: p95 of the recorded per-call wall clock.

Prints timings and metrics only, never text.
"""

from __future__ import annotations

import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "training" / "runs" / "tagger_seed11" / "checkpoint-final"
OUT = ROOT / "training" / "results" / "cpu_latency_val.json"
LLM_RESULT = ROOT / "training" / "results" / "llm_zeroshot_v2_val.json"
WARMUP = 5
SEED = 11


def nearest_rank(values: list[float], quantile: float) -> float:
    """Calculate a nearest-rank quantile from latency samples."""
    ordered = sorted(values)
    return ordered[max(1, math.ceil(quantile * len(ordered))) - 1]


def describe(seconds: list[float]) -> dict[str, float]:
    """Summarize latency samples with mean, median, p95, and maximum."""
    return {"documents": len(seconds), "mean_s": statistics.fmean(seconds),
            "median_s": statistics.median(seconds),
            "p95_s": nearest_rank(seconds, 0.95), "max_s": max(seconds)}


def ensure_checkpoint() -> None:
    """Train and save the seed-11 tagger once."""
    if (CHECKPOINT / "config.json").exists():
        print(f"checkpoint present: {CHECKPOINT.relative_to(ROOT)}")
        return
    from transformers import AutoTokenizer

    from training.train_bio import RunConfig, train_one_model

    config = RunConfig(seed=SEED)
    tokenizer = AutoTokenizer.from_pretrained(config.model)
    print(f"training seed {SEED} on GPU (frozen D26 configuration) ...")
    model, _ = train_one_model(config, tokenizer, quiet=True)
    CHECKPOINT.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(CHECKPOINT)
    tokenizer.save_pretrained(CHECKPOINT)
    print(f"saved to {CHECKPOINT.relative_to(ROOT)} (gitignored, dockerignored)")


def worker(threads: int) -> dict:
    """Runs in a fresh process with CUDA hidden. Returns timings."""
    began = time.perf_counter()
    import torch
    from transformers import AutoModelForTokenClassification, AutoTokenizer
    import_s = time.perf_counter() - began

    torch.set_num_threads(threads)
    from app.skills.normalizer import load_alias_map
    from app.skills.surfaces import canonical_key, scoring_table
    from app.skills.taxonomy import load_taxonomy
    from data.gen.instruct_schema import read_jsonl
    from training.bio_dataset import chunk_document, label_document
    from training.eval_bio import merge_overlapping, set_prf
    from training.train_bio import collate, decode_spans

    assert not torch.cuda.is_available(), "worker must not see a GPU"
    began = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT)
    model = AutoModelForTokenClassification.from_pretrained(CHECKPOINT).eval()
    load_s = time.perf_counter() - began

    def infer(document: str, doc_id: str) -> set[tuple[int, int]]:
        """Tokenize, batch, and run model inference for one document."""
        ids, offsets, labels, _ = label_document(document, [], tokenizer)
        chunks = chunk_document(doc_id, ids, offsets, labels, tokenizer)
        batch = collate(chunks, tokenizer.pad_token_id)
        with torch.no_grad():
            logits = model(input_ids=batch["input_ids"],
                           attention_mask=batch["attention_mask"]).logits
        spans: set[tuple[int, int]] = set()
        for chunk, row in zip(chunks, logits.argmax(-1).tolist()):
            spans |= decode_spans(row[: len(chunk.labels)], chunk.offsets)
        return merge_overlapping(spans)

    rows = read_jsonl(ROOT / "data" / "instruct" / "splits" / "val.jsonl")
    for row in rows[:WARMUP]:
        infer(row.input, row.id)
    seconds, predicted = [], {}
    for row in rows:
        began = time.perf_counter()
        predicted[row.id] = infer(row.input, row.id)
        seconds.append(time.perf_counter() - began)

    alias_map = load_alias_map()
    table = scoring_table(load_taxonomy(), alias_map)
    key = lambda text: canonical_key(text, alias_map, table)  # noqa: E731
    f1 = statistics.fmean(
        set_prf({key(s["name"]) for s in row.output["skills"]},
                {key(row.input[a:b]) for a, b in predicted[row.id]})[2]
        for row in rows
    )
    return {"threads": threads, "import_s": import_s, "model_load_s": load_s,
            **describe(seconds), "sanity_skill_set_f1": f1}


def time_baseline() -> dict[str, float]:
    """Measure the rule baseline's runtime on the document set."""
    from app.skills.normalizer import load_alias_map
    from app.skills.rule_baseline import RuleBaseline
    from app.skills.taxonomy import load_taxonomy

    began = time.perf_counter()
    taxonomy = load_taxonomy()
    taxonomy_s = time.perf_counter() - began
    began = time.perf_counter()
    alias_map = load_alias_map()
    alias_s = time.perf_counter() - began
    began = time.perf_counter()
    baseline = RuleBaseline(taxonomy, alias_map)
    build_s = time.perf_counter() - began
    return {"taxonomy_load_s": taxonomy_s, "alias_load_s": alias_s,
            "index_build_s": build_s, "surfaces": baseline.surfaces}


def main() -> int:
    """Orchestrate. Returns an exit code."""
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        print(json.dumps(worker(int(sys.argv[2]))))
        return 0

    ensure_checkpoint()
    size_mb = sum(p.stat().st_size for p in CHECKPOINT.iterdir()) / 1e6
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "HF_HUB_OFFLINE": "1",
           "TRANSFORMERS_VERBOSITY": "error"}
    results = []
    for threads in (os.cpu_count() or 2, 2):
        print(f"CPU worker, {threads} threads, fresh process ...")
        done = subprocess.run([sys.executable, "-I", __file__, "--worker", str(threads)],
                              env=env, capture_output=True, text=True, encoding="utf-8")
        if done.returncode != 0:
            print(f"worker failed (exit {done.returncode}); last error line: "
                  f"{(done.stderr.strip().splitlines() or [''])[-1]}")
            return done.returncode
        results.append(json.loads(done.stdout.strip().splitlines()[-1]))

    baseline = time_baseline()
    llm = json.loads(LLM_RESULT.read_text(encoding="utf-8"))["latency_seconds"]

    print()
    print("=" * 76)
    print("DEPLOYMENT-TARGET LATENCY (CPU) - validation, 90 documents")
    print("=" * 76)
    print(f"  tagger checkpoint: seed {SEED}, {size_mb:.0f} MB on disk")
    print(f"  {'tagger, CPU':22} {'import s':>9} {'load s':>8} {'mean s':>8} "
          f"{'median s':>9} {'p95 s':>7} {'max s':>7} {'F1 check':>9}")
    for r in results:
        print(f"  {str(r['threads']) + ' threads':22} {r['import_s']:9.2f} "
              f"{r['model_load_s']:8.2f} {r['mean_s']:8.4f} {r['median_s']:9.4f} "
              f"{r['p95_s']:7.4f} {r['max_s']:7.4f} {r['sanity_skill_set_f1']:9.4f}")
    print(f"\n  rule baseline, CPU: taxonomy load {baseline['taxonomy_load_s']:.2f} s, "
          f"alias load {baseline['alias_load_s']:.3f} s, index build "
          f"{baseline['index_build_s']:.2f} s ({baseline['surfaces']} surfaces)")
    print(f"  LLM v2 (API): p95 {nearest_rank(llm, 0.95):.2f} s, "
          f"mean {statistics.fmean(llm):.2f} s, max {max(llm):.2f} s over {len(llm)} calls")
    print("\n  2 threads approximates the free Space's 2 vCPU on this machine's CPU;")
    print("  it is not a measurement on the Space. Warm-up documents excluded.")
    OUT.write_text(json.dumps({"tagger_cpu": results, "baseline_cpu": baseline,
                               "llm_v2": describe(llm), "checkpoint_mb": size_mb},
                              indent=2), encoding="utf-8")
    print(f"\nwrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
