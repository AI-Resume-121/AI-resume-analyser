"""Scores the tagger on validation, with breakdowns and interval statistics.

    python training/eval_bio.py --seeds 11 22 33 --epochs 5

Validation only. The frozen test split is never read by this script.

Two different metrics are reported and deliberately not mixed:

* **Skill-set F1 per document.** Gold and predicted skills are both pushed
  through the same canonicalisation, then compared as sets per document. This
  is the number the rule baseline and the prompt baselines will be scored on,
  so it is the comparable one.
* **Token-span F1.** Exact character-boundary agreement over entities. Stricter
  and not comparable to the above: a prediction of ``Python`` where gold says
  ``Python 3`` is a set-level hit after canonicalisation and a span-level miss.

Checkpoints were not saved by the training run, so the same three seeds are
retrained here with identical configuration. Seeding is deterministic, so this
scores the reported model rather than a different one.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from app.core.config import PROJECT_ROOT  # noqa: E402
from app.skills.normalizer import canonical_form, load_alias_map  # noqa: E402
from app.skills.rule_baseline import RuleBaseline  # noqa: E402
from app.skills.taxonomy import load_taxonomy  # noqa: E402
from data.gen.instruct_schema import read_jsonl  # noqa: E402
from training.bio_dataset import (  # noqa: E402
    BioChunk,
    build_surface_index,
    convert_split,
    narrow_to_mention,
)
from training.train_bio import (  # noqa: E402
    ChunkDataset,
    RunConfig,
    collate,
    decode_spans,
    span_f1,
    train_one_model,
)

SPLIT_DIR = PROJECT_ROOT / "data" / "instruct" / "splits"
RESULT_DIR = PROJECT_ROOT / "training" / "results"

#: Student-t 0.975 quantiles by degrees of freedom, so no SciPy dependency is
#: required for the interval. Printed alongside the result.
T_975 = {1: 12.70620, 2: 4.302653, 3: 3.182446, 4: 2.776445, 5: 2.570582,
         6: 2.446912, 7: 2.364624, 8: 2.306004, 9: 2.262157, 10: 2.228139}


def merge_overlapping(spans: set[tuple[int, int]]) -> set[tuple[int, int]]:
    """Collapse overlapping predicted spans into maximal ranges.

    Chunks overlap by design, so the same entity is predicted twice and the two
    copies may disagree on a boundary by a token.
    """
    if not spans:
        return set()
    ordered = sorted(spans)
    merged = [list(ordered[0])]
    for start, end in ordered[1:]:
        if start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return {(start, end) for start, end in merged}


def canonicalise(surface: str, alias_map, surface_to_id: dict[str, str]) -> str:
    """One canonical key for a surface form, used for gold and predictions alike.

    Falls back to the normalised surface when the skill is outside the
    taxonomy, so an out-of-taxonomy prediction still counts as a distinct
    entity rather than silently vanishing.
    """
    from app.skills.surfaces import canonical_key

    return canonical_key(surface, alias_map, surface_to_id)


def set_prf(gold: set[str], predicted: set[str]) -> tuple[float, float, float]:
    """Precision, recall and F1 for one document's skill sets."""
    if not gold and not predicted:
        return 1.0, 1.0, 1.0
    hits = len(gold & predicted)
    precision = hits / len(predicted) if predicted else 0.0
    recall = hits / len(gold) if gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def t_interval(values: list[float]) -> dict[str, float]:
    """Student-t 95% interval over seed means.

    A normal (1.96) interval understates the uncertainty at n=3, because the
    standard deviation is itself estimated from three numbers.
    """
    n = len(values)
    mean = statistics.fmean(values)
    if n < 2:
        return {"mean": mean, "n": n}
    deviation = statistics.stdev(values)
    quantile = T_975[n - 1]
    half = quantile * deviation / math.sqrt(n)
    return {"mean": mean, "sd": deviation, "n": n, "df": n - 1,
            "t_quantile": quantile, "low": mean - half, "high": mean + half,
            "half_width": half}


def paired_bootstrap(
    first: dict[str, float], second: dict[str, float],
    *, resamples: int = 10_000, seed: int = 20261202,
) -> dict[str, float]:
    """Document-level paired bootstrap on the difference in F1.

    Pairing matters: both systems see the same documents, so resampling them
    independently would discard the correlation and inflate the interval.

    Args:
        first: Per-document F1 for system A, keyed by document id.
        second: Per-document F1 for system B, same keys.
        resamples: Bootstrap draws.
        seed: Fixed, so the interval is reproducible.

    Returns:
        Observed difference, percentile interval, and the share of resamples
        in which the difference reversed sign.
    """
    shared = sorted(set(first) & set(second))
    if not shared:
        return {"documents": 0}
    differences = [first[key] - second[key] for key in shared]
    observed = statistics.fmean(differences)

    generator = torch.Generator().manual_seed(seed)
    count = len(differences)
    tensor = torch.tensor(differences, dtype=torch.float64)
    indices = torch.randint(0, count, (resamples, count), generator=generator)
    draws = tensor[indices].mean(dim=1)
    low, high = torch.quantile(draws, torch.tensor([0.025, 0.975], dtype=torch.float64)).tolist()
    crossings = int((draws * (1 if observed >= 0 else -1) <= 0).sum().item())
    return {"documents": count, "observed_difference": observed,
            "low": low, "high": high, "resamples": resamples, "seed": seed,
            "sign_reversal_share": crossings / resamples}


def predictions_for_split(model, chunks: list[BioChunk], tokenizer, device: str,
                          batch_size: int) -> dict[str, set[tuple[int, int]]]:
    """Predicted character spans per document."""
    loader = DataLoader(ChunkDataset(chunks), batch_size=batch_size,
                        collate_fn=lambda b: collate(b, tokenizer.pad_token_id))
    model.eval()
    rows: list[list[int]] = []
    with torch.no_grad():
        for batch in loader:
            logits = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            ).logits
            rows.extend(logits.argmax(-1).cpu().tolist())

    by_document: dict[str, set[tuple[int, int]]] = defaultdict(set)
    for chunk, predicted in zip(chunks, rows):
        by_document[chunk.example_id] |= decode_spans(
            predicted[: len(chunk.labels)], chunk.offsets
        )
    return {key: merge_overlapping(value) for key, value in by_document.items()}


def main() -> int:  # noqa: C901
    """Score the tagger on validation with breakdowns. Returns an exit code."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--model", default="distilbert-base-uncased")
    parser.add_argument("--reportable-only", action="store_true",
                        help="Restrict the baseline to ESCO-backed concepts.")
    args = parser.parse_args()

    from transformers import AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    surfaces = build_surface_index()
    alias_map = load_alias_map()
    taxonomy = load_taxonomy()

    surface_to_id: dict[str, str] = {}
    for skill in taxonomy.skills:
        for label in skill.all_labels:
            surface_to_id.setdefault(canonical_form(label), skill.skill_id)
        for display in alias_map.display_forms_for(skill.preferred_label):
            surface_to_id.setdefault(canonical_form(display), skill.skill_id)

    train_rows = read_jsonl(SPLIT_DIR / "train.jsonl")
    val_rows = read_jsonl(SPLIT_DIR / "val.jsonl")
    val_by_id = {row.id: row for row in val_rows}

    seen_in_train = {
        canonicalise(skill["name"], alias_map, surface_to_id)
        for row in train_rows for skill in row.output["skills"]
    }

    # Gold skill sets, and per-skill slice tags, from the narrowed spans.
    gold_sets: dict[str, set[str]] = {}
    slice_of_skill: dict[tuple[str, str], str] = {}
    surface_kind: dict[tuple[str, str], str] = {}
    for row in val_rows:
        keys: set[str] = set()
        for skill in row.output["skills"]:
            key = canonicalise(skill["name"], alias_map, surface_to_id)
            keys.add(key)
            slice_of_skill[(row.id, key)] = (
                "seen" if key in seen_in_train else "unseen"
            )
            start, end = narrow_to_mention(
                row.input, skill["evidence_span"]["start"],
                skill["evidence_span"]["end"], skill["name"],
                canonical_id=skill.get("canonical_id", "") or "",
                surfaces=surfaces,
            )
            mention = row.input[start:end]
            surface_kind[(row.id, key)] = (
                "canonical"
                if canonical_form(mention) == canonical_form(skill["name"])
                else "alias"
            )
        gold_sets[row.id] = keys

    val_chunks, val_stats = convert_split(val_rows, tokenizer, surfaces=surfaces)

    # Rule baseline: the non-learned comparator, reportable now ESCO is here.
    # Scored through the same canonicalisation and the same set metric.
    baseline = RuleBaseline(taxonomy, alias_map, reportable_only=args.reportable_only)
    baseline_f1: dict[str, float] = {}
    baseline_pr: list[tuple[float, float]] = []
    for document_id, gold in gold_sets.items():
        predicted = baseline.predict_ids(val_by_id[document_id].input)
        precision, recall, f1 = set_prf(gold, predicted)
        baseline_f1[document_id] = f1
        baseline_pr.append((precision, recall))
    print(f"rule baseline: {baseline.concepts} concepts, {baseline.surfaces} surfaces"
          + (" (ESCO-backed only)" if args.reportable_only else " (ESCO + seed tools)"))
    print(f"  macro skill-set F1: {statistics.fmean(baseline_f1.values()):.4f}"
          f"  P {statistics.fmean(p for p, _ in baseline_pr):.4f}"
          f"  R {statistics.fmean(r for _, r in baseline_pr):.4f}")
    print()

    per_seed_set_f1: list[float] = []
    per_seed_span_f1: list[float] = []
    per_document_f1: dict[str, list[float]] = defaultdict(list)
    recall_slices: dict[str, Counter[str]] = {
        name: Counter() for name in ("subset", "seen", "surface")
    }

    for seed in args.seeds:
        config = RunConfig(model=args.model, seed=seed, epochs=args.epochs,
                           batch_size=args.batch_size)
        print(f"=== seed {seed} ===")
        model, _ = train_one_model(config, tokenizer, quiet=True)
        predicted_spans = predictions_for_split(
            model, val_chunks, tokenizer, device, args.batch_size
        )

        # Token-span F1: a different, stricter metric.
        rows: list[list[int]] = []
        loader = DataLoader(ChunkDataset(val_chunks), batch_size=args.batch_size,
                            collate_fn=lambda b: collate(b, tokenizer.pad_token_id))
        model.eval()
        with torch.no_grad():
            for batch in loader:
                logits = model(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                ).logits
                rows.extend(logits.argmax(-1).cpu().tolist())
        span = span_f1(val_chunks, [r[: len(c.labels)] for c, r in zip(val_chunks, rows)])
        per_seed_span_f1.append(span["f1"])

        document_scores = []
        for document_id, gold in gold_sets.items():
            row = val_by_id[document_id]
            predicted = {
                canonicalise(row.input[start:end], alias_map, surface_to_id)
                for start, end in predicted_spans.get(document_id, set())
            }
            precision, recall, f1 = set_prf(gold, predicted)
            document_scores.append(f1)
            per_document_f1[document_id].append(f1)

            for key in gold:
                hit = key in predicted
                recall_slices["subset"][f"{row.tags.subset}:{'hit' if hit else 'miss'}"] += 1
                tag = slice_of_skill.get((document_id, key), "unseen")
                recall_slices["seen"][f"{tag}:{'hit' if hit else 'miss'}"] += 1
                kind = surface_kind.get((document_id, key), "canonical")
                recall_slices["surface"][f"{kind}:{'hit' if hit else 'miss'}"] += 1

        per_seed_set_f1.append(statistics.fmean(document_scores))
        print(f"  skill-set F1 (macro over documents): {per_seed_set_f1[-1]:.4f}"
              f"   token-span F1: {span['f1']:.4f}")
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    print("\n" + "=" * 68)
    print("D / E. VALIDATION RESULTS - tagger only")
    print("=" * 68)
    print(f"documents: {len(gold_sets)}   chunks: {len(val_chunks)}   "
          f"gold skills: {sum(len(v) for v in gold_sets.values())}")
    print()

    for name, values in (("skill-set F1 per document (macro)", per_seed_set_f1),
                         ("token-span F1 (DIFFERENT METRIC)", per_seed_span_f1)):
        interval = t_interval(values)
        print(f"{name}")
        print(f"  seeds      : {[round(v, 4) for v in values]}")
        print(f"  mean       : {interval['mean']:.4f}   sd {interval['sd']:.4f}")
        print(f"  Student-t  : t(0.975, df={interval['df']}) = "
              f"{interval['t_quantile']:.6f}")
        print(f"  95% CI     : [{interval['low']:.4f}, {interval['high']:.4f}]"
              f"  (half-width {interval['half_width']:.4f})")
        print()

    print("Breakdowns - recall over gold skills, pooled across seeds")
    print("(recall is the cleanly defined metric per slice: a predicted span")
    print(" cannot be assigned to a gold slice it does not belong to.)")
    for name, counter in recall_slices.items():
        print(f"\n  by {name}:")
        groups = sorted({key.split(":")[0] for key in counter})
        for group in groups:
            hit = counter[f"{group}:hit"]
            miss = counter[f"{group}:miss"]
            total = hit + miss
            print(f"    {group:12} n={total // len(args.seeds):5}  "
                  f"recall {hit / total:.4f}" if total else
                  f"    {group:12} n=0")

    out = RESULT_DIR / "eval_val_tagger.json"
    out.write_text(json.dumps({
        "split": "val",
        "seeds": args.seeds,
        "skill_set_f1_per_seed": per_seed_set_f1,
        "token_span_f1_per_seed": per_seed_span_f1,
        "skill_set_interval": t_interval(per_seed_set_f1),
        "token_span_interval": t_interval(per_seed_span_f1),
        "recall_slices": {k: dict(v) for k, v in recall_slices.items()},
        "per_document_mean_f1": {
            k: statistics.fmean(v) for k, v in per_document_f1.items()
        },
        "conversion": {"documents": val_stats.documents,
                       "chunks": val_stats.chunks,
                       "alignment_rate": val_stats.alignment_rate},
    }, indent=2), encoding="utf-8")
    print(f"\nwrote {out.relative_to(PROJECT_ROOT)}")
    print()
    print("=" * 68)
    print("E. PAIRED BOOTSTRAP - tagger minus rule baseline, validation")
    print("=" * 68)
    tagger_mean = {k: statistics.fmean(v) for k, v in per_document_f1.items()}
    boot = paired_bootstrap(tagger_mean, baseline_f1)
    print(f"  documents paired     : {boot['documents']}")
    print(f"  resamples            : {boot['resamples']}  (fixed seed {boot['seed']})")
    print(f"  observed difference  : {boot['observed_difference']:+.4f} F1")
    print(f"  95% percentile CI    : [{boot['low']:+.4f}, {boot['high']:+.4f}]")
    print(f"  sign reversals       : {boot['sign_reversal_share']:.4%} of resamples")
    excludes_zero = boot["low"] > 0 or boot["high"] < 0
    print(f"  interval excludes 0  : {excludes_zero}"
          + ("  -> significant" if excludes_zero else "  -> NOT significant"))

    # Freeform only: where the headline is not inflated by templates shared
    # with training.
    freeform = {row.id for row in val_rows if row.tags.subset == "freeform"}
    if freeform:
        boot_ff = paired_bootstrap(
            {k: v for k, v in tagger_mean.items() if k in freeform},
            {k: v for k, v in baseline_f1.items() if k in freeform},
        )
        print()
        print(f"  freeform only ({boot_ff['documents']} documents):")
        print(f"    tagger  macro F1 : "
              f"{statistics.fmean(v for k, v in tagger_mean.items() if k in freeform):.4f}")
        print(f"    baseline macro F1: "
              f"{statistics.fmean(v for k, v in baseline_f1.items() if k in freeform):.4f}")
        print(f"    difference       : {boot_ff['observed_difference']:+.4f} F1")
        print(f"    95% CI           : [{boot_ff['low']:+.4f}, {boot_ff['high']:+.4f}]")
        print(f"    excludes 0       : {boot_ff['low'] > 0 or boot_ff['high'] < 0}")
        boot["freeform"] = boot_ff

    payload = json.loads(out.read_text(encoding="utf-8"))
    payload["rule_baseline"] = {
        "concepts": baseline.concepts,
        "surfaces": baseline.surfaces,
        "reportable_only": args.reportable_only,
        "macro_f1": statistics.fmean(baseline_f1.values()),
        "per_document_f1": baseline_f1,
    }
    payload["paired_bootstrap"] = boot
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print()
    print(f"updated {out.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
