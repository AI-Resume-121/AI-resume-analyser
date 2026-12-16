"""Every LLM comparator against both rule baselines, side by side (validation).

Re-derives each LLM system's predictions from the gateway cache (no call is
ever made; a missing cached response is reported, not fetched) and scores:

* two views - **all keys** (primary) and **taxonomy-keys-only** (sensitivity);
* two scopes - all 90 validation documents, and the 20 freeform ones;
* each LLM minus the **oracle-vocabulary** baseline, minus the **union**
  baseline and minus the tagger, paired bootstrap by document and by cluster
  (``template_id``; a freeform document is its own cluster);
* freeform false positives by the finder's context tag, every system.

No row is labelled just "baseline": the two rule baselines are always named.
Validation only; nothing here evaluates the D26 decision rule.
"""

from __future__ import annotations

import sys as _sys

if hasattr(_sys.stdout, "reconfigure"):
    _sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import argparse  # noqa: E402
import json  # noqa: E402
import statistics  # noqa: E402
import sys  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import PROJECT_ROOT  # noqa: E402
from app.skills.evidence import find_evidence  # noqa: E402
from app.skills.normalizer import load_alias_map  # noqa: E402
from app.skills.rule_baseline import RuleBaseline  # noqa: E402
from app.skills.surfaces import canonical_key, scoring_table  # noqa: E402
from app.skills.taxonomy import load_taxonomy  # noqa: E402
from app.skills.unlabelled import classify_context  # noqa: E402
from data.gen.gateway_client import CACHE_DIR, _cache_key, extract_json_block  # noqa: E402
from data.gen.instruct_schema import read_jsonl  # noqa: E402
from training.eval_bio import paired_bootstrap, set_prf  # noqa: E402
from training.eval_configs import clustered_bootstrap, macro_prf  # noqa: E402
from training.llm_baseline import MODEL as DEEPSEEK  # noqa: E402
from training.llm_baseline import TEMPERATURE, build_messages_v2, v2_pairs  # noqa: E402
from training.llm_fewshot import SYSTEMS, TRAIN_PATH, messages_for, select_exemplars  # noqa: E402
from training.val_analysis import tagger_spans  # noqa: E402

VAL = PROJECT_ROOT / "data" / "instruct" / "splits" / "val.jsonl"
OUT = PROJECT_ROOT / "training" / "results" / "eval_val_llm_comparison.json"
TAGS = ("body", "education", "title", "header", "not present verbatim")
ORACLE = "rule baseline, oracle vocabulary"
UNION = "rule baseline, union vocabulary"
TAGGER = "tagger (3-seed mean)"


def llm_systems(exemplars):
    """``(label, model, messages(row))`` for every LLM comparator."""
    out = [("LLM DeepSeek zero-shot", DEEPSEEK,
            lambda row: build_messages_v2(row.instruction, row.input))]
    labels = {"deepseek_fewshot": "LLM DeepSeek few-shot",
              "mistral_zeroshot": "LLM Mistral zero-shot",
              "mistral_fewshot": "LLM Mistral few-shot"}
    for system in SYSTEMS:
        out.append((labels[system.name], system.model,
                    lambda row, s=system: messages_for(s, row, exemplars)))
    return out


def cached_pairs(model, messages):
    """Parsed ``(name, quote)`` pairs from the cache, ``None`` if not cached."""
    path = CACHE_DIR / f"{_cache_key(model, messages, TEMPERATURE)}.json"
    if not path.exists():
        return None
    try:
        return v2_pairs(extract_json_block(json.loads(path.read_text(encoding="utf-8"))["text"]))[0]
    except (ValueError, json.JSONDecodeError):
        return []


def main() -> int:  # noqa: C901
    """Run the llm comparison command-line workflow."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--model", default="distilbert-base-uncased")
    parser.add_argument("--cache", required=True, help="tagger offsets cache")
    args = parser.parse_args()

    taxonomy, alias_map = load_taxonomy(), load_alias_map()
    table = scoring_table(taxonomy, alias_map)
    ids = {s.skill_id for s in taxonomy.skills}

    def key_of(text: str) -> str:
        """Map a skill surface to its canonical key."""
        return canonical_key(text, alias_map, table)

    rows = read_jsonl(VAL)
    by_id = {r.id: r for r in rows}
    freeform = {r.id for r in rows if r.tags.subset == "freeform"}
    clusters = {r.id: (r.provenance.template_id or f"freeform:{r.id}") for r in rows}
    gold = {r.id: {key_of(s["name"]) for s in r.output["skills"]} for r in rows}
    vocabulary = frozenset().union(*gold.values())

    hits: dict[str, dict[str, dict[str, list[int]]]] = {}
    for label, baseline in ((ORACLE, RuleBaseline(taxonomy, alias_map, allowed_ids=vocabulary)),
                            (UNION, RuleBaseline(taxonomy, alias_map))):
        per_doc = {}
        for r in rows:
            h: dict[str, list[int]] = defaultdict(list)
            pred = baseline.predict(r.input)
            for (start, _), surface in zip(pred.spans, pred.surfaces):
                h[baseline.surface_table[surface]].append(start)
            per_doc[r.id] = h
        hits[label] = per_doc

    spans = tagger_spans(args, rows)
    tagger_seeds = []
    for seed in spans:
        per_doc = {}
        for r in rows:
            h = defaultdict(list)
            for start, end in spans[seed].get(r.id, []):
                h[key_of(r.input[start:end])].append(start)
            per_doc[r.id] = h
        tagger_seeds.append(per_doc)

    exemplars = select_exemplars(read_jsonl(TRAIN_PATH))
    llms, missing = [], {}
    for label, model, messages_of in llm_systems(exemplars):
        per_doc, absent = {}, 0
        for r in rows:
            pairs = cached_pairs(model, messages_of(r))
            if pairs is None:
                absent += 1
                continue
            h = defaultdict(list)
            for name, _ in pairs:
                h[key_of(name)].extend(start for start, _ in find_evidence(r.input, name))
            per_doc[r.id] = h
        if absent:
            missing[label] = absent
            continue
        hits[label] = per_doc
        llms.append(label)
    for label, absent in missing.items():
        print(f"NOTE: {label} skipped - {absent} of {len(rows)} responses not cached")

    views = {"all keys": lambda ks: set(ks),
             "taxonomy-only": lambda ks: {k for k in ks if k in ids}}
    results: dict[str, object] = {"split": "val", "systems": [ORACLE, UNION, TAGGER, *llms]}

    for view, keep in views.items():
        g = {d: keep(ks) for d, ks in gold.items()}
        sets = {label: {d: keep(h) for d, h in per.items()} for label, per in hits.items()}
        seed_sets = [{d: keep(h) for d, h in per.items()} for per in tagger_seeds]
        print("=" * 100)
        print(f"VIEW: {view}" + ("   (primary)" if view == "all keys" else "   (sensitivity)"))
        print("=" * 100)
        view_out: dict[str, object] = {}
        for scope, docs in (("all", set(g)), ("freeform", freeform)):
            gg = {d: g[d] for d in docs}
            prf = {label: macro_prf(gg, {d: s[d] for d in docs}) for label, s in sets.items()}
            per_seed = [macro_prf(gg, {d: s[d] for d in docs}) for s in seed_sets]
            prf[TAGGER] = {m: statistics.fmean(p[m] for p in per_seed)
                           for m in ("precision", "recall", "f1")}
            print(f"\n  {scope}: {len(docs)} docs, {sum(len(gg[d]) for d in docs)} gold skills")
            print(f"    {'system':36} {'P':>8} {'R':>8} {'F1':>8}")
            for label in (ORACLE, UNION, TAGGER, *llms):
                m = prf[label]
                print(f"    {label:36} {m['precision']:8.4f} {m['recall']:8.4f} {m['f1']:8.4f}")
            view_out[scope] = prf

        f1 = {label: {d: set_prf(g[d], s[d])[2] for d in g} for label, s in sets.items()}
        f1[TAGGER] = {d: statistics.fmean(set_prf(g[d], s[d])[2] for s in seed_sets) for d in g}
        boots = {}
        print("\n  paired bootstrap, 10,000 resamples, seed 20261202; difference [95% CI]")
        print(f"    {'system':24} {'scope':9} {'unit':9} {'n':>3}  "
              f"{'minus ' + ORACLE:>40}  {'minus ' + UNION:>40}  {'minus tagger':>32}")
        for label in llms:
            for scope, docs in (("all", set(g)), ("freeform", freeform)):
                for unit in ("document", "cluster"):
                    cells, n = [], 0
                    for other in (ORACLE, UNION, TAGGER):
                        a = {d: f1[label][d] for d in docs}
                        b = {d: f1[other][d] for d in docs}
                        r = (paired_bootstrap(a, b) if unit == "document"
                             else clustered_bootstrap(a, b, clusters))
                        n = r.get("clusters", r.get("documents"))
                        boots[f"{label} minus {other}, {scope}, by {unit}"] = r
                        cells.append(f"{r['observed_difference']:+.4f} "
                                     f"[{r['low']:+.4f}, {r['high']:+.4f}]")
                    print(f"    {label[4:]:24} {scope:9} {unit:9} {n:3}  "
                          f"{cells[0]:>40}  {cells[1]:>40}  {cells[2]:>32}")
        print("    (each freeform document is its own cluster: freeform rows resample the "
              "same units)")
        view_out["bootstrap"] = boots
        results[view] = view_out

    # --- freeform false positives, all-keys view ---------------------------
    print("\n" + "=" * 100)
    print("FREEFORM FALSE POSITIVES BY FINDER CONTEXT TAG (all keys, one per doc/concept)")
    print("=" * 100)

    def fp(per_doc) -> tuple[Counter, dict[str, set[str]]]:
        """Count false positives across documents."""
        counts, docs = Counter(), defaultdict(set)
        for d in sorted(freeform):
            for k, starts in per_doc[d].items():
                if k in gold[d]:
                    continue
                tag = classify_context(by_id[d].input, min(starts)) if starts else TAGS[4]
                counts[tag] += 1
                docs[tag].add(d)
        return counts, docs

    fps = {}
    print(f"  {'system':36}" + "".join(f"{t[:12]:>13}" for t in TAGS) + f"{'total':>8}")
    seed_fp = [fp(per)[0] for per in tagger_seeds]
    rows_fp = {TAGGER: ({t: statistics.fmean(c[t] for c in seed_fp) for t in TAGS}, {})}
    for label in (ORACLE, UNION, *llms):
        counts, docs = fp(hits[label])
        rows_fp[label] = ({t: float(counts[t]) for t in TAGS}, docs)
    for label in (ORACLE, UNION, TAGGER, *llms):
        counts, docs = rows_fp[label]
        print(f"  {label:36}" + "".join(f"{counts[t]:13.1f}" for t in TAGS)
              + f"{sum(counts.values()):8.1f}")
        fps[label] = {"counts": counts, "doc_ids": {t: sorted(v) for t, v in docs.items()}}
    print("\n  doc ids, LLM systems:")
    for label in llms:
        for tag, docs in sorted(rows_fp[label][1].items()):
            if tag != "body":
                print(f"    {label[4:]:22} {tag:22} {', '.join(sorted(docs))}")
    results["freeform_false_positives"] = fps

    OUT.write_text(json.dumps(results, indent=2, default=list), encoding="utf-8")
    print(f"\nwrote {OUT.relative_to(PROJECT_ROOT)}")
    print("Validation figures only. The decision rule (D26 addendum) is evaluated on the")
    print("frozen test split, after 60/60 human verification.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
