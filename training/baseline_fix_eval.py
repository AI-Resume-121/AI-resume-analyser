"""Re-score the rule baseline after the D25 fixes, against cached tagger offsets.

    python training/baseline_fix_eval.py --cache <scratch>/val_tagger_spans.json

Validation only. Writes ``training/results/eval_val_after_d25.json`` and leaves
the pre-fix record (``eval_val_analysis.json``, ``eval_val_configs.json``)
untouched, so the effect of the fix stays visible.

Two gold views are scored:

* **all keys** - exactly as before;
* **taxonomy keys only** - the 37 gold keys that resolve to no taxonomy concept
  are removed from gold *and* from every system's predictions, so neither
  side is credited or penalised for them.

Also answers: of the non-taxonomy gold keys the tagger recovers, how many
already occur in train gold.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from app.core.config import PROJECT_ROOT  # noqa: E402
from app.skills.normalizer import load_alias_map  # noqa: E402
from app.skills.rule_baseline import RuleBaseline  # noqa: E402
from app.skills.surfaces import canonical_key, scoring_table  # noqa: E402
from app.skills.taxonomy import load_taxonomy  # noqa: E402
from data.gen.instruct_schema import read_jsonl  # noqa: E402
from training.eval_bio import paired_bootstrap, set_prf  # noqa: E402
from training.eval_configs import clustered_bootstrap, macro_prf  # noqa: E402
from training.val_analysis import tagger_spans  # noqa: E402

SPLIT_DIR = PROJECT_ROOT / "data" / "instruct" / "splits"
OUT = PROJECT_ROOT / "training" / "results" / "eval_val_after_d25.json"


def main() -> int:  # noqa: C901
    """Re-score after D25. Returns an exit code."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--model", default="distilbert-base-uncased")
    parser.add_argument("--cache", required=True)
    args = parser.parse_args()

    taxonomy = load_taxonomy()
    alias_map = load_alias_map()
    table = scoring_table(taxonomy, alias_map)
    ids = {skill.skill_id for skill in taxonomy.skills}

    def key_of(text: str) -> str:
        """Map a skill surface to its canonical key."""
        return canonical_key(text, alias_map, table)

    train_rows = read_jsonl(SPLIT_DIR / "train.jsonl")
    val_rows = read_jsonl(SPLIT_DIR / "val.jsonl")
    by_id = {row.id: row for row in val_rows}
    freeform = {row.id for row in val_rows if row.tags.subset == "freeform"}
    clusters = {row.id: (row.provenance.template_id or f"freeform:{row.id}")
                for row in val_rows}
    gold = {row.id: {key_of(s["name"]) for s in row.output["skills"]} for row in val_rows}
    train_gold = {key_of(s["name"]) for row in train_rows for s in row.output["skills"]}

    spans = tagger_spans(args, val_rows)
    tagger_sets = [
        {doc: {key_of(by_id[doc].input[s:e]) for s, e in spans[seed].get(doc, [])}
         for doc in gold}
        for seed in spans
    ]
    oracle = RuleBaseline(taxonomy, alias_map,
                          allowed_ids=frozenset().union(*gold.values()))
    union = RuleBaseline(taxonomy, alias_map)
    oracle_sets = {doc: oracle.predict_ids(by_id[doc].input) for doc in gold}
    union_sets = {doc: union.predict_ids(by_id[doc].input) for doc in gold}

    def only_taxonomy(sets: dict[str, set[str]]) -> dict[str, set[str]]:
        """Filter predicted skills to taxonomy-backed IDs."""
        return {doc: {k for k in keys if k in ids} for doc, keys in sets.items()}

    views = {
        "all keys": (gold, oracle_sets, union_sets, tagger_sets),
        "taxonomy keys only": (
            only_taxonomy(gold), only_taxonomy(oracle_sets),
            only_taxonomy(union_sets), [only_taxonomy(s) for s in tagger_sets],
        ),
    }
    excluded = sum(1 for keys in gold.values() for k in keys if k not in ids)
    print(f"oracle baseline vocabulary : {oracle.concepts} keys / {oracle.surfaces} surfaces")
    print(f"union baseline vocabulary  : {union.concepts} keys / {union.surfaces} surfaces")
    print(f"non-taxonomy gold keys     : {excluded}")
    results: dict[str, object] = {"split": "val", "fix": "D25",
                                  "non_taxonomy_gold_keys": excluded}

    for view, (g, o_sets, u_sets, t_sets) in views.items():
        print()
        print("=" * 76)
        print(f"1. ORACLE BASELINE vs TAGGER - {view}")
        print("=" * 76)
        block: dict[str, object] = {}
        for label, docs in (("all", set(g)), ("freeform", freeform)):
            gg = {d: g[d] for d in docs}
            rows = {
                "oracle rule baseline": macro_prf(gg, {d: o_sets[d] for d in docs}),
                "union rule baseline": macro_prf(gg, {d: u_sets[d] for d in docs}),
            }
            per_seed = [macro_prf(gg, {d: s[d] for d in docs}) for s in t_sets]
            rows["tagger (seed mean)"] = {
                m: statistics.fmean(p[m] for p in per_seed)
                for m in ("precision", "recall", "f1")
            }
            n_docs = len(docs)
            n_gold = sum(len(gg[d]) for d in docs)
            print(f"\n  {label}: n docs {n_docs}, n gold skills {n_gold}")
            print(f"    {'system':24} {'P':>8} {'R':>8} {'F1':>8}")
            for name, m in rows.items():
                print(f"    {name:24} {m['precision']:8.4f} {m['recall']:8.4f} {m['f1']:8.4f}")
            block[label] = {"documents": n_docs, "gold_skills": n_gold, **rows}

        tagger_f1 = {d: statistics.fmean(set_prf(g[d], s[d])[2] for s in t_sets) for d in g}
        oracle_f1 = {d: set_prf(g[d], o_sets[d])[2] for d in g}
        ff = lambda m: {k: v for k, v in m.items() if k in freeform}  # noqa: E731
        boots = {
            "all, by document": paired_bootstrap(tagger_f1, oracle_f1),
            "all, by cluster": clustered_bootstrap(tagger_f1, oracle_f1, clusters),
            "freeform, by document": paired_bootstrap(ff(tagger_f1), ff(oracle_f1)),
            "freeform, by cluster": clustered_bootstrap(ff(tagger_f1), ff(oracle_f1),
                                                        clusters),
        }
        print("\n  paired bootstrap, tagger minus ORACLE baseline (10,000 resamples, "
              "seed 20261202)")
        for name, r in boots.items():
            units = r.get("clusters", r.get("documents"))
            print(f"    {name:24} n={units:3}  diff {r['observed_difference']:+.4f}  "
                  f"95% CI [{r['low']:+.4f}, {r['high']:+.4f}]  "
                  f"reversals {r['sign_reversal_share']:.2%}")
        block["bootstrap_vs_oracle"] = boots
        results[view] = block

    print()
    print("=" * 76)
    print("2. NON-TAXONOMY GOLD KEYS THE TAGGER RECOVERS, AND TRAIN GOLD")
    print("=" * 76)
    print(f"  {'seed':>5} {'recovered':>10} {'also in train gold':>19} "
          f"{'distinct keys':>14} {'distinct in train':>18}")
    recovered_rows = []
    for seed, sets in zip(spans, tagger_sets):
        hits = [(d, k) for d in gold for k in gold[d] & sets[d] if k not in ids]
        in_train = sum(1 for _, k in hits if k in train_gold)
        distinct = {k for _, k in hits}
        distinct_train = sum(1 for k in distinct if k in train_gold)
        recovered_rows.append({"seed": seed, "recovered": len(hits),
                               "in_train_gold": in_train, "distinct": len(distinct),
                               "distinct_in_train_gold": distinct_train})
        print(f"  {seed:>5} {len(hits):10} {in_train:19} {len(distinct):14} "
              f"{distinct_train:18}")
    results["non_taxonomy_recovered"] = recovered_rows

    OUT.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nwrote {OUT.relative_to(PROJECT_ROOT)}")
    print("No decision is taken from these figures. The decision rule is")
    print("evaluated on the frozen test split, after 60/60 human verification.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
