"""Scores the tagger and the rule baseline under three vocabulary configurations.

    python training/eval_configs.py --seeds 11 22 33 --epochs 5

Validation only. The frozen test split is never read.

Why three configurations
------------------------
A single number hides where the difference comes from, so the same two systems
are scored three ways:

(i)   **union, no filtering** - what both systems actually see in the pipeline.
(ii)  **oracle-vocabulary baseline** - the baseline is told, in advance, exactly
      which concepts occur anywhere in the gold set. Nobody could deploy this;
      it has seen the answer key's vocabulary. It is a diagnostic that separates
      "the baseline matched the wrong things" from "the baseline missed the
      mention", and it is never treated as a comparator.
(iii) **ESCO-reportable only** - gold *and* predictions filtered to ESCO-backed
      concepts for **both** systems, so an ESCO-based figure contains nothing
      from the seed vocabulary on either side.

Intervals here are across seeds (Student-t), not a document bootstrap, and the
tagger figure is a mean across seeds. Those are different quantities and are
labelled as such wherever they are printed.

No decision is taken from any of this. The decision rule is evaluated on the
frozen test split, after 60/60 human verification.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import torch  # noqa: E402

from app.core.config import PROJECT_ROOT  # noqa: E402
from app.skills.normalizer import canonical_form, load_alias_map  # noqa: E402
from app.skills.rule_baseline import RuleBaseline  # noqa: E402
from app.skills.taxonomy import load_taxonomy  # noqa: E402
from data.gen.instruct_schema import read_jsonl  # noqa: E402
from training.bio_dataset import build_surface_index, convert_split, narrow_to_mention  # noqa: E402
from training.eval_bio import (  # noqa: E402
    canonicalise,
    paired_bootstrap,
    predictions_for_split,
    set_prf,
    t_interval,
)
from training.train_bio import RunConfig, train_one_model  # noqa: E402

SPLIT_DIR = PROJECT_ROOT / "data" / "instruct" / "splits"
RESULT_DIR = PROJECT_ROOT / "training" / "results"


def clustered_bootstrap(
    first: dict[str, float], second: dict[str, float],
    clusters: dict[str, str],
    *, resamples: int = 10_000, seed: int = 20261202,
) -> dict[str, float]:
    """Paired bootstrap that resamples whole clusters, not documents.

    Documents sharing a generator artefact - a template, a blueprint - are not
    independent: 55 validation documents come from 2 templates, so a
    document-level bootstrap treats 55 correlated observations as 55
    independent ones and reports an interval that is too narrow.

    Resampling clusters respects that correlation. The cost is a much smaller
    effective sample, which is the honest consequence of having few clusters.

    Args:
        first: Per-document score for system A.
        second: Per-document score for system B.
        clusters: Document id -> cluster id.
        resamples: Bootstrap draws.
        seed: Fixed, for reproducibility.
    """
    shared = sorted(set(first) & set(second) & set(clusters))
    if not shared:
        return {"clusters": 0, "documents": 0}

    grouped: dict[str, list[float]] = defaultdict(list)
    for key in shared:
        grouped[clusters[key]].append(first[key] - second[key])
    names = sorted(grouped)
    means = torch.tensor([statistics.fmean(grouped[name]) for name in names],
                         dtype=torch.float64)
    sizes = torch.tensor([len(grouped[name]) for name in names], dtype=torch.float64)
    observed = float((means * sizes).sum() / sizes.sum())

    generator = torch.Generator().manual_seed(seed)
    count = len(names)
    draws = torch.empty(resamples, dtype=torch.float64)
    indices = torch.randint(0, count, (resamples, count), generator=generator)
    picked_means = means[indices]
    picked_sizes = sizes[indices]
    draws = (picked_means * picked_sizes).sum(dim=1) / picked_sizes.sum(dim=1)
    low, high = torch.quantile(
        draws, torch.tensor([0.025, 0.975], dtype=torch.float64)
    ).tolist()
    sign = 1 if observed >= 0 else -1
    reversals = int((draws * sign <= 0).sum().item())
    return {"clusters": count, "documents": len(shared),
            "cluster_sizes": {name: len(grouped[name]) for name in names},
            "observed_difference": observed, "low": low, "high": high,
            "resamples": resamples, "seed": seed,
            "sign_reversal_share": reversals / resamples}


def macro_prf(
    gold_sets: dict[str, set[str]], predicted_sets: dict[str, set[str]]
) -> dict[str, float]:
    """Macro precision, recall and F1 over documents."""
    scores = [
        set_prf(gold, predicted_sets.get(key, set()))
        for key, gold in gold_sets.items()
    ]
    return {
        "precision": statistics.fmean(s[0] for s in scores),
        "recall": statistics.fmean(s[1] for s in scores),
        "f1": statistics.fmean(s[2] for s in scores),
        "documents": len(scores),
        "gold_skills": sum(len(g) for g in gold_sets.values()),
    }


def per_document_f1(
    gold_sets: dict[str, set[str]], predicted_sets: dict[str, set[str]]
) -> dict[str, float]:
    """Calculate F1 for each gold document against its predictions."""
    return {
        key: set_prf(gold, predicted_sets.get(key, set()))[2]
        for key, gold in gold_sets.items()
    }


def main() -> int:  # noqa: C901
    """Run the three configurations and the slice breakdowns."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--model", default="distilbert-base-uncased")
    args = parser.parse_args()

    from transformers import AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    taxonomy = load_taxonomy()
    alias_map = load_alias_map()
    surfaces = build_surface_index()

    surface_to_id: dict[str, str] = {}
    for skill in taxonomy.skills:
        for label in skill.all_labels:
            surface_to_id.setdefault(canonical_form(label), skill.skill_id)
        for display in alias_map.display_forms_for(skill.preferred_label):
            surface_to_id.setdefault(canonical_form(display), skill.skill_id)

    reportable_ids = {skill.skill_id for skill in taxonomy.reportable_skills}

    train_rows = read_jsonl(SPLIT_DIR / "train.jsonl")
    val_rows = read_jsonl(SPLIT_DIR / "val.jsonl")
    val_by_id = {row.id: row for row in val_rows}

    seen_in_train = {
        canonicalise(skill["name"], alias_map, surface_to_id)
        for row in train_rows for skill in row.output["skills"]
    }

    gold_sets: dict[str, set[str]] = {}
    slice_tag: dict[tuple[str, str], str] = {}
    for row in val_rows:
        keys: set[str] = set()
        for skill in row.output["skills"]:
            key = canonicalise(skill["name"], alias_map, surface_to_id)
            keys.add(key)
            slice_tag[(row.id, key)] = "seen" if key in seen_in_train else "unseen"
        gold_sets[row.id] = keys

    gold_vocabulary = frozenset().union(*gold_sets.values()) if gold_sets else frozenset()

    # --- tagger predictions, pooled per seed -------------------------------
    val_chunks, _ = convert_split(val_rows, tokenizer, surfaces=surfaces)
    tagger_sets_per_seed: list[dict[str, set[str]]] = []
    for seed in args.seeds:
        config = RunConfig(model=args.model, seed=seed, epochs=args.epochs,
                           batch_size=args.batch_size)
        print(f"training seed {seed} ...")
        model, _ = train_one_model(config, tokenizer, quiet=True)
        spans = predictions_for_split(model, val_chunks, tokenizer, device,
                                      args.batch_size)
        tagger_sets_per_seed.append({
            document_id: {
                canonicalise(val_by_id[document_id].input[start:end],
                             alias_map, surface_to_id)
                for start, end in spans.get(document_id, set())
            }
            for document_id in gold_sets
        })
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
    print()

    # --- the three configurations ------------------------------------------
    configs: dict[str, dict[str, object]] = {}

    def run_config(name: str, note: str, baseline: RuleBaseline,
                   gold_filter=None) -> None:
        """Evaluate one configuration against filtered gold labels."""
        gold = {
            key: ({identifier for identifier in value if gold_filter(identifier)}
                  if gold_filter else value)
            for key, value in gold_sets.items()
        }
        base_sets = {
            key: baseline.predict_ids(val_by_id[key].input) for key in gold
        }
        if gold_filter:
            base_sets = {
                k: {i for i in v if gold_filter(i)} for k, v in base_sets.items()
            }
        base = macro_prf(gold, base_sets)

        per_seed = []
        for seed_sets in tagger_sets_per_seed:
            filtered = {
                k: ({i for i in v if gold_filter(i)} if gold_filter else v)
                for k, v in seed_sets.items()
            }
            per_seed.append(macro_prf(gold, filtered))
        tagger = {
            metric: statistics.fmean(entry[metric] for entry in per_seed)
            for metric in ("precision", "recall", "f1")
        }
        tagger["documents"] = per_seed[0]["documents"]
        tagger["gold_skills"] = per_seed[0]["gold_skills"]
        tagger["f1_interval_across_seeds"] = t_interval(
            [entry["f1"] for entry in per_seed]
        )
        configs[name] = {"note": note, "baseline": base, "tagger": tagger,
                         "baseline_surfaces": baseline.surfaces,
                         "baseline_concepts": baseline.concepts,
                         "per_document": {
                             "baseline": per_document_f1(gold, base_sets)}}

    run_config(
        "i_union",
        "union taxonomy, no filtering - what the pipeline actually sees",
        RuleBaseline(taxonomy, alias_map),
    )
    run_config(
        "ii_oracle_vocabulary",
        "baseline vocabulary restricted to concepts present in the gold set; "
        "DIAGNOSTIC ONLY, it has seen the answer key's vocabulary",
        RuleBaseline(taxonomy, alias_map, allowed_ids=gold_vocabulary),
    )
    run_config(
        "iii_esco_reportable",
        "gold AND predictions filtered to ESCO-backed concepts, both systems",
        RuleBaseline(taxonomy, alias_map, reportable_only=True),
        gold_filter=lambda identifier: identifier in reportable_ids,
    )

    print("=" * 76)
    print("2. MACRO SKILL-SET P / R / F1, VALIDATION, THREE CONFIGURATIONS")
    print("=" * 76)
    for name, payload in configs.items():
        base, tagger = payload["baseline"], payload["tagger"]
        print(f"\n({name})  {payload['note']}")
        print(f"   documents {base['documents']}   gold skills "
              f"{base['gold_skills']}   baseline vocabulary "
              f"{payload['baseline_concepts']} concepts / "
              f"{payload['baseline_surfaces']} surfaces")
        print(f"   {'system':24} {'P':>8} {'R':>8} {'F1':>8}")
        print(f"   {'rule baseline':24} {base['precision']:8.4f} "
              f"{base['recall']:8.4f} {base['f1']:8.4f}")
        interval = tagger["f1_interval_across_seeds"]
        print(f"   {'tagger (seed mean)':24} {tagger['precision']:8.4f} "
              f"{tagger['recall']:8.4f} {tagger['f1']:8.4f}")
        if "low" in interval:
            print(f"   {'':24} {'':8} {'':8} "
                  f"[{interval['low']:.4f}, {interval['high']:.4f}] "
                  f"across seeds, t(0.975,df={interval['df']})")

    # --- 3. slices, both systems ------------------------------------------
    print()
    print("=" * 76)
    print("3. SLICES - recall over gold skills, both systems (union config)")
    print("=" * 76)
    baseline = RuleBaseline(taxonomy, alias_map)
    base_sets = {key: baseline.predict_ids(val_by_id[key].input) for key in gold_sets}

    slices: dict[str, dict[str, Counter[str]]] = {
        "seen_unseen": {"baseline": Counter(), "tagger": Counter()},
        "subset": {"baseline": Counter(), "tagger": Counter()},
    }
    for document_id, gold in gold_sets.items():
        subset = val_by_id[document_id].tags.subset
        for key in gold:
            tag = slice_tag[(document_id, key)]
            slices["seen_unseen"]["baseline"][f"{tag}:{'hit' if key in base_sets[document_id] else 'miss'}"] += 1
            slices["subset"]["baseline"][f"{subset}:{'hit' if key in base_sets[document_id] else 'miss'}"] += 1
            hits = sum(1 for seed_sets in tagger_sets_per_seed
                       if key in seed_sets[document_id])
            slices["seen_unseen"]["tagger"][f"{tag}:hit"] += hits
            slices["seen_unseen"]["tagger"][f"{tag}:miss"] += len(tagger_sets_per_seed) - hits
            slices["subset"]["tagger"][f"{subset}:hit"] += hits
            slices["subset"]["tagger"][f"{subset}:miss"] += len(tagger_sets_per_seed) - hits

    for slice_name, systems in slices.items():
        print(f"\n  by {slice_name}:")
        groups = sorted({k.split(':')[0] for k in systems['baseline']})
        print(f"    {'group':20} {'n gold':>8} {'baseline R':>12} {'tagger R':>12}")
        for group in groups:
            b_hit = systems["baseline"][f"{group}:hit"]
            b_total = b_hit + systems["baseline"][f"{group}:miss"]
            t_hit = systems["tagger"][f"{group}:hit"]
            t_total = t_hit + systems["tagger"][f"{group}:miss"]
            print(f"    {group:20} {b_total:8} {b_hit / max(b_total, 1):12.4f} "
                  f"{t_hit / max(t_total, 1):12.4f}")

    # --- 4. clustered bootstrap -------------------------------------------
    print()
    print("=" * 76)
    print("4. PAIRED BOOTSTRAP RESAMPLED BY CLUSTER, VALIDATION")
    print("=" * 76)
    print("  blueprint_id is null for all 90 validation documents, so")
    print("  resampling by blueprint is not possible here. The nearest")
    print("  available grouping is the generator artefact: template_id for the")
    print("  70 templated documents, with each of the 20 freeform documents")
    print("  its own cluster, since they share no template.")
    clusters = {
        row.id: (row.provenance.template_id or f"freeform:{row.id}")
        for row in val_rows
    }
    tagger_mean = {
        document_id: statistics.fmean(
            set_prf(gold_sets[document_id], seed_sets[document_id])[2]
            for seed_sets in tagger_sets_per_seed
        )
        for document_id in gold_sets
    }
    base_f1 = per_document_f1(gold_sets, base_sets)

    doc_boot = paired_bootstrap(tagger_mean, base_f1)
    clust = clustered_bootstrap(tagger_mean, base_f1, clusters)
    print()
    print(f"  {'resampling unit':22} {'difference':>12} {'95% CI':>26} "
          f"{'reversals':>10}")
    print(f"  {'document (n=' + str(doc_boot['documents']) + ')':22} "
          f"{doc_boot['observed_difference']:+12.4f} "
          f"{'[' + format(doc_boot['low'], '+.4f') + ', ' + format(doc_boot['high'], '+.4f') + ']':>26} "
          f"{doc_boot['sign_reversal_share']:10.4%}")
    print(f"  {'cluster (n=' + str(clust['clusters']) + ')':22} "
          f"{clust['observed_difference']:+12.4f} "
          f"{'[' + format(clust['low'], '+.4f') + ', ' + format(clust['high'], '+.4f') + ']':>26} "
          f"{clust['sign_reversal_share']:10.4%}")
    print()
    print(f"  cluster sizes: {clust['cluster_sizes'] if clust['clusters'] <= 8 else dict(list(clust['cluster_sizes'].items())[:4])}")
    print(f"  ... {clust['clusters']} clusters total "
          f"({sum(1 for v in clust['cluster_sizes'].values() if v == 1)} singletons)")
    print()
    print("  The cluster interval is the one to read: 55 of 90 documents come")
    print("  from 2 templates, so a document-level bootstrap treats correlated")
    print("  observations as independent and understates the interval.")

    out = RESULT_DIR / "eval_val_configs.json"
    out.write_text(json.dumps({
        "split": "val",
        "seeds": args.seeds,
        "gold_id_space": "seed ids, re-canonicalised through the union taxonomy",
        "configs": {
            name: {k: v for k, v in payload.items() if k != "per_document"}
            for name, payload in configs.items()
        },
        "slices": {k: {s: dict(c) for s, c in v.items()} for k, v in slices.items()},
        "bootstrap_by_document": doc_boot,
        "bootstrap_by_cluster": clust,
    }, indent=2), encoding="utf-8")
    print(f"\nwrote {out.relative_to(PROJECT_ROOT)}")
    print("\nNo decision is taken from these figures. The decision rule is")
    print("evaluated on the frozen test split, after 60/60 human verification.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
