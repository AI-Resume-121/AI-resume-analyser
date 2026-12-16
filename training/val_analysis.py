"""Validation diagnostics: oracle freeform slice, set de-duplication, unresolved
tagger spans, and the causes of oracle-baseline recall misses.

    python training/val_analysis.py --seeds 11 22 33 --epochs 5 \
        --cache <scratch>/val_tagger_spans.json

Validation only; the frozen test split is never read. Prints counts, metrics
and document ids only - no document text, no span text, no skill names.

Tagger predictions are character offsets per document per seed. With
``--cache`` they are written once and reused, so these diagnostics never
retrain just to be re-read; the cache holds offsets only.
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
from app.skills.evidence import find_evidence  # noqa: E402
from app.skills.matcher import MAX_SURFACE_TOKENS  # noqa: E402
from app.skills.normalizer import canonical_form, load_alias_map  # noqa: E402
from app.skills.rule_baseline import MIN_SURFACE_LENGTH, RuleBaseline  # noqa: E402
from app.skills.taxonomy import load_taxonomy  # noqa: E402
from data.gen.instruct_schema import read_jsonl  # noqa: E402
from training.eval_bio import canonicalise, paired_bootstrap, set_prf  # noqa: E402
from training.eval_configs import clustered_bootstrap, macro_prf  # noqa: E402

SPLIT_DIR = PROJECT_ROOT / "data" / "instruct" / "splits"
RESULT_DIR = PROJECT_ROOT / "training" / "results"

#: An evidence span this short that holds no known surface is a written form
#: of the skill the vocabulary lacks; a longer one is a descriptive clause.
SHORT_EVIDENCE_TOKENS = 3


def tagger_spans(args, val_rows) -> dict[str, dict[str, list[list[int]]]]:
    """Per seed, per document, predicted ``[start, end]`` offsets."""
    cache = Path(args.cache) if args.cache else None
    meta = {"seeds": args.seeds, "epochs": args.epochs, "model": args.model}
    if cache and cache.exists():
        payload = json.loads(cache.read_text(encoding="utf-8"))
        if payload.get("meta") == meta:
            print(f"tagger offsets loaded from cache ({len(payload['spans'])} seeds)")
            return payload["spans"]

    from transformers import AutoTokenizer

    from training.bio_dataset import build_surface_index, convert_split
    from training.eval_bio import predictions_for_split
    from training.train_bio import RunConfig, train_one_model

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    chunks, _ = convert_split(val_rows, tokenizer, surfaces=build_surface_index())
    spans: dict[str, dict[str, list[list[int]]]] = {}
    for seed in args.seeds:
        print(f"training seed {seed} ...")
        config = RunConfig(model=args.model, seed=seed, epochs=args.epochs,
                           batch_size=args.batch_size)
        model, _ = train_one_model(config, tokenizer, quiet=True)
        predicted = predictions_for_split(model, chunks, tokenizer, device,
                                          args.batch_size)
        spans[str(seed)] = {
            key: sorted([list(span) for span in value])
            for key, value in predicted.items()
        }
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps({"meta": meta, "spans": spans}), encoding="utf-8")
    return spans


def rule(text: str) -> None:
    """Print a section heading with separator lines."""
    print("=" * 76)
    print(text)
    print("=" * 76)


def bootstrap_row(label: str, result: dict) -> None:
    """Print one bootstrap comparison with its confidence interval."""
    unit_n = result.get("clusters", result.get("documents"))
    print(f"  {label:34} n={unit_n:3}  diff {result['observed_difference']:+.4f}  "
          f"95% CI [{result['low']:+.4f}, {result['high']:+.4f}]  "
          f"reversals {result['sign_reversal_share']:.4%}")


def main() -> int:  # noqa: C901
    """Run items 1-4. Returns an exit code."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--model", default="distilbert-base-uncased")
    parser.add_argument("--cache", default="")
    args = parser.parse_args()

    taxonomy = load_taxonomy()
    alias_map = load_alias_map()
    taxonomy_ids = {skill.skill_id for skill in taxonomy.skills}
    skill_by_id = {skill.skill_id: skill for skill in taxonomy.skills}

    surface_to_id: dict[str, str] = {}
    for skill in taxonomy.skills:
        for label in skill.all_labels:
            surface_to_id.setdefault(canonical_form(label), skill.skill_id)
        for display in alias_map.display_forms_for(skill.preferred_label):
            surface_to_id.setdefault(canonical_form(display), skill.skill_id)

    def key_of(text: str) -> str:
        """Canonicalize a skill label for evaluation."""
        return canonicalise(text, alias_map, surface_to_id)

    val_rows = read_jsonl(SPLIT_DIR / "val.jsonl")
    by_id = {row.id: row for row in val_rows}
    freeform = {row.id for row in val_rows if row.tags.subset == "freeform"}

    gold: dict[str, set[str]] = {}
    entries_by_key: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in val_rows:
        keys = set()
        for entry in row.output["skills"]:
            key = key_of(entry["name"])
            keys.add(key)
            entries_by_key[(row.id, key)].append(entry)
        gold[row.id] = keys
    gold_vocabulary = frozenset().union(*gold.values())

    spans = tagger_spans(args, val_rows)
    seeds = list(spans)
    tagger_sets = [
        {doc: {key_of(by_id[doc].input[s:e]) for s, e in spans[seed].get(doc, [])}
         for doc in gold}
        for seed in seeds
    ]
    oracle = RuleBaseline(taxonomy, alias_map, allowed_ids=gold_vocabulary)
    oracle_sets = {doc: oracle.predict_ids(by_id[doc].input) for doc in gold}

    def tagger_seed_mean_f1(docs: set[str]) -> dict[str, float]:
        """Average per-document tagger F1 across seeds."""
        return {doc: statistics.fmean(set_prf(gold[doc], s[doc])[2] for s in tagger_sets)
                for doc in docs}

    def subset(mapping: dict, docs: set[str]) -> dict:
        """Restrict a mapping to the selected documents."""
        return {k: v for k, v in mapping.items() if k in docs}

    results: dict[str, object] = {"split": "val", "seeds": seeds}

    # ---- 1. oracle config, freeform slice, and bootstraps -------------------
    rule("1. ORACLE-VOCABULARY CONFIG - freeform slice and paired bootstrap")
    print(f"  oracle baseline vocabulary: {oracle.concepts} concepts / "
          f"{oracle.surfaces} surfaces (DIAGNOSTIC ONLY: it has seen the "
          f"gold vocabulary)")
    for label, docs in (("all", set(gold)), ("freeform", freeform)):
        g = subset(gold, docs)
        base = macro_prf(g, subset(oracle_sets, docs))
        per_seed = [macro_prf(g, subset(s, docs)) for s in tagger_sets]
        tag = {m: statistics.fmean(p[m] for p in per_seed)
               for m in ("precision", "recall", "f1")}
        print(f"\n  {label}: n docs {base['documents']}, n gold skills "
              f"{base['gold_skills']}")
        print(f"    {'system':26} {'P':>8} {'R':>8} {'F1':>8}")
        print(f"    {'oracle rule baseline':26} {base['precision']:8.4f} "
              f"{base['recall']:8.4f} {base['f1']:8.4f}")
        print(f"    {'tagger (seed mean)':26} {tag['precision']:8.4f} "
              f"{tag['recall']:8.4f} {tag['f1']:8.4f}")
        results[f"oracle_{label}"] = {"baseline": base, "tagger": tag}

    clusters = {row.id: (row.provenance.template_id or f"freeform:{row.id}")
                for row in val_rows}
    tagger_f1 = tagger_seed_mean_f1(set(gold))
    oracle_f1 = {doc: set_prf(gold[doc], oracle_sets[doc])[2] for doc in gold}
    print("\n  paired bootstrap, tagger (seed-mean per-document F1) minus oracle "
          "baseline,\n  10,000 resamples, seed 20261202:")
    boots = {
        "all_by_document": paired_bootstrap(tagger_f1, oracle_f1),
        "all_by_cluster": clustered_bootstrap(tagger_f1, oracle_f1, clusters),
        "freeform_by_document": paired_bootstrap(subset(tagger_f1, freeform),
                                                 subset(oracle_f1, freeform)),
        "freeform_by_cluster": clustered_bootstrap(subset(tagger_f1, freeform),
                                                   subset(oracle_f1, freeform),
                                                   clusters),
    }
    for name, result in boots.items():
        bootstrap_row(name.replace("_", " "), result)
    print("  (every freeform document is its own cluster, so the two freeform rows")
    print("   resample the same units; they differ only in the random draws)")
    results["oracle_bootstrap"] = boots

    # ---- 2. 930 mentions vs 725 scored skills ------------------------------
    rule("2. GOLD MENTIONS vs SCORED SKILLS")
    entries = sum(len(row.output["skills"]) for row in val_rows)
    distinct = sum(len(keys) for keys in gold.values())
    same_name = differing_names = 0
    for (doc, key), group in entries_by_key.items():
        if len(group) < 2:
            continue
        names = Counter(entry["name"] for entry in group)
        same_name += sum(count - 1 for count in names.values())
        differing_names += len(names) - 1
    unresolved = sum(1 for keys in gold.values() for k in keys if k not in taxonomy_ids)
    print(f"  gold skill entries (mentions)          : {entries}")
    print(f"  scored (document, canonical key) pairs : {distinct}")
    print(f"  collapsed                              : {entries - distinct}")
    print(f"    same name string repeated in a doc   : {same_name}")
    print(f"    different strings, same concept      : {differing_names}")
    print(f"  scored keys that are not taxonomy ids  : {unresolved}")
    print()
    print("  De-duplication rule (identical for gold and every system):")
    print("    per document, the scored set is { canonicalise(name) } over its")
    print("    skill entries, so each concept counts once per document however")
    print("    many times it is mentioned. canonicalise(name):")
    print("      1. canonical_form(name), looked up in the surface->id table built")
    print("         from every taxonomy label and alias display form -> that id;")
    print("      2. else alias_map.resolve(name) -> the id of the resolved form;")
    print("      3. else the normalised string itself, as its own key.")
    results["dedup"] = {"entries": entries, "scored": distinct,
                        "same_name_repeats": same_name,
                        "different_strings_same_concept": differing_names,
                        "unresolved_scored_keys": unresolved}

    # ---- 3. tagger spans with no canonical concept -------------------------
    rule("3. TAGGER SPANS WITH NO CANONICAL CONCEPT")
    rows3 = []
    for seed, sets in zip(seeds, tagger_sets):
        total = unresolved_spans = 0
        tp = fp = 0
        for doc in gold:
            for s, e in spans[seed].get(doc, []):
                total += 1
                key = key_of(by_id[doc].input[s:e])
                if key in taxonomy_ids:
                    continue
                unresolved_spans += 1
                if key in gold[doc]:
                    tp += 1
                else:
                    fp += 1
        without = {doc: {k for k in sets[doc] if k in taxonomy_ids} for doc in gold}
        rows3.append({"seed": seed, "spans": total, "unresolved": unresolved_spans,
                      "matched_gold": tp, "false_positive": fp,
                      "f1_as_scored": macro_prf(gold, sets)["f1"],
                      "f1_if_dropped": macro_prf(gold, without)["f1"]})
    print(f"  {'seed':>5} {'spans':>6} {'no id':>6} {'= gold':>7} {'FP':>4} "
          f"{'F1 scored':>10} {'F1 if dropped':>14}")
    for r in rows3:
        print(f"  {r['seed']:>5} {r['spans']:6} {r['unresolved']:6} "
              f"{r['matched_gold']:7} {r['false_positive']:4} "
              f"{r['f1_as_scored']:10.4f} {r['f1_if_dropped']:14.4f}")
    print()
    print("  What happens to them: they are NOT dropped. canonicalise() falls back")
    print("  to the normalised span text as the key. Such a key scores as a true")
    print("  positive only if the document's gold set holds the same fallback key")
    print("  (a gold name that also resolved to no concept); otherwise it is a")
    print("  false positive. Gold fallback keys get the same treatment, so the")
    print("  rule is symmetric.")
    results["unresolved_tagger_spans"] = rows3

    # ---- 4. oracle baseline recall misses ----------------------------------
    rule("4. ORACLE BASELINE RECALL MISSES BY CAUSE")
    causes: dict[str, list[str]] = defaultdict(list)
    sub_causes: Counter[str] = Counter()
    predicted_spans = {doc: oracle.predict(by_id[doc].input).spans for doc in gold}
    for doc in sorted(gold):
        document = by_id[doc].input
        for key in sorted(gold[doc] - oracle_sets[doc]):
            group = entries_by_key[(doc, key)]

            def invalid(entry: dict) -> bool:
                """Detect an evidence span outside or inconsistent with its document."""
                span = entry["evidence_span"]
                s, e = span["start"], span["end"]
                return not (0 <= s < e <= len(document)) or document[s:e] != span["text"]

            if all(invalid(entry) for entry in group):
                causes["probable gold-label error"].append(doc)
                continue
            if key not in taxonomy_ids:
                causes["gold name resolves to no taxonomy concept"].append(doc)
                continue
            skill = skill_by_id[key]
            surfaces = list(skill.all_labels) + list(
                alias_map.display_forms_for(skill.preferred_label)
            )
            present = [s for s in surfaces if find_evidence(document, s)]
            if present:
                causes["matcher/locator limit"].append(doc)
                if all(len(s.strip()) < MIN_SURFACE_LENGTH for s in present):
                    sub_causes["surface below the minimum length"] += 1
                elif all(len(s.split()) > MAX_SURFACE_TOKENS for s in present):
                    sub_causes["surface beyond the token cap"] += 1
                elif any(
                    ps < me and ms < pe
                    for s in present for ms, me in find_evidence(document, s)
                    for ps, pe in predicted_spans[doc]
                ):
                    sub_causes["swallowed by an overlapping longer match"] += 1
                else:
                    sub_causes["other"] += 1
                continue
            names_in_doc = any(find_evidence(document, entry["name"]) for entry in group)
            short = any(
                len(entry["evidence_span"]["text"].split()) <= SHORT_EVIDENCE_TOKENS
                for entry in group
            )
            if names_in_doc or short:
                causes["alias absent from map"].append(doc)
            else:
                causes["paraphrase"].append(doc)

    missed = sum(len(v) for v in causes.values())
    print(f"  gold (document, concept) pairs : {distinct}")
    print(f"  missed by the oracle baseline  : {missed}  "
          f"(micro miss rate {missed / distinct:.4f}; the 0.1119 gap is macro)")
    print()
    order = ["alias absent from map", "paraphrase", "matcher/locator limit",
             "probable gold-label error", "gold name resolves to no taxonomy concept"]
    for cause in order:
        docs = causes.get(cause, [])
        print(f"  {cause:42} {len(docs):4}")
        if docs:
            print(f"      doc ids: {', '.join(sorted(set(docs)))}")
    if sub_causes:
        print("\n  matcher/locator limit, by sub-cause:")
        for name, count in sub_causes.most_common():
            print(f"      {name:42} {count:4}")
    print()
    print("  Decision rule, applied in this order to each missed pair:")
    print("    1. every gold evidence span has invalid offsets or offsets that")
    print("       disagree with its own text -> probable gold-label error")
    print("    2. the gold key is not a taxonomy id -> resolves to no concept")
    print("       (uncatchable by any lookup; mixes unmapped aliases and skills")
    print("       outside the taxonomy, which no automatic rule can separate)")
    print("    3. a known surface of the concept occurs anywhere in the document")
    print("       -> matcher/locator limit")
    print("    4. the gold name occurs in the document, or the evidence is <= 3")
    print(f"       tokens, yet no known surface does -> alias absent from map")
    print("    5. otherwise -> paraphrase (a descriptive clause)")
    print("  Only mechanical label errors are detectable automatically. A label")
    print("  that is well-formed but semantically wrong lands in 'paraphrase', so")
    print("  those doc ids are the ones worth a human read.")
    results["oracle_misses"] = {
        "pairs": distinct, "missed": missed,
        "by_cause": {c: sorted(set(causes.get(c, []))) for c in order},
        "counts": {c: len(causes.get(c, [])) for c in order},
        "matcher_sub_causes": dict(sub_causes),
    }

    out = RESULT_DIR / "eval_val_analysis.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nwrote {out.relative_to(PROJECT_ROOT)}")
    print("No decision is taken from these figures. The decision rule is")
    print("evaluated on the frozen test split, after 60/60 human verification.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
