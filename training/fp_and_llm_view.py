"""Freeform false-positive anatomy, and LLM v2 under the taxonomy-keys-only view.

    python training/fp_and_llm_view.py --cache <scratch>/val_tagger_spans.json

Validation only; no gold label is read for anything but scoring, and none is
changed. Prints counts, metrics and document ids only.

Item 1 - every freeform false positive of the fixed rule baseline, the tagger
(per seed, then the 3-seed mean) and LLM v2 is classified as:

* ``body`` / ``education`` / ``title`` / ``header`` - the tag the
  unlabelled-mention finder gives a mention at that position
  (:func:`app.skills.unlabelled.classify_context`), taken at the first place
  the system's predicted surface occurs; or
* ``not present verbatim`` - the predicted skill's surface does not occur in
  the document under the canonical locator rule.

For the baseline and the tagger the predicted surface is document text, so it
is always present; only the LLM, which writes a name, can land in the last
bucket. Only the finder's *context tag* is used, not its matcher: the finder
still builds its vocabulary from ``display_forms_for()`` (the D25 bug class)
and trusts stored gold ``canonical_id`` values, which D5 says to re-resolve.

Item 2 - LLM v2 P/R/F1 with the 37 non-taxonomy gold keys removed from gold and
every system's predictions, and paired bootstraps of LLM v2 minus the fixed
union baseline and LLM v2 minus the tagger (seed mean), by document and by
cluster. LLM v2 predictions are re-derived from the gateway cache; no call is
made, and the run refuses if any response is missing.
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
from training.llm_baseline import MODEL, TEMPERATURE, build_messages_v2, v2_pairs  # noqa: E402
from training.val_analysis import tagger_spans  # noqa: E402

SPLIT_DIR = PROJECT_ROOT / "data" / "instruct" / "splits"
OUT = PROJECT_ROOT / "training" / "results" / "eval_val_fp_llm_view.json"
TAGS = ("body", "education", "title", "header", "not present verbatim")


def classify(document: str, starts: list[int]) -> str:
    """Finder context tag at the first occurrence, or not-present."""
    return classify_context(document, min(starts)) if starts else "not present verbatim"


def main() -> int:  # noqa: C901
    """Run items 1 and 2. Returns an exit code."""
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
    ids = {s.skill_id for s in taxonomy.skills}

    def key_of(text: str) -> str:
        """Map a skill surface to its canonical key."""
        return canonical_key(text, alias_map, table)

    rows = read_jsonl(SPLIT_DIR / "val.jsonl")
    by_id = {r.id: r for r in rows}
    freeform = {r.id for r in rows if r.tags.subset == "freeform"}
    clusters = {r.id: (r.provenance.template_id or f"freeform:{r.id}") for r in rows}
    gold = {r.id: {key_of(s["name"]) for s in r.output["skills"]} for r in rows}

    # --- predictions -------------------------------------------------------
    baseline = RuleBaseline(taxonomy, alias_map)
    base_hits: dict[str, dict[str, list[int]]] = {}
    for r in rows:
        pred = baseline.predict(r.input)
        hits: dict[str, list[int]] = defaultdict(list)
        for (start, _), surface in zip(pred.spans, pred.surfaces):
            hits[baseline.surface_table[surface]].append(start)
        base_hits[r.id] = hits

    spans = tagger_spans(args, rows)
    seeds = list(spans)
    tag_hits = []
    for seed in seeds:
        per_doc = {}
        for r in rows:
            hits: dict[str, list[int]] = defaultdict(list)
            for start, end in spans[seed].get(r.id, []):
                hits[key_of(r.input[start:end])].append(start)
            per_doc[r.id] = hits
        tag_hits.append(per_doc)

    llm_hits: dict[str, dict[str, list[int]]] = {}
    llm_quote_grounded: dict[str, set[str]] = {}
    for r in rows:
        path = CACHE_DIR / f"{_cache_key(MODEL, build_messages_v2(r.instruction, r.input), TEMPERATURE)}.json"
        if not path.exists():
            raise SystemExit(f"no cached v2 response for {r.id}; refusing to call")
        try:
            pairs, _ = v2_pairs(extract_json_block(
                json.loads(path.read_text(encoding="utf-8"))["text"]))
        except ValueError:
            pairs = []
        hits = defaultdict(list)
        grounded = set()
        for name, quote in pairs:
            k = key_of(name)
            hits[k].extend(start for start, _ in find_evidence(r.input, name))
            if quote and find_evidence(r.input, quote):
                grounded.add(k)
        llm_hits[r.id] = hits
        llm_quote_grounded[r.id] = grounded

    results: dict[str, object] = {"split": "val"}

    # --- 1. freeform false positives ---------------------------------------
    print("=" * 76)
    print("1. FREEFORM FALSE POSITIVES BY FINDER CONTEXT TAG (20 documents)")
    print("=" * 76)

    def fp_table(hits_by_doc) -> tuple[Counter[str], dict[str, set[str]]]:
        """Count false positives by skill and affected document."""
        counts: Counter[str] = Counter()
        docs: dict[str, set[str]] = defaultdict(set)
        for doc in sorted(freeform):
            for k, starts in hits_by_doc[doc].items():
                if k in gold[doc]:
                    continue
                tag = classify(by_id[doc].input, starts)
                counts[tag] += 1
                docs[tag].add(doc)
        return counts, docs

    systems: dict[str, tuple[dict[str, float], dict[str, set[str]]]] = {}
    base_counts, base_docs = fp_table(base_hits)
    systems["rule baseline (fixed)"] = ({t: float(base_counts[t]) for t in TAGS}, base_docs)
    seed_counts = []
    tagger_docs: dict[str, Counter[str]] = defaultdict(Counter)
    for hits in tag_hits:
        counts, docs = fp_table(hits)
        seed_counts.append(counts)
        for tag, ds in docs.items():
            tagger_docs[tag].update(ds)
    systems["tagger (3-seed mean)"] = (
        {t: statistics.fmean(c[t] for c in seed_counts) for t in TAGS},
        {t: set(c) for t, c in tagger_docs.items()},
    )
    llm_counts, llm_docs = fp_table(llm_hits)
    systems["LLM v2"] = ({t: float(llm_counts[t]) for t in TAGS}, llm_docs)

    print(f"  {'system':24}" + "".join(f"{t:>12}" for t in ("body", "education", "title", "header"))
          + f"{'not verbatim':>14}{'total':>8}")
    for name, (counts, _) in systems.items():
        print(f"  {name:24}" + "".join(f"{counts[t]:12.1f}" for t in TAGS[:4])
              + f"{counts[TAGS[4]]:14.1f}{sum(counts.values()):8.1f}")
    print("\n  tagger per seed: " + "; ".join(
        f"seed {s}: " + ", ".join(f"{t} {c[t]}" for t in TAGS if c[t])
        for s, c in zip(seeds, seed_counts)))

    not_verbatim_grounded = sum(
        1 for doc in freeform for k, starts in llm_hits[doc].items()
        if k not in gold[doc] and not starts and k in llm_quote_grounded[doc]
    )
    print(f"\n  LLM 'not present verbatim' false positives whose quote IS found: "
          f"{not_verbatim_grounded} of {int(llm_counts[TAGS[4]])}")
    print("  (the model named the skill in its own words while quoting real text)")

    print("\n  doc ids per system and tag (tagger: seeds in which the doc has such an FP)")
    for name, (_, docs) in systems.items():
        print(f"  {name}")
        for tag in TAGS:
            if tag not in docs or not docs[tag]:
                continue
            if name.startswith("tagger"):
                listed = ", ".join(f"{d}({tagger_docs[tag][d]})" for d in sorted(docs[tag]))
            else:
                listed = ", ".join(sorted(docs[tag]))
            print(f"    {tag:22} {listed}")
    results["freeform_false_positives"] = {
        name: {"counts": counts, "doc_ids": {t: sorted(d) for t, d in docs.items()}}
        for name, (counts, docs) in systems.items()
    }

    # --- 2. LLM v2, taxonomy-keys-only view --------------------------------
    print()
    print("=" * 76)
    print("2. TAXONOMY-KEYS-ONLY VIEW: LLM v2 with the baseline and the tagger")
    print("=" * 76)

    def only(sets: dict[str, set[str]]) -> dict[str, set[str]]:
        """Restrict document skill sets to selected IDs."""
        return {d: {k for k in ks if k in ids} for d, ks in sets.items()}

    g = only(gold)
    llm_sets = only({d: set(h) for d, h in llm_hits.items()})
    base_sets = only({d: set(h) for d, h in base_hits.items()})
    tag_sets = [only({d: set(h) for d, h in hits.items()}) for hits in tag_hits]
    print(f"  non-taxonomy gold keys removed: "
          f"{sum(len(gold[d]) - len(g[d]) for d in gold)}")
    view: dict[str, object] = {}
    for label, docs in (("all", set(g)), ("freeform", freeform)):
        gg = {d: g[d] for d in docs}
        rows_ = {"LLM v2": macro_prf(gg, {d: llm_sets[d] for d in docs}),
                 "rule baseline (fixed)": macro_prf(gg, {d: base_sets[d] for d in docs})}
        per_seed = [macro_prf(gg, {d: s[d] for d in docs}) for s in tag_sets]
        rows_["tagger (seed mean)"] = {m: statistics.fmean(p[m] for p in per_seed)
                                       for m in ("precision", "recall", "f1")}
        print(f"\n  {label}: n docs {len(docs)}, n gold skills {sum(len(gg[d]) for d in docs)}")
        print(f"    {'system':24} {'P':>8} {'R':>8} {'F1':>8}")
        for name, m in rows_.items():
            print(f"    {name:24} {m['precision']:8.4f} {m['recall']:8.4f} {m['f1']:8.4f}")
        view[label] = rows_

    llm_f1 = {d: set_prf(g[d], llm_sets[d])[2] for d in g}
    base_f1 = {d: set_prf(g[d], base_sets[d])[2] for d in g}
    tag_f1 = {d: statistics.fmean(set_prf(g[d], s[d])[2] for s in tag_sets) for d in g}
    ff = lambda m: {k: v for k, v in m.items() if k in freeform}  # noqa: E731
    boots = {}
    print("\n  paired bootstrap, 10,000 resamples, seed 20261202")
    for other_name, other in (("rule baseline", base_f1), ("tagger", tag_f1)):
        for scope, a, b in (("all", llm_f1, other), ("freeform", ff(llm_f1), ff(other))):
            for unit, fn in (("document", paired_bootstrap),
                             ("cluster", lambda x, y: clustered_bootstrap(x, y, clusters))):
                r = fn(a, b)
                key = f"LLM v2 minus {other_name}, {scope}, by {unit}"
                boots[key] = r
                n = r.get("clusters", r.get("documents"))
                print(f"    {key:46} n={n:3}  diff {r['observed_difference']:+.4f}  "
                      f"[{r['low']:+.4f}, {r['high']:+.4f}]  rev {r['sign_reversal_share']:.2%}")
    print("    (freeform documents are each their own cluster, so the freeform")
    print("     document and cluster rows resample the same units)")
    view["bootstrap"] = boots
    results["taxonomy_only_view"] = view

    OUT.write_text(json.dumps(results, indent=2, default=list), encoding="utf-8")
    print(f"\nwrote {OUT.relative_to(PROJECT_ROOT)}")
    print("No decision is taken from these figures. The decision rule is")
    print("evaluated on the frozen test split, after 60/60 human verification.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
