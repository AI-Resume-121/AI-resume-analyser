"""De facto labelling convention on train and validation: counts only.

For every lexicon mention - the rule baseline's matcher over
``matching_surfaces`` (every label and alias, longest match wins, the canonical
locator rule) - take the **first occurrence per (document, concept)** and
report the fraction of those pairs that are in gold, grouped by:

* the finder's context tag at that occurrence (body, education, title, header);
* the sentence containing that occurrence carrying an aspirational or a
  negation cue (exact phrases in :data:`ASPIRATIONAL` and :data:`NEGATION`).

Split by templated vs freeform, with n for every cell. A cue counts only if it
lies outside every matched skill span in the document, so "learning" inside
"Machine Learning" is not an aspirational cue; how many cue hits that rule
discards is reported. The frozen test split is never read: the split paths are
fixed in code. No label is changed and no text is printed.
"""

from __future__ import annotations

import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import PROJECT_ROOT  # noqa: E402
from app.skills.normalizer import load_alias_map  # noqa: E402
from app.skills.rule_baseline import RuleBaseline  # noqa: E402
from app.skills.surfaces import canonical_key, scoring_table  # noqa: E402
from app.skills.taxonomy import load_taxonomy  # noqa: E402
from app.skills.unlabelled import classify_context  # noqa: E402
from data.gen.instruct_schema import read_jsonl  # noqa: E402

SPLITS = {name: PROJECT_ROOT / "data" / "instruct" / "splits" / f"{name}.jsonl"
          for name in ("train", "val")}
TAGS = ("body", "education", "title", "header")
ASPIRATIONAL = ("learning", "interested in", "want to", "exposure to")
NEGATION = ("no experience", "not familiar", "never used")
#: A sentence ends at . ! ? or a line break.
SENTENCE_END = re.compile(r"[.!?]\s|\n")


def cue_pattern(phrases) -> re.Pattern[str]:
    """Compile a case-insensitive pattern for cue phrases."""
    return re.compile(r"\b(?:" + "|".join(re.escape(p) for p in phrases) + r")\b", re.I)


def sentence_bounds(text: str, offset: int) -> tuple[int, int]:
    """Start and end of the sentence containing ``offset``."""
    start = 0
    for match in SENTENCE_END.finditer(text, 0, offset):
        start = match.end()
    after = SENTENCE_END.search(text, offset)
    return start, after.start() + 1 if after else len(text)


def main() -> int:
    """Run the convention stats command-line workflow."""
    taxonomy, alias_map = load_taxonomy(), load_alias_map()
    table = scoring_table(taxonomy, alias_map)
    baseline = RuleBaseline(taxonomy, alias_map)
    cues = {"aspirational": cue_pattern(ASPIRATIONAL), "negation": cue_pattern(NEGATION)}

    by_tag: dict[tuple, list[int]] = defaultdict(lambda: [0, 0])   # (split, subset, tag)
    by_cue: dict[tuple, list[int]] = defaultdict(lambda: [0, 0])   # (split, subset, cue)
    discarded: Counter[str] = Counter()
    docs: Counter[tuple] = Counter()
    for split, path in SPLITS.items():
        assert path.name != "test.jsonl"
        for row in read_jsonl(path):
            subset = "freeform" if row.tags.subset == "freeform" else "templated"
            docs[(split, subset)] += 1
            text = row.input
            gold = {canonical_key(s["name"], alias_map, table) for s in row.output["skills"]}
            pred = baseline.predict(text)
            skill_spans = list(pred.spans)
            first: dict[str, int] = {}
            for (start, _), surface in zip(pred.spans, pred.surfaces):
                key = baseline.surface_table[surface]
                first[key] = min(start, first.get(key, start))

            def inside_skill(a: int, b: int) -> bool:
                """Check whether a span overlaps a known skill span."""
                return any(s < b and a < e for s, e in skill_spans)

            for key, start in first.items():
                hit = key in gold
                cell = by_tag[(split, subset, classify_context(text, start))]
                cell[0] += hit
                cell[1] += 1
                lo, hi = sentence_bounds(text, start)
                for name, pattern in cues.items():
                    found = False
                    for m in pattern.finditer(text, lo, hi):
                        if inside_skill(m.start(), m.end()):
                            discarded[name] += 1
                        else:
                            found = True
                    if found:
                        cell = by_cue[(split, subset, name)]
                        cell[0] += hit
                        cell[1] += 1

    print("Cue phrases (case-insensitive, whole words, in the sentence of the first occurrence):")
    print(f"  aspirational: {', '.join(repr(p) for p in ASPIRATIONAL)}")
    print(f"  negation    : {', '.join(repr(p) for p in NEGATION)}")
    print("  a cue inside any matched skill span is ignored; ignored hits: "
          + ", ".join(f"{k} {v}" for k, v in discarded.items()))
    print("\nDocuments: " + ", ".join(f"{s}/{t} {n}" for (s, t), n in sorted(docs.items())))

    def fmt(cell) -> str:
        """Format a count and denominator as a displayed proportion."""
        k, n = cell
        return f"{k / n:6.3f} (n={n:4})" if n else f"{'-':>6} (n=   0)"

    for title, groups, cells in (("BY CONTEXT TAG", TAGS, by_tag),
                                 ("BY CUE IN THE SENTENCE", ("aspirational", "negation"), by_cue)):
        print(f"\nFraction of (document, concept) pairs in gold, {title}")
        cols = [(s, t) for s in SPLITS for t in ("templated", "freeform")]
        print(f"  {'':14}" + "".join(f"{s + '/' + t:>20}" for s, t in cols))
        for group in groups:
            print(f"  {group:14}" + "".join(f"{fmt(cells[(s, t, group)]):>20}" for s, t in cols))
    print("\nNo label was read from or written to the test split; no label was changed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
