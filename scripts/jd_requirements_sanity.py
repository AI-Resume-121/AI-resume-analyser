"""Sanity check of the JD requirement parser on real Djinni job descriptions.

Counts only: no JD text, title, company or skill string is printed. Cue
phrases are printed because they come from the parser's own lists
(``app/jd/requirements.py``), not from the documents. Local only; nothing is
sent anywhere.

    python scripts/jd_requirements_sanity.py --count 30 --seed 11
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse  # noqa: E402
from collections import Counter  # noqa: E402

from app.core.config import PROJECT_ROOT  # noqa: E402
from app.extract.rule import RuleExtractor  # noqa: E402
from app.jd.requirements import RequirementReader  # noqa: E402
from app.llm.schema import Requirement  # noqa: E402
from app.parsing.normalizer import normalize_text  # noqa: E402

JD_FILE = PROJECT_ROOT / "data" / "external" / "djinni" / "job_descriptions_en.parquet"
TEXT_COLUMNS = ("Long Description", "description", "Description")


def main() -> int:
    """Run the jd requirements sanity command-line workflow."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=30)
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()

    import pandas as pd

    if not JD_FILE.exists():
        print("JD corpus missing - run: python scripts/download_djinni.py --jobs")
        return 1
    columns = list(pd.read_parquet(JD_FILE).columns)
    column = next((c for c in TEXT_COLUMNS if c in columns), None)
    if column is None:
        print(f"no text column among {TEXT_COLUMNS}; columns are {columns}")
        return 1
    frame = pd.read_parquet(JD_FILE, columns=[column]).dropna()
    sample = frame.sample(n=min(args.count, len(frame)), random_state=args.seed)

    extractor = RuleExtractor()
    mentions_by_source: Counter[str] = Counter()
    skills_by_level: Counter[str] = Counter()
    cues: Counter[tuple[str, str]] = Counter()
    docs_with: Counter[str] = Counter()
    no_skill_docs = 0
    for raw in sample[column]:
        text = normalize_text(str(raw))
        reader = RequirementReader(text)
        per_skill: dict[str, tuple[Requirement, str]] = {}
        for m in extractor.extract(text, "job"):
            decision = reader.level_at(m.start, m.end)
            mentions_by_source[decision.source] += 1
            if decision.cue:
                cues[(decision.level.value, decision.cue)] += 1
            label = "no-cue" if decision.source == "default" else decision.level.value
            current = per_skill.get(m.key)
            # Required (cued) beats preferred beats no cue, as in weigh().
            rank = {"must_have": 2, "nice_to_have": 1, "no-cue": 0}
            if current is None or rank[label] > rank[current[0]]:
                per_skill[m.key] = (label, decision.source)
        if not per_skill:
            no_skill_docs += 1
        for label, _ in per_skill.values():
            skills_by_level[label] += 1
        for label in {label for label, _ in per_skill.values()}:
            docs_with[label] += 1

    total = sum(skills_by_level.values())
    print(f"JDs: {len(sample)} (seed {args.seed}); JDs with no lexicon skill: {no_skill_docs}")
    print(f"distinct (JD, skill) pairs: {total}")
    for label in ("must_have", "nice_to_have", "no-cue"):
        n = skills_by_level[label]
        print(f"  {label:13} {n:5}  ({n / max(total, 1):.1%})   in {docs_with[label]} JDs")
    print(f"mentions by deciding source: {dict(mentions_by_source)}")
    print("cue phrases that fired (level, phrase): mentions")
    for (level, phrase), n in cues.most_common():
        print(f"  {level:13} {phrase!r:28} {n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
