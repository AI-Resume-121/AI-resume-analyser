"""Machine pre-check of the test labels, to shorten the human review.

    python scripts/audit_test_labels.py
    python scripts/audit_test_labels.py --show bp-011

Checks everything about a gold label that can be decided without judgement -
spans, duplicate concepts, requirement/cue agreement, derivable experience
years, placeholder contacts - and separates the examples that are mechanically
clean from the ones needing a human eye.

It does **not** mark anything reviewed. Mechanical checks cannot answer the
questions the review exists for: is this really a skill claim, is this
must-have or nice-to-have, is this document coherent. A clean report here means
"nothing obviously broken", not "verified".
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from app.core.config import PROJECT_ROOT  # noqa: E402
from app.skills.evidence import evidence_occurs, is_short_skill  # noqa: E402
from app.skills.normalizer import canonical_form, load_alias_map  # noqa: E402
from app.skills.resolver import build_concept_index  # noqa: E402
from app.skills.taxonomy import load_taxonomy  # noqa: E402
from data.gen.fact_checks import experience_years_supported  # noqa: E402
from data.gen.instruct_schema import InstructExample, read_jsonl  # noqa: E402
from data.gen.label_splitter import SPLITS, compound_candidates  # noqa: E402
from data.gen.placeholders import describe_violations, violations  # noqa: E402

TEST_PATH = PROJECT_ROOT / "data" / "instruct" / "splits" / "test.jsonl"
REVIEW_DIR = PROJECT_ROOT / "data" / "instruct" / "review"

#: Cue wording whose requirement level is unambiguous, for cross-checking a
#: JD skill's label against the cue the generator recorded.
MUST_CUES = ("required", "must", "essential", "mandatory", "non-negotiable", "need")
NICE_CUES = ("prefer", "nice", "bonus", "plus", "desirable", "welcome", "advantageous",
             "helpful", "ideally", "would also")


def audit(example: InstructExample, index) -> dict[str, list[str]]:
    """Return problems and judgement-calls for one example, by category."""
    out: dict[str, list[str]] = {}

    def add(kind: str, message: str) -> None:
        """Group an audit message under its finding category."""
        out.setdefault(kind, []).append(message)

    document = example.input
    skills = example.output["skills"]

    # --- Hard checks: these are defects, not judgements. -------------------
    for skill in skills:
        span = skill["evidence_span"]
        if document[span["start"] : span["end"]] != span["text"]:
            add("BROKEN SPAN", f"{skill['name']!r} span does not slice to its text")
        elif not evidence_occurs(document, span["text"]):
            add("BROKEN SPAN", f"{skill['name']!r} evidence not found in document")

    ids = [s.get("canonical_id") for s in skills if s.get("canonical_id")]
    for cid, n in Counter(ids).items():
        in_skills_section = [
            s for s in skills
            if s.get("canonical_id") == cid and s.get("section") == "skills"
        ]
        if len(in_skills_section) > 1:
            names = sorted({s["name"] for s in in_skills_section})
            add("DUPLICATE CONCEPT", f"{names} are one concept, listed {len(in_skills_section)}x in the skills section")

    found = violations(document)
    if found:
        add("UNSAFE CONTACT", describe_violations(found))

    years = example.output.get(
        "experience_years", example.output.get("experience_years_required")
    )
    if not experience_years_supported(document, years):
        add("YEARS UNSUPPORTED", f"gold says {years}, document gives no basis")

    if example.task.value == "job_extraction":
        for skill in skills:
            if skill.get("requirement") is None:
                add("MISSING REQUIREMENT", f"{skill['name']!r} has no must/nice label")

    # --- Judgement calls: flagged for a human, not defects. ---------------
    compounds = [s["name"] for s in skills if s["name"] in SPLITS]
    if compounds:
        add("SPLIT ME", f"joins two skills: {compounds}")
    unclassified = compound_candidates([s["name"] for s in skills])
    if unclassified:
        add("MAYBE COMPOUND", f"looks compound, unclassified: {unclassified}")

    short = sorted({s["name"] for s in skills if is_short_skill(s["name"])})
    if short:
        add("SHORT SKILL SPAN", f"check these point at the skill: {short}")

    for skill in skills:
        cue = (skill.get("cue") or "").lower()
        req = skill.get("requirement")
        if not cue or req is None:
            continue
        says_must = any(c in cue for c in MUST_CUES)
        says_nice = any(c in cue for c in NICE_CUES)
        if says_must and not says_nice and req != "must_have":
            add("CUE DISAGREES", f"{skill['name']!r} cue {cue!r} reads must-have, labelled {req}")
        if says_nice and not says_must and req != "nice_to_have":
            add("CUE DISAGREES", f"{skill['name']!r} cue {cue!r} reads nice-to-have, labelled {req}")

    unresolved = [s["name"] for s in skills if not index.resolve(s["name"])]
    if unresolved:
        add("UNRESOLVED", f"{len(unresolved)} name(s) match no taxonomy concept: "
                          f"{sorted(set(unresolved))[:6]}")

    path = REVIEW_DIR / f"{example.id}.json"
    if path.exists():
        extras = json.loads(path.read_text(encoding="utf-8")).get(
            "MAYBE_MISSING_FROM_GOLD"
        ) or []
        body = [e["skill"] for e in extras if e["where"] == "body"]
        if body:
            add("MAYBE MISSING", f"mentioned in body, absent from gold: {body}")
    return out


HARD = {"BROKEN SPAN", "DUPLICATE CONCEPT", "UNSAFE CONTACT", "YEARS UNSUPPORTED",
        "MISSING REQUIREMENT"}


def main() -> int:
    """Run the audit. Returns 1 if any hard defect is found."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--show", default="", help="Print full detail for ids containing this.")
    args = parser.parse_args()

    examples = read_jsonl(TEST_PATH)
    index = build_concept_index(load_taxonomy(), load_alias_map())
    results = {e.id: audit(e, index) for e in examples}

    hard = {i: r for i, r in results.items() if HARD & set(r)}
    soft = {i: r for i, r in results.items() if r and not HARD & set(r)}
    clean = [i for i, r in results.items() if not r]

    print(f"test examples: {len(examples)}")
    print(f"  hard defects      : {len(hard)}")
    print(f"  judgement calls   : {len(soft)}")
    print(f"  nothing flagged   : {len(clean)}")
    print()

    # Count examples per flag kind, not messages: Counter.update over a dict
    # would try to add its list values as counts.
    counts: Counter[str] = Counter()
    for result in results.values():
        counts.update(result.keys())
    print("flags by kind:")
    for kind, n in counts.most_common():
        marker = "HARD" if kind in HARD else "    "
        print(f"  {marker} {kind:22} {n} example(s)")

    if hard:
        print()
        print("HARD DEFECTS — these are bugs, not judgement calls:")
        for example_id, result in sorted(hard.items()):
            print(f"  {example_id}")
            for kind in sorted(set(result) & HARD):
                for message in result[kind]:
                    print(f"      {kind}: {message}")

    if args.show:
        print()
        for example_id, result in sorted(results.items()):
            if args.show not in example_id:
                continue
            print("=" * 74)
            print(example_id, "— nothing flagged" if not result else "")
            for kind, messages in sorted(result.items()):
                for message in messages:
                    print(f"  {kind}: {message}")

    print()
    print(f"{len(clean)} example(s) have no mechanical flag at all:")
    for example_id in sorted(clean):
        print(f"  {example_id}")
    print()
    print("This is NOT a review. It cannot judge whether a mention is a skill")
    print("claim, whether a cue is must-have or nice-to-have, or whether a")
    print("document is coherent. Nothing here was marked reviewed.")
    return 1 if hard else 0


if __name__ == "__main__":
    raise SystemExit(main())
