"""Substitutes surrogates into the authorised resumes, then measures residuals.

    python scripts/surrogate_c0ldsmi1e.py --count 20 --measure-only
    python scripts/surrogate_c0ldsmi1e.py --count 20

Reads ``labeling/real_resumes.jsonl``, substitutes consistent invented values,
and writes ``labeling/real_resumes_surrogate.jsonl`` beside it - both under
``data/external/`` (gitignored, dockerignored), both still marked
``local_only``.

Then it measures what the substitution missed, with a second independent pass:
regex detectors plus NER over the *substituted* text. A residual is any
identifier-shaped span that is not a known surrogate. **No resume text is
printed** - counts, rates and character-class silhouettes only.

Substitution reduces re-identification risk; it does not eliminate it, and the
residual figures below are the evidence for how far it gets. The
``human_cleared`` flag stays unset: only a person who has read a document can
set it, and the send guard requires it.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import spacy  # noqa: E402

from app.core.config import PROJECT_ROOT  # noqa: E402
from app.parsing.pii_scrubber import contains_pii  # noqa: E402
from app.parsing.surrogate import (  # noqa: E402
    SUBSTITUTED_LABELS,
    _FIRST,
    _LAST,
    _ORGS,
    _PLACES,
    _STREETS,
    build_skill_guard,
    protected_spans,
    substitute,
)
from app.skills.normalizer import load_alias_map  # noqa: E402
from app.skills.taxonomy import load_taxonomy  # noqa: E402
from data.gen.instruct_schema import read_jsonl, write_jsonl  # noqa: E402

LABEL_DIR = PROJECT_ROOT / "data" / "external" / "c0ldsmi1e" / "labeling"
SOURCE = LABEL_DIR / "real_resumes.jsonl"
TARGET = LABEL_DIR / "real_resumes_surrogate.jsonl"
REPORT = LABEL_DIR / "SURROGATE_REPORT.md"

#: Every value the substituter can introduce. A residual is an
#: identifier-shaped span that is NOT one of these.
SURROGATE_VALUES = frozenset(
    v.lower()
    for pool in (_FIRST, _LAST, _ORGS, _PLACES, _STREETS)
    for v in pool
) | {"example.com", "555-0142", "xx 00000"}


def silhouette(text: str, limit: int = 28) -> str:
    """Character-class sketch: letters -> a, digits -> 9."""
    return re.sub(r"\d", "9", re.sub(r"[A-Za-z]", "a", text))[:limit]


def is_surrogate(text: str) -> bool:
    """True when this span is something the substituter introduced."""
    lowered = text.lower().strip()
    if lowered in SURROGATE_VALUES:
        return True
    return any(value in lowered for value in SURROGATE_VALUES)


def measure(text: str, nlp, skill_guard: list[str]) -> tuple[Counter[str], list[str]]:
    """Second-pass residual scan over substituted text.

    Returns ``(counts_by_kind, silhouettes)``. Skill spans are excluded: a
    protected skill is not a residual identifier.
    """
    counts: Counter[str] = Counter()
    shapes: list[str] = []
    protected = protected_spans(text, skill_guard)

    for rule, hits in contains_pii(text).items():
        counts[f"regex:{rule}"] += hits

    for entity in nlp(text).ents:
        if entity.label_ not in SUBSTITUTED_LABELS:
            continue
        if any(s <= entity.start_char and entity.end_char <= e for s, e in protected):
            continue
        if is_surrogate(entity.text):
            continue
        counts[f"ner:{entity.label_}"] += 1
        if len(shapes) < 10:
            shapes.append(f"{entity.label_}:{silhouette(entity.text)}")
    return counts, shapes


def main() -> int:
    """Substitute and measure. Returns a process exit code."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--measure-only", action="store_true",
                        help="Measure an existing substituted file; write nothing.")
    args = parser.parse_args()

    if not SOURCE.exists():
        print(f"{SOURCE} missing. Run: python scripts/sample_c0ldsmi1e_for_labeling.py",
              file=sys.stderr)
        return 2

    nlp = spacy.load("en_core_web_sm")
    skill_guard = build_skill_guard(load_taxonomy(), load_alias_map())
    examples = read_jsonl(SOURCE)[: args.count]

    before_pii: Counter[str] = Counter()
    after: Counter[str] = Counter()
    shapes: list[str] = []
    applied: Counter[str] = Counter()
    shifts: list[int] = []
    docs_with_residual = 0

    for example in examples:
        for rule, hits in contains_pii(example.input).items():
            before_pii[f"regex:{rule}"] += hits
        for entity in nlp(example.input).ents:
            if entity.label_ in SUBSTITUTED_LABELS:
                before_pii[f"ner:{entity.label_}"] += 1

        result = substitute(example.input, skill_guard, nlp=nlp)
        applied.update(result.counts)
        shifts.append(result.year_shift)

        residual, residual_shapes = measure(result.text, nlp, skill_guard)
        if residual:
            docs_with_residual += 1
        after.update(residual)
        shapes.extend(residual_shapes[: max(0, 10 - len(shapes))])

        if not args.measure_only:
            example.input = result.text
            example.provenance.note = (
                (example.provenance.note or "")
                + f" Surrogate-substituted (year shift {result.year_shift:+d})."
            )

    if not args.measure_only:
        write_jsonl(examples, TARGET)

    def rate(counter: Counter[str], key: str) -> str:
        """Format a finding count as a per-document rate."""
        return f"{counter[key] / max(len(examples), 1):.2f}/doc"

    print(f"documents: {len(examples)}")
    print(f"year shifts used: {sorted(set(shifts))}")
    print()
    print("substitutions applied:")
    for kind, n in applied.most_common():
        print(f"  {kind:14} {n:5}")
    print()
    kinds = sorted(set(before_pii) | set(after))
    print(f"{'signal':24} {'before':>8} {'after':>8} {'removed':>9}")
    for kind in kinds:
        b, a = before_pii[kind], after[kind]
        removed = f"{(b - a) / b:6.0%}" if b else "     --"
        print(f"  {kind:22} {b:8} {a:8} {removed:>9}")
    print()
    total_before = sum(before_pii.values())
    total_after = sum(after.values())
    print(f"  {'TOTAL':22} {total_before:8} {total_after:8} "
          f"{(total_before - total_after) / max(total_before, 1):6.0%}")
    print()
    print(f"documents with at least one residual: {docs_with_residual} of {len(examples)}")
    print()
    print("Residual recall estimate is an UPPER bound on what was removed: the")
    print("second pass uses the same detector families as the first, so an")
    print("identifier neither pass can see is counted as removed when it is not.")

    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        "# Surrogate substitution - residual measurement",
        "",
        f"Generated: {timestamp}   Documents: **{len(examples)}**",
        f"Year shifts used (whole years, one per document): {sorted(set(shifts))}",
        "",
        "## Substitutions applied",
        "",
        "| Kind | Count |",
        "| --- | --- |",
        *[f"| {kind} | {n} |" for kind, n in applied.most_common()],
        "",
        "## Identifiers before and after",
        "",
        "| Signal | Before | After | Removed |",
        "| --- | --- | --- | --- |",
    ]
    for kind in kinds:
        b, a = before_pii[kind], after[kind]
        lines.append(f"| {kind} | {b} | {a} | {(b - a) / b:.0%} |" if b
                     else f"| {kind} | {b} | {a} | - |")
    removed_share = (total_before - total_after) / max(total_before, 1)
    lines += [
        f"| **TOTAL** | **{total_before}** | **{total_after}** | "
        f"**{removed_share:.0%}** |",
        "",
        f"Documents with at least one residual: **{docs_with_residual} of {len(examples)}**",
        "",
        "## Shape examples of residuals",
        "",
        "Character-class silhouettes only (letters -> `a`, digits -> `9`).",
        "",
        *([f"- `{s}`" for s in shapes] if shapes else ["- _(none)_"]),
        "",
        "## Interpretation",
        "",
        "These rates are an **upper bound** on removal. The second pass uses the",
        "same detector families as the first, so an identifier that neither pass",
        "can see counts as removed when it is not. Free text can identify a",
        "person without naming them - an unusual job history, a rare",
        "qualification - and no substitution reaches that.",
        "",
        "So the output stays `local_only`. The `human_cleared` flag is set only",
        "by a person who has read the document, and the send guard requires it.",
    ]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nreport: {REPORT.relative_to(PROJECT_ROOT)}  [gitignored]")
    if not args.measure_only:
        print(f"wrote:  {TARGET.relative_to(PROJECT_ROOT)}  [gitignored, local_only]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
