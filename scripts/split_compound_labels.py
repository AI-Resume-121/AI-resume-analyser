"""Applies the compound-label splitter to a generated corpus, in place.

    python scripts/split_compound_labels.py --dry-run
    python scripts/split_compound_labels.py

Rewrites `data/instruct/raw/freeform.jsonl` (the train/val free-written
corpus), splitting allowlisted compound labels into separate skills and
re-resolving every `canonical_id` against the active taxonomy.

The paired test corpus is deliberately **not** touched: its labels are about to
be hand-verified, and `REVIEW_CHECKLIST.md` asks the reviewer to split any
compound they find. A machine pass over the test set would pre-empt a judgement
that is the reviewer's to make.

Every rewrite is validated before being written: each span must still quote the
document exactly, and the whole example must still satisfy the schema.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from app.core.config import PROJECT_ROOT  # noqa: E402
from app.skills.normalizer import load_alias_map  # noqa: E402
from app.skills.resolver import build_concept_index  # noqa: E402
from app.skills.taxonomy import load_taxonomy  # noqa: E402
from data.gen.instruct_schema import read_jsonl, write_jsonl  # noqa: E402
from data.gen.label_splitter import (  # noqa: E402
    SPLITS,
    compound_candidates,
    split_output,
)

DEFAULT_TARGET = PROJECT_ROOT / "data" / "instruct" / "raw" / "freeform.jsonl"


def main() -> int:
    """Split compound labels. Returns a process exit code."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--target", type=Path, default=DEFAULT_TARGET)
    parser.add_argument("--dry-run", action="store_true", help="Report only; write nothing.")
    args = parser.parse_args()

    examples = read_jsonl(args.target)
    index = build_concept_index(load_taxonomy(), load_alias_map())

    names_before = [s["name"] for e in examples for s in e.output["skills"]]
    split_counts: Counter[str] = Counter()
    added_total = 0

    for example in examples:
        found = [s["name"] for s in example.output["skills"] if s["name"] in SPLITS]
        new_output, added = split_output(example.output)
        added_total += added
        split_counts.update(found)

        # Re-resolve every id: split parts carry None, and re-resolving the
        # untouched ones costs nothing and keeps the corpus internally
        # consistent with the active taxonomy.
        for skill in new_output["skills"]:
            skill["canonical_id"] = index.resolve(skill["name"])
        if not args.dry_run:
            example.output = new_output

    names_after = (
        [s["name"] for e in examples for s in e.output["skills"]]
        if not args.dry_run
        else names_before
    )

    print(f"target: {args.target.relative_to(PROJECT_ROOT)}")
    print(f"examples: {len(examples)}")
    print()
    print("BEFORE")
    print(f"  skill mentions      : {len(names_before)}")
    print(f"  distinct names      : {len(set(names_before))}")
    print(f"  compound mentions   : {sum(1 for n in names_before if n in SPLITS)}")
    print()
    print("SPLIT")
    if split_counts:
        for name, count in split_counts.most_common():
            print(f"  {count:3}x  {name!r} -> {', '.join(SPLITS[name])}")
    else:
        print("  (nothing to split)")
    print(f"  net mentions added  : {added_total}")

    if args.dry_run:
        print("\nDRY RUN - nothing written.")
    else:
        failures = [
            e.id for e in examples
            if not e.spans_are_consistent()
        ]
        if failures:
            print(f"\nREFUSING TO WRITE: {len(failures)} example(s) have inconsistent "
                  f"spans after splitting: {failures[:5]}", file=sys.stderr)
            return 1
        for example in examples:
            example.parsed_output()  # raises if the schema is violated
        write_jsonl(examples, args.target)
        print()
        print("AFTER")
        print(f"  skill mentions      : {len(names_after)}")
        print(f"  distinct names      : {len(set(names_after))}")
        print(f"  compound mentions   : {sum(1 for n in names_after if n in SPLITS)}")
        resolved = sum(
            1 for e in examples for s in e.output["skills"] if s["canonical_id"]
        )
        total = len(names_after)
        print(f"  resolved canonical_id: {resolved}/{total} ({resolved / total:.0%})")
        print(f"\nwrote {args.target.relative_to(PROJECT_ROOT)}")

    leftover = compound_candidates(names_after)
    if leftover:
        print(f"\n{len(leftover)} compound-looking name(s) in neither list - review and "
              "add to SPLITS or KEEP_WHOLE:")
        for name in leftover[:20]:
            print(f"  {name!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
