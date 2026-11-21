"""Checks the corpus is safe to freeze, and shows what freezing would produce.

    python scripts/pre_freeze_report.py
    python scripts/pre_freeze_report.py --show-training 10

Reads ``data/instruct/raw/*.jsonl`` and reports, without writing anything:

1. whether any blueprint behind a paired test document also appears in the
   training corpus - by tag, by exact content, and by near-duplicate overlap;
2. the split counts freezing would produce, from the same allocator the freeze
   uses, so the manifest is previewed rather than predicted;
3. optionally, training examples printed for reading.

Separate from ``make_splits`` on purpose: this writes nothing, so it can be run
and re-run while deciding, and the freeze stays a single deliberate act.
"""

from __future__ import annotations

import sys as _sys

# Generated documents contain characters cp1252 cannot encode (non-breaking
# hyphens, dashes, quotes). Without this, printing a rejection reason kills
# the script on Windows *after* the data is written - the work survives but
# the summary is lost and the exit looks like a crash.
if hasattr(_sys.stdout, "reconfigure"):
    _sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    _sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import argparse
import hashlib
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import PROJECT_ROOT  # noqa: E402
from app.parsing.normalizer import normalize_text  # noqa: E402
from data.gen.instruct_schema import InstructExample, read_jsonl  # noqa: E402
from data.gen.make_splits import (  # noqa: E402
    TEST_SIZE,
    VAL_SIZE,
    _describe,
    allocate,
    pool_key,
)

RAW_DIR = PROJECT_ROOT / "data" / "instruct" / "raw"

#: Shingle width for near-duplicate detection. Long enough that ordinary
#: resume phrasing ("years of experience in") does not collide.
SHINGLE_WORDS = 10


def shingles(text: str) -> set[str]:
    """Hashed overlapping word windows of ``text``."""
    words = normalize_text(text).lower().split()
    return {
        hashlib.sha256(" ".join(words[i : i + SHINGLE_WORDS]).encode()).hexdigest()
        for i in range(max(len(words) - SHINGLE_WORDS + 1, 0))
    }


def load_corpora() -> dict[str, list[InstructExample]]:
    """Every committed raw corpus, keyed by filename stem."""
    return {
        path.stem: read_jsonl(path)
        for path in sorted(RAW_DIR.glob("*.jsonl"))
        if not path.name.startswith("_")
    }


def report_overlap(corpora: dict[str, list[InstructExample]]) -> bool:
    """Check paired test blueprints against training data. True when clean."""
    paired = [e for group in corpora.values() for e in group if e.tags.blueprint_id]
    others = [e for group in corpora.values() for e in group if not e.tags.blueprint_id]

    print("=" * 74)
    print("(a) BLUEPRINT OVERLAP: paired test documents vs everything else")
    print("=" * 74)
    print(f"paired test documents : {len(paired)} "
          f"({len({e.tags.blueprint_id for e in paired})} blueprints)")
    print(f"other documents       : {len(others)}")

    clean = True

    # template_id lives on provenance, not tags. The paired generator stores the
    # blueprint id there too, so a training document reusing a blueprint would
    # collide on this set.
    tagged = {e.tags.blueprint_id for e in paired} & {
        e.provenance.template_id for e in others if e.provenance.template_id
    }
    print(f"\n1. by blueprint tag      : {'CLEAN' if not tagged else f'OVERLAP {tagged}'}")
    clean &= not tagged

    paired_hashes = {e.content_hash() for e in paired}
    exact = paired_hashes & {e.content_hash() for e in others}
    print(f"2. by exact content hash : {'CLEAN' if not exact else f'OVERLAP {len(exact)} document(s)'}")
    clean &= not exact

    # Near-duplicate check: two renderings of one blueprint share facts and
    # much phrasing, so an exact-hash check alone would miss a training
    # document that paraphrased a test document.
    paired_shingles: set[str] = set()
    for example in paired:
        paired_shingles |= shingles(example.input)
    worst: list[tuple[float, str]] = []
    for example in others:
        own = shingles(example.input)
        if own:
            worst.append((len(own & paired_shingles) / len(own), example.id))
    worst.sort(reverse=True)
    print(f"3. by {SHINGLE_WORDS}-word shingle overlap:")
    if worst:
        for share, example_id in worst[:5]:
            print(f"     {share:6.2%}  {example_id}")
        high = [(s, i) for s, i in worst if s > 0.10]
        print(f"   {'CLEAN' if not high else f'SUSPECT {len(high)} document(s) over 10%'}")
        clean &= not high
    else:
        print("     (no other documents yet)")
    return clean


def report_splits(corpora: dict[str, list[InstructExample]], test_size: int, val_size: int) -> None:
    """Preview the manifest the freeze would write."""
    examples = [e.model_copy(deep=True) for group in corpora.values() for e in group]
    print()
    print("=" * 74)
    print("(b) PLANNED SPLIT COUNTS")
    print("=" * 74)
    print("available by pool:")
    for pool, count in sorted(Counter(pool_key(e) for e in examples).items()):
        print(f"  {pool:20} {count}")

    try:
        splits = allocate(examples, test_size=test_size, val_size=val_size)
    except ValueError as exc:
        print(f"\nALLOCATION WOULD FAIL: {exc}")
        return

    print()
    for name, subset in splits.items():
        summary = _describe(subset)
        print(f"{name.value:6} n={summary['count']:4}  tasks={summary['by_task']}")
        print(f"         pools={summary['by_pool']}")
        print(f"         label_source={summary['by_label_source']}  "
              f"human_verified={summary['human_verified']}")
        if summary["blueprint_pairs"]:
            print(f"         blueprint_pairs={summary['blueprint_pairs']}")
        if summary["by_renderer"]:
            print(f"         renderers={summary['by_renderer']}")


def show_training(corpora: dict[str, list[InstructExample]], count: int) -> None:
    """Print training examples in full for reading."""
    pool = [
        e for group in corpora.values() for e in group
        if not e.tags.blueprint_id and e.provenance.method.value == "freeform_gateway"
    ]
    print()
    print("=" * 74)
    print(f"(c) {min(count, len(pool))} TRAINING EXAMPLES (of {len(pool)})")
    print("=" * 74)
    step = max(len(pool) // max(count, 1), 1)
    for example in pool[::step][:count]:
        output = example.output
        print("#" * 74)
        print(f"# {example.id}   task={example.task.value}   "
              f"label_source={example.provenance.label_source.value}")
        years = output.get("experience_years", output.get("experience_years_required"))
        print(f"# experience_years={years}   skills={len(output['skills'])}")
        for skill in output["skills"]:
            requirement = f"  [{skill['requirement']}]" if skill.get("requirement") else ""
            print(f"#   - {skill['name']}{requirement}  <- {skill['evidence_span']['text']!r}")
        print("-" * 74)
        print(example.input)
        print()


def main() -> int:
    """Run the report. Returns 1 if freezing looks unsafe."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--test-size", type=int, default=TEST_SIZE)
    parser.add_argument("--val-size", type=int, default=VAL_SIZE)
    parser.add_argument("--show-training", type=int, default=0)
    args = parser.parse_args()

    corpora = load_corpora()
    if not corpora:
        print(f"no corpora in {RAW_DIR}", file=sys.stderr)
        return 2
    for name, group in corpora.items():
        print(f"  {name}.jsonl: {len(group)} example(s)")
    print()

    clean = report_overlap(corpora)
    report_splits(corpora, args.test_size, args.val_size)
    if args.show_training:
        show_training(corpora, args.show_training)

    print()
    print("NOTHING WAS WRITTEN. Freeze with: python -m data.gen.make_splits")
    return 0 if clean else 1


if __name__ == "__main__":
    raise SystemExit(main())
