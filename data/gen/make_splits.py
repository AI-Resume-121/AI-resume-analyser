"""Freezes train/val/test splits and writes an auditable manifest.

    python -m data.gen.make_splits

Run ONCE. The splits are the foundation every reported number rests on, so they
are written with content hashes into ``SPLIT_MANIFEST.json`` and must not be
regenerated after training begins - a regenerated split silently invalidates
every previously reported metric.

Allocation policy, in priority order:

1. **Test gets the hard cases.** The test split is filled first, preferring
   free-written examples and held-out templates. Testing mainly on
   ``templated_train`` would measure template recall, not extraction.
2. **Test is capped at the hand-verifiable size** (60), because a label nobody
   checked is not ground truth.
3. **No content overlap.** Allocation is by content hash, so the same document
   text cannot appear in two splits even if it was generated twice.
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
import json
import random
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Final

from app.core.config import PROJECT_ROOT
from data.gen.instruct_schema import (
    GenerationMethod,
    InstructExample,
    SplitName,
    read_jsonl,
    write_jsonl,
)

RAW_DIR: Final[Path] = PROJECT_ROOT / "data" / "instruct" / "raw"
SPLIT_DIR: Final[Path] = PROJECT_ROOT / "data" / "instruct" / "splits"
MANIFEST_PATH: Final[Path] = SPLIT_DIR / "SPLIT_MANIFEST.json"

#: Hand-verifiable test size. Agreed with the project owner; >= the 50 floor.
TEST_SIZE: Final[int] = 60
VAL_SIZE: Final[int] = 90

#: Test-split quota per subset. Equal halves so the free-written and held-out
#: templated columns in results.md each rest on ~30 examples. A strict priority
#: order would fill all 60 slots with free-form text and leave the templated
#: comparison column empty.
TEST_QUOTAS: Final[dict[str, int]] = {"freeform_paired": 30, "templated_heldout": 30}

#: Fallback order if a quota pool runs short. Only the two test-only pools: a
#: short test split is reported as short, never topped up from training pools,
#: because a test example drawn from training vocabulary or from the teacher's
#: own training documents would quietly reintroduce the confound it replaces.
_TEST_PRIORITY: Final[tuple[str, ...]] = ("freeform_paired", "templated_heldout")

#: Pools that must never reach the training split. Held-out templates use
#: vocabulary withheld from training. Paired renderings are the free-form test
#: documents; training on either rendering would put one half of a test pair, or
#: its twin, into the model.
NEVER_TRAIN: Final[frozenset[str]] = frozenset({"templated_heldout", "freeform_paired"})


def pool_key(example: InstructExample) -> str:
    """The allocation pool an example belongs to.

    Paired test renderings and teacher-written training documents both carry
    ``subset="freeform"``, so the subset tag alone cannot separate them. An
    earlier version keyed pools by that tag, which would have filled the
    free-form test quota with a random mix of training documents and test
    renderings - restoring the teacher-style confound the pairing removes, and
    sending paired renderings into training. The ``blueprint_id`` is what
    identifies a paired rendering, so it decides the pool.
    """
    return "freeform_paired" if example.tags.blueprint_id else example.tags.subset


def _deduplicate(examples: list[InstructExample]) -> tuple[list[InstructExample], int]:
    """Drop examples whose content hash has already been seen."""
    seen: set[str] = set()
    unique: list[InstructExample] = []
    for example in examples:
        digest = example.content_hash()
        if digest in seen:
            continue
        seen.add(digest)
        unique.append(example)
    return unique, len(examples) - len(unique)


def allocate(
    examples: list[InstructExample],
    *,
    test_size: int = TEST_SIZE,
    val_size: int = VAL_SIZE,
    seed: int = 20260103,
) -> dict[SplitName, list[InstructExample]]:
    """Assign examples to splits.

    Test is filled by per-subset quota (scaled to ``test_size``), each quota
    interleaving resumes and JDs so neither task dominates. Shortfalls are
    topped up in :data:`_TEST_PRIORITY` order. Leftover :data:`NEVER_TRAIN`
    examples go to validation, never to training.

    Raises:
        ValueError: If held-out leftovers alone exceed the validation budget,
            which would force them into training.
    """
    rng = random.Random(seed)
    pools: dict[str, list[InstructExample]] = {}
    for example in examples:
        pools.setdefault(pool_key(example), []).append(example)
    for pool in pools.values():
        rng.shuffle(pool)

    def take_balanced(subset: str, limit: int, chosen: set[str]) -> list[InstructExample]:
        """Up to ``limit`` unchosen examples, alternating resume / JD.

        Examples sharing a ``blueprint_id`` are selected as one unit. Splitting
        a pair would put one rendering of a fact-set in training and its twin in
        test - near-duplicate content that the content hash cannot catch,
        because the two documents are worded differently. It would also leave an
        unpaired document in the paired analysis.
        """
        pool = [e for e in pools.get(subset, []) if e.id not in chosen]

        units: list[list[InstructExample]] = []
        groups: dict[str, list[InstructExample]] = {}
        for example in pool:
            key = example.tags.blueprint_id
            if key is None:
                units.append([example])
            elif key in groups:
                groups[key].append(example)
            else:
                groups[key] = [example]
                units.append(groups[key])

        resumes = [u for u in units if u[0].task.value == "resume_extraction"]
        jobs = [u for u in units if u[0].task.value == "job_extraction"]
        interleaved = [u for pair in zip(resumes, jobs) for u in pair]
        # Odd leftovers from the longer list come last.
        interleaved += resumes[len(jobs):] + jobs[len(resumes):]

        taken: list[InstructExample] = []
        for unit in interleaved:
            # Never take a partial unit: better to stop one short than to split
            # a pair across two splits.
            if len(taken) + len(unit) > limit:
                continue
            taken += unit
        return taken

    scale = test_size / sum(TEST_QUOTAS.values())
    chosen: set[str] = set()
    test: list[InstructExample] = []
    for subset, quota in TEST_QUOTAS.items():
        picked = take_balanced(subset, round(quota * scale), chosen)
        test += picked
        chosen |= {e.id for e in picked}
    for subset in _TEST_PRIORITY:
        if len(test) >= test_size:
            break
        picked = take_balanced(subset, test_size - len(test), chosen)
        test += picked
        chosen |= {e.id for e in picked}
    test = test[:test_size]
    chosen = {e.id for e in test}

    remaining = [e for e in examples if e.id not in chosen]
    rng.shuffle(remaining)
    protected = [e for e in remaining if pool_key(e) in NEVER_TRAIN]
    if len(protected) > val_size:
        raise ValueError(
            f"{len(protected)} test-only examples are left after the test split but "
            f"validation only holds {val_size}; the excess would leak into "
            "training. Generate fewer held-out examples or raise --val-size."
        )
    others = [e for e in remaining if pool_key(e) not in NEVER_TRAIN]
    val = protected + others[: val_size - len(protected)]
    train = others[val_size - len(protected):]

    _assert_pairs_intact({"train": train, "val": val, "test": test})
    _assert_no_test_only_in_train(train)

    for example in test:
        example.split = SplitName.TEST
    for example in val:
        example.split = SplitName.VAL
    for example in train:
        example.split = SplitName.TRAIN

    return {SplitName.TRAIN: train, SplitName.VAL: val, SplitName.TEST: test}


def _assert_no_test_only_in_train(train: list[InstructExample]) -> None:
    """Raise if any test-only example reached training."""
    leaked = [e.id for e in train if pool_key(e) in NEVER_TRAIN]
    if leaked:
        raise ValueError(f"test-only examples in training: {leaked[:5]}")


def _assert_pairs_intact(splits: dict[str, list[InstructExample]]) -> None:
    """Raise if any blueprint's renderings are spread across splits."""
    location: dict[str, str] = {}
    for name, subset in splits.items():
        for example in subset:
            key = example.tags.blueprint_id
            if key is None:
                continue
            if location.setdefault(key, name) != name:
                raise ValueError(
                    f"blueprint {key} is split across {location[key]} and {name}; "
                    "paired renderings must stay together"
                )


def _describe(examples: list[InstructExample]) -> dict[str, object]:
    """Summarise one split for the manifest."""
    return {
        "count": len(examples),
        "by_task": dict(Counter(e.task.value for e in examples)),
        "by_subset": dict(Counter(e.tags.subset for e in examples)),
        "by_pool": dict(Counter(pool_key(e) for e in examples)),
        "by_method": dict(Counter(e.provenance.method.value for e in examples)),
        "by_label_source": dict(Counter(e.provenance.label_source.value for e in examples)),
        # Which model wrote which documents is a design variable now that the
        # free-form test half is rendered by two families, so it is recorded
        # alongside the counts rather than only in prose.
        "by_renderer": dict(
            Counter(
                e.provenance.generator.requested_model
                for e in examples
                if e.provenance.generator is not None
            )
        ),
        "blueprint_pairs": len({e.tags.blueprint_id for e in examples if e.tags.blueprint_id}),
        "human_verified": sum(1 for e in examples if e.provenance.human_verified),
        "synthetic": sum(1 for e in examples if e.provenance.synthetic),
        "total_skill_mentions": sum(len(e.output.get("skills", [])) for e in examples),
        "content_hashes": sorted(e.content_hash() for e in examples),
    }


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-size", type=int, default=TEST_SIZE)
    parser.add_argument("--val-size", type=int, default=VAL_SIZE)
    parser.add_argument("--seed", type=int, default=20260103)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite an existing manifest. Invalidates every reported number.",
    )
    args = parser.parse_args()

    if MANIFEST_PATH.exists() and not args.force:
        raise SystemExit(
            f"{MANIFEST_PATH.relative_to(PROJECT_ROOT)} already exists.\n"
            "Splits are frozen on purpose: regenerating them invalidates every "
            "metric already reported against them. Pass --force only if you "
            "intend to discard previous results."
        )

    sources = sorted(path for path in RAW_DIR.glob("*.jsonl") if not path.name.startswith("_"))
    if not sources:
        raise SystemExit(
            f"no *.jsonl in {RAW_DIR.relative_to(PROJECT_ROOT)}. Run:\n"
            "  python -m data.gen.generate_templated --count 450\n"
            "  python -m data.gen.generate_freeform --count 150"
        )

    examples: list[InstructExample] = []
    for path in sources:
        loaded = read_jsonl(path)
        print(f"  {path.name}: {len(loaded)} examples")
        examples.extend(loaded)

    examples, duplicates = _deduplicate(examples)
    if duplicates:
        print(f"  dropped {duplicates} duplicate document(s) by content hash")

    splits = allocate(
        examples, test_size=args.test_size, val_size=args.val_size, seed=args.seed
    )

    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    for name, subset in splits.items():
        write_jsonl(subset, SPLIT_DIR / f"{name.value}.jsonl")

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": args.seed,
        "sources": [path.name for path in sources],
        "duplicates_dropped": duplicates,
        "schema_version": "1.0",
        "splits": {name.value: _describe(subset) for name, subset in splits.items()},
        "notes": [
            "Test split is filled from freeform and held-out-template examples "
            "first, so it is not a template-recall test.",
            "Labels in train/val are model-authored or by-construction. Only the "
            "test split is hand-verified, and only after REVIEW_CHECKLIST.md is "
            "completed. Until then human_verified is 0 and no metric may be "
            "reported from this data.",
        ],
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print()
    for name, subset in splits.items():
        summary = _describe(subset)
        print(f"  {name.value:6} n={summary['count']:4}  {summary['by_subset']}")
    print(f"\nmanifest: {MANIFEST_PATH.relative_to(PROJECT_ROOT)}")
    verified = splits[SplitName.TEST]
    print(
        f"\nNEXT: hand-verify {len(verified)} test examples "
        "(data/instruct/REVIEW_CHECKLIST.md). No number may be reported until then."
    )


if __name__ == "__main__":
    main()
