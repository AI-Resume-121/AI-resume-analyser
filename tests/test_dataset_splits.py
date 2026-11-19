"""Tests for dataset generation and split integrity.

The leakage and provenance tests here are the mechanical backing for the
project's honesty claims. If they pass, "no document appears in two splits" and
"every example is labelled with its provenance" are facts about the data rather
than assertions in a README.
"""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import pytest

from app.core.config import PROJECT_ROOT
from app.llm.schema import JobExtraction, ResumeExtraction
from data.gen.generate_templated import generate
from data.gen.instruct_schema import (
    GenerationMethod,
    LabelSource,
    SplitName,
    read_jsonl,
)
from data.gen.make_splits import MANIFEST_PATH, SPLIT_DIR, allocate
from data.gen.skill_pool import build_skill_pool

GENERATED_COUNT = 60


@pytest.fixture(scope="module")
def generated():
    """A small deterministic batch of templated examples."""
    return generate(GENERATED_COUNT, seed=424242)


# --- Generation ------------------------------------------------------------


def test_generation_is_deterministic() -> None:
    """Byte-identical output for a fixed seed.

    Without this the split manifest's content hashes are meaningless, because
    the dataset could not be reproduced to check them against.
    """
    first = generate(12, seed=99)
    second = generate(12, seed=99)
    assert [e.input for e in first] == [e.input for e in second]
    assert [e.output for e in first] == [e.output for e in second]


def test_different_seeds_produce_different_data() -> None:
    assert generate(8, seed=1)[0].input != generate(8, seed=2)[0].input


def test_every_span_is_exact(generated) -> None:
    for example in generated:
        assert example.spans_are_consistent(), f"{example.id} has a broken span"


def test_every_label_validates_against_the_schema(generated) -> None:
    for example in generated:
        parsed = example.parsed_output()
        assert isinstance(parsed, (ResumeExtraction, JobExtraction))


def test_templated_labels_are_by_construction(generated) -> None:
    for example in generated:
        assert example.provenance.label_source is LabelSource.BY_CONSTRUCTION
        assert example.provenance.method is GenerationMethod.TEMPLATED


def test_everything_is_marked_synthetic(generated) -> None:
    assert all(example.provenance.synthetic for example in generated)


def test_nothing_is_marked_human_verified_yet(generated) -> None:
    # Only the owner's review may set this, and only on the test split.
    assert not any(example.provenance.human_verified for example in generated)


def test_both_tasks_are_represented(generated) -> None:
    tasks = {example.task.value for example in generated}
    assert tasks == {"resume_extraction", "job_extraction"}


def test_experience_years_is_evidenced_by_the_document(generated) -> None:
    """experience_years must be derivable from year ranges in the text.

    Regression: an earlier generator assigned it at random, which would have
    trained the model to emit an unsupported number - the exact behaviour the
    hallucination metric exists to detect.
    """
    import re

    resumes = [e for e in generated if e.task.value == "resume_extraction"]
    assert resumes, "no resumes generated"
    for example in resumes:
        years = example.parsed_output().experience_years
        assert years is not None
        ranges = re.findall(r"\((\d{4}) - (\d{4})\)", example.input)
        assert ranges, f"{example.id} states no year ranges"
        assert years == float(sum(int(end) - int(start) for start, end in ranges))


def test_synthetic_phone_numbers_are_undialable(generated) -> None:
    """Generated data is committed publicly, so it must not contain real numbers."""
    import re

    for example in generated:
        for number in re.findall(r"\+91 (\d)\d{3,4} \d{5}", example.input):
            assert number == "0", f"{example.id} contains a dialable-looking number"


def test_synthetic_phone_numbers_are_caught_by_the_scrubber(generated) -> None:
    from app.parsing.pii_scrubber import scrub

    resumes = [e for e in generated if e.task.value == "resume_extraction"]
    assert all(scrub(e.input).counts.get("phone") == 1 for e in resumes)


def test_graduation_precedes_first_employment(generated) -> None:
    import re

    for example in (e for e in generated if e.task.value == "resume_extraction"):
        ranges = re.findall(r"\((\d{4}) - (\d{4})\)", example.input)
        education = example.parsed_output().education
        if not ranges or not education or education[0].year is None:
            continue
        assert education[0].year <= min(int(start) for start, _ in ranges)


def test_job_skills_are_all_classified(generated) -> None:
    for example in (e for e in generated if e.task.value == "job_extraction"):
        extraction = example.parsed_output()
        assert extraction.skills
        assert all(skill.requirement is not None for skill in extraction.skills)


def test_job_descriptions_contain_both_requirement_levels(generated) -> None:
    jobs = [e for e in generated if e.task.value == "job_extraction"]
    levels = {
        skill.requirement
        for example in jobs
        for skill in example.parsed_output().skills
    }
    assert len(levels) == 2


def test_skills_are_attributed_to_real_sections(generated) -> None:
    sections = {
        skill.section.value
        for example in generated
        for skill in example.parsed_output().skills
    }
    # If segmentation silently failed, everything would land in "other".
    assert sections - {"other"}


def test_no_duplicate_concept_within_one_document(generated) -> None:
    """A skills list must not present two spellings of one concept as two skills."""
    for example in generated:
        extraction = example.parsed_output()
        skills_section = [
            skill for skill in extraction.skills if skill.section.value == "skills"
        ]
        ids = [skill.canonical_id for skill in skills_section]
        assert len(ids) == len(set(ids)), f"{example.id} lists a concept twice"


def test_heldout_examples_use_unseen_vocabulary(generated) -> None:
    by_subset: dict[str, list[int]] = {}
    for example in generated:
        by_subset.setdefault(example.tags.subset, []).append(
            example.tags.unseen_skill_count
        )

    train_unseen = by_subset.get("templated_train", [])
    heldout_unseen = by_subset.get("templated_heldout", [])
    assert train_unseen and heldout_unseen
    # Training examples draw only from the training pool, by definition.
    assert sum(train_unseen) == 0
    # Held-out examples must contain SOME unseen vocabulary, but must not be
    # entirely unseen - otherwise the subset tests vocabulary, not templates.
    assert sum(heldout_unseen) > 0


def test_skill_pool_halves_are_disjoint(taxonomy, alias_map) -> None:
    pool = build_skill_pool(taxonomy, alias_map)
    train_ids = {surface.canonical_id for surface in pool.train}
    heldout_ids = {surface.canonical_id for surface in pool.heldout}
    assert not train_ids & heldout_ids


def test_skill_pool_partition_is_stable(taxonomy, alias_map) -> None:
    # Partition is by stable hash, so adding taxonomy concepts cannot move an
    # existing one from held-out into train.
    first = build_skill_pool(taxonomy, alias_map)
    second = build_skill_pool(taxonomy, alias_map)
    assert first.train_canonical_ids == second.train_canonical_ids


# --- Splits ----------------------------------------------------------------


def test_allocation_has_no_content_overlap(generated) -> None:
    """The leakage test. Content hash ignores labels: same text in two splits is
    leakage even if the annotations differ."""
    splits = allocate(list(generated), test_size=12, val_size=12, seed=5)
    hashes = {
        name: {example.content_hash() for example in subset}
        for name, subset in splits.items()
    }
    for left, right in combinations(hashes, 2):
        assert not hashes[left] & hashes[right], f"{left}/{right} overlap"


def test_allocation_assigns_every_example_exactly_once(generated) -> None:
    splits = allocate(list(generated), test_size=12, val_size=12, seed=5)
    ids = [example.id for subset in splits.values() for example in subset]
    assert len(ids) == len(set(ids)) == GENERATED_COUNT


def test_allocation_respects_requested_sizes(generated) -> None:
    splits = allocate(list(generated), test_size=12, val_size=10, seed=5)
    assert len(splits[SplitName.TEST]) == 12
    assert len(splits[SplitName.VAL]) == 10


def test_test_split_contains_both_tasks(generated) -> None:
    splits = allocate(list(generated), test_size=12, val_size=12, seed=5)
    tasks = {example.task.value for example in splits[SplitName.TEST]}
    assert tasks == {"resume_extraction", "job_extraction"}


@pytest.fixture(scope="module")
def mixed_pool():
    """Templated examples with a block relabelled as free-form.

    Free-form examples need the gateway, so the split policy is tested on a
    stand-in: the allocation logic only reads the subset tag.
    """
    examples = generate(120, seed=31337)
    for example in [e for e in examples if e.tags.subset == "templated_train"][:40]:
        example.tags.subset = "freeform"
    return examples


def test_test_split_balances_freeform_and_heldout(mixed_pool) -> None:
    """Each subset column in results.md must rest on a comparable count."""
    splits = allocate([e.model_copy(deep=True) for e in mixed_pool], test_size=20, val_size=20, seed=5)
    counts = {
        subset: sum(1 for e in splits[SplitName.TEST] if e.tags.subset == subset)
        for subset in ("freeform", "templated_heldout")
    }
    heldout_available = sum(1 for e in mixed_pool if e.tags.subset == "templated_heldout")
    assert counts["templated_heldout"] == min(10, heldout_available)
    assert counts["freeform"] >= 10


def test_test_split_avoids_training_vocabulary_when_possible(mixed_pool) -> None:
    """Testing on training-vocabulary templates would measure template recall."""
    splits = allocate([e.model_copy(deep=True) for e in mixed_pool], test_size=20, val_size=20, seed=5)
    assert all(e.tags.subset != "templated_train" for e in splits[SplitName.TEST])


def test_heldout_examples_never_reach_training(mixed_pool) -> None:
    """Training on held-out vocabulary would void the held-out comparison."""
    splits = allocate([e.model_copy(deep=True) for e in mixed_pool], test_size=10, val_size=20, seed=5)
    assert not [e for e in splits[SplitName.TRAIN] if e.tags.subset == "templated_heldout"]


def test_allocation_refuses_to_leak_heldout_into_training(mixed_pool) -> None:
    with pytest.raises(ValueError, match="leak into training"):
        allocate([e.model_copy(deep=True) for e in mixed_pool], test_size=2, val_size=1, seed=5)


def test_split_labels_are_written_onto_examples(generated) -> None:
    splits = allocate(list(generated), test_size=12, val_size=12, seed=5)
    for name, subset in splits.items():
        assert all(example.split is name for example in subset)


# --- Committed artefacts ---------------------------------------------------


@pytest.mark.skipif(not MANIFEST_PATH.exists(), reason="splits not yet frozen")
def test_frozen_splits_have_no_leakage() -> None:
    """Re-verify the on-disk splits, not just the allocation function."""
    hashes: dict[str, set[str]] = {}
    for name in ("train", "val", "test"):
        path = SPLIT_DIR / f"{name}.jsonl"
        hashes[name] = {example.content_hash() for example in read_jsonl(path)}
    for left, right in combinations(hashes, 2):
        assert not hashes[left] & hashes[right], f"{left}/{right} overlap on disk"


@pytest.mark.skipif(not MANIFEST_PATH.exists(), reason="splits not yet frozen")
def test_manifest_hashes_match_the_split_files() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    for name, summary in manifest["splits"].items():
        actual = sorted(
            example.content_hash() for example in read_jsonl(SPLIT_DIR / f"{name}.jsonl")
        )
        assert actual == summary["content_hashes"], f"{name} drifted from the manifest"


def test_slots_train_and_heldout_pools_are_disjoint() -> None:
    import yaml

    slots = yaml.safe_load(
        (PROJECT_ROOT / "data" / "gen" / "templates" / "slots.yaml").read_text(
            encoding="utf-8"
        )
    )
    for name, pools in slots.items():
        if not isinstance(pools, dict) or "train" not in pools:
            continue
        train, heldout = pools["train"], pools["heldout"]
        if isinstance(train, dict):  # headings: nested by section
            for key in train:
                assert not set(train[key]) & set(heldout.get(key, [])), f"{name}.{key}"
        else:
            overlap = {str(v) for v in train} & {str(v) for v in heldout}
            # "" is a legitimate shared seniority value.
            assert not overlap - {""}, f"{name} pools overlap: {overlap}"
