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
    """Verify different seeds produce different data."""
    assert generate(8, seed=1)[0].input != generate(8, seed=2)[0].input


def test_every_span_is_exact(generated) -> None:
    """Verify every span is exact."""
    for example in generated:
        assert example.spans_are_consistent(), f"{example.id} has a broken span"


def test_every_label_validates_against_the_schema(generated) -> None:
    """Verify every label validates against the schema."""
    for example in generated:
        parsed = example.parsed_output()
        assert isinstance(parsed, (ResumeExtraction, JobExtraction))


def test_templated_labels_are_by_construction(generated) -> None:
    """Verify templated labels are by construction."""
    for example in generated:
        assert example.provenance.label_source is LabelSource.BY_CONSTRUCTION
        assert example.provenance.method is GenerationMethod.TEMPLATED


def test_everything_is_marked_synthetic(generated) -> None:
    """Verify everything is marked synthetic."""
    assert all(example.provenance.synthetic for example in generated)


def test_nothing_is_marked_human_verified_yet(generated) -> None:
    # Only the owner's review may set this, and only on the test split.
    """Verify nothing is marked human verified yet."""
    assert not any(example.provenance.human_verified for example in generated)


def test_both_tasks_are_represented(generated) -> None:
    """Verify both tasks are represented."""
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
    """Verify synthetic phone numbers are caught by the scrubber."""
    from app.parsing.pii_scrubber import scrub

    resumes = [e for e in generated if e.task.value == "resume_extraction"]
    assert all(scrub(e.input).counts.get("phone") == 1 for e in resumes)


def test_graduation_precedes_first_employment(generated) -> None:
    """Verify graduation precedes first employment."""
    import re

    for example in (e for e in generated if e.task.value == "resume_extraction"):
        ranges = re.findall(r"\((\d{4}) - (\d{4})\)", example.input)
        education = example.parsed_output().education
        if not ranges or not education or education[0].year is None:
            continue
        assert education[0].year <= min(int(start) for start, _ in ranges)


def test_job_skills_are_all_classified(generated) -> None:
    """Verify job skills are all classified."""
    for example in (e for e in generated if e.task.value == "job_extraction"):
        extraction = example.parsed_output()
        assert extraction.skills
        assert all(skill.requirement is not None for skill in extraction.skills)


def test_job_descriptions_contain_both_requirement_levels(generated) -> None:
    """Verify job descriptions contain both requirement levels."""
    jobs = [e for e in generated if e.task.value == "job_extraction"]
    levels = {
        skill.requirement
        for example in jobs
        for skill in example.parsed_output().skills
    }
    assert len(levels) == 2


def test_skills_are_attributed_to_real_sections(generated) -> None:
    """Verify skills are attributed to real sections."""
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
    """Verify heldout examples use unseen vocabulary."""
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
    """Verify skill pool halves are disjoint."""
    pool = build_skill_pool(taxonomy, alias_map)
    train_ids = {surface.canonical_id for surface in pool.train}
    heldout_ids = {surface.canonical_id for surface in pool.heldout}
    assert not train_ids & heldout_ids


def test_skill_pool_partition_is_stable(taxonomy, alias_map) -> None:
    # Partition is by stable hash, so adding taxonomy concepts cannot move an
    # existing one from held-out into train.
    """Verify skill pool partition is stable."""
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
    """Verify allocation assigns every example exactly once."""
    splits = allocate(list(generated), test_size=12, val_size=12, seed=5)
    ids = [example.id for subset in splits.values() for example in subset]
    assert len(ids) == len(set(ids)) == GENERATED_COUNT


def test_allocation_respects_requested_sizes(mixed_pool) -> None:
    # Needs a pool with enough test-only examples: the allocator no longer tops
    # up a short test split from training templates.
    """Verify allocation respects requested sizes."""
    splits = allocate(_copy(mixed_pool), test_size=12, val_size=20, seed=5)
    assert len(splits[SplitName.TEST]) == 12
    assert len(splits[SplitName.VAL]) == 20


def test_test_split_contains_both_tasks(generated) -> None:
    """Verify test split contains both tasks."""
    splits = allocate(list(generated), test_size=12, val_size=12, seed=5)
    tasks = {example.task.value for example in splits[SplitName.TEST]}
    assert tasks == {"resume_extraction", "job_extraction"}


@pytest.fixture(scope="module")
def mixed_pool():
    """A stand-in for the real corpus, built from templated examples.

    Contains all four kinds the allocator must tell apart:

    * paired test renderings - ``subset="freeform"`` *and* a ``blueprint_id``,
      two examples per blueprint;
    * teacher-written training documents - ``subset="freeform"``, no blueprint;
    * held-out templates and training templates.

    The two free-form kinds deliberately share a subset tag, because the real
    generators do. An earlier fixture relabelled the subset tag only, which is
    exactly the shortcut that hid the bug where the allocator pooled the two
    kinds together.
    """
    examples = generate(120, seed=31337)
    train_templates = [e for e in examples if e.tags.subset == "templated_train"]
    for index, example in enumerate(train_templates[:12]):
        example.tags.subset = "freeform"
        example.tags.blueprint_id = f"bp-{index // 2:03d}"
    for example in train_templates[12:40]:
        example.tags.subset = "freeform"  # training free-form: no blueprint
    return examples


def _copy(pool):
    """Provide copy for this test."""
    return [e.model_copy(deep=True) for e in pool]


def test_test_split_balances_paired_and_heldout(mixed_pool) -> None:
    """Each subset column in results.md must rest on a comparable count."""
    from data.gen.make_splits import pool_key

    splits = allocate(_copy(mixed_pool), test_size=20, val_size=20, seed=5)
    counts = {
        pool: sum(1 for e in splits[SplitName.TEST] if pool_key(e) == pool)
        for pool in ("freeform_paired", "templated_heldout")
    }
    assert counts["templated_heldout"] == 10
    assert counts["freeform_paired"] == 10


def test_free_form_test_half_is_only_paired_renderings(mixed_pool) -> None:
    """Regression: the allocator pooled test renderings with training documents.

    Both carry subset="freeform". Keyed by that tag, the free-form test quota
    would have taken a random mix, putting teacher-written training documents
    into the test split - the confound the pairing exists to remove.
    """
    splits = allocate(_copy(mixed_pool), test_size=20, val_size=20, seed=5)
    free_form_in_test = [e for e in splits[SplitName.TEST] if e.tags.subset == "freeform"]
    assert free_form_in_test
    assert all(e.tags.blueprint_id for e in free_form_in_test)


def test_paired_renderings_never_reach_training(mixed_pool) -> None:
    """Verify paired renderings never reach training."""
    splits = allocate(_copy(mixed_pool), test_size=20, val_size=20, seed=5)
    assert not [e for e in splits[SplitName.TRAIN] if e.tags.blueprint_id]


def test_training_free_form_documents_never_reach_test(mixed_pool) -> None:
    """The other direction: teacher-written training text stays out of test."""
    splits = allocate(_copy(mixed_pool), test_size=20, val_size=20, seed=5)
    leaked = [
        e for e in splits[SplitName.TEST]
        if e.tags.subset == "freeform" and not e.tags.blueprint_id
    ]
    assert leaked == []


def test_short_test_split_is_never_topped_up_from_training_pools() -> None:
    """With too few test-only examples, test comes up short rather than borrowing
    training templates - a short split is reported; a contaminated one is not
    detectable afterwards."""
    examples = [e for e in generate(60, seed=8) if e.tags.subset == "templated_train"]
    splits = allocate(examples, test_size=10, val_size=5, seed=1)
    assert splits[SplitName.TEST] == []


def test_test_split_avoids_training_vocabulary_when_possible(mixed_pool) -> None:
    """Testing on training-vocabulary templates would measure template recall."""
    splits = allocate(_copy(mixed_pool), test_size=20, val_size=20, seed=5)
    assert all(e.tags.subset != "templated_train" for e in splits[SplitName.TEST])


def test_heldout_examples_never_reach_training(mixed_pool) -> None:
    """Training on held-out vocabulary would void the held-out comparison."""
    splits = allocate(_copy(mixed_pool), test_size=10, val_size=20, seed=5)
    assert not [e for e in splits[SplitName.TRAIN] if e.tags.subset == "templated_heldout"]


def test_allocation_refuses_to_leak_heldout_into_training(mixed_pool) -> None:
    """Verify allocation refuses to leak heldout into training."""
    with pytest.raises(ValueError, match="leak into training"):
        allocate(_copy(mixed_pool), test_size=2, val_size=1, seed=5)


def test_split_labels_are_written_onto_examples(generated) -> None:
    """Verify split labels are written onto examples."""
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
    """Verify manifest hashes match the split files."""
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    for name, summary in manifest["splits"].items():
        actual = sorted(
            example.content_hash() for example in read_jsonl(SPLIT_DIR / f"{name}.jsonl")
        )
        assert actual == summary["content_hashes"], f"{name} drifted from the manifest"


def test_slots_train_and_heldout_pools_are_disjoint() -> None:
    """Verify slots train and heldout pools are disjoint."""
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


# --- Paired blueprint renderings -------------------------------------------


def _fake_pair(blueprint, document_a: str, document_b: str):
    """Two renderings of one blueprint, as the gateway path would produce."""
    from data.gen.generate_paired import build_example, label_rendering

    made = []
    for text, model in ((document_a, "deepseek/x"), (document_b, "other/y")):
        made.append(
            build_example(
                blueprint,
                text,
                label_rendering(blueprint, text),
                served_model=model,
                requested_model=model,
                generated_date="2026-11-19",
                temperature=0.9,
                train_surfaces=frozenset(),
            )
        )
    return made


@pytest.fixture(scope="module")
def blueprint(taxonomy, alias_map):
    """Provide blueprint for this test."""
    from data.gen.blueprints import build_blueprints
    from data.gen.skill_pool import build_skill_pool

    pool = build_skill_pool(taxonomy, alias_map)
    return next(b for b in build_blueprints(6, pool, seed=5) if not b.is_job)


def _render(blueprint, *, style: str) -> str:
    """A minimal document containing every blueprint skill."""
    joined = ", ".join(blueprint.surfaces)
    employment = "\n".join(
        f"{e.title}, {e.company} ({e.start_year} - {e.end_year})" for e in blueprint.employments
    )
    if style == "terse":
        return f"SKILLS\n{joined}\n\nEXPERIENCE\n{employment}\n"
    return (
        f"A {blueprint.seniority} professional.\n\nCore Competencies\n{joined}\n\n"
        f"Employment History\n{employment}\n"
    )


def test_blueprint_seniority_matches_experience(taxonomy, alias_map) -> None:
    """A 'senior' engineer with two years would contradict itself."""
    from data.gen.blueprints import build_blueprints, seniority_for
    from data.gen.skill_pool import build_skill_pool

    for bp in build_blueprints(20, build_skill_pool(taxonomy, alias_map), seed=3):
        assert bp.seniority == seniority_for(bp.experience_years)


def test_blueprints_are_deterministic(taxonomy, alias_map) -> None:
    """Verify blueprints are deterministic."""
    from data.gen.blueprints import build_blueprints
    from data.gen.skill_pool import build_skill_pool

    pool = build_skill_pool(taxonomy, alias_map)
    assert build_blueprints(8, pool, seed=9) == build_blueprints(8, pool, seed=9)


def test_paired_renderings_share_one_gold_skill_set(blueprint) -> None:
    """The point of pairing: same facts, different prose."""
    first, second = _fake_pair(blueprint, _render(blueprint, style="terse"),
                               _render(blueprint, style="prose"))
    assert first.input != second.input
    names = lambda e: sorted(s["name"] for s in e.output["skills"])
    assert names(first) == names(second) == sorted(blueprint.surfaces)
    assert first.output["experience_years"] == second.output["experience_years"]
    assert first.tags.blueprint_id == second.tags.blueprint_id


def test_paired_renderings_have_their_own_spans(blueprint) -> None:
    """Verify paired renderings have their own spans."""
    first, second = _fake_pair(blueprint, _render(blueprint, style="terse"),
                               _render(blueprint, style="prose"))
    assert first.spans_are_consistent() and second.spans_are_consistent()
    # Offsets are located per document, so they must differ between renderings.
    assert [s["evidence_span"]["start"] for s in first.output["skills"]] != [
        s["evidence_span"]["start"] for s in second.output["skills"]
    ]


def test_rendering_missing_a_skill_is_rejected(blueprint) -> None:
    """Relabelling instead would make the two halves of a pair unequal."""
    from data.gen.generate_paired import RenderRejected, label_rendering

    document = _render(blueprint, style="terse").replace(blueprint.surfaces[0], "", 1)
    with pytest.raises(RenderRejected, match="omitted"):
        label_rendering(blueprint, document)


def test_renderers_are_distinguishable(blueprint) -> None:
    """Verify renderers are distinguishable."""
    first, second = _fake_pair(blueprint, _render(blueprint, style="terse"),
                               _render(blueprint, style="prose"))
    assert first.provenance.generator.requested_model != second.provenance.generator.requested_model
    assert first.id != second.id


def test_pairs_are_never_split_across_splits(generated, blueprint) -> None:
    """One rendering in train and its twin in test is near-duplicate leakage
    that the content hash cannot catch, because the wording differs."""
    pair = _fake_pair(blueprint, _render(blueprint, style="terse"),
                      _render(blueprint, style="prose"))
    pool = [e.model_copy(deep=True) for e in generated] + pair
    splits = allocate(pool, test_size=10, val_size=10, seed=4)

    located = {
        name: {e.tags.blueprint_id for e in subset if e.tags.blueprint_id}
        for name, subset in splits.items()
    }
    seen = [name for name, ids in located.items() if blueprint.blueprint_id in ids]
    assert len(seen) == 1, f"blueprint appears in {seen}"


def test_split_integrity_check_catches_a_broken_pair(blueprint) -> None:
    """Verify split integrity check catches a broken pair."""
    from data.gen.make_splits import _assert_pairs_intact

    first, second = _fake_pair(blueprint, _render(blueprint, style="terse"),
                               _render(blueprint, style="prose"))
    with pytest.raises(ValueError, match="split across"):
        _assert_pairs_intact({"train": [first], "test": [second]})
