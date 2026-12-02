"""Tests for the compound-label splitter.

The splitter edits gold labels, so the risks are: inventing skills nobody
listed, producing two mentions of one concept, and leaving a span that no
longer quotes the document.
"""

from __future__ import annotations

import pytest

from app.skills.evidence import evidence_occurs
from app.skills.resolver import build_concept_index
from data.gen.label_splitter import (
    KEEP_WHOLE,
    SPLITS,
    compound_candidates,
    split_output,
    split_skill,
)


def _skill(name: str, document: str, **extra) -> dict:
    start = document.index(name)
    return {
        "name": name,
        "canonical_id": "seed:whatever",
        "evidence_span": {"start": start, "end": start + len(name), "text": name},
        "section": "skills",
        "requirement": None,
        "cue": None,
        **extra,
    }


# --- Splitting --------------------------------------------------------------


def test_two_skill_compound_becomes_two_skills() -> None:
    document = "Skills: JavaScript/TypeScript and Docker"
    parts = split_skill(_skill("JavaScript/TypeScript", document))
    assert [p["name"] for p in parts] == ["JavaScript", "TypeScript"]


def test_split_spans_still_quote_the_document() -> None:
    document = "Skills: JavaScript/TypeScript and Docker"
    for part in split_skill(_skill("JavaScript/TypeScript", document)):
        span = part["evidence_span"]
        assert document[span["start"] : span["end"]] == span["text"] == part["name"]


def test_split_spans_lie_inside_the_original_span() -> None:
    document = "Tools: AWS (EC2, S3, Lambda, EKS) in production"
    original = _skill("AWS (EC2, S3, Lambda, EKS)", document)
    o = original["evidence_span"]
    for part in split_skill(original):
        span = part["evidence_span"]
        assert o["start"] <= span["start"] < span["end"] <= o["end"]


def test_five_way_compound_splits_fully() -> None:
    document = "Tools: AWS (EC2, S3, Lambda, EKS) in production"
    parts = split_skill(_skill("AWS (EC2, S3, Lambda, EKS)", document))
    assert [p["name"] for p in parts] == ["AWS", "EC2", "S3", "Lambda", "EKS"]


def test_alias_parenthetical_yields_one_skill_not_two() -> None:
    """Splitting these would make two mentions of a single concept.

    CPython is an alias of python in the alias map, so 'Python (CPython)' must
    narrow to one skill rather than split - the duplicate-concept error the
    templated corpus is tested against.
    """
    document = "Backend in Python (CPython) mostly"
    parts = split_skill(_skill("Python (CPython)", document))
    assert [p["name"] for p in parts] == ["Python"]


def test_no_split_produces_two_parts_with_the_same_canonical_id(taxonomy, alias_map) -> None:
    """Checks the whole allowlist, not one entry."""
    index = build_concept_index(taxonomy, alias_map)
    for compound, parts in SPLITS.items():
        ids = [index.resolve(p) for p in parts]
        resolved = [i for i in ids if i]
        assert len(resolved) == len(set(resolved)), (
            f"{compound!r} splits into parts sharing a canonical id: "
            f"{dict(zip(parts, ids))}"
        )


def test_canonical_id_is_cleared_for_split_parts() -> None:
    """The compound's id described the whole string; a part must re-resolve."""
    document = "Skills: Git/GitHub"
    for part in split_skill(_skill("Git/GitHub", document)):
        assert part["canonical_id"] is None


def test_requirement_and_section_are_inherited() -> None:
    document = "Required: JavaScript/TypeScript"
    original = _skill("JavaScript/TypeScript", document, requirement="must_have",
                      section="requirements", cue="Required:")
    for part in split_skill(original):
        assert part["requirement"] == "must_have"
        assert part["section"] == "requirements"
        assert part["cue"] == "Required:"


# --- Not splitting ----------------------------------------------------------


@pytest.mark.parametrize("name", ["CI/CD", "GNU/Linux", "A/B testing", "TCP/IP"])
def test_genuine_single_concepts_are_untouched(name: str) -> None:
    document = f"Skills: {name} and more"
    assert split_skill(_skill(name, document)) == [_skill(name, document)]


@pytest.mark.parametrize(
    "name",
    [
        "cloud platform (AWS, GCP, or Azure)",
        "orchestration tools (e.g., Airflow or Dagster)",
        "transformer-based models (BERT, GPT, etc.)",
    ],
)
def test_disjunctions_are_never_split(name: str) -> None:
    """One requirement satisfiable several ways is not several requirements.

    Splitting 'a cloud platform (AWS, GCP, or Azure)' would assert the job
    demands all three - one vague label replaced by three false must-haves.
    """
    assert name in KEEP_WHOLE
    document = f"Experience with a {name} required"
    assert len(split_skill(_skill(name, document))) == 1


def test_unknown_name_is_untouched() -> None:
    document = "Skills: Rust and Go"
    assert split_skill(_skill("Rust", document))[0]["name"] == "Rust"


def test_part_absent_from_the_span_is_dropped_not_guessed() -> None:
    """A part that is not in the quoted text gets no invented offset."""
    document = "Skills: JavaScript only"
    skill = {
        "name": "JavaScript/TypeScript",
        "canonical_id": None,
        # Span quotes text that lacks the TypeScript half.
        "evidence_span": {"start": 8, "end": 18, "text": "JavaScript"},
        "section": "skills",
        "requirement": None,
        "cue": None,
    }
    parts = split_skill(skill)
    assert [p["name"] for p in parts] == ["JavaScript"]
    assert evidence_occurs(document, parts[0]["evidence_span"]["text"])


def test_the_two_lists_do_not_overlap() -> None:
    assert not set(SPLITS) & KEEP_WHOLE


# --- Corpus level -----------------------------------------------------------


def test_split_output_reports_net_growth() -> None:
    document = "Skills: JavaScript/TypeScript, Git/GitHub, Python"
    output = {
        "schema_version": "1.0",
        "skills": [
            _skill("JavaScript/TypeScript", document),
            _skill("Git/GitHub", document),
            _skill("Python", document),
        ],
        "experience_years": None,
        "education": [],
    }
    new_output, added = split_output(output)
    assert added == 2  # two compounds each gain one part
    assert len(new_output["skills"]) == 5
    assert output["skills"][0]["name"] == "JavaScript/TypeScript"  # input untouched


def test_committed_corpus_has_no_compound_labels() -> None:
    """The splitter was applied; nothing compound should remain."""
    from app.core.config import PROJECT_ROOT
    from data.gen.instruct_schema import read_jsonl

    path = PROJECT_ROOT / "data" / "instruct" / "raw" / "freeform.jsonl"
    if not path.exists():
        pytest.skip("free-written corpus not generated")
    names = [s["name"] for e in read_jsonl(path) for s in e.output["skills"]]
    assert [n for n in names if n in SPLITS] == []


def test_corpus_compound_candidates_are_all_classified() -> None:
    """A new compound spelling must not pass through unexamined."""
    from app.core.config import PROJECT_ROOT
    from data.gen.instruct_schema import read_jsonl

    path = PROJECT_ROOT / "data" / "instruct" / "raw" / "freeform.jsonl"
    if not path.exists():
        pytest.skip("free-written corpus not generated")
    names = [s["name"] for e in read_jsonl(path) for s in e.output["skills"]]
    assert compound_candidates(names) == []
