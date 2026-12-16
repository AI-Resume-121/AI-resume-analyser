"""Tests for the extraction schema - the project's definition of correctness."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.llm.schema import (
    EvidenceSpan,
    ExtractedSkill,
    JobExtraction,
    Requirement,
    ResumeExtraction,
    ungrounded_skills,
)
from app.parsing.section_segmenter import SectionKind

DOCUMENT = "SKILLS\nPython, Docker\n"


def _skill(name: str, start: int, end: int, **kwargs: object) -> ExtractedSkill:
    """Provide skill for this test."""
    return ExtractedSkill(
        name=name,
        evidence_span=EvidenceSpan(start=start, end=end, text=DOCUMENT[start:end]),
        **kwargs,  # type: ignore[arg-type]
    )


def test_valid_resume_extraction() -> None:
    """Verify valid resume extraction."""
    extraction = ResumeExtraction(
        skills=[_skill("Python", 7, 13, section=SectionKind.SKILLS)],
        experience_years=3.5,
    )
    assert extraction.skills[0].name == "Python"
    assert extraction.schema_version == "1.0"


def test_span_end_must_exceed_start() -> None:
    """Verify span end must exceed start."""
    with pytest.raises(ValidationError, match="must be greater than"):
        EvidenceSpan(start=10, end=10, text="x")


def test_span_consistency_check() -> None:
    """Verify span consistency check."""
    good = EvidenceSpan(start=7, end=13, text="Python")
    assert good.is_consistent_with(DOCUMENT)
    # Right text, wrong place - a distinct failure from fabrication.
    misplaced = EvidenceSpan(start=0, end=6, text="Python")
    assert not misplaced.is_consistent_with(DOCUMENT)


def test_span_length() -> None:
    """Verify span length."""
    assert EvidenceSpan(start=7, end=13, text="Python").length == 6


def test_unknown_field_is_rejected() -> None:
    # extra="forbid" so a model inventing fields fails validation loudly.
    """Verify unknown field is rejected."""
    with pytest.raises(ValidationError):
        ResumeExtraction(skills=[], confidence=0.9)  # type: ignore[call-arg]


def test_resume_skill_must_not_carry_a_requirement() -> None:
    """Verify resume skill must not carry a requirement."""
    with pytest.raises(ValidationError, match="requirement must be None"):
        ResumeExtraction(
            skills=[_skill("Python", 7, 13, requirement=Requirement.MUST_HAVE)]
        )


def test_job_skill_must_carry_a_requirement() -> None:
    """An unclassified JD skill has no weight, so it would be silently dropped."""
    with pytest.raises(ValidationError, match="requirement is required"):
        JobExtraction(skills=[_skill("Python", 7, 13)])


def test_valid_job_extraction_and_must_have_filter() -> None:
    """Verify valid job extraction and must have filter."""
    extraction = JobExtraction(
        skills=[
            _skill("Python", 7, 13, requirement=Requirement.MUST_HAVE, cue="Required:"),
            _skill("Docker", 15, 21, requirement=Requirement.NICE_TO_HAVE),
        ],
        experience_years_required=2.0,
    )
    assert [s.name for s in extraction.must_have_skills] == ["Python"]


@pytest.mark.parametrize("years", [-1.0, 61.0])
def test_implausible_experience_years_are_rejected(years: float) -> None:
    # Catches a model echoing a page number or a year as a duration.
    """Verify implausible experience years are rejected."""
    with pytest.raises(ValidationError):
        ResumeExtraction(skills=[], experience_years=years)


@pytest.mark.parametrize("year", [1800, 2200])
def test_implausible_graduation_years_are_rejected(year: int) -> None:
    """Verify implausible graduation years are rejected."""
    with pytest.raises(ValidationError):
        ResumeExtraction(skills=[], education=[{"year": year}])  # type: ignore[list-item]


def test_ungrounded_skills_flags_fabrication() -> None:
    """The basis of the hallucinated-skill metric."""
    extraction = ResumeExtraction(
        skills=[
            _skill("Python", 7, 13),
            ExtractedSkill(
                name="Kubernetes",
                evidence_span=EvidenceSpan(start=0, end=10, text="Kubernetes"),
            ),
        ]
    )
    flagged = ungrounded_skills(extraction, DOCUMENT)
    assert [s.name for s in flagged] == ["Kubernetes"]


def test_reflowed_quote_is_not_counted_as_fabrication() -> None:
    # Whitespace-insensitive: penalise invention, not formatting.
    """Verify reflowed quote is not counted as fabrication."""
    document = "Built with\nPython daily"
    extraction = ResumeExtraction(
        skills=[
            ExtractedSkill(
                name="Python",
                evidence_span=EvidenceSpan(start=0, end=17, text="Built with Python"),
            )
        ]
    )
    assert ungrounded_skills(extraction, document) == []


def test_round_trips_through_json() -> None:
    """Verify round trips through json."""
    original = JobExtraction(
        skills=[_skill("Python", 7, 13, requirement=Requirement.MUST_HAVE)],
        experience_years_required=1.0,
    )
    assert JobExtraction.model_validate_json(original.model_dump_json()) == original
