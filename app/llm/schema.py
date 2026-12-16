"""The structured-extraction contract.

This schema is the single definition of "correct output" shared by every part of
the project: it is the target the fine-tuned model is trained to emit, the
validator behind the JSON-validity metric, the shape of the gold labels in
``data/instruct/``, and the input the rule-based extractor is adapted to.
Changing it invalidates the dataset, so it is versioned.

Why ``evidence_span`` is mandatory: a skill without a pointer into the source
text cannot be checked. The span is what makes the hallucinated-skill rate
measurable - a predicted skill whose span text does not occur verbatim in the
input is, by definition, invented. It is also what makes the product
explainable, since the UI can highlight *why* a skill was credited.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Final

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.parsing.section_segmenter import SectionKind

#: Bump on any breaking change; recorded in DATASET.md and every eval result.
SCHEMA_VERSION: Final[str] = "1.0"


class Requirement(StrEnum):
    """How strongly a job description demands a skill."""

    MUST_HAVE = "must_have"
    NICE_TO_HAVE = "nice_to_have"


class EvidenceSpan(BaseModel):
    """A character range in the normalised source text, plus the text itself.

    Both the offsets and the text are stored because they fail differently: a
    model that emits plausible-looking text with wrong offsets is caught by the
    consistency check, and a model that emits valid offsets for text it never
    saw is caught by verifying the quoted text against the document.
    """

    model_config = ConfigDict(extra="forbid")

    start: Annotated[int, Field(ge=0, description="Inclusive start offset.")]
    end: Annotated[int, Field(ge=0, description="Exclusive end offset.")]
    text: Annotated[str, Field(min_length=1, description="The quoted source text.")]

    @model_validator(mode="after")
    def _end_after_start(self) -> EvidenceSpan:
        """Reject an evidence span whose end does not follow its start."""
        if self.end <= self.start:
            raise ValueError(f"end ({self.end}) must be greater than start ({self.start})")
        return self

    @property
    def length(self) -> int:
        """Span length in characters."""
        return self.end - self.start

    def is_consistent_with(self, document: str) -> bool:
        """True when ``document[start:end]`` equals :attr:`text`.

        A span can quote real text but point at the wrong place; this
        distinguishes a grounded-but-misplaced span from a fabricated one.
        """
        return document[self.start : self.end] == self.text


class ExtractedSkill(BaseModel):
    """One skill found in a document."""

    model_config = ConfigDict(extra="forbid")

    name: Annotated[str, Field(min_length=1, description="Surface form as written.")]
    canonical_id: Annotated[
        str | None,
        Field(default=None, description="Taxonomy ID, or None if unresolved."),
    ]
    evidence_span: EvidenceSpan
    section: Annotated[
        SectionKind,
        Field(default=SectionKind.OTHER, description="Section the mention came from."),
    ]
    requirement: Annotated[
        Requirement | None,
        Field(
            default=None,
            description="Set for job descriptions only; None on resumes.",
        ),
    ]
    cue: Annotated[
        str | None,
        Field(default=None, description="Cue phrase that drove the requirement label."),
    ]


class EducationEntry(BaseModel):
    """One qualification."""

    model_config = ConfigDict(extra="forbid")

    degree: Annotated[str | None, Field(default=None, description='e.g. "B.Tech".')]
    field: Annotated[str | None, Field(default=None, description='e.g. "Computer Science".')]
    institution: str | None = None
    # Upper bound guards against a model emitting a page number as a year.
    year: Annotated[int | None, Field(default=None, ge=1900, le=2100)] = None


class ResumeExtraction(BaseModel):
    """Everything extracted from one resume."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = SCHEMA_VERSION
    skills: list[ExtractedSkill] = Field(default_factory=list)
    #: Total professional experience. Fractional years are allowed; 60 is a
    #: sanity ceiling that catches a model echoing a year as a duration.
    experience_years: Annotated[float | None, Field(default=None, ge=0.0, le=60.0)] = None
    education: list[EducationEntry] = Field(default_factory=list)

    @model_validator(mode="after")
    def _resume_skills_have_no_requirement(self) -> ResumeExtraction:
        """Resumes state what a candidate has, not what is required."""
        offenders = [skill.name for skill in self.skills if skill.requirement is not None]
        if offenders:
            raise ValueError(
                f"requirement must be None on a resume; set on: {offenders}"
            )
        return self


class JobExtraction(BaseModel):
    """Everything extracted from one job description."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = SCHEMA_VERSION
    skills: list[ExtractedSkill] = Field(default_factory=list)
    experience_years_required: Annotated[
        float | None, Field(default=None, ge=0.0, le=60.0)
    ] = None
    education_required: list[EducationEntry] = Field(default_factory=list)

    @model_validator(mode="after")
    def _job_skills_are_classified(self) -> JobExtraction:
        """Every JD skill must be must-have or nice-to-have.

        The weighted-overlap score multiplies by a per-requirement weight, so an
        unclassified skill has no defined weight and would be silently dropped.
        """
        offenders = [skill.name for skill in self.skills if skill.requirement is None]
        if offenders:
            raise ValueError(
                f"requirement is required on a job description; missing on: {offenders}"
            )
        return self

    @property
    def must_have_skills(self) -> list[ExtractedSkill]:
        """Skills labelled must-have."""
        return [s for s in self.skills if s.requirement is Requirement.MUST_HAVE]


def ungrounded_skills(
    extraction: ResumeExtraction | JobExtraction, document: str
) -> list[ExtractedSkill]:
    """Return skills whose evidence text does not occur in ``document``.

    The basis of the hallucinated-skill metric. Grounding is decided by
    :func:`app.skills.evidence.evidence_occurs`, the same rule the dataset
    locator uses, so a span the dataset accepted can never be scored as a
    hallucination here. An earlier version used a whitespace-collapsed
    substring test instead, which was both laxer (no word bounds, so evidence
    quoting ``C`` matched inside ``Collaborated``) and inconsistent with the
    locator - the metric would partly have measured a disagreement between two
    of our own functions.
    """
    from app.skills.evidence import evidence_occurs

    return [
        skill
        for skill in extraction.skills
        if not evidence_occurs(document, skill.evidence_span.text)
    ]
