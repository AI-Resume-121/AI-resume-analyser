"""The dataset locator and the hallucination metric must share one rule.

If the metric were stricter than the locator, a span the dataset accepted would
be scored as a hallucination and the hallucinated-skill rate would partly
measure a disagreement between two of our own functions. If it were more
lenient, fabricated evidence would pass. These tests pin them together.
"""

from __future__ import annotations

import pytest

from app.llm.schema import EvidenceSpan, ExtractedSkill, ResumeExtraction, ungrounded_skills
from app.skills.evidence import (
    MIN_CASE_INSENSITIVE_CHARS,
    EvidenceNotFound,
    evidence_occurs,
    find_evidence,
    is_short_skill,
    locate_evidence,
)
from data.gen.spans import SpanNotFound, locate_span

#: (document, quote, should match). Every case is checked through *both* the
#: locator and the metric, so the two cannot drift apart.
CASES: list[tuple[str, str, bool]] = [
    ("SKILLS\nPython, Docker", "Docker", True),
    ("Must have time series analysis experience", "Time series analysis", True),
    ("Strong test-driven development habits", "Test driven development", True),
    ("Built services\nin Python daily", "services in Python", True),
    ("Languages: C++, C#", "C++", True),
    ("Built ASP.NET services", ".NET", True),
    ("Experience with MONGODB at scale", "MongoDB", True),
    ("Collaborated on JavaScript services", "Java", False),
    ("Collaborated on JavaScript services", "Kubernetes", False),
    ("SKILLS\nPython", "Kubernetes", False),
]


def _metric_says_grounded(document: str, quote: str) -> bool:
    """Ask the hallucination metric whether this evidence is grounded."""
    extraction = ResumeExtraction(
        skills=[
            ExtractedSkill(
                name="x",
                evidence_span=EvidenceSpan(start=0, end=len(quote), text=quote),
            )
        ]
    )
    return not ungrounded_skills(extraction, document)


@pytest.mark.parametrize(("document", "quote", "expected"), CASES)
def test_locator_and_metric_agree(document: str, quote: str, expected: bool) -> None:
    """Verify locator and metric agree."""
    located = bool(find_evidence(document, quote))
    assert located is expected
    assert evidence_occurs(document, quote) is expected
    assert _metric_says_grounded(document, quote) is expected


@pytest.mark.parametrize(("document", "quote", "expected"), CASES)
def test_generator_alias_uses_the_same_rule(document: str, quote: str, expected: bool) -> None:
    """data.gen.spans is an adapter, not a second implementation."""
    try:
        locate_span(document, quote)
        located = True
    except SpanNotFound:
        located = False
    assert located is expected


def test_generator_exception_is_the_canonical_one() -> None:
    """Verify generator exception is the canonical one."""
    assert SpanNotFound is EvidenceNotFound


def test_metric_rejects_evidence_quoting_a_word_fragment() -> None:
    """Regression: the old collapsed-substring metric accepted this.

    Evidence of 'C' matched inside 'Collaborated', so a model could claim the
    skill C with evidence that merely contained the letter.
    """
    assert not _metric_says_grounded("Collaborated with the design team", "C")


def test_reflowed_quote_is_still_grounded() -> None:
    # Penalise invention, not formatting.
    """Verify reflowed quote is still grounded."""
    assert _metric_says_grounded("Built with\nPython daily", "Built with Python")


def test_strictest_strategy_wins_when_several_match() -> None:
    """Verify strictest strategy wins when several match."""
    document = "python scripts, then Python services"
    assert locate_evidence(document, "Python")[0] == document.index("Python")


def test_near_disambiguates_repeated_quotes() -> None:
    """Verify near disambiguates repeated quotes."""
    document = "Python here. Later: Python again."
    assert locate_evidence(document, "Python", near=25)[0] == 20
    assert locate_evidence(document, "Python", near=0)[0] == 0


@pytest.mark.parametrize("name", ["C", "R", "Go", " c "])
def test_short_skills_are_flagged(name: str) -> None:
    """Verify short skills are flagged."""
    assert is_short_skill(name)


@pytest.mark.parametrize("name", ["C++", "SQL", "Python", "C#"])
def test_normal_skills_are_not_flagged(name: str) -> None:
    """Verify normal skills are not flagged."""
    assert not is_short_skill(name)


def test_short_skills_stay_case_sensitive() -> None:
    """Verify short skills stay case sensitive."""
    assert len("R") < MIN_CASE_INSENSITIVE_CHARS
    assert not evidence_occurs("an r-value and a c-string", "R")
    assert evidence_occurs("statistics in R and Python", "R")


def test_empty_quote_matches_nothing() -> None:
    """Verify empty quote matches nothing."""
    assert find_evidence("anything", "   ") == []
    with pytest.raises(EvidenceNotFound):
        locate_evidence("anything", "")


def test_short_symbol_skills_are_self_anchoring() -> None:
    """C# is two characters but its symbol prevents in-word matches, so it is
    matched case-insensitively and not flagged for review."""
    assert not is_short_skill("C#")
    assert evidence_occurs("Services written in c# and F#", "C#")
    assert not evidence_occurs("Collaborated on C-suite reporting", "C#")


@pytest.mark.parametrize(
    ("document", "quote"),
    [
        ("It's a plus if you have TensorFlow.", "It\u2019s a plus if you have TensorFlow."),
        ("Test-driven development", "Test\u2011driven development"),
        ('Uses "clean" interfaces', 'Uses \u201cclean\u201d interfaces'),
        ("Built it - carefully", "Built it \u2014 carefully"),
    ],
)
def test_typographic_variants_in_a_quote_are_grounded(document: str, quote: str) -> None:
    """A model typing a curly apostrophe is not inventing evidence.

    Documents are normalised on the way in; quotes are now normalised the same
    way, so the two sides cannot disagree over punctuation alone.
    """
    assert evidence_occurs(document, quote)
    assert _metric_says_grounded(document, quote)


def test_stored_span_text_comes_from_the_document_not_the_quote() -> None:
    """Normalising the quote must not put normalised text into the dataset."""
    document = "It's a plus if you have TensorFlow."
    start, end = locate_evidence(document, "It\u2019s a plus")
    assert document[start:end] == "It's a plus"
