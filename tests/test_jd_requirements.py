"""Required vs preferred weighting of JD skills."""

from __future__ import annotations

import pytest

from app.core.settings import AppSettings
from app.jd.requirements import RequirementReader, cue_level, is_heading, weigh
from app.llm.schema import Requirement

MUST, NICE = Requirement.MUST_HAVE, Requirement.NICE_TO_HAVE

JD = (
    "Data Engineer\n"
    "Requirements\n"
    "Python\n"
    "SQL\n"
    "Nice to have\n"
    "Kubernetes\n"
    "Docker\n"
    "Responsibilities\n"
    "Build Spark jobs\n"
    "Python required, Go is a plus\n"
)


def level(text: str, word: str, occurrence: int = 0) -> tuple[Requirement, str]:
    """Provide level for this test."""
    start = -1
    for _ in range(occurrence + 1):
        start = text.index(word, start + 1)
    decision = RequirementReader(text).level_at(start, start + len(word))
    return decision.level, decision.source


@pytest.mark.parametrize(("word", "expected"), [
    ("Python", (MUST, "heading")),
    ("SQL", (MUST, "heading")),
    ("Kubernetes", (NICE, "heading")),
    ("Docker", (NICE, "heading")),
])
def test_heading_decides_for_list_items(word, expected) -> None:
    """Verify heading decides for list items."""
    assert level(JD, word) == expected


def test_unqualified_section_gets_the_default_not_an_earlier_heading() -> None:
    """'Responsibilities' ends the walk: Spark is not promoted by 'Nice to have'."""
    assert level(JD, "Spark") == (MUST, "default")


def test_clause_cue_beats_the_line_and_the_heading() -> None:
    """Verify clause cue beats the line and the heading."""
    assert level(JD, "Python", occurrence=1) == (MUST, "clause")
    assert level(JD, "Go") == (NICE, "clause")


def test_line_cue_applies_to_every_skill_on_the_line() -> None:
    """Verify line cue applies to every skill on the line."""
    text = "About the role\nNice to have: Docker, Kubernetes\n"
    assert level(text, "Kubernetes") == (NICE, "line")


def test_preferred_cue_wins_over_required_in_the_same_text() -> None:
    """Verify preferred cue wins over required in the same text."""
    assert cue_level("preferred requirements") is NICE
    assert cue_level("must have") is MUST
    assert cue_level("we build things") is None


def test_skill_name_is_not_read_as_its_own_cue() -> None:
    """Verify skill name is not read as its own cue."""
    text = "Skills\nRequirements Analysis\n"
    start = text.index("Requirements Analysis")
    decision = RequirementReader(text).level_at(start, start + len("Requirements Analysis"))
    assert decision.source != "clause" and decision.source != "line"


def test_bullets_and_sentences_are_not_headings() -> None:
    """Verify bullets and sentences are not headings."""
    assert is_heading("Nice to have:")
    assert is_heading("Preferred qualifications")
    assert not is_heading("- Docker")
    assert not is_heading("You will design pipelines and own them end to end.")


def test_weigh_uses_configured_weights_and_required_wins() -> None:
    """Verify weigh uses configured weights and required wins."""
    text = "Nice to have\nDocker\nRequirements\nDocker\nKafka\n"
    mentions = [("docker", text.index("Docker"), text.index("Docker") + 6),
                ("docker", text.rindex("Docker"), text.rindex("Docker") + 6),
                ("kafka", text.index("Kafka"), text.index("Kafka") + 5)]
    settings = AppSettings()
    out = weigh(text, mentions, weight_required=settings.weight_required,
                weight_preferred=settings.weight_preferred)
    assert out == {"docker": (MUST, 1.0), "kafka": (MUST, 1.0)}
    nice_only = weigh(text, mentions[:1], weight_required=1.0, weight_preferred=0.5)
    assert nice_only == {"docker": (NICE, 0.5)}


def test_default_weights_are_one_and_a_half() -> None:
    """Verify default weights are one and a half."""
    settings = AppSettings()
    assert (settings.weight_required, settings.weight_preferred) == (1.0, 0.5)


def test_the_deciding_cue_phrase_is_reported() -> None:
    """Verify the deciding cue phrase is reported."""
    reader = RequirementReader(JD)
    start = JD.index("Kubernetes")
    assert reader.level_at(start, start + 10).cue == "nice to have"
    start = JD.index("Go")
    assert reader.level_at(start, start + 2).cue == "is a plus"
    start = JD.index("Spark")
    assert reader.level_at(start, start + 5).cue is None
