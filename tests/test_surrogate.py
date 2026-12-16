"""Tests for surrogate substitution.

Two properties the dataset depends on, and the tests exist because both were
broken in a first version: skill mentions must survive, and every interval
between dates - and so ``experience_years`` - must be unchanged.
"""

from __future__ import annotations

import re

import pytest
import spacy

from app.parsing.surrogate import (
    build_skill_guard,
    protected_spans,
    shift_years,
    substitute,
    year_shift_for,
)
from data.gen.fact_checks import find_year_ranges

RESUME = """\
Priya Nair
priya.nair@realmail.com | +91 98765 43210 | 42 Brigade Road, Bangalore KA 560001

PROFILE
Backend developer with six years of experience.

EXPERIENCE
Backend Developer, Oracle (2019 - 2022)
Built services with Java, Spark and Jira. Led Django work for Amazon.
Senior Engineer, Adobe (2022 - 2024)
Used Go, R and Kubernetes daily. Raised coverage to 95% across 1,200 users.

TECHNICAL SKILLS
Java, Spark, Jira, Django, Kubernetes, PostgreSQL, Docker, k8s, scikit-learn

EDUCATION
B.Tech in Computer Science, Anna University, graduated 2019
"""


@pytest.fixture(scope="module")
def nlp():
    """Provide nlp for this test."""
    return spacy.load("en_core_web_sm")


@pytest.fixture(scope="module")
def guard(taxonomy, alias_map) -> list[str]:
    """Provide guard for this test."""
    return build_skill_guard(taxonomy, alias_map)


@pytest.fixture(scope="module")
def result(guard, nlp):
    """Provide result for this test."""
    return substitute(RESUME, guard, nlp=nlp)


# --- Skills must survive ----------------------------------------------------


@pytest.mark.parametrize(
    "skill",
    ["Java", "Spark", "Jira", "Django", "Kubernetes", "PostgreSQL", "Docker",
     "k8s", "scikit-learn", "Go", "R"],
)
def test_skill_mentions_survive_substitution(result, skill: str) -> None:
    """spaCy tags Java, Spark, Jira and Django as PERSON.

    Substituting those would destroy the vocabulary the project measures, so
    every taxonomy and alias surface is protected before NER is consulted.
    """
    assert skill in result.text


def test_every_skill_in_the_document_survives(guard, result) -> None:
    """Verify every skill in the document survives."""
    for surface in guard:
        if surface in RESUME:
            assert surface in result.text, f"{surface!r} was substituted away"


@pytest.mark.parametrize(
    "structural",
    ["B.Tech", "Developer", "Engineer", "Senior", "EDUCATION", "EXPERIENCE",
     "TECHNICAL SKILLS", "PROFILE"],
)
def test_structural_vocabulary_survives(result, structural: str) -> None:
    """Degrees, role words and headings are extraction signal, not identifiers.

    NER returned "Engineer, Adobe" as one span and "B.Tech" as an ORG; both
    would have been substituted away.
    """
    assert structural in result.text


def test_protected_spans_cover_the_skills_section(guard) -> None:
    """Verify protected spans cover the skills section."""
    spans = protected_spans(RESUME, guard)
    assert spans
    covered = {RESUME[s:e] for s, e in spans}
    assert "Java" in covered and "Kubernetes" in covered


# --- Dates shift together, durations never change ---------------------------


def test_employment_durations_are_unchanged(result) -> None:
    """Verify employment durations are unchanged."""
    before = [
        (r.start, r.end) for r in find_year_ranges(RESUME) if not r.on_education_line
    ]
    after = [
        (r.start, r.end)
        for r in find_year_ranges(result.text)
        if not r.on_education_line
    ]
    assert len(before) == len(after) and before
    assert [end - start for start, end in before] == [
        end - start for start, end in after
    ]


def test_computed_experience_years_is_unchanged(result) -> None:
    """Verify computed experience years is unchanged."""
    def total(text: str) -> int:
        """Provide total for this test."""
        return sum(
            (r.end or 0) - r.start
            for r in find_year_ranges(text)
            if not r.on_education_line and not r.is_open_ended
        )

    assert total(RESUME) == total(result.text) > 0


def test_every_date_moved_by_the_same_offset(result) -> None:
    """One offset per document is what preserves intervals.

    Randomising dates individually would corrupt experience_years, the only
    numeric label the dataset carries.
    """
    before = [int(y) for y in re.findall(r"\b((?:19|20)\d{2})\b", RESUME)]
    after = [int(y) for y in re.findall(r"\b((?:19|20)\d{2})\b", result.text)]
    assert len(before) == len(after)
    offsets = {a - b for b, a in zip(before, after)}
    assert offsets == {result.year_shift}


def test_year_shift_is_never_zero_and_is_deterministic() -> None:
    """Verify year shift is never zero and is deterministic."""
    assert year_shift_for(RESUME) != 0
    assert year_shift_for(RESUME) == year_shift_for(RESUME)


def test_quantities_are_not_shifted_as_dates(guard) -> None:
    """'1,200 users' and '95%' are quantified achievements, not dates."""
    text = "Raised coverage to 95% across 1,200 users and 2000 records in 2019."
    shifted, _ = shift_years(text, 5, [])
    assert "95%" in shifted and "1,200 users" in shifted
    assert "2024" in shifted  # the real date did move


# --- Consistency ------------------------------------------------------------


def test_one_real_value_maps_to_one_fake_value(guard, nlp) -> None:
    """Verify one real value maps to one fake value."""
    text = "Priya Nair\n\nReferences: Priya Nair can be reached via the office.\n"
    out = substitute(text, guard, nlp=nlp).text
    names = re.findall(r"\b[A-Z][a-z]+ [A-Z][a-z]+\b", out)
    assert names and len(set(names)) == 1, f"inconsistent surrogates: {set(names)}"


def test_distinct_values_get_distinct_surrogates(guard, nlp) -> None:
    """Pure hashing collided, silently merging two employers into one."""
    out = substitute(RESUME, guard, nlp=nlp).text
    orgs = re.findall(r"(?:Developer|Engineer), ([A-Z][\w ]+?) \(", out)
    assert len(orgs) == len(set(orgs)) == 2


def test_substitution_is_deterministic(guard, nlp) -> None:
    """Verify substitution is deterministic."""
    assert substitute(RESUME, guard, nlp=nlp).text == substitute(RESUME, guard, nlp=nlp).text


def test_surrogates_differ_between_documents(guard, nlp) -> None:
    """A surrogate shared across documents would relink the two people it
    was meant to separate."""
    other = RESUME.replace("Backend", "Frontend")
    first = substitute(RESUME, guard, nlp=nlp)
    second = substitute(other, guard, nlp=nlp)
    assert first.year_shift != second.year_shift or first.text[:40] != second.text[:40]


# --- Identifiers are actually removed ---------------------------------------


@pytest.mark.parametrize(
    "identifier",
    ["Priya Nair", "priya.nair@realmail.com", "98765", "Brigade Road", "560001"],
)
def test_structured_identifiers_are_removed(result, identifier: str) -> None:
    """Verify structured identifiers are removed."""
    assert identifier not in result.text


def test_substituted_email_is_a_reserved_domain(result) -> None:
    """Verify substituted email is a reserved domain."""
    from data.gen.placeholders import email_violations

    assert email_violations(result.text) == []


def test_substituted_phone_is_a_placeholder(result) -> None:
    """Verify substituted phone is a placeholder."""
    from data.gen.placeholders import phone_violations

    assert phone_violations(result.text) == []


def test_counts_are_reported_without_text(result) -> None:
    """The result must be safe to log: counts only, never matched content."""
    assert result.total > 0
    assert all(isinstance(v, int) for v in result.counts.values())


# --- human_cleared gates sending --------------------------------------------


def _local_example():
    """Provide local example for this test."""
    from data.gen.generate_templated import generate

    example = generate(1, seed=11)[0]
    example.provenance.local_only = True
    return example


def test_local_only_is_blocked_without_human_clearance() -> None:
    """Verify local only is blocked without human clearance."""
    from app.llm.guards import LocalOnlyViolation, assert_no_local_only, is_sendable

    example = _local_example()
    assert not is_sendable(example)
    with pytest.raises(LocalOnlyViolation, match="human_cleared"):
        assert_no_local_only([example])


def test_human_cleared_allows_sending() -> None:
    """Verify human cleared allows sending."""
    from app.llm.guards import assert_no_local_only, is_sendable

    example = _local_example()
    example.provenance.human_cleared = True
    assert is_sendable(example)
    assert_no_local_only([example])


def test_surrogate_substitution_alone_does_not_clear_a_document(guard, nlp) -> None:
    """Substitution removed 88% of detectable identifiers on a 20-document
    sample and still left a residual in every one, so it is not clearance."""
    from app.llm.guards import is_sendable

    example = _local_example()
    example.input = substitute(example.input, guard, nlp=nlp).text
    assert not is_sendable(example)


def test_partition_treats_cleared_documents_as_sendable() -> None:
    """Verify partition treats cleared documents as sendable."""
    from app.llm.guards import partition_sendable

    blocked, cleared = _local_example(), _local_example()
    cleared.provenance.human_cleared = True
    sendable, local = partition_sendable([blocked, cleared])
    assert len(sendable) == 1 and len(local) == 1


# --- D25 regression: the guard must protect every alias ----------------------


def test_guard_protects_every_alias_the_map_resolves(guard, alias_map) -> None:
    """The guard read display_forms_for() and left 29 of 108 aliases exposed."""
    missing = [a for a in alias_map.matching_forms() if a not in guard]
    assert missing == []


def test_matching_only_alias_is_protected_from_substitution(taxonomy, alias_map) -> None:
    """A matching_only spelling must be shielded like any other skill surface.

    "CSharp" is in the matching_only section, which display_forms_for() never
    returns, so before D25 nothing stopped NER replacing it as an ORG.
    """
    from app.parsing.surrogate import build_skill_index

    document = "Wrote CSharp services and maintained the CPP toolchain."
    spans = protected_spans(document, build_skill_index(taxonomy, alias_map))
    covered = {document[s:e] for s, e in spans}
    assert "CSharp" in covered
    assert "CPP" in covered
