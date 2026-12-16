"""Tests for PII scrubbing and the PII-safe logger.

These back two claims in the report that would otherwise be unverifiable: that
protected attributes cannot reach the scorer or an LLM prompt, and that raw
resume text cannot reach a log sink.
"""

from __future__ import annotations

import logging

import pytest

from app.core.logging import PIIRedactingFilter, configure_logging, text_fingerprint
from app.parsing.normalizer import normalize_text
from app.parsing.pii_scrubber import PLACEHOLDER, contains_pii, scrub


def test_email_is_removed() -> None:
    """Verify email is removed."""
    result = scrub("Contact: priya.nair@example.com")
    assert "priya.nair@example.com" not in result.text
    assert result.counts["email"] == 1


@pytest.mark.parametrize(
    "phone",
    ["+91 98765 43210", "+91-98765-43210", "(044) 2345 6789", "9876543210"],
)
def test_phone_formats_are_removed(phone: str) -> None:
    """Verify phone formats are removed."""
    result = scrub(f"Phone: {phone}")
    assert phone not in result.text


def test_short_number_runs_are_not_treated_as_phones() -> None:
    # Years, versions and percentages must survive - they are the quantified
    # achievements the suggestion rules look for.
    """Verify short number runs are not treated as phones."""
    text = "Raised coverage to 95% in 2024 using Python 3.11"
    assert "2024" in scrub(text).text
    assert "95" in scrub(text).text


@pytest.mark.parametrize(
    "span",
    [
        "2022-2024", "2022 - 2024", "(2021 - 2023)", "1,200 resumes", "40%",
        # Near-misses for the 3-3-4 branch added for NANP numbers. Each has a
        # digit grouping that must NOT be read as 3-3-4.
        "2024-01-15",        # ISO date: 4-2-2
        "v1.2.3456",         # version: 1-1-4
        "192.168.1.1",       # IPv4: 3-3-1-1
        "2019-2021",         # 4-4
        "Section 4.2.3",     # 1-1-1
    ],
)
def test_date_ranges_and_metrics_are_not_scrubbed_as_phones(span: str) -> None:
    """Regression: a permissive phone pattern ate employment date ranges.

    experience_years is derived from these ranges, so corrupting them would make
    the field unlearnable - and would have done so silently.

    The later cases guard the 3-3-4 branch added for NANP numbers such as
    555-105-0928: it must match a phone grouping and nothing else that happens
    to contain digits and separators.
    """
    assert span in scrub(f"Backend Developer, Northwind {span}").text


@pytest.mark.parametrize(
    "number", ["555-105-0928", "212 555 0199", "044.234.5678"]
)
def test_nanp_three_three_four_numbers_are_scrubbed(number: str) -> None:
    """The other half of the above: the branch must actually fire.

    Found by the placeholder test, which flagged 555-105-0928 in a generated
    document that the scrubber had passed as clean.
    """
    assert number not in scrub(f"Phone: {number}").text


@pytest.mark.parametrize(
    "line",
    [
        "Gender: Female",
        "Sex: M",
        "Marital Status: Single",
        "Nationality: Indian",
        "Religion: Hindu",
    ],
)
def test_protected_attributes_are_removed(line: str) -> None:
    """Verify protected attributes are removed."""
    result = scrub(line)
    assert PLACEHOLDER in result.text
    assert result.counts.get("protected_attribute") == 1


@pytest.mark.parametrize("line", ["Age: 23", "I am 23 years old"])
def test_age_is_removed(line: str) -> None:
    """Verify age is removed."""
    assert scrub(line).counts.get("age") == 1


@pytest.mark.parametrize("line", ["Photo: attached", "Passport size photo", "Headshot below"])
def test_photo_references_are_removed(line: str) -> None:
    """Verify photo references are removed."""
    assert scrub(line).counts.get("photo") == 1


@pytest.mark.parametrize("skill", ["Photo editing", "photo retouching", "Adobe Photoshop"])
def test_photo_skills_survive(skill: str) -> None:
    # Regression: found by the Djinni PII scan - design CVs list these as skills.
    """Verify photo skills survive."""
    assert scrub(f"Skills: {skill}").text == f"Skills: {skill}"


def test_date_of_birth_is_removed() -> None:
    """Verify date of birth is removed."""
    assert scrub("D.O.B: 14/03/2002").counts.get("dob") == 1


def test_gendered_pronouns_are_removed() -> None:
    """Verify gendered pronouns are removed."""
    result = scrub("She led the migration. Mr Rao reviewed it.")
    assert result.counts.get("gendered_term", 0) >= 2


def test_urls_and_handles_are_removed() -> None:
    """Verify urls and handles are removed."""
    result = scrub("github.com/pnair and https://linkedin.com/in/pnair")
    assert "pnair" not in result.text


def test_known_name_is_removed_when_supplied() -> None:
    # Regexes cannot find arbitrary names, so a known name must be passed in
    # explicitly rather than hoped for.
    """Verify known name is removed when supplied."""
    result = scrub("Priya Nair built the pipeline.", extra_names=("Priya Nair",))
    assert "Priya Nair" not in result.text
    assert result.counts["name"] == 1


def test_name_removal_is_case_insensitive() -> None:
    """Verify name removal is case insensitive."""
    result = scrub("PRIYA NAIR and priya nair", extra_names=("Priya Nair",))
    assert "nair" not in result.text.lower()


def test_scrubbing_reports_whether_offsets_moved() -> None:
    """Verify scrubbing reports whether offsets moved."""
    unchanged = scrub("No identifiers in this line.")
    assert unchanged.offsets_preserved is True
    changed = scrub("mail me at a@b.com")
    assert changed.offsets_preserved is False


def test_skills_survive_scrubbing(messy_resume_text: str) -> None:
    # Scrubbing must not destroy the signal the whole product depends on.
    """Verify skills survive scrubbing."""
    result = scrub(normalize_text(messy_resume_text), extra_names=("Priya Nair",))
    for skill in ("Python", "k8s", "scikit-learn", "Tableau"):
        assert skill in result.text


def test_name_swap_does_not_change_scrubbed_text() -> None:
    """The fairness invariant: identity must not survive into scored text.

    Two documents identical but for the candidate's name must scrub to the same
    string. Since every downstream component (embedder, matcher, prompt) sees
    only scrubbed text, this is what makes the score name-invariant.
    """
    template = "{name}\nSKILLS\nPython, Docker\n"
    first = scrub(template.format(name="Priya Nair"), extra_names=("Priya Nair",))
    second = scrub(template.format(name="John Smith"), extra_names=("John Smith",))
    assert first.text == second.text


def test_contains_pii_does_not_modify_input() -> None:
    """Verify contains pii does not modify input."""
    text = "a@b.com"
    assert contains_pii(text) == {"email": 1}
    assert text == "a@b.com"


def test_clean_text_reports_no_pii() -> None:
    """Verify clean text reports no pii."""
    assert contains_pii("SKILLS\nPython, Docker, Kubernetes") == {}


# --- Logging ---------------------------------------------------------------


def test_fingerprint_is_stable_and_non_reversible() -> None:
    """Verify fingerprint is stable and non reversible."""
    first = text_fingerprint("secret resume text")
    assert first == text_fingerprint("secret resume text")
    assert "secret" not in first
    assert "len=18" in first


def test_fingerprint_differs_for_different_text() -> None:
    """Verify fingerprint differs for different text."""
    assert text_fingerprint("a") != text_fingerprint("b")


def test_sensitive_extra_fields_are_redacted() -> None:
    """Verify sensitive extra fields are redacted."""
    record = logging.LogRecord(
        name="t", level=logging.INFO, pathname=__file__, lineno=1,
        msg="parsed resume", args=(), exc_info=None,
    )
    record.resume_text = "Priya Nair, priya@example.com, Python"
    record.doc_id = 42

    assert PIIRedactingFilter().filter(record) is True
    assert "Priya Nair" not in record.resume_text
    assert record.resume_text.startswith("sha256:")
    assert record.doc_id == 42  # non-sensitive fields pass through


def test_overlong_message_is_truncated() -> None:
    """Verify overlong message is truncated."""
    record = logging.LogRecord(
        name="t", level=logging.INFO, pathname=__file__, lineno=1,
        msg="X" * 5000, args=(), exc_info=None,
    )
    PIIRedactingFilter().filter(record)
    assert len(record.getMessage()) < 300
    assert "truncated" in record.getMessage()


def test_raw_text_cannot_reach_a_log_sink(caplog: pytest.LogCaptureFixture) -> None:
    """End-to-end: a careless log call produces a redacted line, not a leak."""
    configure_logging("INFO")
    logger = logging.getLogger("app.test")
    logger.addFilter(PIIRedactingFilter())

    secret = "Priya Nair priya.nair@example.com +91 98765 43210"
    with caplog.at_level(logging.INFO, logger="app.test"):
        logger.info("extracted skills", extra={"resume_text": secret})

    captured = caplog.text
    assert "priya.nair@example.com" not in captured
    assert "98765" not in captured
