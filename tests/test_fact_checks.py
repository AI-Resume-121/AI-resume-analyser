"""Tests for rendering fact checks: dates and stated experience."""

from __future__ import annotations

from dataclasses import replace

import pytest

from data.gen.blueprints import Blueprint, Employment, build_blueprints
from data.gen.fact_checks import (
    fact_fix_instruction,
    fact_violations,
    find_year_ranges,
    job_years_violations,
    resume_date_violations,
)
from data.gen.generate_paired import RenderRejected, label_rendering
from data.gen.skill_pool import build_skill_pool


@pytest.fixture(scope="module")
def resume_bp(taxonomy, alias_map) -> Blueprint:
    """Provide resume bp for this test."""
    base = next(b for b in build_blueprints(6, build_skill_pool(taxonomy, alias_map), seed=5)
                if not b.is_job)
    return replace(
        base,
        employments=(
            Employment("Data Engineer", "Quillon Research", 2024, 2026),
            Employment("Data Engineer", "Halberd Analytics", 2021, 2024),
        ),
        institution="Konark Institute of Applied Sciences",
        experience_years=5.0,
    )


@pytest.fixture(scope="module")
def job_bp(taxonomy, alias_map) -> Blueprint:
    """Provide job bp for this test."""
    base = next(b for b in build_blueprints(6, build_skill_pool(taxonomy, alias_map), seed=5)
                if b.is_job)
    return replace(base, experience_years=3.0)


GOOD_RESUME = (
    "EXPERIENCE\n"
    "Data Engineer, Quillon Research (2024 - 2026)\n"
    "Data Engineer, Halberd Analytics, 2021 to 2024\n\n"
    "EDUCATION\n"
    "B.Tech, Konark Institute of Applied Sciences, 2017 - 2021\n"
)


def test_faithful_resume_passes(resume_bp: Blueprint) -> None:
    """Verify faithful resume passes."""
    assert resume_date_violations(resume_bp, GOOD_RESUME) == []


def test_month_names_are_allowed_when_years_match(resume_bp: Blueprint) -> None:
    """Verify month names are allowed when years match."""
    text = GOOD_RESUME.replace("(2024 - 2026)", "(January 2024 - March 2026)")
    assert resume_date_violations(resume_bp, text) == []


def test_contradicted_end_year_is_caught(resume_bp: Blueprint) -> None:
    """The bp-000 case: 'January 2024 - April 2025' for a 2024-2026 role."""
    text = GOOD_RESUME.replace("(2024 - 2026)", "(January 2024 - April 2025)")
    problems = resume_date_violations(resume_bp, text)
    assert any("missing role Quillon Research" in p for p in problems)
    assert any("unexpected employment range" in p for p in problems)


@pytest.mark.parametrize("open_word", ["Present", "Current", "now", "till date"])
def test_open_ended_role_is_caught(resume_bp: Blueprint, open_word: str) -> None:
    """The bp-008 / bp-016 case: 'Present' makes the gold depend on today."""
    text = GOOD_RESUME.replace("(2024 - 2026)", f"(2024 - {open_word})")
    assert any("open-ended" in p for p in resume_date_violations(resume_bp, text))


def test_merged_roles_are_caught(resume_bp: Blueprint) -> None:
    """The bp-006 case: three roles rendered as two, every year still present."""
    text = (
        "EXPERIENCE\nQuillon Research, 2024 - 2026\nHalberd Analytics, 2019 - 2024\n"
    )
    assert any("missing role Halberd" in p for p in resume_date_violations(resume_bp, text))


def test_extra_role_is_caught(resume_bp: Blueprint) -> None:
    """Verify extra role is caught."""
    text = GOOD_RESUME.replace("EDUCATION", "Intern, Orrery Systems (2019 - 2020)\n\nEDUCATION")
    assert any("unexpected" in p for p in resume_date_violations(resume_bp, text))


def test_education_ranges_are_not_employment(resume_bp: Blueprint) -> None:
    """Verify education ranges are not employment."""
    ranges = find_year_ranges(GOOD_RESUME, institution=resume_bp.institution)
    education = [r for r in ranges if r.on_education_line]
    assert [(r.start, r.end) for r in education] == [(2017, 2021)]


def test_institution_line_without_degree_keyword_is_education(resume_bp: Blueprint) -> None:
    """Verify institution line without degree keyword is education."""
    text = GOOD_RESUME + "Konark Institute of Applied Sciences 2015 - 2017\n"
    assert resume_date_violations(resume_bp, text) == []


@pytest.mark.parametrize(
    "phrase",
    ["3 years of experience", "3+ years", "three years of experience", "at least 3 yrs"],
)
def test_job_years_stated_in_any_common_form(job_bp: Blueprint, phrase: str) -> None:
    """Verify job years stated in any common form."""
    assert job_years_violations(job_bp, f"Requirements\n{phrase} in backend work.") == []


def test_job_years_missing_is_caught(job_bp: Blueprint) -> None:
    """Verify job years missing is caught."""
    assert job_years_violations(job_bp, "Requirements\nSome experience preferred.")


def test_job_years_wrong_number_is_caught(job_bp: Blueprint) -> None:
    """Verify job years wrong number is caught."""
    assert job_years_violations(job_bp, "Requirements\n5 years of experience.")


def test_fix_instruction_names_found_dates_and_restates_history(resume_bp: Blueprint) -> None:
    """Verify fix instruction names found dates and restates history."""
    text = GOOD_RESUME.replace("(2024 - 2026)", "(January 2024 - April 2025)")
    instruction = fact_fix_instruction(resume_bp, text, fact_violations(resume_bp, text))
    assert "January 2024 - April 2025" in instruction
    assert "Quillon Research, 2024 to 2026" in instruction
    assert "Present" in instruction  # explicitly forbidden


def test_label_rendering_rejects_contradicted_dates(resume_bp: Blueprint) -> None:
    """End to end: every skill present, but the dates are wrong -> rejected."""
    document = (
        "SKILLS\n" + ", ".join(resume_bp.surfaces) + "\n\n"
        + GOOD_RESUME.replace("(2024 - 2026)", "(2024 - Present)")
    )
    with pytest.raises(RenderRejected) as caught:
        label_rendering(resume_bp, document)
    assert "facts" in caught.value.kinds
    assert "Present" in caught.value.fix_instruction


def test_label_rendering_collects_all_defects_at_once(resume_bp: Blueprint) -> None:
    """Fixing one defect per attempt would exhaust attempts on messy documents."""
    document = (
        "SKILLS\n" + ", ".join(resume_bp.surfaces[1:]) + "\n"
        "Phone: +91 98765 43210\n\n"
        + GOOD_RESUME.replace("(2024 - 2026)", "(2024 - Present)")
    )
    with pytest.raises(RenderRejected) as caught:
        label_rendering(resume_bp, document)
    assert set(caught.value.kinds) == {"omission", "placeholder", "facts"}


def test_lowercase_mid_sentence_skill_is_accepted(resume_bp: Blueprint) -> None:
    """Regression: a case-sensitive locator rejected these as omissions."""
    lowered = ", ".join(s.lower() if len(s) >= 3 else s for s in resume_bp.surfaces)
    extraction = label_rendering(resume_bp, f"Worked with {lowered}.\n\n{GOOD_RESUME}")
    assert len(extraction.skills) == len(resume_bp.skills)


# --- Free-written experience_years support ----------------------------------


@pytest.mark.parametrize(
    "document",
    [
        "Backend Developer (2021 - 2024). Earlier: Intern (2020 - 2021).",
        "I have 4 years of experience.",
        "Roughly four years of experience in backend work.",
    ],
)
def test_supported_experience_years_is_accepted(document: str) -> None:
    """Verify supported experience years is accepted."""
    from data.gen.fact_checks import experience_years_supported

    assert experience_years_supported(document, 4.0)


@pytest.mark.parametrize(
    "document",
    [
        "Backend Developer (2021 - 2024).",          # ranges sum to 3, not 7
        "Backend Developer (2021 - Present).",       # open-ended
        "Backend Developer. No dates anywhere.",     # no basis at all
    ],
)
def test_unsupported_experience_years_is_rejected(document: str) -> None:
    """Verify unsupported experience years is rejected."""
    from data.gen.fact_checks import experience_years_supported

    assert not experience_years_supported(document, 7.0)


def test_none_is_always_supported() -> None:
    """None is the correct label when the document gives no basis."""
    from data.gen.fact_checks import experience_years_supported

    assert experience_years_supported("No dates at all.", None)


def test_education_years_alone_do_not_support_experience() -> None:
    """Verify education years alone do not support experience."""
    from data.gen.fact_checks import experience_years_supported

    assert not experience_years_supported(
        "B.Tech, Konark Institute of Applied Sciences, 2017 - 2021", 4.0
    )
