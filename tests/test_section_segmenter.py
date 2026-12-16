"""Tests for section segmentation."""

from __future__ import annotations

import pytest

from app.parsing.normalizer import normalize_text
from app.parsing.section_segmenter import (
    SectionKind,
    section_for_offset,
    segment_sections,
)


def _kinds(text: str) -> list[SectionKind]:
    """Provide kinds for this test."""
    return [section.kind for section in segment_sections(normalize_text(text))]


def test_resume_sections_are_found_in_order(messy_resume_text: str) -> None:
    """Verify resume sections are found in order."""
    kinds = _kinds(messy_resume_text)
    assert kinds == [
        SectionKind.HEADER,
        SectionKind.SUMMARY,
        SectionKind.SKILLS,
        SectionKind.EXPERIENCE,
        SectionKind.PROJECTS,
        SectionKind.EDUCATION,
    ]


def test_jd_requirements_section_is_labelled(sample_jd_text: str) -> None:
    """Verify jd requirements section is labelled."""
    assert SectionKind.REQUIREMENTS in _kinds(sample_jd_text)
    assert SectionKind.RESPONSIBILITIES in _kinds(sample_jd_text)


def test_text_before_first_heading_becomes_header(messy_resume_text: str) -> None:
    """Verify text before first heading becomes header."""
    sections = segment_sections(normalize_text(messy_resume_text))
    header = sections[0]
    assert header.kind is SectionKind.HEADER
    # The contact block is what the PII scrubber and fairness tests care about.
    assert "priya.nair@example.com" in header.text


@pytest.mark.parametrize(
    ("heading", "expected"),
    [
        ("TECHNICAL SKILLS", SectionKind.SKILLS),
        ("Technical Skills", SectionKind.SKILLS),
        ("technical skills", SectionKind.SKILLS),
        ("Skills:", SectionKind.SKILLS),
        ("Core Competencies", SectionKind.SKILLS),
        ("WORK EXPERIENCE", SectionKind.EXPERIENCE),
        ("Employment History", SectionKind.EXPERIENCE),
        ("2. Education", SectionKind.EDUCATION),
        ("Academic Qualifications", SectionKind.EDUCATION),
        ("PROJECTS -----", SectionKind.PROJECTS),
    ],
)
def test_heading_spellings_and_decorations(heading: str, expected: SectionKind) -> None:
    """Verify heading spellings and decorations."""
    sections = segment_sections(f"{heading}\nsome content here")
    assert sections[0].kind is expected


def test_longer_heading_wins_over_shorter() -> None:
    # "work experience" must beat the bare "experience" pattern.
    """Verify longer heading wins over shorter."""
    sections = segment_sections("WORK EXPERIENCE\ncontent")
    assert sections[0].title == "WORK EXPERIENCE"
    assert sections[0].kind is SectionKind.EXPERIENCE


def test_prose_mentioning_a_heading_word_is_not_a_heading() -> None:
    # This is the discriminator that makes a keyword-only approach wrong.
    """Verify prose mentioning a heading word is not a heading."""
    prose = "My skills include Python and I have experience with Docker."
    sections = segment_sections(prose)
    assert len(sections) == 1
    assert sections[0].kind is SectionKind.OTHER


def test_long_line_starting_with_heading_word_is_not_a_heading() -> None:
    """Verify long line starting with heading word is not a heading."""
    long_line = "Skills that I developed across four years of professional work"
    sections = segment_sections(f"{long_line}\ncontent")
    assert sections[0].kind is SectionKind.OTHER


def test_document_with_no_headings_yields_one_other_section() -> None:
    """Verify document with no headings yields one other section."""
    sections = segment_sections("just some text\nwith two lines")
    assert len(sections) == 1
    assert sections[0].kind is SectionKind.OTHER
    assert sections[0].start == 0


def test_empty_document_yields_no_sections() -> None:
    """Verify empty document yields no sections."""
    assert segment_sections("") == []
    assert segment_sections("   \n  ") == []


def test_section_offsets_slice_the_original_text(messy_resume_text: str) -> None:
    """Verify section offsets slice the original text."""
    text = normalize_text(messy_resume_text)
    for section in segment_sections(text):
        assert text[section.start : section.end] == section.text


def test_sections_do_not_overlap(messy_resume_text: str) -> None:
    """Verify sections do not overlap."""
    sections = segment_sections(normalize_text(messy_resume_text))
    for earlier, later in zip(sections, sections[1:]):
        assert earlier.end <= later.start


def test_section_for_offset_locates_a_skill(messy_resume_text: str) -> None:
    """Verify section for offset locates a skill."""
    text = normalize_text(messy_resume_text)
    sections = segment_sections(text)
    # "Tableau" appears only in the skills list.
    assert section_for_offset(sections, text.index("Tableau")) is SectionKind.SKILLS


def test_section_for_offset_outside_any_section_is_other() -> None:
    """Verify section for offset outside any section is other."""
    sections = segment_sections("SKILLS\nPython")
    assert section_for_offset(sections, 9999) is SectionKind.OTHER
