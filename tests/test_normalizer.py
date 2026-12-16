"""Tests for text normalisation."""

from __future__ import annotations

import pytest

from app.parsing.normalizer import collapse_for_matching, normalize_text


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("• Deployed services", "Deployed services"),
        ("▪ Item", "Item"),
        ("  *  Starred", "Starred"),
        ("- Dashed", "Dashed"),
        ("— Em-dashed", "Em-dashed"),
    ],
)
def test_bullet_markers_are_stripped(raw: str, expected: str) -> None:
    """Verify bullet markers are stripped."""
    assert normalize_text(raw) == expected


@pytest.mark.parametrize("raw", ["-5% regression", "-2024 cohort", "*args handling"])
def test_ambiguous_markers_without_a_space_are_content(raw: str) -> None:
    # A leading '-' or '*' is only a bullet when a space follows it; otherwise it
    # is part of the text and stripping it would corrupt the content.
    """Verify ambiguous markers without a space are content."""
    assert normalize_text(raw) == raw


def test_ligatures_are_expanded() -> None:
    # U+FB03 'ffi'. Without NFKC, "efficient" would not match the taxonomy.
    """Verify ligatures are expanded."""
    assert normalize_text("eﬃcient") == "efficient"


@pytest.mark.parametrize("dash", ["–", "—", "−", "‒"])
def test_dash_variants_become_hyphens(dash: str) -> None:
    """Verify dash variants become hyphens."""
    assert normalize_text(f"K8s{dash}based") == "K8s-based"


def test_line_broken_word_is_rejoined() -> None:
    """Verify line broken word is rejoined."""
    assert normalize_text("Computer Scie-\nnce") == "Computer Science"


def test_real_compound_across_lines_is_preserved() -> None:
    # Uppercase after the break means it is not hyphenation, so the hyphen stays.
    """Verify real compound across lines is preserved."""
    assert normalize_text("Java-\nScript") == "Java-\nScript"


def test_soft_hyphen_is_removed() -> None:
    """Verify soft hyphen is removed."""
    assert normalize_text("Py­thon") == "Python"


def test_line_structure_survives() -> None:
    # The segmenter finds headings by line, so newlines must not be collapsed.
    """Verify line structure survives."""
    assert normalize_text("SKILLS\nPython\n\nEXPERIENCE") == "SKILLS\nPython\n\nEXPERIENCE"


def test_blank_line_runs_collapse_to_one() -> None:
    """Verify blank line runs collapse to one."""
    assert normalize_text("A\n\n\n\n\nB") == "A\n\nB"


def test_form_feed_becomes_a_blank_line() -> None:
    # pdf_extractor joins pages with \f; it must not survive as content.
    """Verify form feed becomes a blank line."""
    assert "\f" not in normalize_text("page one\fpage two")


def test_horizontal_whitespace_runs_collapse() -> None:
    """Verify horizontal whitespace runs collapse."""
    assert normalize_text("Python     Docker") == "Python Docker"


def test_normalisation_is_idempotent(messy_resume_text: str) -> None:
    # The data generator relies on this: it emits already-normalised text so
    # recorded offsets stay valid.
    """Verify normalisation is idempotent."""
    once = normalize_text(messy_resume_text)
    assert normalize_text(once) == once


def test_collapse_for_matching_lowercases_and_squashes() -> None:
    """Verify collapse for matching lowercases and squashes."""
    assert collapse_for_matching("  Node.JS \n  Developer ") == "node.js developer"


def test_empty_input_is_handled() -> None:
    """Verify empty input is handled."""
    assert normalize_text("") == ""
    assert normalize_text("   \n\n  ") == ""
