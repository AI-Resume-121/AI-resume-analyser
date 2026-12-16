"""Hybrid scoring: coverage, section chunks, semantic similarity, combination."""

from __future__ import annotations

import re

import pytest

from app.core.settings import AppSettings
from app.scoring import chunk_document, combine, coverage, semantic_similarity


class WordTokenizer:
    """Whitespace 'word-pieces' with offsets, standing in for MiniLM's."""

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=True):
        """Provide call for this test."""
        return {"offset_mapping": [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]}


class KeywordEmbedder:
    """Two-dimensional vectors: does the chunk mention 'python', or not."""

    tokenizer = WordTokenizer()

    def encode(self, texts):
        """Provide encode for this test."""
        return [[1.0, 0.0] if "python" in t.lower() else [0.0, 1.0] for t in texts]


def test_coverage_is_weighted() -> None:
    """Verify coverage is weighted."""
    weights = {"python": 1.0, "sql": 1.0, "docker": 0.5}
    assert coverage(weights, {"python", "docker"}) == pytest.approx(1.5 / 2.5)
    assert coverage({}, {"python"}) is None


def test_combine_uses_alpha_and_beta() -> None:
    """Verify combine uses alpha and beta."""
    s = combine(0.5, 1.0, 0.7, 0.3)
    assert s.value == pytest.approx(0.65) and not s.warnings


def test_combine_falls_back_with_a_warning() -> None:
    """Verify combine falls back with a warning."""
    assert combine(0.5, None, 0.7, 0.3).value == 0.5
    assert combine(0.5, None, 0.7, 0.3).warnings
    assert combine(None, 0.8, 0.7, 0.3).value == 0.8
    assert combine(None, None, 0.7, 0.3).value is None


def test_defaults_are_the_recorded_design_choices() -> None:
    """Verify defaults are the recorded design choices."""
    settings = AppSettings()
    assert (settings.score_alpha, settings.score_beta) == (0.7, 0.3)
    assert (settings.chunk_tokens, settings.chunk_overlap) == (200, 40)


def test_chunks_respect_the_token_limit_and_overlap() -> None:
    """Verify chunks respect the token limit and overlap."""
    text = "Experience\n" + " ".join(f"w{i}" for i in range(450))
    chunks = chunk_document(text, WordTokenizer(), max_tokens=200, overlap=40)
    sizes = [len(c.split()) for c in chunks]
    assert max(sizes) <= 200
    assert chunks[0].split()[-40:] == chunks[1].split()[:40]


def test_chunks_never_cross_a_section_boundary() -> None:
    """Verify chunks never cross a section boundary."""
    text = "Skills\nPython SQL\nEducation\nBSc Physics"
    chunks = chunk_document(text, WordTokenizer(), max_tokens=200, overlap=40)
    assert not any("Python" in c and "Physics" in c for c in chunks)


def test_overlap_must_be_smaller_than_the_window() -> None:
    """Verify overlap must be smaller than the window."""
    with pytest.raises(ValueError):
        chunk_document("Skills\nPython", WordTokenizer(), max_tokens=10, overlap=10)


def test_semantic_is_mean_of_best_matches_in_unit_range() -> None:
    """Verify semantic is mean of best matches in unit range."""
    resume = "Skills\nPython and SQL"
    jd_match = "Requirements\nPython"
    jd_mixed = "Requirements\nPython\n\nResponsibilities\nmanage budgets"
    assert semantic_similarity(resume, jd_match, KeywordEmbedder(), 200, 40) == pytest.approx(1.0)
    mixed = semantic_similarity(resume, jd_mixed, KeywordEmbedder(), 200, 40)
    assert mixed == pytest.approx(0.5)
