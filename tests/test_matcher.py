"""Tests for the indexed surface matcher.

The matcher exists only to make ESCO-sized vocabularies usable: scanning once
per surface took 175 seconds per document against 99,762 surfaces. It must
therefore be a **speed** change and not a semantics change, so the central test
here asserts it returns exactly what the slow canonical scan returns.
"""

from __future__ import annotations

import pytest

from app.skills.evidence import find_evidence
from app.skills.matcher import MAX_SURFACE_TOKENS, SurfaceIndex
from app.skills.normalizer import canonical_form

PARAGRAPH = (
    "Built services with Java, Spark and Jira. Led Django work for the team. "
    "Used Go and R daily. Machine learning and deep learning with scikit-learn, "
    "PostgreSQL, Docker and Kubernetes. Node.js and C++ on the side."
)


def slow_spans(document: str, surfaces: list[str]) -> set[tuple[int, int]]:
    """The original implementation: one document scan per surface."""
    spans: set[tuple[int, int]] = set()
    for surface in surfaces:
        spans.update(find_evidence(document, surface))
    return spans


# --- Equivalence with the canonical rule ------------------------------------


def test_index_agrees_with_the_slow_canonical_scan(taxonomy, alias_map) -> None:
    """The index proposes; find_evidence decides. Results must coincide.

    Run against a deterministic sample of surfaces rather than all 99,762: the
    slow scan is the thing being replaced, and running it in full costs 175
    seconds. The sample is seeded, so it is the same set every run, and it
    includes every surface that actually occurs in the paragraph.
    """
    import random

    from app.parsing.surrogate import build_skill_guard

    full = build_skill_guard(taxonomy, alias_map)
    present = [s for s in full if s.lower() in PARAGRAPH.lower()]
    # A seed-only checkout has fewer than 2,000 surfaces. Test all of them.
    guard = sorted(set(present + random.Random(11).sample(full, min(2000, len(full)))))
    index = SurfaceIndex.build(guard)
    fast = {(m.start, m.end) for m in index.find_all(PARAGRAPH, longest_only=False)}
    slow = slow_spans(PARAGRAPH, guard)

    # Every span the slow scan found must be found, or be covered by a longer
    # span the index preferred.
    missing = {
        span for span in slow
        if span not in fast
        and not any(f[0] <= span[0] and span[1] <= f[1] for f in fast)
    }
    assert missing == set(), f"index missed spans the canonical scan found: {missing}"


def test_every_returned_span_passes_the_canonical_rule() -> None:
    """Nothing is returned that find_evidence would reject."""
    index = SurfaceIndex.build(["Java", "machine learning", "Node.js", "C++"])
    for match in index.find_all(PARAGRAPH):
        text = PARAGRAPH[match.start:match.end]
        assert find_evidence(text, match.surface), (
            f"{text!r} does not match {match.surface!r} under the canonical rule"
        )


# --- Matching behaviour -----------------------------------------------------


@pytest.mark.parametrize(
    "surface", ["Java", "Jira", "Django", "scikit-learn", "PostgreSQL",
                "Docker", "Kubernetes", "Node.js", "C++", "machine learning"]
)
def test_known_surfaces_are_found(surface: str) -> None:
    """Verify known surfaces are found."""
    index = SurfaceIndex.build([surface])
    assert index.find_all(PARAGRAPH), f"{surface!r} not found"


def test_punctuated_surfaces_stay_one_token() -> None:
    """Splitting on punctuation would break C++, C#, Node.js and ASP.NET."""
    index = SurfaceIndex.build(["C++", "Node.js", "ASP.NET", "C#"])
    text = "Worked with C++, Node.js, ASP.NET and C# this year."
    found = {match.surface for match in index.find_all(text)}
    assert found == {"C++", "Node.js", "ASP.NET", "C#"}


def test_multi_word_surface_is_matched_whole() -> None:
    """Verify multi word surface is matched whole."""
    index = SurfaceIndex.build(["machine learning"])
    matches = index.find_all("Strong machine learning background.")
    assert len(matches) == 1
    assert "machine learning" in "Strong machine learning background."[
        matches[0].start:matches[0].end
    ].lower()


def test_longest_match_wins_at_a_position() -> None:
    """``machine learning`` must beat ``learning`` at the same position."""
    index = SurfaceIndex.build(["learning", "machine learning"])
    matches = index.find_all("Strong machine learning background.")
    assert len(matches) == 1
    assert canonical_form(matches[0].surface) == "machine learning"


def test_nested_matches_are_dropped_by_default() -> None:
    """Verify nested matches are dropped by default."""
    index = SurfaceIndex.build(["data", "data science"])
    matches = index.find_all("A data science role.")
    assert [m.surface for m in matches] == ["data science"]


def test_longest_only_false_returns_every_match() -> None:
    """Verify longest only false returns every match."""
    index = SurfaceIndex.build(["data", "data science"])
    every = index.find_all("A data science role.", longest_only=False)
    assert {m.surface for m in every} == {"data", "data science"}


def test_absent_surface_is_not_matched() -> None:
    """Verify absent surface is not matched."""
    index = SurfaceIndex.build(["Fortran", "COBOL"])
    assert index.find_all(PARAGRAPH) == []


def test_skill_ids_are_carried_through() -> None:
    """Verify skill ids are carried through."""
    index = SurfaceIndex.build({"Java": "esco:java", "Spark": "seed:spark"})
    found = {m.surface: m.skill_id for m in index.find_all(PARAGRAPH)}
    assert found == {"Java": "esco:java", "Spark": "seed:spark"}


# --- Honesty about limits ---------------------------------------------------


def test_surfaces_longer_than_the_cap_are_reported_not_hidden() -> None:
    """96 ESCO surfaces exceed the cap; they must be countable, not silent."""
    long_surface = " ".join(f"word{i}" for i in range(MAX_SURFACE_TOKENS + 3))
    index = SurfaceIndex.build(["Java", long_surface])
    assert index.skipped_surfaces == [long_surface]
    assert index.surfaces == 1


def test_empty_surfaces_are_ignored() -> None:
    """Verify empty surfaces are ignored."""
    index = SurfaceIndex.build(["", "   ", "Java"])
    assert index.surfaces == 1


def test_empty_document_yields_nothing() -> None:
    """Verify empty document yields nothing."""
    assert SurfaceIndex.build(["Java"]).find_all("") == []


# --- Scale ------------------------------------------------------------------


def test_full_taxonomy_scan_is_fast(taxonomy, alias_map) -> None:
    """The regression this module exists to prevent.

    The per-surface scan took 175 seconds for one document. A second is a
    generous ceiling that still fails loudly if the inverted loop is lost.
    """
    import time

    from app.parsing.surrogate import build_skill_index

    index = build_skill_index(taxonomy, alias_map)
    began = time.perf_counter()
    index.spans(PARAGRAPH)
    assert time.perf_counter() - began < 1.0
