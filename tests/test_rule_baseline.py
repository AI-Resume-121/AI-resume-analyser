"""Tests for the taxonomy lookup baseline.

The baseline's job is to be a *fair* comparator, so these tests mostly guard
against accidentally weakening it: it must see every surface the tagger's
labels came from, and it must keep ESCO-backed concepts separable from the seed
tool vocabulary so an ESCO-based figure stays honest.
"""

from __future__ import annotations

import pytest

from app.skills.rule_baseline import MIN_SURFACE_LENGTH, RuleBaseline
from app.skills.taxonomy import ESCO_CSV_PATH

RESUME = (
    "Backend Developer with six years of experience.\n"
    "Built services with Java and Spark. Led Django work.\n"
    "Machine learning with scikit-learn and PostgreSQL.\n"
)


@pytest.fixture(scope="module")
def baseline(taxonomy, alias_map) -> RuleBaseline:
    """Provide baseline for this test."""
    return RuleBaseline(taxonomy, alias_map)


@pytest.fixture(scope="module")
def esco_only(taxonomy, alias_map) -> RuleBaseline:
    """Provide esco only for this test."""
    return RuleBaseline(taxonomy, alias_map, reportable_only=True)


def test_baseline_finds_skills_it_knows(baseline) -> None:
    """Verify baseline finds skills it knows."""
    prediction = baseline.predict(RESUME)
    assert len(prediction) > 0
    found = {surface.lower() for surface in prediction.surfaces}
    assert "java" in found


def test_spans_point_at_real_text(baseline) -> None:
    """Every span must be usable for error analysis, not just a count."""
    prediction = baseline.predict(RESUME)
    for (start, end), surface in zip(prediction.spans, prediction.surfaces):
        assert 0 <= start < end <= len(RESUME)
        assert RESUME[start:end].strip()


def test_predict_ids_deduplicates_repeated_mentions(baseline) -> None:
    """Verify predict ids deduplicates repeated mentions."""
    once = baseline.predict_ids("Java experience.")
    twice = baseline.predict_ids("Java experience. More Java experience.")
    assert once == twice


def test_short_surfaces_are_kept_by_default(baseline) -> None:
    """D25: dropping surfaces under 3 characters cost 20 gold mentions."""
    assert MIN_SURFACE_LENGTH == 1
    assert baseline.min_length == 1
    assert any(len(surface) <= 2 for surface in baseline.surface_table)


# --- D25 regression: the alias table ----------------------------------------


def test_every_alias_the_map_resolves_is_in_the_surface_table(baseline, alias_map) -> None:
    """The baseline must see every alias the scorer credits.

    It used to read display_forms_for(), which silently omitted 35 of 108.
    """
    missing = [a for a in alias_map.matching_forms() if a not in baseline.surface_table]
    assert missing == []
    assert len(alias_map.matching_forms()) == len(alias_map.mapping)


def test_every_surface_maps_to_the_scorers_key(baseline, taxonomy, alias_map) -> None:
    """Agreement by construction: what the baseline emits is what gold uses."""
    from app.skills.surfaces import canonical_key, scoring_table

    table = scoring_table(taxonomy, alias_map)
    disagreements = [
        surface for surface, key in baseline.surface_table.items()
        if canonical_key(surface, alias_map, table) != key
    ]
    assert disagreements == []


def test_display_forms_stay_generation_only(alias_map) -> None:
    """The fix must not leak matching_only spellings into generated documents.

    aliases.yaml records why: when "C plus plus" was generatable, the generator
    demanded it verbatim and renderings were rejected.
    """
    generatable = {f for forms in alias_map.display.values() for f in forms}
    assert "C plus plus" not in generatable
    assert "C plus plus" in alias_map.matching_forms()


# --- D25 regression: short surfaces under the canonical rule -----------------

TWO_LETTER_DOCUMENT = (
    "Built services in JS and shipped ML pipelines. Analysis in R. "
    "The js folder, the ml suffix and a lone r are not skills."
)


def _drop_nested(spans: set[tuple[int, int]]) -> set[tuple[int, int]]:
    """Provide drop nested for this test."""
    return {s for s in spans
            if not any(o != s and o[0] <= s[0] and s[1] <= o[1] for o in spans)}


def test_baseline_and_locator_agree_on_two_letter_skills(taxonomy, alias_map) -> None:
    """Identical spans to find_evidence, including its case-sensitivity."""
    from app.skills.evidence import find_evidence
    from app.skills.surfaces import canonical_key, scoring_table

    table = scoring_table(taxonomy, alias_map)
    keys = {canonical_key(s, alias_map, table) for s in ("JS", "ML", "R")}
    baseline = RuleBaseline(taxonomy, alias_map, allowed_ids=frozenset(keys))
    assert {"JS", "ML", "R"} <= set(baseline.surface_table)

    expected = _drop_nested({
        span for surface in baseline.surface_table
        for span in find_evidence(TWO_LETTER_DOCUMENT, surface)
    })
    found = set(baseline.predict(TWO_LETTER_DOCUMENT).spans)
    assert found == expected

    matched = {TWO_LETTER_DOCUMENT[s:e] for s, e in found}
    assert {"JS", "ML", "R"} <= matched
    assert not {"js", "ml", "r"} & matched, "short surfaces are case-sensitive"


def test_reportable_only_excludes_the_seed_vocabulary(baseline, esco_only) -> None:
    """ESCO lacks concrete tool names, so the ESCO-only baseline must be smaller."""
    assert esco_only.concepts < baseline.concepts
    assert esco_only.surfaces <= baseline.surfaces


def test_reportable_only_yields_only_esco_ids(esco_only) -> None:
    """An ESCO-based figure must contain nothing from the seed vocabulary."""
    for identifier in esco_only.predict_ids(RESUME):
        assert not identifier.startswith("seed:"), identifier


def test_combined_baseline_recovers_tool_names(baseline, esco_only) -> None:
    """The reason the taxonomies are unioned at all.

    ESCO has no label for Django or scikit-learn; the seed vocabulary does.
    """
    text = "Led Django work with scikit-learn and Kubernetes."
    assert len(baseline.predict_ids(text)) > len(esco_only.predict_ids(text))


def test_empty_document_predicts_nothing(baseline) -> None:
    """Verify empty document predicts nothing."""
    assert baseline.predict_ids("") == set()


def test_document_with_no_known_skill_predicts_nothing(baseline) -> None:
    """Verify document with no known skill predicts nothing."""
    assert baseline.predict_ids("Zzzqqx wmbbl vvtth.") == set()


def test_baseline_is_deterministic(baseline) -> None:
    """Verify baseline is deterministic."""
    assert baseline.predict_ids(RESUME) == baseline.predict_ids(RESUME)


@pytest.mark.needs_esco
@pytest.mark.skipif(not ESCO_CSV_PATH.is_file(), reason="full ESCO vocabulary not installed")
def test_baseline_sees_a_large_surface_vocabulary(baseline) -> None:
    """A comparison against a crippled baseline would prove nothing."""
    assert baseline.surfaces > 50_000
