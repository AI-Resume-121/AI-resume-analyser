"""Regression tests for the unlabelled-mention finder fixes (D25 addendum).

1. Its vocabulary must hold every alias the alias map resolves; it used to read
   the generation-only ``display_forms_for()`` and miss ``matching_only`` ones.
2. Gold must be re-resolved from each skill's ``name`` (D5). The stored
   ``canonical_id`` is stale for any concept ESCO took over, so trusting it
   both suppressed real omissions and re-reported skills gold already has.
"""

from __future__ import annotations

import pytest

from app.skills.unlabelled import MIN_VOCAB_CHARS, build_vocabulary, find_unlabelled


@pytest.fixture(scope="module")
def vocabulary(taxonomy, alias_map):
    """Provide vocabulary for this test."""
    return build_vocabulary(taxonomy, alias_map)


def gold(name: str, canonical_id: str | None, document: str) -> dict:
    """Provide gold for this test."""
    start = document.index(name)
    return {"name": name, "canonical_id": canonical_id,
            "evidence_span": {"start": start, "end": start + len(name), "text": name}}


def test_every_alias_long_enough_is_searched(vocabulary, alias_map) -> None:
    """Verify every alias long enough is searched."""
    surfaces = {surface for surface, _, _ in vocabulary}
    missing = [a for a in alias_map.matching_forms()
               if len(a.strip()) >= MIN_VOCAB_CHARS and a not in surfaces]
    assert missing == []


def test_matching_only_alias_is_flagged_when_gold_omits_it(vocabulary) -> None:
    """Verify matching only alias is flagged when gold omits it."""
    document = "Built payment services in CSharp for six years."
    found = {e.surface for e in find_unlabelled(document, [], vocabulary)}
    assert "CSharp" in found


def test_vocabulary_keys_agree_with_the_scorer(vocabulary, taxonomy, alias_map) -> None:
    """Verify vocabulary keys agree with the scorer."""
    from app.skills.unlabelled import gold_resolver

    resolve = gold_resolver(taxonomy, alias_map)
    assert all(resolve(surface) == key for surface, key, _ in vocabulary)


def test_stale_stored_id_does_not_resurface_a_gold_skill(vocabulary) -> None:
    """Gold names Kubernetes under a stale id; it must not be reported missing."""
    document = "Ran Kubernetes clusters in production."
    stale = [gold("Kubernetes", "seed:no-longer-exists", document)]
    found = {e.surface.lower() for e in find_unlabelled(document, stale, vocabulary)}
    assert "kubernetes" not in found


def test_wrong_stored_id_does_not_hide_a_real_omission(vocabulary, taxonomy, alias_map) -> None:
    """A stored id pointing at another concept must not suppress that concept."""
    from app.skills.unlabelled import gold_resolver

    document = "Ran Kubernetes clusters and wrote Python tooling."
    python_key = gold_resolver(taxonomy, alias_map)("Python")
    mislabelled = [gold("Kubernetes", python_key, document)]
    found = {e.surface.lower() for e in find_unlabelled(document, mislabelled, vocabulary)}
    assert "python" in found


def test_resolver_can_be_injected(vocabulary) -> None:
    """Callers that already hold a resolver need not load the taxonomy again."""
    document = "Ran Kubernetes clusters in production."
    entry = [gold("Kubernetes", None, document)]
    seen = []

    def resolve(name: str) -> str:
        """Provide resolve for this test."""
        seen.append(name)
        return "never-matches"

    find_unlabelled(document, entry, vocabulary, resolve=resolve)
    assert seen == ["Kubernetes"]
