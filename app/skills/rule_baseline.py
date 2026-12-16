"""Taxonomy lookup baseline: the non-learned system the tagger is measured against.

This is the honest comparator. It does exactly one thing - find every span in
the document that matches a known skill surface - using the same canonical
matching rule as the dataset locator and the hallucination metric. No model, no
training, no thresholds to tune.

It is deliberately not weak. With ESCO plus the seed tool vocabulary it has
99,000+ surfaces to match, and resumes list skills explicitly, so a lookup
baseline is genuinely hard to beat on precision. If the tagger does not clear
it, the tagger is not earning its keep, and that comparison is only meaningful
if the baseline is given every surface the tagger's training labels came from.

Its vocabulary is :func:`app.skills.surfaces.matching_surfaces`: every label
and **every** alias the alias map resolves, each mapped to exactly the key the
scorer would give it. Two documented-behaviour bugs were fixed there (D25):

* it used to read aliases from ``display_forms_for``, a generation-only view
  that omits ``matching_only`` aliases and anything keyed off a non-preferred
  label - 35 of 108 aliases were invisible;
* it used to drop surfaces under 3 characters, although the canonical locator
  matches short surfaces case-sensitively precisely so that ``Go``, ``ML`` and
  ``R`` can be matched safely. ``min_length`` now defaults to 1.

``reportable_only`` still restricts output to ESCO-backed concepts, so an
ESCO-based figure contains nothing from the seed vocabulary.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

from app.skills.matcher import SurfaceIndex
from app.skills.normalizer import AliasMap, canonical_form
from app.skills.schema import Taxonomy
from app.skills.surfaces import matching_surfaces

#: Shortest surface matched. 1, because the canonical locator already matches
#: short surfaces case-sensitively: "Go" matches the language, not "go to".
#: The former value of 3 dropped 20 gold mentions on validation, and the
#: docstring's claim that aliases recovered them was false (D25).
MIN_SURFACE_LENGTH: Final[int] = 1


@dataclass(slots=True)
class BaselinePrediction:
    """What the baseline found in one document.

    Attributes:
        skill_ids: Canonical ids, deduplicated.
        spans: Character ranges, one per surface occurrence.
        surfaces: The matched surface text per span, for error analysis.
    """

    skill_ids: frozenset[str]
    spans: tuple[tuple[int, int], ...]
    surfaces: tuple[str, ...]

    def __len__(self) -> int:
        """Return the number of matched skill IDs."""
        return len(self.skill_ids)


class RuleBaseline:
    """Matches known skill surfaces in a document."""

    def __init__(
        self,
        taxonomy: Taxonomy,
        alias_map: AliasMap,
        *,
        reportable_only: bool = False,
        min_length: int = MIN_SURFACE_LENGTH,
        allowed_ids: frozenset[str] | None = None,
    ) -> None:
        """Build the baseline's surface index.

        Args:
            taxonomy: Source of concepts and their labels.
            alias_map: Hand-written alias surfaces.
            reportable_only: Keep only ESCO-backed concepts.
            min_length: Shortest surface to match.
            allowed_ids: When given, restrict the vocabulary to these canonical
                ids. Used for the **oracle-vocabulary** variant, which is told
                in advance exactly which concepts the gold set contains. That
                is not a system anyone could deploy - it has seen the answer
                key's vocabulary - so its figure is a diagnostic ceiling for
                how much of the plain baseline's error is vocabulary noise
                rather than a missed mention, never a comparator.
        """
        self.reportable_only = reportable_only
        self.min_length = min_length
        self.allowed_ids = allowed_ids
        # Restrict the matcher vocabulary before indexing its surface forms.
        self.surface_table = matching_surfaces(
            taxonomy, alias_map, reportable_only=reportable_only,
            allowed_ids=allowed_ids, min_length=min_length,
        )
        self._index = SurfaceIndex.build(self.surface_table)
        self.concepts = len(set(self.surface_table.values()))

    @property
    def surfaces(self) -> int:
        """Distinct normalised surfaces the baseline can match."""
        return self._index.surfaces

    def predict(self, document: str) -> BaselinePrediction:
        """Every known skill the document mentions."""
        matches = self._index.find_all(document)
        identifiers = {
            match.skill_id or canonical_form(match.surface) for match in matches
        }
        return BaselinePrediction(
            skill_ids=frozenset(identifiers),
            spans=tuple((match.start, match.end) for match in matches),
            surfaces=tuple(match.surface for match in matches),
        )

    def predict_ids(self, document: str) -> set[str]:
        """Canonical ids only, for set-level scoring."""
        return set(self.predict(document).skill_ids)
