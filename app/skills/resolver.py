"""Maps a skill surface form onto a canonical taxonomy ID.

Resolution order, most to least specific:

1. Exact canonical-form match against a taxonomy label (preferred or alt).
2. Alias-map resolution, then another canonical-form match.
3. Unresolved - returns None.

Step 3 returning None rather than guessing is deliberate. An unresolved skill is
reported as such, and the share of unresolved mentions is itself a diagnostic:
it tells you whether the taxonomy or the alias map is the thing limiting recall.
"""

from __future__ import annotations

from dataclasses import dataclass

from app.skills.normalizer import AliasMap, canonical_form
from app.skills.schema import Taxonomy


@dataclass(frozen=True, slots=True)
class ConceptIndex:
    """Canonical-form lookup over a taxonomy, with alias fallback."""

    by_canonical_label: dict[str, str]
    alias_map: AliasMap

    def resolve(self, surface: str) -> str | None:
        """Return the taxonomy ID for ``surface``, or None if unresolved."""
        key = canonical_form(surface)
        # Direct taxonomy labels take precedence over alias resolution.
        if key in self.by_canonical_label:
            return self.by_canonical_label[key]

        aliased = self.alias_map.resolve(surface)
        if aliased != key and aliased in self.by_canonical_label:
            return self.by_canonical_label[aliased]
        return None

    def __len__(self) -> int:
        """Return the number of indexed canonical labels."""
        return len(self.by_canonical_label)


def build_concept_index(taxonomy: Taxonomy, alias_map: AliasMap) -> ConceptIndex:
    """Build a :class:`ConceptIndex` from a taxonomy and alias map.

    When two concepts share a canonical label, the first in taxonomy order wins
    and the collision is left silent - ESCO contains genuine near-duplicates,
    and the alternative (raising) would make the taxonomy unloadable.
    """
    by_label: dict[str, str] = {}
    for skill in taxonomy.skills:
        for label in skill.all_labels:
            by_label.setdefault(canonical_form(label), skill.skill_id)
    return ConceptIndex(by_canonical_label=by_label, alias_map=alias_map)
