"""Taxonomy types."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum


class TaxonomySource(StrEnum):
    """Where a loaded taxonomy came from.

    Tracked because it governs what may be *claimed*: numbers produced against
    the development seed must never be reported as ESCO-based results.
    """

    ESCO = "esco"
    DEV_SEED = "dev_seed"


@dataclass(frozen=True, slots=True)
class Skill:
    """One canonical skill concept.

    Attributes:
        skill_id: Stable identifier. The ESCO concept URI when available,
            otherwise a ``seed:`` slug.
        preferred_label: Canonical human-readable name.
        alt_labels: Synonyms from the taxonomy itself (not the hand-written
            alias map, which is applied separately).
        source: Which taxonomy this came from.
    """

    skill_id: str
    preferred_label: str
    alt_labels: tuple[str, ...] = ()
    source: TaxonomySource = TaxonomySource.DEV_SEED

    @property
    def all_labels(self) -> tuple[str, ...]:
        """Preferred label followed by alternatives, deduplicated in order."""
        seen: dict[str, None] = {}
        for label in (self.preferred_label, *self.alt_labels):
            cleaned = label.strip()
            if cleaned:
                seen.setdefault(cleaned, None)
        return tuple(seen)


@dataclass(frozen=True, slots=True)
class Taxonomy:
    """An immutable set of skills with lookup by ID.

    Attributes:
        skills: All concepts, in load order.
        source: Provenance of the whole collection.
        meta: Load diagnostics - row counts, skipped rows, file path.
    """

    skills: tuple[Skill, ...]
    source: TaxonomySource
    meta: dict[str, object] = field(default_factory=dict)
    #: Derived lookup index. Declared as a field so it exists in __slots__;
    #: populated in __post_init__ because it is derived from `skills`.
    _by_id: dict[str, Skill] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        # Bypass frozen= to fill the derived index.
        object.__setattr__(self, "_by_id", {s.skill_id: s for s in self.skills})

    def __len__(self) -> int:
        return len(self.skills)

    def get(self, skill_id: str) -> Skill | None:
        """Return the skill with ``skill_id``, or None."""
        return self._by_id.get(skill_id)

    @property
    def is_reportable(self) -> bool:
        """True when results from this taxonomy may be published as ESCO-based.

        The development seed exists so the pipeline runs before ESCO is
        downloaded; it is far too small to produce meaningful recall figures.
        """
        return self.source is TaxonomySource.ESCO
