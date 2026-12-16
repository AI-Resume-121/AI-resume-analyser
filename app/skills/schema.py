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
    #: ESCO plus the seed tool vocabulary. ESCO is competence-oriented and
    #: lacks most concrete tool names - it has no label for Jira, Django,
    #: Docker, Kubernetes or scikit-learn - so loading it alone *reduced* skill
    #: coverage from 12 matches to 7 on a test paragraph. Reportability is
    #: tracked per concept instead, on Skill.is_reportable.
    COMBINED = "esco+seed"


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
    def is_reportable(self) -> bool:
        """True when this concept is ESCO-backed.

        Only ESCO-backed concepts may appear in a figure described as
        ESCO-based. Seed concepts exist so concrete tool names are still
        matched, and they are excluded from reportable counts.
        """
        return self.source is TaxonomySource.ESCO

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
        """Build the skill ID lookup index after initialization."""
        object.__setattr__(self, "_by_id", {s.skill_id: s for s in self.skills})

    def __len__(self) -> int:
        """Return the number of skills in the taxonomy."""
        return len(self.skills)

    def get(self, skill_id: str) -> Skill | None:
        """Return the skill with ``skill_id``, or None."""
        return self._by_id.get(skill_id)

    @property
    def is_reportable(self) -> bool:
        """True when this taxonomy contains ESCO-backed concepts.

        The development seed exists so the pipeline runs before ESCO is
        downloaded; it is far too small to produce meaningful recall figures.
        For a combined taxonomy this being True does **not** mean every concept
        is reportable - check :attr:`Skill.is_reportable` per concept, or use
        :attr:`reportable_skills`.
        """
        return self.source in (TaxonomySource.ESCO, TaxonomySource.COMBINED)

    @property
    def reportable_skills(self) -> tuple[Skill, ...]:
        """Only the ESCO-backed concepts."""
        return tuple(skill for skill in self.skills if skill.is_reportable)

    @property
    def unreportable_skills(self) -> tuple[Skill, ...]:
        """Concepts that are not ESCO-backed, so may not be reported as ESCO."""
        return tuple(skill for skill in self.skills if not skill.is_reportable)
