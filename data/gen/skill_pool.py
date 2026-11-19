"""The skill surface forms available to the templated generator.

Surface forms come from two places: taxonomy preferred labels, and the alias map
(so generated resumes say ``k8s`` and ``sklearn`` as often as real ones do).

The pool is partitioned into train and held-out halves by a *stable hash* of the
canonical ID rather than by shuffling. That means the partition does not move
when the taxonomy grows, so regenerating after adding skills cannot quietly
leak a previously held-out skill into training.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from dataclasses import dataclass
from typing import Final

from app.skills.normalizer import AliasMap, canonical_form
from app.skills.schema import Taxonomy

#: Fraction of concepts reserved for held-out examples.
HELDOUT_FRACTION: Final[float] = 0.15

#: Stable partition salt. Changing it reshuffles the split - don't.
_PARTITION_SALT: Final[bytes] = b"resume-analyzer/skill-pool/v1"


@dataclass(frozen=True, slots=True)
class SkillSurface:
    """One way of writing one skill."""

    surface: str
    canonical_id: str
    preferred_label: str
    is_alias: bool


def _is_heldout(canonical_id: str) -> bool:
    """Deterministically assign a concept to the held-out pool."""
    digest = hashlib.sha256(_PARTITION_SALT + canonical_id.encode("utf-8")).digest()
    # First two bytes as a uniform value in [0, 1).
    value = int.from_bytes(digest[:2], "big") / 65536.0
    return value < HELDOUT_FRACTION


@dataclass(frozen=True, slots=True)
class SkillPool:
    """Train and held-out skill surface forms, grouped by concept."""

    train: tuple[SkillSurface, ...]
    heldout: tuple[SkillSurface, ...]

    @property
    def train_canonical_ids(self) -> frozenset[str]:
        """Concept IDs reachable from the training pool."""
        return frozenset(surface.canonical_id for surface in self.train)

    @property
    def train_surface_forms(self) -> frozenset[str]:
        """Canonicalised surface forms seen during training.

        Used to compute ``tags.unseen_skill_count`` so error analysis can
        separate "the model has never seen this string" from "the model failed
        on a string it was trained on".
        """
        return frozenset(canonical_form(s.surface) for s in self.train)

    def by_concept(self, *, heldout: bool) -> dict[str, list[SkillSurface]]:
        """Group one pool's surface forms by canonical ID."""
        grouped: dict[str, list[SkillSurface]] = defaultdict(list)
        for surface in self.heldout if heldout else self.train:
            grouped[surface.canonical_id].append(surface)
        return dict(grouped)

    def mixed_by_concept(self, *, heldout_ratio: float) -> dict[str, list[SkillSurface]]:
        """Group train concepts plus a proportional slice of held-out concepts.

        Held-out *examples* should mostly use skills the model has seen, so that
        the held-out subset measures generalisation to unseen *templates and
        phrasing* rather than collapsing into a pure unseen-vocabulary test.
        Drawing every skill from the held-out pool would conflate two different
        failure modes and make the subset comparison uninterpretable.

        Args:
            heldout_ratio: Target share of concepts drawn from the held-out pool.
        """
        train_grouped = self.by_concept(heldout=False)
        heldout_grouped = self.by_concept(heldout=True)

        keep = max(1, int(len(train_grouped) * heldout_ratio / max(1 - heldout_ratio, 1e-9)))
        # Sorted for determinism; the hash partition already randomised order.
        selected = sorted(heldout_grouped)[:keep]
        return train_grouped | {concept: heldout_grouped[concept] for concept in selected}


def build_skill_pool(taxonomy: Taxonomy, alias_map: AliasMap) -> SkillPool:
    """Assemble the generator's skill vocabulary from the taxonomy and aliases.

    A concept contributes its preferred label, its taxonomy alt-labels, and any
    alias from the hand-written map whose target matches its canonical form.

    Args:
        taxonomy: Loaded taxonomy (ESCO or development seed).
        alias_map: Loaded alias map.

    Returns:
        A :class:`SkillPool` whose two halves share no canonical ID.
    """
    train: list[SkillSurface] = []
    heldout: list[SkillSurface] = []

    for skill in taxonomy.skills:
        target = train if not _is_heldout(skill.skill_id) else heldout

        for label in skill.all_labels:
            target.append(
                SkillSurface(
                    surface=label,
                    canonical_id=skill.skill_id,
                    preferred_label=skill.preferred_label,
                    is_alias=False,
                )
            )

        # Natural spellings ("K8s", not "k8s") so generated documents read like
        # documents a person wrote.
        for alias in alias_map.display_forms_for(skill.preferred_label):
            target.append(
                SkillSurface(
                    surface=alias,
                    canonical_id=skill.skill_id,
                    preferred_label=skill.preferred_label,
                    is_alias=True,
                )
            )

    return SkillPool(train=tuple(train), heldout=tuple(heldout))
