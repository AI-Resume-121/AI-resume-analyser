"""One definition of "which concept does this surface mean", shared by the
scorer and every matcher.

Before this module the scorer and the rule baseline each built their own
surface table, from different sources, and disagreed: the scorer resolved
aliases through :meth:`AliasMap.resolve`, while the baseline only knew the
aliases :meth:`AliasMap.display_forms_for` happened to emit. 35 of 108 aliases
were invisible to the baseline as a result (D25). A baseline that cannot see a
surface the scorer credits is measuring a table mismatch, not a method.

So the scorer's rule lives here, and the baseline's table is derived from it:
every surface the baseline matches is mapped to exactly the key
:func:`canonical_key` would give that surface. Agreement is by construction.
"""

from __future__ import annotations

from collections.abc import Iterable

from app.skills.normalizer import AliasMap, canonical_form
from app.skills.schema import Taxonomy


def scoring_table(taxonomy: Taxonomy, alias_map: AliasMap) -> dict[str, str]:
    """``canonical_form(surface)`` -> concept id, the scorer's first lookup.

    Every taxonomy label, then each concept's generatable alias forms. The
    first concept to claim a form keeps it, in taxonomy order (ESCO first).
    Aliases missing here are still reached by :func:`canonical_key` through
    ``alias_map.resolve``.
    """
    table: dict[str, str] = {}
    # Preserve the first concept to claim a normalized label or display alias.
    for skill in taxonomy.skills:
        for label in skill.all_labels:
            table.setdefault(canonical_form(label), skill.skill_id)
        for display in alias_map.display_forms_for(skill.preferred_label):
            table.setdefault(canonical_form(display), skill.skill_id)
    return table


def canonical_key(surface: str, alias_map: AliasMap, table: dict[str, str]) -> str:
    """The key one surface is scored under, for gold and predictions alike.

    1. ``canonical_form(surface)`` in the table -> that concept id;
    2. else ``alias_map.resolve(surface)`` -> the id of the resolved form, or
       the resolved form itself if no concept carries it;
    3. else the normalised surface, as its own key, so an out-of-taxonomy
       skill still counts as a distinct entity rather than vanishing.
    """
    normalised = canonical_form(surface)
    identifier = table.get(normalised)
    if identifier:
        return identifier
    resolved = alias_map.resolve(surface)
    if resolved:
        return table.get(canonical_form(resolved), canonical_form(resolved))
    return normalised


def matching_surfaces(
    taxonomy: Taxonomy,
    alias_map: AliasMap,
    *,
    reportable_only: bool = False,
    allowed_ids: Iterable[str] | None = None,
    min_length: int = 1,
) -> dict[str, str]:
    """Surface, in original spelling -> the key :func:`canonical_key` gives it.

    Every label of every selected concept and **every** alias the alias map
    resolves, ``matching_only`` included. A surface is kept only when its key
    is one of the selected concepts' keys, so filtering by ``reportable_only``
    or ``allowed_ids`` restricts aliases and labels identically.

    Args:
        taxonomy: Concepts and labels.
        alias_map: Aliases, all sections.
        reportable_only: Keep only ESCO-backed concepts.
        allowed_ids: Keep only these keys. May include fallback keys that are
            not taxonomy ids, which is how an alias whose target carries no
            taxonomy label stays matchable under the scorer's own rule.
        min_length: Shortest surface kept. Default 1: short surfaces are
            matched case-sensitively by the canonical locator rule, so they
            are kept rather than dropped (D25).
    """
    table = scoring_table(taxonomy, alias_map)
    skills = taxonomy.reportable_skills if reportable_only else taxonomy.skills
    selected = {skill.skill_id for skill in skills}
    every_id = {skill.skill_id for skill in taxonomy.skills}
    allowed = set(allowed_ids) if allowed_ids is not None else None

    def keep(key: str) -> bool:
        """Decide whether a skill key belongs in the selected surface table."""
        if allowed is not None:
            return key in allowed
        # A fallback key (an alias whose target carries no taxonomy label) is
        # kept in the union, never in an ESCO-only table.
        return key in selected or (not reportable_only and key not in every_id)

    surfaces: dict[str, str] = {}
    candidates = [label for skill in skills for label in skill.all_labels]
    candidates += list(alias_map.matching_forms())
    for surface in candidates:
        text = surface.strip()
        if len(text) < min_length or text in surfaces:
            continue
        key = canonical_key(text, alias_map, table)
        if keep(key):
            surfaces[text] = key
    return surfaces
