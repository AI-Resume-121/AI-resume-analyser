"""Taxonomy, alias map, scorer key function and rule matcher, loaded once.

Loading the ESCO union and building its surface index takes several seconds,
so every extractor and the service share one instance per process.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from app.skills.normalizer import AliasMap, load_alias_map
from app.skills.rule_baseline import RuleBaseline
from app.skills.schema import Taxonomy
from app.skills.surfaces import canonical_key, scoring_table
from app.skills.taxonomy import load_taxonomy


@dataclass(frozen=True)
class SkillResources:
    """Everything that maps text to canonical skill keys."""

    taxonomy: Taxonomy
    alias_map: AliasMap
    table: dict[str, str]
    rule: RuleBaseline

    def key_of(self, surface: str) -> str:
        """The scorer's canonical key for a surface (D5): one rule everywhere."""
        return canonical_key(surface, self.alias_map, self.table)

    def display_name(self, key: str, fallback: str) -> str:
        """The taxonomy's preferred label, or ``fallback`` for an unknown key."""
        skill = self.taxonomy.get(key)
        return skill.preferred_label if skill else fallback


@lru_cache(maxsize=1)
def get_resources() -> SkillResources:
    """The process-wide resources."""
    taxonomy, alias_map = load_taxonomy(), load_alias_map()
    return SkillResources(taxonomy=taxonomy, alias_map=alias_map,
                          table=scoring_table(taxonomy, alias_map),
                          rule=RuleBaseline(taxonomy, alias_map))
