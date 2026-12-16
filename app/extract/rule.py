"""Rule extractor: the lexicon matcher over every label and alias (D25)."""

from __future__ import annotations

from app.extract.base import DocumentKind, Mention, evidence_quote
from app.skills.resources import SkillResources, get_resources


class RuleExtractor:
    """Longest-match lexicon lookup. Always available; the last fallback."""

    name = "rule"

    def __init__(self, resources: SkillResources | None = None) -> None:
        """Store optional skill resources for rule-based extraction."""
        self._resources = resources

    @property
    def resources(self) -> SkillResources:
        """Load skill resources on first access."""
        if self._resources is None:
            self._resources = get_resources()
        return self._resources

    def extract(self, text: str, kind: DocumentKind) -> list[Mention]:
        """Convert rule matches into ordered, quoted skill mentions."""
        rule = self.resources.rule
        prediction = rule.predict(text)
        mentions = [
            Mention(key=rule.surface_table[surface], name=text[start:end], start=start,
                    end=end, quote=evidence_quote(text, start, end))
            for (start, end), surface in zip(prediction.spans, prediction.surfaces)
        ]
        return sorted(mentions, key=lambda m: m.start)
