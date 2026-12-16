"""Finds every known skill surface in a document, fast enough for ESCO.

The obvious implementation asks "does this surface appear?" once per surface.
That is fine for the 186-label development seed and unusable for ESCO: with
99,762 surfaces it measured **175 seconds for a single document**, roughly 24
hours for the 490-document train split, because the cost is
``len(surfaces) x len(document)``.

This module inverts the loop. The document is tokenised once, and each window
of up to :data:`MAX_SURFACE_TOKENS` tokens is normalised and looked up in a
dictionary, so the cost is ``len(document) x MAX_SURFACE_TOKENS`` with O(1)
lookups and no dependence on the size of the taxonomy.

**The canonical rule is still the authority.** The index only proposes
candidate positions; every candidate is confirmed by
:func:`app.skills.evidence.find_evidence`, the same function the dataset
locator and the hallucination metric use. So this is a speed change, not a
semantics change, and ``tests/test_matcher.py`` asserts the two agree surface
for surface.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Final, Iterable

from app.skills.evidence import find_evidence
from app.skills.normalizer import canonical_form

#: Longest surface, in normalised tokens, that will be matched. 99.9% of ESCO
#: surfaces are 13 tokens or fewer; the longest is 27. Windows are the inner
#: loop, so the cap trades a handful of very long phrases - which essentially
#: never occur verbatim in a resume - for a 2x scan. Surfaces above the cap are
#: counted in :attr:`SurfaceIndex.skipped_surfaces` rather than silently lost.
MAX_SURFACE_TOKENS: Final[int] = 13

#: A token for matching purposes. Keeps the characters that distinguish skills
#: (``c++``, ``c#``, ``node.js``, ``asp.net``) inside a single token, so they
#: are not split into pieces that no longer match.
_TOKEN_RE: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9+#._-]*[A-Za-z0-9+#])?")


@dataclass(slots=True)
class SurfaceMatch:
    """One confirmed occurrence of a known surface.

    Attributes:
        start: Character offset of the first character.
        end: Character offset just past the last character.
        surface: The indexed surface that matched.
        skill_id: Canonical id, when the index was built with one.
    """

    start: int
    end: int
    surface: str
    skill_id: str = ""

    @property
    def length(self) -> int:
        """Return the matched surface span length in characters."""
        return self.end - self.start


@dataclass
class SurfaceIndex:
    """Normalised-form lookup over every surface of every known skill.

    Attributes:
        skipped_surfaces: Surfaces longer than :data:`MAX_SURFACE_TOKENS`,
            which this index cannot propose. Reported rather than hidden.
    """

    _by_norm: dict[str, list[tuple[str, str]]] = field(default_factory=dict, repr=False)
    _max_tokens: int = 1
    skipped_surfaces: list[str] = field(default_factory=list)

    @property
    def surfaces(self) -> int:
        """Number of distinct normalised forms indexed."""
        return len(self._by_norm)

    @classmethod
    def build(
        cls, surfaces: Iterable[str] | dict[str, str],
        *, max_tokens: int = MAX_SURFACE_TOKENS,
    ) -> SurfaceIndex:
        """Index surfaces, optionally mapping each to a canonical id.

        Args:
            surfaces: Either an iterable of surface strings, or a mapping from
                surface to canonical skill id.
            max_tokens: Longest surface to index, in normalised tokens.
        """
        pairs = (
            surfaces.items() if isinstance(surfaces, dict)
            else ((surface, "") for surface in surfaces)
        )
        index = cls()
        # Count skipped long surfaces so recall limits remain visible to callers.
        for surface, skill_id in pairs:
            normalised = canonical_form(surface)
            if not normalised:
                continue
            count = len(normalised.split())
            if count > max_tokens:
                index.skipped_surfaces.append(surface)
                continue
            index._max_tokens = max(index._max_tokens, count)
            index._by_norm.setdefault(normalised, []).append((surface, skill_id))
        return index

    def find_all(self, document: str, *, longest_only: bool = True) -> list[SurfaceMatch]:
        """Every confirmed surface occurrence in ``document``.

        Args:
            document: Text to scan.
            longest_only: Keep only the longest match at each position and drop
                matches nested inside another, so ``machine learning`` wins over
                ``learning``. Set False to get every match.

        Returns:
            Matches ordered by position.
        """
        tokens = [(m.start(), m.end()) for m in _TOKEN_RE.finditer(document)]
        matches: list[SurfaceMatch] = []

        for first in range(len(tokens)):
            limit = min(self._max_tokens, len(tokens) - first)
            for width in range(limit, 0, -1):
                start = tokens[first][0]
                end = tokens[first + width - 1][1]
                candidate = document[start:end]
                entries = self._by_norm.get(canonical_form(candidate))
                if not entries:
                    continue
                # The index proposed it; the canonical rule decides.
                confirmed = next(
                    (surface for surface, _ in entries if find_evidence(candidate, surface)),
                    None,
                )
                if confirmed is None:
                    continue
                skill_id = next(
                    (identifier for surface, identifier in entries if surface == confirmed),
                    "",
                )
                matches.append(SurfaceMatch(start, end, confirmed, skill_id))
                if longest_only:
                    break

        if not longest_only:
            return matches
        return _drop_nested(matches)

    def spans(self, document: str) -> list[tuple[int, int]]:
        """Character ranges of every confirmed surface occurrence."""
        return [(match.start, match.end) for match in self.find_all(document)]


def _drop_nested(matches: list[SurfaceMatch]) -> list[SurfaceMatch]:
    """Remove matches wholly contained in a longer one."""
    ordered = sorted(matches, key=lambda m: (m.start, -m.length))
    kept: list[SurfaceMatch] = []
    reach = -1
    # Earlier, longer matches own their covered range.
    for match in ordered:
        if match.end <= reach:
            continue
        kept.append(match)
        reach = max(reach, match.end)
    return kept
