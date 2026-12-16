"""Required vs preferred: weighting the skills a job description asks for.

Each skill mention in a JD gets a requirement level, decided by the nearest
evidence, in this order:

1. a cue phrase in the **clause** holding the mention ("Python required,
   Go is a plus" makes Python required and Go preferred);
2. a cue phrase anywhere on the mention's **line** ("Nice to have: Docker,
   Kubernetes");
3. the nearest cue-bearing **heading** above it ("Preferred qualifications",
   "Nice to have:"). Walking up, a short heading-like line with a cue decides;
   a recognised section heading without one ("Responsibilities") ends the
   walk, so a "Requirements" heading further up does not reach past it; any
   other short line is taken for a list item (the normaliser strips bullet
   markers, so "- Docker" arrives as "Docker") and skipped;
4. otherwise **required**, because a JD that lists a skill without
   qualification is asking for it.

A skill mentioned several times takes the strongest level found: once any
mention is required, the skill is required. Weights come from
:class:`app.core.settings.AppSettings` (1.0 and 0.5 by default, D27).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Final, Iterable

from app.llm.schema import Requirement
from app.parsing.section_segmenter import _match_heading

#: Phrases that mark a skill as optional. Checked before the required cues, so
#: "preferred requirements" reads as preferred.
PREFERRED_CUES: Final[tuple[str, ...]] = (
    "nice to have", "nice-to-have", "good to have", "good-to-have",
    "preferred", "preferably", "preferable", "a plus", "is a plus", "bonus",
    "desirable", "desired", "ideally", "an advantage", "advantageous",
    "would be great", "would be nice", "optional", "not required",
    "familiarity with is", "plus point",
)

#: Phrases that mark a skill as required.
REQUIRED_CUES: Final[tuple[str, ...]] = (
    "must have", "must-have", "must", "required", "requirement", "requirements",
    "mandatory", "essential", "minimum qualifications", "minimum", "we require",
    "you will need", "you need", "need to have", "proficiency in",
    "strong experience", "hands-on experience",
)

#: A heading line: at most this many characters and words.
MAX_HEADING_CHARS: Final[int] = 60
MAX_HEADING_WORDS: Final[int] = 6
_BULLET: Final[re.Pattern[str]] = re.compile(r"^\s*(?:[-*•·▪>]|\d+[.)])\s")

_CLAUSE_SPLIT: Final[re.Pattern[str]] = re.compile(r"[,;.()]|\s+(?:and|or)\s+")


def _pattern(phrases: tuple[str, ...]) -> re.Pattern[str]:
    """Compile a case-insensitive boundary pattern for cue phrases."""
    ordered = sorted(phrases, key=len, reverse=True)
    return re.compile(r"(?<!\w)(?:" + "|".join(re.escape(p) for p in ordered) + r")(?!\w)",
                      re.IGNORECASE)


_PREFERRED: Final[re.Pattern[str]] = _pattern(PREFERRED_CUES)
_REQUIRED: Final[re.Pattern[str]] = _pattern(REQUIRED_CUES)


def cue_match(text: str) -> tuple[Requirement, str] | None:
    """The level a piece of text states and the cue phrase (lower-cased)."""
    for pattern, level in ((_PREFERRED, Requirement.NICE_TO_HAVE),
                           (_REQUIRED, Requirement.MUST_HAVE)):
        found = pattern.search(text)
        if found:
            return level, found.group(0).lower()
    return None


def cue_level(text: str) -> Requirement | None:
    """The level a piece of text states, or None when it states neither."""
    found = cue_match(text)
    return found[0] if found else None


def _bounds(text: str, offset: int, pattern: re.Pattern[str]) -> tuple[int, int]:
    """Find the clause boundaries around a skill mention."""
    start = 0
    for match in pattern.finditer(text, 0, offset):
        start = match.end()
    after = pattern.search(text, offset)
    return start, after.start() if after else len(text)


@dataclass(frozen=True, slots=True)
class LevelDecision:
    """The level of one mention and what decided it."""

    level: Requirement
    source: str  # "clause", "line", "heading" or "default"
    cue: str | None = None  # the cue phrase that decided, from the lists above


def is_heading(line: str) -> bool:
    """True for a short, non-bullet line that does not read as a sentence."""
    stripped = line.strip()
    if not stripped or len(stripped) > MAX_HEADING_CHARS or _BULLET.match(line):
        return False
    if stripped.endswith(":"):
        return True
    return len(stripped.split()) <= MAX_HEADING_WORDS and stripped[-1] not in ".!?,;"


class RequirementReader:
    """Decides the requirement level of a JD mention by its position."""

    def __init__(self, jd_text: str) -> None:
        """Store the job description used to classify skill requirements."""
        self.text = jd_text

    def level_at(self, start: int, end: int | None = None) -> LevelDecision:
        """Level of the mention at ``[start, end)``."""
        end = start if end is None else end
        line_start = self.text.rfind("\n", 0, start) + 1
        line_end = self.text.find("\n", end)
        line_end = len(self.text) if line_end < 0 else line_end
        line = self.text[line_start:line_end]

        lo, hi = _bounds(line, start - line_start, _CLAUSE_SPLIT)
        clause = line[lo:max(hi, end - line_start)]
        # The mention itself never counts as a cue ("Required Skills" is a
        # heading, but a skill called "Requirements Analysis" is not a cue).
        mention = self.text[start:end]
        for scope, source in ((clause, "clause"), (line, "line")):
            found = cue_match(scope.replace(mention, " ", 1) if mention else scope)
            if found is not None:
                return LevelDecision(found[0], source, found[1])

        cursor = line_start - 1
        while cursor > 0:
            previous_start = self.text.rfind("\n", 0, cursor) + 1
            previous = self.text[previous_start:cursor]
            if is_heading(previous):
                found = cue_match(previous)
                if found is not None:
                    return LevelDecision(found[0], "heading", found[1])
                if _match_heading(previous.strip().rstrip(":")) is not None:
                    break
            cursor = previous_start - 1
        return LevelDecision(Requirement.MUST_HAVE, "default")


def weigh(
    jd_text: str,
    mentions: Iterable[tuple[str, int, int]],
    *,
    weight_required: float = 1.0,
    weight_preferred: float = 0.5,
) -> dict[str, tuple[Requirement, float]]:
    """Requirement level and weight per skill key.

    Args:
        jd_text: The normalised JD.
        mentions: ``(skill_key, start, end)`` for every mention found.
        weight_required: Weight of a required skill.
        weight_preferred: Weight of a preferred skill.

    Returns:
        ``{skill_key: (level, weight)}``; required wins over preferred.
    """
    reader = RequirementReader(jd_text)
    levels: dict[str, Requirement] = {}
    for key, start, end in mentions:
        level = reader.level_at(start, end).level
        if levels.get(key) is not Requirement.MUST_HAVE:
            levels[key] = level
    weight = {Requirement.MUST_HAVE: weight_required, Requirement.NICE_TO_HAVE: weight_preferred}
    return {key: (level, weight[level]) for key, level in levels.items()}
