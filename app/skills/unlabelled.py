"""Finds taxonomy skills a document mentions but its gold label omits.

A review aid, not an extractor. Gold labels on the test split decide what
counts as a miss for every system under evaluation, so a skill the document
mentions and the label leaves out silently penalises every system that finds
it. This scans each document against the taxonomy and alias vocabulary and
reports what is present in the text but absent from the gold, for a human to
accept or reject.

It is deliberately recall-oriented and will over-report: a word can match a
skill name without being a skill claim ("I use Excel at home", "go to market"),
and that is the reviewer's call, not this module's. Nothing here edits a label.

Matching uses :mod:`app.skills.evidence` - the same rule as the dataset
locator and the hallucination metric - so an extra reported here is an extra
the pipeline would also match, rather than an artefact of a third rule.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Final, Iterable

from app.skills.evidence import find_evidence, is_short_skill
from app.skills.normalizer import AliasMap, canonical_form
from app.skills.schema import Taxonomy

#: Vocabulary entries shorter than this are skipped entirely. One- and
#: two-character alphanumeric names (C, R, Go) match far too much to be useful
#: as a suggestion, and the review export already flags them where they appear
#: in gold.
MIN_VOCAB_CHARS = 3

#: A line naming a qualification. A skill word here is usually the *field of
#: study* ("M.Sc in Artificial Intelligence"), not a claim to the skill.
_EDUCATION_LINE_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:b\.?\s?tech|b\.?\s?e\b|b\.?\s?sc|m\.?\s?tech|m\.?\s?sc|b\.?\s?c\.?\s?a|"
    r"bachelor|master|degree|diploma|universit|institut|college|graduat|gpa|cgpa|"
    r"academic qualification|education)",
    re.IGNORECASE,
)

#: A line naming a role. A skill word here is usually part of the *job title*
#: ("NLP Engineer", "Machine Learning Engineer"), not a listed requirement.
_TITLE_LINE_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:engineer|developer|analyst|manager|designer|scientist|architect|"
    r"administrator|consultant|intern|lead|specialist|job id|job title|"
    r"we are hiring|is hiring|join\s+\w+\s+as)\b",
    re.IGNORECASE,
)

#: Lines at the top of a document, where names and titles live.
_HEADER_LINES: Final[int] = 3


@dataclass(frozen=True, slots=True)
class Extra:
    """A skill mentioned in a document but missing from its gold label."""

    surface: str
    canonical_id: str
    start: int
    end: int
    quote: str
    #: True when the surface came from the alias map rather than the taxonomy's
    #: own labels, which is weaker evidence and worth showing differently.
    via_alias: bool
    #: Where the match sits. "body" is the only context that usually means a
    #: real skill claim; the rest are reported but marked, because a scan of
    #: the frozen test split found 13 hits on a degree field and 11 inside a
    #: job title out of 48 total.
    context_kind: str = "body"

    @property
    def is_short(self) -> bool:
        """True for a short, case-sensitively matched name."""
        return is_short_skill(self.surface)

    @property
    def likely_real(self) -> bool:
        """True when the mention reads as a skill claim rather than a label."""
        return self.context_kind == "body"


def build_vocabulary(
    taxonomy: Taxonomy, alias_map: AliasMap
) -> list[tuple[str, str, bool]]:
    """Return ``(surface, canonical_id, via_alias)`` for every searchable name.

    Longest surfaces first, so a multiword skill is found before one of its
    words ("machine learning" before "learning").
    """
    vocabulary: list[tuple[str, str, bool]] = []
    for skill in taxonomy.skills:
        for label in skill.all_labels:
            if len(label) >= MIN_VOCAB_CHARS:
                vocabulary.append((label, skill.skill_id, False))
        for alias in alias_map.display_forms_for(skill.preferred_label):
            if len(alias) >= MIN_VOCAB_CHARS:
                vocabulary.append((alias, skill.skill_id, True))
    vocabulary.sort(key=lambda entry: len(entry[0]), reverse=True)
    return vocabulary


def classify_context(document: str, start: int) -> str:
    """Describe where ``start`` sits: education line, title line, or body.

    A skill word inside "M.Sc in Artificial Intelligence" names a field of
    study and one inside "NLP Engineer" names a role; neither is a claim to the
    skill. Telling the reviewer which is which is the difference between a
    usable aid and a list to wade through.
    """
    line_start = document.rfind("\n", 0, start) + 1
    line_end = document.find("\n", start)
    line = document[line_start : line_end if line_end != -1 else len(document)]

    if _EDUCATION_LINE_RE.search(line):
        return "education"
    if document[:start].count("\n") < _HEADER_LINES:
        return "header"
    if _TITLE_LINE_RE.search(line):
        return "title"
    return "body"


def find_unlabelled(
    document: str,
    gold_skills: Iterable[dict],
    vocabulary: list[tuple[str, str, bool]],
    *,
    context: int = 40,
) -> list[Extra]:
    """Return vocabulary skills present in ``document`` but absent from gold.

    A concept already in gold is never reported again, however many further
    mentions it has: the question for the reviewer is "is this skill missing",
    not "is this mention missing". Overlapping matches are suppressed so a
    skill found inside a longer skill's span is not reported separately.

    Args:
        document: The normalised document text.
        gold_skills: Serialised gold skills, each with ``name`` and optionally
            ``canonical_id``.
        vocabulary: From :func:`build_vocabulary`.
        context: Characters of surrounding text to quote.
    """
    gold_ids = {s.get("canonical_id") for s in gold_skills if s.get("canonical_id")}
    gold_forms = {canonical_form(s["name"]) for s in gold_skills}

    claimed: list[tuple[int, int]] = [
        (s["evidence_span"]["start"], s["evidence_span"]["end"])
        for s in gold_skills
        if s.get("evidence_span")
    ]
    found: list[Extra] = []
    seen_ids: set[str] = set()

    for surface, canonical_id, via_alias in vocabulary:
        if canonical_id in gold_ids or canonical_id in seen_ids:
            continue
        if canonical_form(surface) in gold_forms:
            continue
        matches = find_evidence(document, surface)
        if not matches:
            continue
        start, end = matches[0]
        # Skip a match that sits inside a span already claimed by gold or by a
        # longer extra: "SQL" inside "PostgreSQL" is not a separate finding.
        if any(a <= start and end <= b for a, b in claimed):
            continue
        claimed.append((start, end))
        seen_ids.add(canonical_id)
        found.append(
            Extra(
                surface=surface,
                canonical_id=canonical_id,
                start=start,
                end=end,
                quote=document[max(0, start - context) : end + context].replace("\n", " / "),
                via_alias=via_alias,
                context_kind=classify_context(document, start),
            )
        )

    found.sort(key=lambda extra: extra.start)
    return found
