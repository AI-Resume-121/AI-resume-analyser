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

Two fixes (D25 addendum). The vocabulary comes from
:func:`app.skills.surfaces.matching_surfaces`, so every alias ``resolve()``
knows is searched, ``matching_only`` included; it used to come from the
generation-only ``display_forms_for()``. And gold is re-resolved from each
skill's ``name`` through the scorer's own :func:`canonical_key` (D5), instead
of trusting the stored ``canonical_id``, which still holds pre-ESCO ``seed:``
ids for concepts ESCO now owns.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable, Final, Iterable

from app.skills.evidence import is_short_skill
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
    """Return ``(surface, key, via_alias)`` for every searchable name.

    Built from :func:`app.skills.surfaces.matching_surfaces`, so each surface
    carries exactly the key the scorer would give it, and every alias the map
    resolves is included. Surfaces under :data:`MIN_VOCAB_CHARS` are skipped,
    as before. Longest surfaces first, so a multiword skill is found before one
    of its words ("machine learning" before "learning").
    """
    from app.skills.surfaces import matching_surfaces

    aliases = set(alias_map.matching_forms())
    labels = {label for skill in taxonomy.skills for label in skill.all_labels}
    vocabulary = [
        (surface, key, surface in aliases and surface not in labels)
        for surface, key in matching_surfaces(
            taxonomy, alias_map, min_length=MIN_VOCAB_CHARS
        ).items()
    ]
    vocabulary.sort(key=lambda entry: len(entry[0]), reverse=True)
    return vocabulary


def gold_resolver(taxonomy: Taxonomy, alias_map: AliasMap) -> Callable[[str], str]:
    """The scorer's key function, for re-resolving gold names (D5)."""
    from app.skills.surfaces import canonical_key, scoring_table

    table = scoring_table(taxonomy, alias_map)
    return lambda name: canonical_key(name, alias_map, table)


@lru_cache(maxsize=1)
def _default_resolver() -> Callable[[str], str]:
    """Build the default gold-label skill resolver from local resources."""
    from app.skills.normalizer import load_alias_map
    from app.skills.taxonomy import load_taxonomy

    return gold_resolver(load_taxonomy(), load_alias_map())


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


@lru_cache(maxsize=4)
def _index_for(vocabulary: tuple[tuple[str, str, bool], ...]):
    """Index a vocabulary, cached so repeated calls do not rebuild it.

    Building the ESCO-sized index costs about half a second, which is nothing
    once but ruinous when every document pays it.
    """
    from app.skills.matcher import SurfaceIndex

    return SurfaceIndex.build({surface: cid for surface, cid, _ in vocabulary})


def find_unlabelled(
    document: str,
    gold_skills: Iterable[dict],
    vocabulary: list[tuple[str, str, bool]] | tuple[tuple[str, str, bool], ...],
    *,
    context: int = 40,
    resolve: Callable[[str], str] | None = None,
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
        resolve: Maps a gold ``name`` to its key. Defaults to the scorer's
            :func:`canonical_key` over the project taxonomy. The stored
            ``canonical_id`` is never used (D5).
    """
    gold_skills = list(gold_skills)
    resolve = resolve or _default_resolver()
    gold_ids = {resolve(s["name"]) for s in gold_skills}
    gold_forms = {canonical_form(s["name"]) for s in gold_skills}

    claimed: list[tuple[int, int]] = [
        (s["evidence_span"]["start"], s["evidence_span"]["end"])
        for s in gold_skills
        if s.get("evidence_span")
    ]
    found: list[Extra] = []
    seen_ids: set[str] = set()

    # One indexed pass over the document, not one document scan per surface.
    # The per-surface loop cost 183 seconds against ESCO's 99,762 surfaces; the
    # index is built from the same vocabulary, and every candidate it proposes
    # is still confirmed by find_evidence, so the matching rule is unchanged.
    index = _index_for(tuple(vocabulary))
    by_surface = {surface: (cid, alias) for surface, cid, alias in vocabulary}
    occurrences = sorted(
        index.find_all(document, longest_only=False),
        key=lambda match: (-match.length, match.start),
    )

    for match in occurrences:
        surface = match.surface
        canonical_id, via_alias = by_surface.get(surface, (match.skill_id, False))
        if canonical_id in gold_ids or canonical_id in seen_ids:
            continue
        if canonical_form(surface) in gold_forms:
            continue
        start, end = match.start, match.end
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
