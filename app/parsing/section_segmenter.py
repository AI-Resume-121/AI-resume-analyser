"""Splits a normalised resume into labelled sections.

Deliberately heuristic rather than learned. Resume section headings are a
near-closed vocabulary written by people who *want* them to be recognised, so
regex over a synonym list is both accurate and inspectable - and the extractor
needs to report *which* section a skill came from, which means a wrong answer
here must be explainable.

Headings are detected by a conjunction of signals rather than keywords alone,
because "Skills" as a heading and "skills" inside a sentence are very different
things.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum
from typing import Final


class SectionKind(StrEnum):
    """Canonical resume section types."""

    HEADER = "header"  # Pre-heading contact block.
    SUMMARY = "summary"
    EDUCATION = "education"
    EXPERIENCE = "experience"
    SKILLS = "skills"
    PROJECTS = "projects"
    CERTIFICATIONS = "certifications"
    ACHIEVEMENTS = "achievements"
    PUBLICATIONS = "publications"
    # Job-description sections. The same segmenter runs over JDs, and a JD's
    # requirements block is where the must-have cues live, so it needs a label.
    REQUIREMENTS = "requirements"
    RESPONSIBILITIES = "responsibilities"
    OTHER = "other"


#: Heading synonyms per section, longest-first within each entry so that
#: "work experience" is preferred over "experience".
_HEADING_PATTERNS: Final[dict[SectionKind, tuple[str, ...]]] = {
    SectionKind.SUMMARY: (
        "professional summary", "career summary", "career objective",
        "personal statement", "about me", "profile", "summary", "objective",
    ),
    SectionKind.EDUCATION: (
        "education and training", "academic background", "academic qualifications",
        "educational qualifications", "education", "academics", "qualifications",
    ),
    SectionKind.EXPERIENCE: (
        "professional experience", "work experience", "employment history",
        "work history", "career history", "relevant experience", "internships",
        "experience", "employment", "internship",
    ),
    SectionKind.SKILLS: (
        "technical skills", "core competencies", "skills and abilities",
        "key skills", "technologies", "tech stack", "competencies",
        "areas of expertise", "skills", "expertise",
    ),
    SectionKind.PROJECTS: (
        "academic projects", "personal projects", "selected projects",
        "projects", "portfolio",
    ),
    SectionKind.CERTIFICATIONS: (
        "certifications and licenses", "certifications", "certificates",
        "licenses", "courses", "training",
    ),
    SectionKind.ACHIEVEMENTS: (
        "awards and honors", "achievements", "accomplishments", "awards",
        "honors", "honours",
    ),
    SectionKind.PUBLICATIONS: ("publications", "research", "papers", "patents"),
    SectionKind.REQUIREMENTS: (
        "requirements and qualifications", "minimum qualifications",
        "preferred qualifications", "what we are looking for", "who you are",
        "qualifications", "requirements", "eligibility",
    ),
    SectionKind.RESPONSIBILITIES: (
        "key responsibilities", "roles and responsibilities",
        "what you will do", "what you'll do", "the role",
        "responsibilities", "duties",
    ),
}

#: Built once: (compiled pattern, kind), ordered longest-phrase-first globally
#: so a more specific heading always wins.
_COMPILED_HEADINGS: Final[tuple[tuple[re.Pattern[str], SectionKind], ...]] = tuple(
    (
        re.compile(
            # Optional decorative numbering, the phrase with flexible internal
            # separators, then optional trailing colon/dashes. Anchored to the
            # whole line: a heading is a line, not a substring.
            r"^\s*(?:\d{1,2}[.)]\s*)?"
            + re.escape(phrase).replace(r"\ ", r"[\s_\-/&]+")
            + r"\s*:?\s*[-=_]*\s*$",
            re.IGNORECASE,
        ),
        kind,
    )
    for phrase, kind in sorted(
        ((phrase, kind) for kind, phrases in _HEADING_PATTERNS.items() for phrase in phrases),
        key=lambda item: len(item[0]),
        reverse=True,
    )
)

#: A heading line is short. Prose sentences that happen to start with "Skills"
#: are much longer than this, which is the cheapest discriminator available.
MAX_HEADING_CHARS: Final[int] = 60

#: Sentence-ending punctuation disqualifies a line from being a heading.
_SENTENCE_END_RE: Final[re.Pattern[str]] = re.compile(r"[.!?,;]\s*$")


@dataclass(frozen=True, slots=True)
class Section:
    """A contiguous labelled region of the document.

    ``start``/``end`` are character offsets into the *normalised* text, so
    ``text == document[start:end]``. Downstream evidence spans are absolute
    offsets into the same string, which makes them comparable across sections.
    """

    kind: SectionKind
    title: str
    start: int
    end: int
    text: str

    @property
    def is_empty(self) -> bool:
        """True when the section has a heading but no content under it."""
        return not self.text.strip()


def _match_heading(line: str) -> tuple[SectionKind, str] | None:
    """Return the section kind if ``line`` is a heading, else None."""
    stripped = line.strip()
    # Length and sentence punctuation screen out ordinary prose before regex matching.
    if not stripped or len(stripped) > MAX_HEADING_CHARS:
        return None
    if _SENTENCE_END_RE.search(stripped):
        return None

    for pattern, kind in _COMPILED_HEADINGS:
        if pattern.match(stripped):
            return kind, stripped
    return None


def segment_sections(text: str) -> list[Section]:
    """Split normalised ``text`` into sections.

    Text before the first recognised heading becomes a :attr:`SectionKind.HEADER`
    section - that is where contact details live, and keeping it labelled lets
    the PII scrubber and the "skills never evidenced in experience" rule both
    exclude it deliberately.

    A document with no recognisable headings yields a single
    :attr:`SectionKind.OTHER` section spanning everything, so callers never have
    to handle an empty list.

    Args:
        text: Output of :func:`app.parsing.normalizer.normalize_text`.

    Returns:
        Sections in document order, covering the text without overlaps.
    """
    if not text.strip():
        return []

    # Offset bookkeeping: rebuild each line's absolute start as we walk.
    boundaries: list[tuple[int, int, SectionKind, str]] = []
    offset = 0
    for line in text.split("\n"):
        matched = _match_heading(line)
        if matched is not None:
            kind, title = matched
            boundaries.append((offset, offset + len(line), kind, title))
        offset += len(line) + 1  # +1 for the newline consumed by split

    if not boundaries:
        return [
            Section(
                kind=SectionKind.OTHER,
                title="",
                start=0,
                end=len(text),
                text=text,
            )
        ]

    sections: list[Section] = []

    header_end = boundaries[0][0]
    if text[:header_end].strip():
        sections.append(
            Section(
                kind=SectionKind.HEADER,
                title="",
                start=0,
                end=header_end,
                text=text[:header_end],
            )
        )

    for index, (_, heading_end, kind, title) in enumerate(boundaries):
        body_start = heading_end + 1
        body_end = boundaries[index + 1][0] if index + 1 < len(boundaries) else len(text)
        body_start = min(body_start, body_end)
        sections.append(
            Section(
                kind=kind,
                title=title,
                start=body_start,
                end=body_end,
                text=text[body_start:body_end],
            )
        )

    return sections


def section_for_offset(sections: list[Section], offset: int) -> SectionKind:
    """Return the kind of the section containing ``offset``.

    Used to label a skill mention with its source section. Offsets outside every
    section (possible if text was edited after segmentation) report
    :attr:`SectionKind.OTHER` rather than raising.
    """
    for section in sections:
        if section.start <= offset < section.end:
            return section.kind
    return SectionKind.OTHER
