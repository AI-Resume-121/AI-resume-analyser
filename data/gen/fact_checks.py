"""Checks that a rendered document states the facts its gold label claims.

Skills are checked by locating each one (``label_rendering``). These checks
cover the other gold fields a renderer can silently change:

* **Resumes:** every blueprint role must appear with exactly its start and end
  years, no role may be open-ended ("Present", "Current"), and no additional
  employment range may appear. Otherwise the gold ``experience_years`` - the sum
  of the blueprint's ranges - is not supported by the text.
* **Job descriptions:** the required years of experience must be stated.

Found on the first paired run: 5 of 15 second-renderer resumes stated dates
contradicting their blueprint (e.g. "January 2024 - April 2025" for a 2024-2026
role), so their gold ``experience_years`` was wrong while every skill check
passed.

Degrees are deliberately *not* checked literally. Renderers paraphrase them
("bachelor's degree", "Master of Technology") without changing the fact, and a
literal check would reject correct documents.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Final

from data.gen.blueprints import Blueprint

_MONTH: Final[str] = (
    r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+"
)
_OPEN_ENDED: Final[str] = r"present|current|currently|now|today|till\s+date|to\s+date|date"

#: A year range, optionally with month names, possibly open-ended. Dashes are
#: already plain hyphens after normalisation.
_RANGE_RE: Final[re.Pattern[str]] = re.compile(
    rf"(?:{_MONTH})?(?P<start>(?:19|20)\d{{2}})"
    rf"\s*(?:-|to|until|till)\s*"
    rf"(?:(?:{_MONTH})?(?P<end>(?:19|20)\d{{2}})|(?P<open>{_OPEN_ENDED}))\b",
    re.IGNORECASE,
)

#: A line mentioning education: its year ranges are study periods, not roles.
_EDUCATION_LINE_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:b\.?\s?tech|b\.?\s?e\b|b\.?\s?sc|m\.?\s?tech|m\.?\s?sc|b\.?\s?c\.?\s?a|"
    r"bachelor|master|degree|universit|institut|college|school|graduat|gpa|cgpa)",
    re.IGNORECASE,
)

_NUMBER_WORDS: Final[dict[int, str]] = {
    1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six",
    7: "seven", 8: "eight", 9: "nine", 10: "ten", 11: "eleven", 12: "twelve",
}


@dataclass(frozen=True, slots=True)
class YearRange:
    """One date range found in a document."""

    start: int
    end: int | None  # None when open-ended
    text: str
    on_education_line: bool

    @property
    def is_open_ended(self) -> bool:
        """Report whether this date range has no end date."""
        return self.end is None


def find_year_ranges(document: str, *, institution: str = "") -> list[YearRange]:
    """Every year range in ``document``, tagged with whether it is education.

    Args:
        institution: The blueprint's institution, so a line naming it counts as
            an education line even without a degree keyword.
    """
    ranges: list[YearRange] = []
    for line in document.split("\n"):
        education = bool(_EDUCATION_LINE_RE.search(line)) or bool(
            institution and institution.lower() in line.lower()
        )
        for match in _RANGE_RE.finditer(line):
            ranges.append(
                YearRange(
                    start=int(match.group("start")),
                    end=int(match.group("end")) if match.group("end") else None,
                    text=match.group(0).strip(),
                    on_education_line=education,
                )
            )
    return ranges


def resume_date_violations(blueprint: Blueprint, document: str) -> list[str]:
    """Problems with the employment dates a resume rendering states."""
    found = [
        r for r in find_year_ranges(document, institution=blueprint.institution)
        if not r.on_education_line
    ]
    stated = {(r.start, r.end) for r in found if not r.is_open_ended}
    required = {(e.start_year, e.end_year) for e in blueprint.employments}

    problems = [f"open-ended date '{r.text}'" for r in found if r.is_open_ended]
    problems += [
        f"missing role {e.company}, {e.start_year} to {e.end_year}"
        for e in blueprint.employments
        if (e.start_year, e.end_year) not in stated
    ]
    problems += [
        f"unexpected employment range '{r.text}'"
        for r in found
        if not r.is_open_ended and (r.start, r.end) not in required
    ]
    return problems


def job_years_violations(blueprint: Blueprint, document: str) -> list[str]:
    """Problems with the experience requirement a JD rendering states."""
    years = int(blueprint.experience_years)
    forms = [str(years)] + ([_NUMBER_WORDS[years]] if years in _NUMBER_WORDS else [])
    pattern = re.compile(
        rf"\b(?:{'|'.join(forms)})\s*\+?\s*(?:years?|yrs?)\b", re.IGNORECASE
    )
    if pattern.search(document):
        return []
    return [f"required experience of {years} year(s) is not stated"]


def fact_violations(blueprint: Blueprint, document: str) -> list[str]:
    """All non-skill fact problems in one rendering."""
    if blueprint.is_job:
        return job_years_violations(blueprint, document)
    return resume_date_violations(blueprint, document)


def fact_fix_instruction(blueprint: Blueprint, document: str, problems: list[str]) -> str:
    """A retry instruction that names the wrong facts and restates the right ones."""
    if blueprint.is_job:
        return (
            f"That draft does not state the required experience. State explicitly "
            f"that {int(blueprint.experience_years)} years of experience are required."
        )
    found = [r.text for r in find_year_ranges(document, institution=blueprint.institution)
             if not r.on_education_line]
    history = "\n".join(
        f"  - {e.title} at {e.company}, {e.start_year} to {e.end_year}"
        for e in blueprint.employments
    )
    return (
        "That draft states employment dates that do not match the required history "
        f"(found: {', '.join(found) or 'none'}; problems: {'; '.join(problems)}). "
        f"The employment history must be exactly:\n{history}\n"
        "Write both years for every role as four-digit years. Do not use 'Present', "
        "'Current' or any other open-ended date, and do not add any other role."
    )


def experience_years_supported(document: str, claimed: float | None) -> bool:
    """True when ``claimed`` years is evidenced by the document itself.

    Accepts either an explicit statement ("5 years of experience") or year
    ranges that sum to the claim. Used for free-written documents, where the
    model proposes the number instead of it coming from a blueprint: an
    unsupported number trains the model to invent one, which is the behaviour
    the hallucination metric exists to detect.
    """
    if claimed is None:
        return True
    years = int(claimed)
    forms = [str(years)] + ([_NUMBER_WORDS[years]] if years in _NUMBER_WORDS else [])
    if re.search(rf"\b(?:{'|'.join(forms)})\s*\+?\s*(?:years?|yrs?)\b", document, re.I):
        return True
    employment = [r for r in find_year_ranges(document) if not r.on_education_line]
    if not employment or any(r.is_open_ended for r in employment):
        return False
    total = sum((r.end or 0) - r.start for r in employment)
    return abs(total - claimed) < 0.51
