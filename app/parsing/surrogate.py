"""Replaces personal data with consistent invented values.

Scrubbing to ``[REDACTED]`` destroys the shape of a resume: a document full of
placeholders no longer parses, segments or reads like the thing the extractor
will meet in production. Surrogate substitution keeps the shape and removes the
person - "Priya Nair" becomes "Marisol Vantreight" everywhere in that document,
and stays that way.

Four properties, in the order they matter:

1. **Skills survive.** spaCy's NER tags ``Java``, ``Spark``, ``Jira`` and
   ``Django`` as PERSON and ``Oracle`` as NORP. Substituting those would
   destroy the vocabulary the whole project measures. So every span matching
   the taxonomy, the alias map or the seed skill list is computed first and is
   never replaced, whatever NER says about it.
2. **Consistency within a document.** One real value maps to one fake value, so
   a name in the header and the same name in a reference still match.
   Deliberately **not** consistent across documents: a surrogate shared between
   two resumes would relink the two people it was meant to separate.
3. **Durations are preserved exactly.** Every date in a document shifts by the
   same whole number of years, so every interval - and therefore
   ``experience_years`` - is unchanged. Randomising dates individually would
   corrupt the one numeric label the dataset carries.
4. **Determinism.** The surrogate for a value is chosen by hashing it with a
   per-document seed, so a rerun produces byte-identical output and a diff
   means a real change.

This reduces re-identification risk; it does not eliminate it. Free text can
identify a person without naming them - an unusual job history, a rare
qualification - and no substitution reaches that. Output stays local.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Final

from app.parsing.pii_scrubber import _EMAIL_RE, _PHONE_RE, _URL_RE
from app.skills.evidence import find_evidence
from app.skills.matcher import SurfaceIndex
from app.skills.normalizer import AliasMap
from app.skills.schema import Taxonomy

#: Entity labels whose text is replaced. DATE is handled separately by the year
#: shift; CARDINAL, PERCENT and MONEY are left alone because quantified
#: achievements are signal the suggestion rules depend on.
SUBSTITUTED_LABELS: Final[frozenset[str]] = frozenset(
    {"PERSON", "GPE", "LOC", "ORG", "FAC", "NORP"}
)

#: Year range treated as a date rather than a quantity.
_MIN_YEAR, _MAX_YEAR = 1950, 2035

#: Per-document year offset is drawn from this range, excluding zero, so dates
#: move but stay plausible. Whole years only: that is what preserves intervals.
_MAX_YEAR_SHIFT: Final[int] = 5

_MONTHS: Final[str] = (
    r"jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec|"
    r"january|february|march|april|june|july|august|september|october|november|december"
)

#: A four-digit year in date context: next to a month, another year, a range
#: marker or a date keyword. Context is required so "1,200 users" and "2000
#: records" are not shifted as if they were dates.
#: The trailing guard blocks a digit, or a comma/period followed by a digit,
#: so "1,200" and "1.234" are not read as years while "2019." at the end of
#: a sentence still is. A blanket "not followed by a period" rejected real
#: dates and left them unshifted.
#:
#: Prefixes are captured rather than looked behind: Python requires a
#: fixed-width lookbehind, and the month alternation is not one. Only the
#: year group's span is ever used, so the prefix text is untouched.
_YEAR_IN_CONTEXT_RE: Final[re.Pattern[str]] = re.compile(
    rf"\b(?:{_MONTHS})\.?\s+(?P<year2>(?:19|20)\d{{2}})(?!\d)(?![,.]\d)"
    rf"|\b(?:since|from|until|till|through|graduated|class\s+of)\s+(?P<year3>(?:19|20)\d{{2}})(?!\d)(?![,.]\d)"
    rf"|[-–]\s*(?P<year4>(?:19|20)\d{{2}})(?!\d)(?![,.]\d)"
    rf"|(?<![\d,.])(?P<year>(?:19|20)\d{{2}})(?!\d)(?![,.]\d)"
    rf"(?=\s*(?:[-–]|to\b|until\b|till\b|through\b|present|current|\)|,|\.|$|\n))",
    re.IGNORECASE,
)

#: Consumes an optional state or region prefix, so "KA 560001" is replaced
#: whole rather than leaving "KA" stranded in front of the surrogate.
_POSTCODE_RE: Final[re.Pattern[str]] = re.compile(
    r"\b[A-Z]{2}\s?\d{5}(?:-\d{4})?\b|\b[A-Z]{2}\s+\d{6}\b|\b\d{6}\b"
)
_ADDRESS_RE: Final[re.Pattern[str]] = re.compile(
    r"\b\d{1,5}\s+[A-Z][\w.'-]*(?:\s+[A-Z][\w.'-]*){0,3}\s+"
    r"(?:Street|St|Avenue|Ave|Road|Rd|Lane|Ln|Drive|Dr|Boulevard|Blvd|Court|Ct|Way|Suite|Apt)\b",
    re.IGNORECASE,
)

#: Structural vocabulary that must survive substitution, like skills. NER
#: routinely swallows these into an entity - "Senior Engineer, Adobe" became one
#: ORG span in testing, which destroyed the job title, and "B.Tech" was replaced
#: as an organisation. Degrees, role words and section headings are extraction
#: signal, not identifiers.
_STRUCTURAL_GUARD: Final[tuple[str, ...]] = (
    # Degrees and qualifications.
    "B.Tech", "BTech", "B.E.", "B.E", "BE", "B.Sc", "BSc", "B.S.", "B.C.A", "BCA",
    "M.Tech", "MTech", "M.Sc", "MSc", "M.S.", "MBA", "MCA", "Ph.D", "PhD",
    "Bachelor", "Bachelors", "Master", "Masters", "Diploma", "Doctorate",
    # Role words, which carry the job title.
    "Engineer", "Developer", "Analyst", "Manager", "Designer", "Scientist",
    "Architect", "Administrator", "Consultant", "Intern", "Specialist",
    "Lead", "Senior", "Junior", "Associate", "Principal", "Staff", "Head",
    "Director", "Officer", "Technician", "Programmer", "Tester",
    # Section headings.
    "EDUCATION", "Education", "EXPERIENCE", "Experience", "SKILLS", "Skills",
    "PROJECTS", "Projects", "SUMMARY", "Summary", "PROFILE", "Profile",
    "CERTIFICATIONS", "Certifications", "ACHIEVEMENTS", "Achievements",
    "OBJECTIVE", "Objective", "LANGUAGES", "Languages", "INTERESTS",
    "Work History", "Employment History", "Technical Skills",
    "Professional Experience", "Academic Qualifications",
)

#: A resume's opening name line: two or three capitalised words, no digits.
#: NER misses these - a standalone name on its own line has no sentence context
#: - and the name is the single most identifying field in the document, so it
#: is handled explicitly rather than left to the model.
_NAME_LINE_RE: Final[re.Pattern[str]] = re.compile(
    r"^[A-Z][a-z'\-]{1,20}(?:\s+[A-Z]\.?)?(?:\s+[A-Z][a-z'.\-]{1,20}){1,2}$"
)

#: Lines searched for that opening name.
_HEADER_LINES: Final[int] = 4

# --- Surrogate pools. All invented; none is a real organisation or person. ----
_FIRST: Final[tuple[str, ...]] = (
    "Marisol", "Thaddeus", "Orinthia", "Caspian", "Velorie", "Barnaby",
    "Seraphine", "Quillon", "Ondine", "Fennimore", "Calliope", "Rothwell",
    "Isadora", "Emrys", "Lysandra", "Corbin", "Neve", "Alaric",
)
_LAST: Final[tuple[str, ...]] = (
    "Vantreight", "Quillfeather", "Marchetti", "Thornbury", "Castellane",
    "Ravensworth", "Dunmore", "Fairweather", "Holloway", "Pemberton",
    "Ashgrove", "Wintersell", "Brambleton", "Selwyn",
)
_ORGS: Final[tuple[str, ...]] = (
    "Sablefish Networks", "Quillon Research", "Mirepoix Logistics",
    "Tandem Ironworks", "Halberd Analytics", "Orrery Systems",
    "Pelham Dynamics", "Varda Interactive", "Kestrel Technologies",
    "Lumen Data Works", "Ardent Cloud", "Greystone Robotics",
)
_PLACES: Final[tuple[str, ...]] = (
    "Fairhaven", "Northvale", "Cedar Hollow", "Bramblewick", "Stonemarch",
    "Aldermere", "Westcairn", "Thornfield", "Marrowgate", "Eastmoor",
)
_STREETS: Final[tuple[str, ...]] = (
    "Harborside Lane", "Alder Street", "Quarry Road", "Lantern Way",
    "Fennel Avenue", "Brookstone Drive",
)


@dataclass(slots=True)
class SurrogateResult:
    """A substituted document and what was changed.

    Attributes:
        text: The substituted document.
        counts: Replacements per category. Safe to log: counts only.
        mapping_size: Distinct real values replaced.
        year_shift: Whole years every date moved by. Intervals are unchanged.
        protected: Skill spans that were shielded from substitution.
    """

    text: str
    counts: dict[str, int] = field(default_factory=dict)
    mapping_size: int = 0
    year_shift: int = 0
    protected: int = 0

    @property
    def total(self) -> int:
        """Total replacements made."""
        return sum(self.counts.values())


def build_skill_guard(taxonomy: Taxonomy, alias_map: AliasMap) -> list[str]:
    """Return every skill surface that must never be substituted.

    Longest first, so ``machine learning`` shields before ``learning``.
    """
    surfaces: set[str] = set(_STRUCTURAL_GUARD)
    for skill in taxonomy.skills:
        surfaces.update(label for label in skill.all_labels if len(label) >= 2)
    # Every alias the map resolves, not display_forms_for(): that view is for
    # generation, omits matching_only aliases and anything keyed off a
    # non-preferred label, and left 29 of 108 aliases unprotected (D25) -
    # free for NER to substitute as if they were names.
    surfaces.update(alias_map.matching_forms())
    return sorted(surfaces, key=len, reverse=True)


def build_skill_index(taxonomy: Taxonomy, alias_map: AliasMap) -> SurfaceIndex:
    """A reusable index over every protected surface.

    Build this once and pass it to :func:`protected_spans` and
    :func:`substitute`. Rebuilding per document is what made the ESCO-sized
    guard unusable.
    """
    return SurfaceIndex.build(build_skill_guard(taxonomy, alias_map))


def protected_spans(
    document: str, skill_guard: list[str] | SurfaceIndex
) -> list[tuple[int, int]]:
    """Character ranges holding a known skill, which substitution must not touch.

    Still decided by the project's canonical matching rule - the index proposes
    candidates and ``find_evidence`` confirms each one - so a span shielded here
    is exactly a span the extractor would match.

    Args:
        document: Text to scan.
        skill_guard: A :class:`SurfaceIndex`, or a list of surfaces which will
            be indexed on the spot. Pass the index when scanning more than one
            document: scanning per surface took 175 seconds per document
            against ESCO's 99,762 surfaces, roughly 24 hours for the train
            split, versus 5.6 milliseconds through the index.
    """
    index = (
        skill_guard if isinstance(skill_guard, SurfaceIndex)
        else SurfaceIndex.build(skill_guard)
    )
    return index.spans(document)


def _overlaps(start: int, end: int, spans: list[tuple[int, int]]) -> bool:
    """Check whether a span intersects any protected span."""
    return any(start < span_end and span_start < end for span_start, span_end in spans)


def _pick(pool: tuple[str, ...], value: str, seed: str, taken: set[str]) -> str:
    """Choose a pool entry for ``value``, avoiding ones already used.

    Pure hashing collides: in testing two different employers both mapped to
    the same surrogate, which silently merged two organisations into one. The
    hash still decides the starting point, so the choice stays deterministic,
    but it then steps to the first free entry.
    """
    digest = hashlib.sha256(f"{seed}\x00{value.lower()}".encode()).digest()
    start = int.from_bytes(digest[:4], "big") % len(pool)
    for step in range(len(pool)):
        candidate = pool[(start + step) % len(pool)]
        if candidate not in taken:
            return candidate
    # Pool exhausted: suffix to keep surrogates distinct rather than merge.
    return f"{pool[start]} {len(taken)}"


def _document_seed(document: str) -> str:
    """Per-document seed: the same name in two documents gets different fakes."""
    return hashlib.sha256(document.encode()).hexdigest()[:16]


def year_shift_for(document: str) -> int:
    """The whole-year offset for this document: deterministic, never zero."""
    digest = hashlib.sha256(("years" + _document_seed(document)).encode()).digest()
    magnitude = 1 + int.from_bytes(digest[:2], "big") % _MAX_YEAR_SHIFT
    return magnitude if digest[2] % 2 else -magnitude


def shift_years(document: str, offset: int, protected: list[tuple[int, int]]) -> tuple[str, int]:
    """Shift every in-context year by ``offset`` whole years.

    One offset for the whole document, so every interval between two dates -
    and therefore every computed duration - is preserved exactly. Returns the
    new text and the number of years shifted.
    """
    replacements: list[tuple[int, int, str]] = []
    # Collect offsets first so substitutions cannot invalidate later match positions.
    for match in _YEAR_IN_CONTEXT_RE.finditer(document):
        group = next(
            name for name in ("year", "year2", "year3", "year4") if match.group(name)
        )
        start, end = match.span(group)
        if _overlaps(start, end, protected):
            continue
        year = int(match.group(group))
        if not _MIN_YEAR <= year <= _MAX_YEAR:
            continue
        replacements.append((start, end, str(year + offset)))

    for start, end, new in reversed(replacements):
        document = document[:start] + new + document[end:]
    return document, len(replacements)


def substitute(
    document: str,
    skill_guard: list[str] | SurfaceIndex,
    *,
    nlp=None,
) -> SurrogateResult:
    """Replace personal data in ``document`` with consistent invented values.

    Args:
        document: Normalised document text.
        skill_guard: From :func:`build_skill_guard`.
        nlp: A loaded spaCy pipeline for name/place/organisation substitution.
            Omit to run regex substitution and the date shift only.

    Returns:
        A :class:`SurrogateResult`.
    """
    seed = _document_seed(document)
    # Indexed once here: this function scans for protected spans twice, before
    # and after the date shift moves character offsets.
    skill_guard = (
        skill_guard if isinstance(skill_guard, SurfaceIndex)
        else SurfaceIndex.build(skill_guard)
    )
    protected = protected_spans(document, skill_guard)
    counts: dict[str, int] = {}
    mapping: dict[str, str] = {}

    used: dict[str, set[str]] = {}

    def surrogate(kind: str, value: str, pool: tuple[str, ...]) -> str:
        """Assign a stable replacement for a sensitive value."""
        key = f"{kind}:{value.lower().strip()}"
        if key not in mapping:
            taken = used.setdefault(kind, set())
            if kind == "person":
                first = _pick(_FIRST, value, seed, set())
                last = _pick(_LAST, value, seed + "x", taken)
                mapping[key] = f"{first} {last}"
                taken.add(last)
            else:
                chosen = _pick(pool, value, seed, taken)
                mapping[key] = chosen
                taken.add(chosen)
        return mapping[key]

    # Dates first: the year shift reads positions that later edits would move.
    offset = year_shift_for(document)
    document, shifted = shift_years(document, offset, protected)
    if shifted:
        counts["date_shift"] = shifted
    # Positions moved, so protected spans are recomputed against the new text.
    protected = protected_spans(document, skill_guard)

    replacements: list[tuple[int, int, str]] = []

    def plan(start: int, end: int, new: str, kind: str) -> None:
        """Queue a nonoverlapping replacement and count its category."""
        if _overlaps(start, end, protected) or _overlaps(start, end,
                                                         [(s, e) for s, e, _ in replacements]):
            return
        replacements.append((start, end, new))
        counts[kind] = counts.get(kind, 0) + 1

    # The opening name line, handled before NER because NER misses it: a name
    # alone on a line has no sentence context to classify.
    offset_in_doc = 0
    for line_number, line in enumerate(document.split("\n")):
        if line_number >= _HEADER_LINES:
            break
        stripped = line.strip()
        if stripped and _NAME_LINE_RE.match(stripped) and not _overlaps(
            offset_in_doc, offset_in_doc + len(line), protected
        ):
            start = offset_in_doc + line.index(stripped)
            plan(start, start + len(stripped),
                 surrogate("person", stripped, _FIRST), "person")
            break
        offset_in_doc += len(line) + 1

    # Structured identifiers, most specific pattern first.
    for match in _EMAIL_RE.finditer(document):
        local = surrogate("person", match.group(), _FIRST).lower().replace(" ", ".")
        plan(*match.span(), f"{local}@example.com", "email")
    for match in _URL_RE.finditer(document):
        plan(*match.span(), "https://example.com/profile", "url")
    for match in _ADDRESS_RE.finditer(document):
        plan(*match.span(), f"12 {surrogate('street', match.group(), _STREETS)}", "address")
    for match in _PHONE_RE.finditer(document):
        plan(*match.span(), "555-0142", "phone")
    for match in _POSTCODE_RE.finditer(document):
        plan(*match.span(), "XX 00000", "postcode")

    def trim_to_unprotected(start: int, end: int) -> list[tuple[int, int]]:
        """Split a span around any protected ranges inside it.

        NER spans routinely straddle protected text: "Engineer, Adobe" came
        back as one ORG, and skipping the whole span because "Engineer" is
        protected left the employer name in place. Trimming substitutes the
        identifying half and preserves the structural half.
        """
        pieces = [(start, end)]
        for guard_start, guard_end in protected:
            next_pieces: list[tuple[int, int]] = []
            for piece_start, piece_end in pieces:
                if guard_end <= piece_start or guard_start >= piece_end:
                    next_pieces.append((piece_start, piece_end))
                    continue
                if piece_start < guard_start:
                    next_pieces.append((piece_start, guard_start))
                if guard_end < piece_end:
                    next_pieces.append((guard_end, piece_end))
            pieces = next_pieces
        # Keep only pieces that still look like a name: at least two
        # characters and containing a capital letter.
        kept: list[tuple[int, int]] = []
        for piece_start, piece_end in pieces:
            text = document[piece_start:piece_end]
            stripped = text.strip(" ,.;:|-\n\t")
            if len(stripped) < 2 or not any(c.isupper() for c in stripped):
                continue
            lead = text.index(stripped)
            kept.append((piece_start + lead, piece_start + lead + len(stripped)))
        return kept

    # Names, places and organisations, which only NER can find.
    if nlp is not None:
        for entity in nlp(document).ents:
            if entity.label_ not in SUBSTITUTED_LABELS:
                continue
            if entity.label_ == "PERSON":
                pool, kind = _FIRST, "person"
            elif entity.label_ in {"GPE", "LOC", "FAC"}:
                pool, kind = _PLACES, "place"
            else:
                pool, kind = _ORGS, "org"
            for piece_start, piece_end in trim_to_unprotected(
                entity.start_char, entity.end_char
            ):
                piece = document[piece_start:piece_end]
                plan(piece_start, piece_end, surrogate(kind, piece, pool), kind)

    for start, end, new in sorted(replacements, reverse=True):
        document = document[:start] + new + document[end:]

    # Sweep: once a value is known to be a name, place or organisation, every
    # remaining occurrence of it is replaced with the same surrogate. NER tags
    # one mention and misses another - a name in a header was substituted while
    # the same name in a later reference line survived - and a single surviving
    # occurrence defeats the whole substitution.
    protected = protected_spans(document, skill_guard)
    for key, replacement in mapping.items():
        kind, _, original = key.partition(":")
        if len(original) < 3 or original == replacement.lower():
            continue
        pattern = re.compile(rf"(?<![\w]){re.escape(original)}(?![\w])", re.IGNORECASE)
        sweep: list[tuple[int, int]] = [
            match.span()
            for match in pattern.finditer(document)
            if not _overlaps(*match.span(), protected)
        ]
        for start, end in reversed(sweep):
            document = document[:start] + replacement + document[end:]
        if sweep:
            counts["sweep"] = counts.get("sweep", 0) + len(sweep)

    return SurrogateResult(
        text=document,
        counts=counts,
        mapping_size=len(mapping),
        year_shift=offset,
        protected=len(protected),
    )
