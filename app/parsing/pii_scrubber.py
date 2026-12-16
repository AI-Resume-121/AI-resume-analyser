"""Removes personally identifying and protected-attribute text.

Serves two separate purposes:

1. **Fairness.** Name, gender, age, nationality and photo references must not
   reach the scorer or the LLM, so the score cannot be influenced by them. This
   is enforced structurally, not by convention - see
   ``tests/test_pii_scrubber.py``, which asserts the score is invariant to
   swapping a candidate's name.
2. **Data protection.** Nothing identifying is sent to an external API. Only
   synthetic text is sent at all, but the scrubber runs regardless as a
   second line of defence, including over the Djinni corpus whose anonymisation
   method is undocumented.

Scrubbing replaces each match with a fixed-width placeholder so that character
offsets stay *stable* where possible; where length differs, callers must
re-derive spans against the scrubbed text. :func:`scrub` reports whether offsets
were preserved.

This is a regex scrubber, not a named-entity model. It reliably catches
structured identifiers (email, phone, URL, DOB, explicit gender/age statements)
and is weaker on free-form names - which is exactly why the limitation is
documented in the README rather than overstated.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Final

_EMAIL_RE: Final[re.Pattern[str]] = re.compile(
    r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"
)

#: Phone numbers, as three explicit shapes rather than one permissive pattern.
#:
#: A looser "digits, separator, digits" rule also matches employment date ranges
#: like "2022-2024", and scrubbing those would destroy the evidence the
#: experience_years field is derived from. So a match must carry a positive
#: signal that it IS a phone number: a country code, a parenthesised area code,
#: or an unbroken run of 10-12 digits.
_PHONE_RE: Final[re.Pattern[str]] = re.compile(
    r"""(?<![\w.])(?:
          \+\d{1,3}[\s.\-]?\d{3,5}[\s.\-]?\d{3,5}(?:[\s.\-]?\d{2,4})?   # +91 98765 43210
        | \(\d{2,5}\)[\s.\-]?\d{3,5}[\s.\-]?\d{3,5}                     # (044) 2345 6789
        | \d{3}[\s.\-]\d{3}[\s.\-]\d{4}                                 # 555-105-0928
        | \d{10,12}                                                     # 9876543210
    )(?![\w.])""",
    re.VERBOSE,
)

_URL_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:https?://|www\.)[^\s<>\"]+|\b(?:linkedin\.com|github\.com)/[^\s<>\"]+",
    re.IGNORECASE,
)

#: Dates of birth and ages, stated explicitly.
_DOB_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:date\s+of\s+birth|d\.?o\.?b\.?|birth\s*date)\b\s*[:\-]?\s*[^\n]{0,24}",
    re.IGNORECASE,
)
_AGE_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:age)\b\s*[:\-]?\s*\d{1,2}\b|\b\d{1,2}\s+years?\s+old\b",
    re.IGNORECASE,
)

#: Protected attributes that occasionally appear on resumes, especially in
#: regions where a "personal details" block is conventional.
_PROTECTED_ATTR_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:gender|sex|marital\s+status|nationality|religion|caste|race|"
    r"ethnicity|civil\s+status)\b\s*[:\-]?\s*[^\n]{0,24}",
    re.IGNORECASE,
)

#: Standalone honorifics and gendered pronouns.
_GENDERED_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:mr|mrs|ms|miss|mx|shri|smt|sri)\.?\s+(?=[A-Z])"
    r"|\b(?:he|she|him|her|his|hers)\b",
    re.IGNORECASE,
)

#: Photo references only with context showing an attached image is meant.
#: Bare "photo" is a skill word on design CVs ("photo editing", "photo
#: retouching"); an earlier, looser rule redacted it on ~1% of the Djinni corpus.
_PHOTO_RE: Final[re.Pattern[str]] = re.compile(
    r"\bpassport[\s\-]?size\s+(?:photo|photograph)s?\b"
    r"|\b(?:headshot|profile\s+picture)\b"
    r"|\b(?:photo|photograph)\s*[:\-]?\s*(?:attached|enclosed|below|above)\b",
    re.IGNORECASE,
)

PLACEHOLDER: Final[str] = "[REDACTED]"

#: Applied in order. Email and URL run before phone so that digit runs inside
#: an address or handle are not mistaken for a phone number.
_RULES: Final[tuple[tuple[str, re.Pattern[str]], ...]] = (
    ("email", _EMAIL_RE),
    ("url", _URL_RE),
    ("dob", _DOB_RE),
    ("age", _AGE_RE),
    ("protected_attribute", _PROTECTED_ATTR_RE),
    ("photo", _PHOTO_RE),
    ("phone", _PHONE_RE),
    ("gendered_term", _GENDERED_RE),
)


@dataclass(frozen=True, slots=True)
class ScrubResult:
    """Scrubbed text plus a per-rule count of what was removed.

    Attributes:
        text: The scrubbed text.
        counts: Rule name -> number of replacements. Safe to log: counts only,
            never the matched content.
        offsets_preserved: True when the scrubbed text is the same length as the
            input, so existing character spans remain valid.
    """

    text: str
    counts: dict[str, int]
    offsets_preserved: bool

    @property
    def total_removed(self) -> int:
        """Total number of redactions across all rules."""
        return sum(self.counts.values())


def scrub(text: str, *, extra_names: tuple[str, ...] = ()) -> ScrubResult:
    """Remove identifying and protected-attribute text.

    Args:
        text: Normalised document text.
        extra_names: Known names to redact literally, case-insensitively. The
            regex rules cannot reliably find arbitrary personal names, so when a
            name is known from elsewhere (a parsed header, or a dataset column)
            it should be passed here rather than hoped for.

    Returns:
        A :class:`ScrubResult`.

    >>> scrub("Email: a.b@x.com, phone +91 98765 43210").counts["email"]
    1
    """
    counts: dict[str, int] = {}
    scrubbed = text

    # Explicitly supplied names are redacted before the generic regex rules.
    for name in extra_names:
        if not name.strip():
            continue
        pattern = re.compile(rf"\b{re.escape(name.strip())}\b", re.IGNORECASE)
        scrubbed, replaced = pattern.subn(PLACEHOLDER, scrubbed)
        if replaced:
            counts["name"] = counts.get("name", 0) + replaced

    for rule_name, pattern in _RULES:
        scrubbed, replaced = pattern.subn(PLACEHOLDER, scrubbed)
        if replaced:
            counts[rule_name] = replaced

    return ScrubResult(
        text=scrubbed,
        counts=counts,
        offsets_preserved=len(scrubbed) == len(text),
    )


def contains_pii(text: str) -> dict[str, int]:
    """Report structured PII found in ``text`` without modifying it.

    Used by ``scripts/pii_scan_djinni.py`` to check empirically whether a corpus
    advertised as anonymised actually is.
    """
    return {
        rule_name: len(pattern.findall(text))
        for rule_name, pattern in _RULES
        if pattern.search(text)
    }
