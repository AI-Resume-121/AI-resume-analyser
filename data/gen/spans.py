"""Recovers character offsets from a quoted snippet.

Shared by the paired and free-form generators (the model quotes evidence, it
never counts characters) and the label-review tool (a human edits evidence
*text*, not offsets, because hand-maintained offsets are error-prone).

Matching is tried from strictest to most tolerant, and the first strategy that
finds the quote wins:

1. exact text;
2. exact text, any whitespace or hyphen run matching any other;
3. case-insensitive (quotes of three characters or more only);
4. case-insensitive, whitespace/hyphen tolerant.

Case tolerance is not a convenience. A skill written mid-sentence in lowercase
- "experience with time series analysis" - is a genuine mention, and a
case-sensitive locator rejected exactly those. On the first paired run it
recorded 24 "omissions" of which 22 were the skill present in different case,
which made job descriptions (skills mid-sentence) fail at 36% against 92% for
resumes (skills in a list, original casing), and made concept skills look
"implicit" when they were merely lowercase.

Every match is bounded by non-alphanumerics, so ``C`` cannot match inside
``Collaborated`` and ``Java`` cannot match inside ``JavaScript``. Quotes under
three characters stay case-sensitive: case-insensitive ``r`` or ``c`` would match
far too much.
"""

from __future__ import annotations

import re
from typing import Final

#: Shortest quote allowed to match case-insensitively.
MIN_CASE_INSENSITIVE_CHARS: Final[int] = 3

_SEPARATORS: Final[re.Pattern[str]] = re.compile(r"[\s\-]+")


class SpanNotFound(ValueError):
    """Raised when a quote cannot be located in the document."""


def _compile(quote: str, *, tolerant: bool, ignore_case: bool) -> re.Pattern[str]:
    """Build the search pattern for one matching strategy."""
    if tolerant:
        parts = [re.escape(part) for part in _SEPARATORS.split(quote) if part]
        body = r"[\s\-]+".join(parts)
    else:
        body = re.escape(quote)
    # Word boundaries only where the quote itself starts or ends with a word
    # character: "C++" and ".NET" must still match at their symbol edges.
    before = r"(?<![A-Za-z0-9])" if quote[0].isalnum() else ""
    after = r"(?![A-Za-z0-9])" if quote[-1].isalnum() else ""
    return re.compile(before + body + after, re.IGNORECASE if ignore_case else 0)


def locate_span(document: str, quote: str, *, near: int | None = None) -> tuple[int, int]:
    """Find ``quote`` in ``document`` and return ``(start, end)``.

    When the quote occurs more than once, the occurrence closest to ``near``
    wins (the previous offset, during review), so editing one mention of a
    repeated skill does not jump to another mention.

    Raises:
        SpanNotFound: If no strategy locates the quote.
    """
    quote = quote.strip()
    if not quote:
        raise SpanNotFound("empty quote")

    strategies = [(False, False), (True, False)]
    if len(quote) >= MIN_CASE_INSENSITIVE_CHARS:
        strategies += [(False, True), (True, True)]

    for tolerant, ignore_case in strategies:
        pattern = _compile(quote, tolerant=tolerant, ignore_case=ignore_case)
        candidates = [(m.start(), m.end()) for m in pattern.finditer(document)]
        if candidates:
            if near is None:
                return candidates[0]
            return min(candidates, key=lambda span: abs(span[0] - near))

    raise SpanNotFound(f"quote not found in document: {quote[:60]!r}")
