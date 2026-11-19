"""Recovers character offsets from a quoted snippet.

Shared by the free-form generator (the model quotes evidence, it never counts
characters) and the test-split review tool (a human edits evidence *text*, not
offsets, because hand-maintaining offsets is error-prone and tedious).
"""

from __future__ import annotations

import re


class SpanNotFound(ValueError):
    """Raised when a quote cannot be located in the document."""


def locate_span(document: str, quote: str, *, near: int | None = None) -> tuple[int, int]:
    """Find ``quote`` in ``document`` and return ``(start, end)``.

    Tries an exact match first, then a whitespace-insensitive one, because
    quotes are routinely reflowed. When the quote occurs more than once, the
    occurrence closest to ``near`` wins (the previous offset, during review), so
    editing one mention of a repeated skill does not jump to another mention.

    Raises:
        SpanNotFound: If the quote does not occur in the document.
    """
    quote = quote.strip()
    if not quote:
        raise SpanNotFound("empty quote")

    exact = [(m.start(), m.end()) for m in re.finditer(re.escape(quote), document)]
    candidates = exact or [
        (m.start(), m.end())
        for m in re.finditer(r"\s+".join(re.escape(part) for part in quote.split()), document)
    ]
    if not candidates:
        raise SpanNotFound(f"quote not found in document: {quote[:60]!r}")
    if near is None:
        return candidates[0]
    return min(candidates, key=lambda span: abs(span[0] - near))
