"""Span location for the data generators.

A thin adapter over :mod:`app.skills.evidence`, which holds the single
canonical matching rule shared with the hallucinated-skill metric. The rule is
documented there; nothing here may diverge from it.

The generator-facing names are kept so callers read naturally in a data-
generation context, and so the dependency runs one way: ``data.gen`` depends on
``app``, never the reverse.
"""

from __future__ import annotations

from app.skills.evidence import (
    MIN_CASE_INSENSITIVE_CHARS,
    EvidenceNotFound,
    is_short_skill,
    locate_evidence,
)

#: Generator-facing alias. Same exception, so ``except SpanNotFound`` and
#: ``except EvidenceNotFound`` catch the same failures.
SpanNotFound = EvidenceNotFound

__all__ = [
    "MIN_CASE_INSENSITIVE_CHARS",
    "SpanNotFound",
    "is_short_skill",
    "locate_span",
]


def locate_span(document: str, quote: str, *, near: int | None = None) -> tuple[int, int]:
    """Find ``quote`` in ``document`` and return ``(start, end)``.

    Raises:
        SpanNotFound: If the quote cannot be located.
    """
    return locate_evidence(document, quote, near=near)
