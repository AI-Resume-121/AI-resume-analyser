"""THE canonical rule for deciding whether an evidence quote occurs in a document.

One rule, one module, three callers:

* the dataset locator, which turns a quoted snippet into character offsets
  (``data/gen/spans.py``);
* the hallucinated-skill metric, which asks whether a predicted skill's evidence
  occurs in the input at all (``app.llm.schema.ungrounded_skills``);
* the label-review tool, which recomputes offsets after a human edits a quote.

They must agree. If the metric were stricter than the locator, a span the
dataset accepted would be scored as a hallucination and the hallucination rate
would measure a disagreement between two of our own functions. If it were more
lenient, fabricated evidence would pass. So the rule lives here and nowhere
else.

The rule, strictest strategy first; the first one that matches wins:

1. exact text;
2. exact text with any whitespace or hyphen run matching any other;
3. case-insensitive, for quotes of :data:`MIN_CASE_INSENSITIVE_CHARS` or more;
4. case-insensitive and whitespace/hyphen tolerant.

**Case tolerance** is required, not a convenience: a skill written mid-sentence
("experience with time series analysis") is a real mention, and a
case-sensitive rule rejected exactly those. On the first paired generation run
22 of 24 recorded "omissions" were this, which depressed job-description yield
to 36% against 92% for resumes.

**Word bounds** stop a short skill matching inside a longer word - ``C`` inside
``Collaborated``, ``Java`` inside ``JavaScript``. Bounds apply only at an end of
the quote that is alphanumeric, so ``C++`` and ``.NET`` still match at their
symbol edges.

**Short, purely alphanumeric quotes stay case-sensitive.** Case-insensitive
``r`` or ``c`` would match far too much. A short quote containing a symbol is
exempt: ``C#`` and ``C++`` are self-anchoring, because the symbol cannot occur
inside an ordinary word, so matching ``c#`` in lowercase prose is safe and
necessary.

The residual risk is that a short alphanumeric skill still matches an unrelated
single letter in the right case - ``R`` in "R&D", ``Go`` in "Go to market". No
rule fixes that without context, so :func:`is_short_skill` marks these for human
review instead of pretending it is solved.
"""

from __future__ import annotations

import re
from typing import Final

#: Shortest quote allowed to match case-insensitively.
MIN_CASE_INSENSITIVE_CHARS: Final[int] = 3

_SEPARATORS: Final[re.Pattern[str]] = re.compile(r"[\s\-]+")


class EvidenceNotFound(ValueError):
    """Raised when a quote cannot be located in a document."""


def _is_self_anchoring(quote: str) -> bool:
    """True when ``quote`` contains a character no ordinary word contains.

    ``C#`` and ``.NET`` cannot be matched inside a word, so they are safe to
    match case-insensitively however short they are.
    """
    return any(not char.isalnum() and not char.isspace() for char in quote)


def is_short_skill(name: str) -> bool:
    """True when ``name`` is short, alphanumeric, and so matched case-sensitively.

    These are the skills whose spans a human should check - ``C``, ``R``, ``Go``
    - because the right single letter in an unrelated word still matches.
    ``C#`` and ``C++`` are not flagged: their symbols anchor them.
    """
    cleaned = name.strip()
    return len(cleaned) < MIN_CASE_INSENSITIVE_CHARS and not _is_self_anchoring(cleaned)


def _compile(quote: str, *, tolerant: bool, ignore_case: bool) -> re.Pattern[str]:
    """Build the search pattern for one matching strategy."""
    if tolerant:
        parts = [re.escape(part) for part in _SEPARATORS.split(quote) if part]
        body = r"[\s\-]+".join(parts)
    else:
        body = re.escape(quote)
    before = r"(?<![A-Za-z0-9])" if quote[0].isalnum() else ""
    after = r"(?![A-Za-z0-9])" if quote[-1].isalnum() else ""
    return re.compile(before + body + after, re.IGNORECASE if ignore_case else 0)


def _strategies(quote: str) -> list[tuple[bool, bool]]:
    """``(tolerant, ignore_case)`` pairs to try, strictest first."""
    strategies = [(False, False), (True, False)]
    if len(quote) >= MIN_CASE_INSENSITIVE_CHARS or _is_self_anchoring(quote):
        strategies += [(False, True), (True, True)]
    return strategies


def find_evidence(document: str, quote: str) -> list[tuple[int, int]]:
    """Every match of ``quote`` in ``document`` under the first strategy that hits.

    The quote is normalised exactly as documents are, because a model that types
    a curly apostrophe in its evidence while the document holds a straight one
    is not inventing anything - it is a typographic difference, and the
    document side has already been normalised. Offsets are still returned
    against the document, and callers store the document's own text, so no
    normalised quote ever reaches the dataset.

    Returns an empty list when no strategy matches.
    """
    from app.parsing.normalizer import normalize_text

    quote = normalize_text(quote).strip()
    if not quote:
        return []
    # Stop at the first matching strategy to avoid weaker matches overriding exact ones.
    for tolerant, ignore_case in _strategies(quote):
        pattern = _compile(quote, tolerant=tolerant, ignore_case=ignore_case)
        matches = [(m.start(), m.end()) for m in pattern.finditer(document)]
        if matches:
            return matches
    return []


def locate_evidence(document: str, quote: str, *, near: int | None = None) -> tuple[int, int]:
    """Return ``(start, end)`` for ``quote`` in ``document``.

    When the quote occurs more than once, the occurrence closest to ``near``
    wins, so editing one mention of a repeated skill does not jump to another.

    Raises:
        EvidenceNotFound: If no strategy locates the quote.
    """
    matches = find_evidence(document, quote)
    if not matches:
        raise EvidenceNotFound(f"quote not found in document: {quote.strip()[:60]!r}")
    if near is None:
        return matches[0]
    # Repeated quotations are disambiguated by the caller's approximate offset.
    return min(matches, key=lambda span: abs(span[0] - near))


def evidence_occurs(document: str, quote: str) -> bool:
    """True when ``quote`` occurs in ``document`` under the canonical rule.

    The grounding test behind the hallucinated-skill metric.
    """
    return bool(find_evidence(document, quote))
