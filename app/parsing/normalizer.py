"""Text normalisation applied between extraction and every downstream stage.

Resume PDFs are full of typographic debris - ligatures, curly quotes, six kinds
of dash, decorative bullets, soft hyphens, words split across line breaks. All
of it defeats exact string matching, which is what the skill extractor relies
on, so it is cleaned once here rather than worked around in each consumer.

Offsets change during normalisation, so normalise *before* computing any
evidence span. Every span in the project refers to normalised text.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Final

#: Unambiguous decorative list markers. These are never content, so they are
#: stripped wherever they start a line.
_BULLET_SYMBOLS: Final[str] = "•·▪▫◦‣⁃∙●○■□"

#: Ambiguous markers: also legitimate content ("-5% regression", "-2024",
#: "*emphasis*"). Only treated as a bullet when followed by whitespace.
#:
#: ASCII '-' must be here rather than in _BULLET_SYMBOLS because the character
#: substitution above rewrites en/em dashes to '-' BEFORE this runs - so an
#: em-dash bullet arrives at this point already spelled '-'.
_BULLET_AMBIGUOUS: Final[str] = "-*>"

_BULLET_LINE_RE: Final[re.Pattern[str]] = re.compile(
    rf"^[ \t]*(?:[{re.escape(_BULLET_SYMBOLS)}]+|[{re.escape(_BULLET_AMBIGUOUS)}]+(?=[ \t]))[ \t]*",
    re.MULTILINE,
)

#: Characters that normalise to a plain hyphen, space or apostrophe. NFKC
#: handles ligatures and most width variants but leaves dashes and quotes alone.
_CHAR_REPLACEMENTS: Final[dict[str, str]] = {
    "‐": "-", "‑": "-", "‒": "-", "–": "-",
    "—": "-", "―": "-", "−": "-",
    "‘": "'", "’": "'", "‛": "'", "′": "'",
    "“": '"', "”": '"', "„": '"', "″": '"',
    " ": " ", " ": " ", " ": " ", " ": " ",
    " ": " ", " ": " ", " ": " ", "　": " ",
    "…": "...",
    "­": "",   # soft hyphen: a rendering hint, never real content
    "​": "",   # zero-width space
    "‌": "", "‍": "", "﻿": "",
}

_TRANSLATION_TABLE: Final[dict[int, str]] = {
    ord(source): target for source, target in _CHAR_REPLACEMENTS.items()
}

#: A word broken across a line by hyphenation: "experi-\nence" -> "experience".
#: Requires lowercase on both sides so real compounds ("Java-\nScript") and
#: enumerations are left alone.
_LINE_BREAK_HYPHEN_RE: Final[re.Pattern[str]] = re.compile(r"([a-z])-\n([a-z])")

_TRAILING_SPACE_RE: Final[re.Pattern[str]] = re.compile(r"[ \t]+$", re.MULTILINE)
_HORIZONTAL_RUN_RE: Final[re.Pattern[str]] = re.compile(r"[ \t]{2,}")
_BLANK_RUN_RE: Final[re.Pattern[str]] = re.compile(r"\n{3,}")


def normalize_text(text: str) -> str:
    """Normalise extracted document text.

    Applies, in order: Unicode NFKC, character substitution, newline
    canonicalisation, de-hyphenation of line-broken words, bullet-marker
    removal, and whitespace collapsing.

    Line structure is deliberately preserved - the section segmenter needs
    newlines to find headings, so this never joins lines that were separate.

    >>> normalize_text("• Deployed  K8s—clusters")
    'Deployed K8s-clusters'
    >>> normalize_text("experi-\\nence")
    'experience'
    """
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(_TRANSLATION_TABLE)

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Form feeds mark PDF page breaks; keep them as blank lines, not content.
    text = text.replace("\f", "\n\n")

    text = _LINE_BREAK_HYPHEN_RE.sub(r"\1\2", text)
    text = _BULLET_LINE_RE.sub("", text)

    text = _TRAILING_SPACE_RE.sub("", text)
    text = _HORIZONTAL_RUN_RE.sub(" ", text)
    text = _BLANK_RUN_RE.sub("\n\n", text)

    return text.strip()


def collapse_for_matching(text: str) -> str:
    """Lowercase and squash all whitespace, for comparison only.

    Destroys offsets, so this is used for equality tests and cache keys - never
    as the text a span is computed against.

    >>> collapse_for_matching("  Node.JS \\n  Developer ")
    'node.js developer'
    """
    return " ".join(text.lower().split())
