"""The extractor protocol shared by the three backends.

An extractor turns one normalised document into skill mentions. Every
mention carries character offsets into that exact document, so evidence is
always a real substring rather than a model's paraphrase, and its key comes
from the scorer's ``canonical_key`` so all backends agree on identity.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

DocumentKind = Literal["resume", "job"]

#: Characters of surrounding text kept in an evidence quote, each side.
QUOTE_CONTEXT = 60


@dataclass(frozen=True, slots=True)
class Mention:
    """One skill found in a document.

    Attributes:
        key: Canonical skill key (taxonomy id, or the normalised surface).
        name: The skill as written in the document.
        start: Start offset of the mention in the document.
        end: End offset.
        quote: The evidence shown to the user: the mention with its line
            context, always a verbatim substring of the document.
    """

    key: str
    name: str
    start: int
    end: int
    quote: str


class ExtractorUnavailable(RuntimeError):
    """This backend cannot run now; the service falls back to the next one.

    Raised for: an API failure or timeout, a spend cap, a missing checkpoint,
    an unconfigured gateway, or an unparseable model reply. The message is a
    short reason for the warnings list and never contains document text.
    """


@runtime_checkable
class Extractor(Protocol):
    """A skill extraction backend."""

    name: str

    def extract(self, text: str, kind: DocumentKind) -> list[Mention]:
        """Mentions in ``text``, in document order.

        Raises:
            ExtractorUnavailable: When the backend cannot produce a result.
        """
        ...


def evidence_quote(text: str, start: int, end: int, context: int = QUOTE_CONTEXT) -> str:
    """The mention plus up to ``context`` characters each side, within its line."""
    line_start = text.rfind("\n", 0, start) + 1
    line_end = text.find("\n", end)
    line_end = len(text) if line_end < 0 else line_end
    lo = max(line_start, start - context)
    hi = min(line_end, end + context)
    return text[lo:hi].strip()
