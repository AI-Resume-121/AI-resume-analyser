"""Shared types for document extraction."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Protocol, runtime_checkable


class SourceFormat(StrEnum):
    """Input document formats the parser supports."""

    PDF = "pdf"
    DOCX = "docx"
    TXT = "txt"


@dataclass(frozen=True, slots=True)
class RawDocument:
    """Text extracted from a single document, before normalisation.

    Attributes:
        text: Extracted text, pages joined by form feeds for PDFs.
        source_format: Which extractor produced this.
        page_count: Pages for PDF, ``1`` for DOCX/TXT (no pagination available).
        meta: Extractor-specific diagnostics, e.g. empty-page counts. Must never
            contain document text - it is logged.
    """

    text: str
    source_format: SourceFormat
    page_count: int
    meta: dict[str, object] = field(default_factory=dict)

    @property
    def is_empty(self) -> bool:
        """True when extraction produced nothing usable (e.g. a scanned PDF)."""
        return not self.text.strip()


@runtime_checkable
class Extractor(Protocol):
    """Reads one document format into a :class:`RawDocument`."""

    source_format: SourceFormat

    def extract(self, path: Path) -> RawDocument:
        """Extract text from ``path``.

        Raises:
            ExtractionError: If the file is unreadable or malformed.
        """
        ...


class ExtractionError(RuntimeError):
    """Raised when a document cannot be read at all.

    Distinct from an *empty* extraction: a corrupt file is an error, a scanned
    image-only PDF parses fine and legitimately yields no text.
    """
