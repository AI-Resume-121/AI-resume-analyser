"""PDF text extraction via pdfplumber."""

from __future__ import annotations

import io
from pathlib import Path

import pdfplumber

from app.parsing.base import ExtractionError, RawDocument, SourceFormat

#: Pages are joined by form feed so the segmenter can see page boundaries.
PAGE_SEPARATOR = "\f"


class PdfExtractor:
    """Extracts text from a PDF, one page at a time."""

    source_format = SourceFormat.PDF

    def extract(self, path: Path) -> RawDocument:
        """Extract text from a PDF file; see :meth:`extract_bytes`."""
        try:
            data = path.read_bytes()
        except OSError as exc:
            raise ExtractionError(f"could not read {path.name!r}: {exc}") from exc
        return self.extract_bytes(data, path.name)

    def extract_bytes(self, data: bytes, name: str = "upload") -> RawDocument:
        """Extract text from PDF bytes held in memory.

        An image-only (scanned) PDF yields an empty result rather than an error;
        callers check :attr:`RawDocument.is_empty`. OCR is out of scope.
        """
        pages: list[str] = []
        try:
            with pdfplumber.open(io.BytesIO(data)) as pdf:
                for page in pdf.pages:
                    pages.append(page.extract_text() or "")
        except Exception as exc:  # pdfplumber raises a wide variety of errors
            raise ExtractionError(f"could not read PDF {name!r}: {exc}") from exc

        empty_pages = sum(1 for page in pages if not page.strip())
        return RawDocument(
            text=PAGE_SEPARATOR.join(pages),
            source_format=self.source_format,
            page_count=len(pages),
            meta={
                "empty_pages": empty_pages,
                # A PDF with pages but no text at all is almost certainly a scan.
                "likely_scanned": bool(pages) and empty_pages == len(pages),
            },
        )
