"""Chooses an extractor from file content, not just the filename."""

from __future__ import annotations

from pathlib import Path
from typing import Final

from app.parsing.base import ExtractionError, Extractor, RawDocument, SourceFormat
from app.parsing.docx_extractor import DocxExtractor
from app.parsing.pdf_extractor import PdfExtractor
from app.parsing.txt_extractor import TxtExtractor

_EXTENSION_MAP: Final[dict[str, SourceFormat]] = {
    ".pdf": SourceFormat.PDF,
    ".docx": SourceFormat.DOCX,
    ".txt": SourceFormat.TXT,
    ".md": SourceFormat.TXT,
}

#: Leading bytes that identify a format regardless of extension. DOCX is a ZIP
#: container, so "PK" is necessary but not sufficient - it is confirmed by
#: looking for the word/ entry below.
_PDF_MAGIC: Final[bytes] = b"%PDF-"
_ZIP_MAGIC: Final[bytes] = b"PK\x03\x04"


def sniff_format(path: Path) -> SourceFormat:
    """Determine a file's format from its magic bytes, falling back to extension.

    Content wins over extension because an uploaded file's name is user-supplied
    and routinely wrong - a PDF saved as ``resume.txt`` would otherwise be
    decoded as mojibake instead of parsed.

    Raises:
        ExtractionError: If the format cannot be determined.
    """
    try:
        header = path.read_bytes()[:2048]
    except OSError as exc:
        raise ExtractionError(f"could not read {path.name!r}: {exc}") from exc

    if header.startswith(_PDF_MAGIC):
        return SourceFormat.PDF
    if header.startswith(_ZIP_MAGIC):
        # A DOCX always stores word/document.xml; a plain ZIP does not.
        if b"word/" in header or b"[Content_Types].xml" in header:
            return SourceFormat.DOCX
        raise ExtractionError(f"{path.name!r} is a ZIP archive but not a DOCX")

    suffix = path.suffix.lower()
    if suffix in _EXTENSION_MAP:
        return _EXTENSION_MAP[suffix]

    raise ExtractionError(
        f"unsupported file {path.name!r}: not a PDF or DOCX, and extension "
        f"{suffix or '(none)'} is not one of {sorted(_EXTENSION_MAP)}"
    )


def get_extractor(source_format: SourceFormat) -> Extractor:
    """Return the extractor for ``source_format``."""
    match source_format:
        case SourceFormat.PDF:
            return PdfExtractor()
        case SourceFormat.DOCX:
            return DocxExtractor()
        case SourceFormat.TXT:
            return TxtExtractor()


def sniff_bytes(data: bytes, filename: str) -> SourceFormat:
    """:func:`sniff_format` for bytes held in memory (an upload)."""
    header = data[:2048]
    # Trust file signatures before the upload's claimed extension.
    if header.startswith(_PDF_MAGIC):
        return SourceFormat.PDF
    if header.startswith(_ZIP_MAGIC):
        if b"word/" in header or b"[Content_Types].xml" in header:
            return SourceFormat.DOCX
        raise ExtractionError(f"{filename!r} is a ZIP archive but not a DOCX")
    suffix = Path(filename).suffix.lower()
    if suffix in _EXTENSION_MAP:
        return _EXTENSION_MAP[suffix]
    raise ExtractionError(
        f"unsupported file {filename!r}: not a PDF or DOCX, and extension "
        f"{suffix or '(none)'} is not one of {sorted(_EXTENSION_MAP)}"
    )


def extract_bytes(data: bytes, filename: str) -> RawDocument:
    """Sniff and extract an in-memory upload; nothing is written to disk."""
    return get_extractor(sniff_bytes(data, filename)).extract_bytes(data, filename)


def extract_document(path: Path) -> RawDocument:
    """Sniff ``path``'s format and extract its text."""
    return get_extractor(sniff_format(path)).extract(path)
