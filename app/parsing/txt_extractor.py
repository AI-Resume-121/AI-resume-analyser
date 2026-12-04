"""Plain-text extraction with encoding fallback."""

from __future__ import annotations

from codecs import BOM_UTF16_BE, BOM_UTF16_LE, BOM_UTF32_BE, BOM_UTF32_LE
from pathlib import Path

from app.parsing.base import ExtractionError, RawDocument, SourceFormat

#: Tried in order. utf-8-sig strips a BOM, which Windows editors often add;
#: cp1252 catches text saved by older Windows tools.
ENCODINGS = ("utf-8-sig", "utf-8", "cp1252", "latin-1")


class TxtExtractor:
    """Reads a plain-text file, trying several encodings."""

    source_format = SourceFormat.TXT

    def extract(self, path: Path) -> RawDocument:
        """Read ``path`` as text.

        ``latin-1`` is last and cannot fail on any byte sequence, so it acts as
        a guaranteed fallback; the encoding actually used is recorded in meta.
        """
        try:
            data = path.read_bytes()
        except OSError as exc:
            raise ExtractionError(f"could not read {path.name!r}: {exc}") from exc
        return self.extract_bytes(data, path.name)

    def extract_bytes(self, data: bytes, name: str = "upload") -> RawDocument:
        """Decode text bytes held in memory."""

        # UTF-32 LE shares its leading two bytes with UTF-16 LE.
        if data.startswith((BOM_UTF32_LE, BOM_UTF32_BE)):
            encodings = ("utf-32",)
        elif data.startswith((BOM_UTF16_LE, BOM_UTF16_BE)):
            encodings = ("utf-16",)
        else:
            encodings = ENCODINGS

        for encoding in encodings:
            try:
                text = data.decode(encoding)
            except UnicodeDecodeError:
                continue
            if "\x00" in text:
                raise ExtractionError("the TXT file contains binary data")
            return RawDocument(
                text=text,
                source_format=self.source_format,
                page_count=1,
                meta={"encoding": encoding},
            )

        raise ExtractionError(f"could not decode {name!r} with any of {ENCODINGS}")
