"""DOCX text extraction via python-docx."""

from __future__ import annotations

import io
from pathlib import Path

import docx
from docx.document import Document
from docx.table import Table
from docx.text.paragraph import Paragraph

from app.parsing.base import ExtractionError, RawDocument, SourceFormat


def _table_lines(table: Table) -> list[str]:
    """Flatten a table to one tab-separated line per row.

    Two-column tables are a very common resume layout (label on the left, dates
    or detail on the right). ``python-docx`` keeps table text out of
    ``document.paragraphs`` entirely, so ignoring tables would silently drop
    whole sections.
    """
    lines: list[str] = []
    for row in table.rows:
        cells = [cell.text.strip() for cell in row.cells]
        # Deduplicate horizontally merged cells, which repeat their text.
        deduped: list[str] = [
            cell for index, cell in enumerate(cells) if index == 0 or cell != cells[index - 1]
        ]
        line = "\t".join(cell for cell in deduped if cell)
        if line:
            lines.append(line)
    return lines


def _iter_block_text(document: Document) -> list[str]:
    """Yield paragraph and table text in document order.

    Order matters: the section segmenter relies on a heading preceding its
    content, so reading all paragraphs and then all tables would scramble it.
    """
    lines: list[str] = []
    for child in document.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            # The public API preserves inline breaks and tabs as separators.
            text = Paragraph(child, document).text
            if text.strip():
                lines.append(text)
        elif tag == "tbl":
            lines.extend(_table_lines(Table(child, document)))
    return lines


class DocxExtractor:
    """Extracts text from a .docx file, including table contents."""

    source_format = SourceFormat.DOCX

    def extract(self, path: Path) -> RawDocument:
        """Extract text from a DOCX file; see :meth:`extract_bytes`."""
        try:
            data = path.read_bytes()
        except OSError as exc:
            raise ExtractionError(f"could not read {path.name!r}: {exc}") from exc
        return self.extract_bytes(data, path.name)

    def extract_bytes(self, data: bytes, name: str = "upload") -> RawDocument:
        """Extract text from DOCX bytes held in memory.

        Raises:
            ExtractionError: If the file is not a readable DOCX. Legacy ``.doc``
                is a different, unsupported binary format.
        """
        try:
            document = docx.Document(io.BytesIO(data))
            # Walk paragraphs and table cells in their document order.
            lines = _iter_block_text(document)
        except Exception as exc:
            raise ExtractionError(f"could not read DOCX {name!r}: {exc}") from exc

        return RawDocument(
            text="\n".join(lines),
            source_format=self.source_format,
            page_count=1,  # DOCX has no fixed pagination before rendering.
            meta={"block_count": len(lines)},
        )
