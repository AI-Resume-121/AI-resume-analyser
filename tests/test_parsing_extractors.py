"""Tests for document extraction and format dispatch."""

from __future__ import annotations

import zipfile
from pathlib import Path

import docx
import pytest

from app.parsing.base import ExtractionError, SourceFormat
from app.parsing.dispatch import extract_document, get_extractor, sniff_format
from app.parsing.txt_extractor import TxtExtractor


def test_txt_extraction(tmp_txt_file: Path) -> None:
    """Verify txt extraction."""
    document = extract_document(tmp_txt_file)
    assert document.source_format is SourceFormat.TXT
    assert "TECHNICAL SKILLS" in document.text
    assert document.page_count == 1
    assert not document.is_empty


@pytest.mark.parametrize(
    ("encoding", "expected"),
    [("utf-8", "Café Résumé"), ("utf-8-sig", "Café Résumé"), ("cp1252", "Café Résumé")],
)
def test_txt_encoding_fallback(tmp_path: Path, encoding: str, expected: str) -> None:
    """Verify txt encoding fallback."""
    path = tmp_path / "r.txt"
    path.write_bytes(expected.encode(encoding))
    assert expected in TxtExtractor().extract(path).text


def test_txt_records_which_encoding_worked(tmp_path: Path) -> None:
    """Verify txt records which encoding worked."""
    path = tmp_path / "r.txt"
    path.write_bytes("plain".encode("utf-8"))
    assert TxtExtractor().extract(path).meta["encoding"] == "utf-8-sig"


def test_undecodable_bytes_fall_back_to_latin1(tmp_path: Path) -> None:
    """Verify undecodable bytes fall back to latin1."""
    path = tmp_path / "r.txt"
    path.write_bytes(bytes([0x80, 0x81, 0xFF, 0xFE]))
    # latin-1 cannot fail, so extraction succeeds rather than raising.
    assert TxtExtractor().extract(path).meta["encoding"] in {"cp1252", "latin-1"}


def test_docx_extraction(tmp_path: Path) -> None:
    """Verify docx extraction."""
    path = tmp_path / "resume.docx"
    document = docx.Document()
    document.add_paragraph("TECHNICAL SKILLS")
    document.add_paragraph("Python, Docker")
    document.save(path)

    extracted = extract_document(path)
    assert extracted.source_format is SourceFormat.DOCX
    assert "TECHNICAL SKILLS" in extracted.text
    assert "Python, Docker" in extracted.text


def test_docx_table_contents_are_extracted(tmp_path: Path) -> None:
    """Two-column tables are a common resume layout.

    python-docx keeps table text out of document.paragraphs entirely, so an
    extractor that only walks paragraphs silently drops whole sections.
    """
    path = tmp_path / "table.docx"
    document = docx.Document()
    document.add_paragraph("EXPERIENCE")
    table = document.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "Backend Developer"
    table.rows[0].cells[1].text = "2022 - 2024"
    document.save(path)

    text = extract_document(path).text
    assert "Backend Developer" in text
    assert "2022 - 2024" in text


def test_docx_preserves_document_order(tmp_path: Path) -> None:
    # The segmenter needs a heading to precede its content.
    """Verify docx preserves document order."""
    path = tmp_path / "order.docx"
    document = docx.Document()
    document.add_paragraph("SKILLS")
    table = document.add_table(rows=1, cols=1)
    table.rows[0].cells[0].text = "Python"
    document.add_paragraph("EDUCATION")
    document.save(path)

    text = extract_document(path).text
    assert text.index("SKILLS") < text.index("Python") < text.index("EDUCATION")


def test_format_is_sniffed_from_content_not_extension(tmp_path: Path) -> None:
    """An uploaded file's name is user-supplied and routinely wrong."""
    mislabelled = tmp_path / "resume.txt"
    mislabelled.write_bytes(b"%PDF-1.4\n%fake trailer\n")
    assert sniff_format(mislabelled) is SourceFormat.PDF


def test_docx_mislabelled_as_txt_is_detected(tmp_path: Path) -> None:
    """Verify docx mislabelled as txt is detected."""
    real = tmp_path / "real.docx"
    docx.Document().save(real)
    mislabelled = tmp_path / "resume.txt"
    mislabelled.write_bytes(real.read_bytes())
    assert sniff_format(mislabelled) is SourceFormat.DOCX


def test_plain_zip_is_rejected(tmp_path: Path) -> None:
    """Verify plain zip is rejected."""
    path = tmp_path / "archive.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("notes.txt", "hello")
    with pytest.raises(ExtractionError, match="not a DOCX"):
        sniff_format(path)


def test_unsupported_extension_is_rejected(tmp_path: Path) -> None:
    """Verify unsupported extension is rejected."""
    path = tmp_path / "resume.rtf"
    path.write_bytes(b"{\\rtf1}")
    with pytest.raises(ExtractionError, match="unsupported file"):
        sniff_format(path)


def test_markdown_is_treated_as_text(tmp_path: Path) -> None:
    """Verify markdown is treated as text."""
    path = tmp_path / "resume.md"
    path.write_text("# SKILLS\nPython", encoding="utf-8")
    assert sniff_format(path) is SourceFormat.TXT


def test_missing_file_raises_extraction_error(tmp_path: Path) -> None:
    """Verify missing file raises extraction error."""
    with pytest.raises(ExtractionError):
        sniff_format(tmp_path / "nope.txt")


def test_corrupt_docx_raises_extraction_error(tmp_path: Path) -> None:
    """Verify corrupt docx raises extraction error."""
    path = tmp_path / "broken.docx"
    # Valid ZIP header so it dispatches to DOCX, but not a real DOCX.
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("word/nonsense.xml", "<not-a-document/>")
    with pytest.raises(ExtractionError, match="could not read DOCX"):
        extract_document(path)


@pytest.mark.parametrize(
    ("source_format", "expected_attr"),
    [
        (SourceFormat.PDF, SourceFormat.PDF),
        (SourceFormat.DOCX, SourceFormat.DOCX),
        (SourceFormat.TXT, SourceFormat.TXT),
    ],
)
def test_every_format_has_an_extractor(
    source_format: SourceFormat, expected_attr: SourceFormat
) -> None:
    """Verify every format has an extractor."""
    assert get_extractor(source_format).source_format is expected_attr
