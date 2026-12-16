"""User-facing document and score boundaries; synthetic inputs only."""

from io import BytesIO
from zipfile import ZipFile

import docx
import pytest
from pydantic import ValidationError

from app.core.settings import AppSettings
from app.skills import resources, taxonomy
from app.service import DocumentError, ResumeFile, analyze, read_resume


@pytest.fixture(autouse=True)
def seed_only(monkeypatch, tmp_path):
    """Provide seed only for this test."""
    monkeypatch.setattr(taxonomy, "ESCO_CSV_PATH", tmp_path / "not-present.csv")
    resources.get_resources.cache_clear()
    try:
        yield
    finally:
        resources.get_resources.cache_clear()


def offline(resume, jd):
    """Provide offline for this test."""
    return analyze(resume, jd, "rule", settings=AppSettings(offline_demo=True))


@pytest.mark.parametrize("encoding", ["utf-8-sig", "utf-16", "utf-32", "cp1252"])
def test_text_encodings_use_correct_skill_boundaries(encoding):
    """Verify text encodings use correct skill boundaries."""
    resume = ResumeFile("Skills: Python — SQL".encode(encoding), "sample.TXT")
    result = offline(resume, "Required: Python, SQL")
    assert result.score == 1
    assert {skill.name for skill in result.matched} == {"Python", "SQL"}


def test_docx_manual_break_and_tab_separate_skills():
    """Verify docx manual break and tab separate skills."""
    document = docx.Document()
    p = document.add_paragraph()
    p.add_run("Python").add_break()
    p.add_run("SQL\tDocker")
    f = BytesIO()
    document.save(f)
    result = offline(ResumeFile(f.getvalue(), "sample.docx"), "Required: Python, SQL, Docker")
    assert result.score == 1
    assert len(result.matched) == 3


def test_aliases_and_duplicates_do_not_inflate_weighted_coverage():
    """Verify aliases and duplicates do not inflate weighted coverage."""
    result = offline(
        "Skills: PostgreSQL, K8s, Kubernetes\nExperience: Deployed a Python service to K8s.",
        "Required: PostgreSQL, Python\nNice to have: Kubernetes, Docker",
    )
    assert len(result.matched) == 3
    assert [s.name for s in result.missing] == ["Docker"]
    assert result.score == pytest.approx(0.8333)


@pytest.mark.parametrize(
    ("resume", "jd", "expected", "matched", "missing"),
    [
        ("Skills: Java", "Required: Python, SQL", 0, 0, 2),
        ("Skills: Python", "We are hiring for a role.", None, 0, 0),
        ("Skills: Python, SQL", "Required: Python, SQL", 1, 2, 0),
    ],
)
def test_offline_score_boundaries(resume, jd, expected, matched, missing):
    """Verify offline score boundaries."""
    result = offline(resume, jd)
    assert result.score == expected
    assert result.components.semantic is None
    assert len(result.matched) == matched
    assert len(result.missing) == missing


def test_upload_at_size_limit_and_one_byte_over():
    """Verify upload at size limit and one byte over."""
    settings = AppSettings(max_upload_bytes=6)
    assert read_resume(ResumeFile(b"Python", "resume.txt"), settings) == "Python"
    with pytest.raises(DocumentError, match="larger than"):
        read_resume(ResumeFile(b"Python!", "resume.txt"), settings)


def test_pasted_text_at_character_limit_and_one_over():
    """Verify pasted text at character limit and one over."""
    settings = AppSettings(max_resume_chars=6)
    assert read_resume("Python", settings) == "Python"
    with pytest.raises(DocumentError, match="longer than"):
        read_resume("Pythons", settings)


def test_job_text_at_character_limit_and_one_over():
    """Verify job text at character limit and one over."""
    settings = AppSettings(offline_demo=True, max_jd_chars=6)
    assert analyze("Python", "Python", settings=settings).score == 1
    with pytest.raises(DocumentError, match="job description is longer"):
        analyze("Python", "Pythons", settings=settings)


@pytest.mark.parametrize(
    ("data", "name", "error"),
    [
        (b"", "empty.txt", "no text could be extracted"),
        (b"not a document", "broken.docx", "could not be read"),
        (b"%PDF-1.4\nnot a PDF", "broken.pdf", "PDF could not be opened"),
        (b"\x89PNG\r\n\x1a\n\x00\x00Python", "renamed.txt", "could not be read"),
    ],
)
def test_bad_upload_has_a_friendly_error(data, name, error):
    """Verify bad upload has a friendly error."""
    with pytest.raises(DocumentError, match=error):
        offline(ResumeFile(data, name), "Required: Python")


def test_zip_is_not_treated_as_plain_text():
    """Verify zip is not treated as plain text."""
    f = BytesIO()
    with ZipFile(f, "w") as z:
        z.writestr("notes.txt", "Python")
    with pytest.raises(DocumentError, match="could not be read"):
        offline(ResumeFile(f.getvalue(), "notes.txt"), "Required: Python")


@pytest.mark.parametrize(
    "options",
    [
        {"score_alpha": 0.9, "score_beta": 0.9},
        {"score_alpha": 0, "score_beta": 0},
        {"weight_required": float("inf")},
        {"chunk_tokens": 40, "chunk_overlap": 40},
        {"chunk_tokens": 39, "chunk_overlap": 40},
    ],
)
def test_invalid_settings_are_rejected_before_analysis(options):
    """Verify invalid settings are rejected before analysis."""
    with pytest.raises(ValidationError):
        AppSettings(**options)


def test_valid_nondefault_settings_and_zero_overlap():
    """Verify valid nondefault settings and zero overlap."""
    assert AppSettings(score_alpha=0.2, score_beta=0.8, chunk_overlap=0).chunk_overlap == 0


def pdf_with_pages(count):
    # Tiny vector PDF with embedded text and no third-party test fixture.
    """Provide pdf with pages for this test."""
    pages = [4 + i for i in range(count)]
    stream = b"BT /F1 12 Tf 30 700 Td (Skills: Python and SQL) Tj ET"
    kids = " ".join(f"{i} 0 R" for i in pages)
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {count} >>".encode(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    content_id = len(objs) + count + 1
    objs.extend(
        f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_id} 0 R >>".encode()
        for _ in pages
    )
    objs.append(f"<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"\nendstream")
    data = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, obj in enumerate(objs, 1):
        offsets.append(len(data))
        data.extend(f"{number} 0 obj\n".encode() + obj + b"\nendobj\n")
    xref = len(data)
    data.extend(f"xref\n0 {len(offsets) + 1}\n0000000000 65535 f \n".encode())
    for offset in offsets:
        data.extend(f"{offset:010d} 00000 n \n".encode())
    data.extend(f"trailer\n<< /Root 1 0 R /Size {len(offsets) + 1} >>\n"
                f"startxref\n{xref}\n%%EOF\n".encode())
    return bytes(data)


def test_pdf_text_extraction_at_exact_page_cap():
    """Verify pdf text extraction at exact page cap."""
    result = offline(ResumeFile(pdf_with_pages(10), "resume.pdf"), "Required: Python, SQL")
    assert result.score == 1
    assert len(result.matched) == 2


def test_mislabeled_pdf_still_enforces_page_cap():
    """Verify mislabeled pdf still enforces page cap."""
    resume = ResumeFile(pdf_with_pages(11), "resume.txt")
    with pytest.raises(DocumentError, match="PDF has 11 pages; the limit is 10"):
        offline(resume, "Required: Python")


@pytest.mark.parametrize(
    ("source", "resume", "jd", "error"),
    [
        ("Upload a file", "", "Python", "Please upload a resume file."),
        ("Paste text", " ", "Python", "Please paste the resume text."),
        ("Paste text", "Python", " ", "Please paste the job description."),
    ],
)
def test_streamlit_form_rejects_incomplete_submissions(monkeypatch, source, resume, jd, error):
    """Verify streamlit form rejects incomplete submissions."""
    from pathlib import Path

    from app.core.settings import get_app_settings

    testing = pytest.importorskip("streamlit.testing.v1")
    monkeypatch.setenv("APP_OFFLINE_DEMO", "true")
    get_app_settings.cache_clear()
    try:
        path = Path(__file__).resolve().parents[1] / "app/ui/streamlit_app.py"
        page = testing.AppTest.from_file(str(path)).run()
        page.radio[0].set_value(source)
        page.text_area[0].input(resume)
        page.text_area[1].input(jd)
        page.checkbox[0].set_value(True)
        page.button[0].click().run()
        assert not page.exception
        assert [e.value for e in page.error] == [error]
        assert not page.metric
    finally:
        get_app_settings.cache_clear()
