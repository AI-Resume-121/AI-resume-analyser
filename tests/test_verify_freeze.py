"""Tests for the D26 freeze verifier, on temporary trees only."""

from __future__ import annotations

import hashlib

from scripts import verify_freeze as vf

CONTENT = b"line one\nline two\n"


def make_tree(tmp_path, *, raw: bytes, file_bytes: bytes, lf_rows=True, extra_rows=""):
    """Provide make tree for this test."""
    (tmp_path / "docs").mkdir()
    (tmp_path / "a.py").write_bytes(file_bytes)
    raw_hash = hashlib.sha256(raw).hexdigest()[:16]
    lf = vf.lf_hash(raw)
    doc = ("## D26. Frozen\n\n"
           f"{vf.RAW_TABLE}\n|---|---|\n| `a.py` | `{raw_hash}` |\n\n")
    if lf_rows:
        doc += f"{vf.LF_TABLE}\n|---|---|\n| `a.py` | `{lf}` |\n{extra_rows}\nafter\n"
    (tmp_path / "docs" / "decisions.md").write_text(doc, encoding="utf-8")
    return tmp_path


def test_crlf_and_lf_give_the_same_hash() -> None:
    """Verify crlf and lf give the same hash."""
    assert vf.lf_hash(CONTENT) == vf.lf_hash(CONTENT.replace(b"\n", b"\r\n"))


def test_lf_checkout_matches(tmp_path) -> None:
    """Verify lf checkout matches."""
    root = make_tree(tmp_path, raw=CONTENT, file_bytes=CONTENT)
    assert vf.main(["--root", str(root)]) == 0


def test_crlf_checkout_matches(tmp_path) -> None:
    """Verify crlf checkout matches."""
    root = make_tree(tmp_path, raw=CONTENT, file_bytes=CONTENT.replace(b"\n", b"\r\n"))
    assert vf.main(["--root", str(root)]) == 0


def test_changed_content_is_a_mismatch(tmp_path, capsys) -> None:
    """Verify changed content is a mismatch."""
    root = make_tree(tmp_path, raw=CONTENT, file_bytes=CONTENT + b"edit\n")
    assert vf.main(["--root", str(root)]) == 1
    assert "MISMATCH" in capsys.readouterr().out


def test_missing_ignored_input_is_reported_not_failed(tmp_path, capsys) -> None:
    """Verify missing ignored input is reported not failed."""
    row = f"| `gone.csv` (gitignored) | `{'0' * 16}` |\n"
    root = make_tree(tmp_path, raw=CONTENT, file_bytes=CONTENT, extra_rows=row)
    assert vf.main(["--root", str(root)]) == 0
    assert "1 missing" in capsys.readouterr().out


def test_derive_refuses_when_raw_bytes_drifted(tmp_path, capsys) -> None:
    """Verify derive refuses when raw bytes drifted."""
    root = make_tree(tmp_path, raw=CONTENT, file_bytes=CONTENT + b"edit\n", lf_rows=False)
    assert vf.main(["--derive-lf", "--root", str(root)]) == 1
    assert "refusing" in capsys.readouterr().out


def test_report_never_contains_file_content(tmp_path, capsys) -> None:
    """Verify report never contains file content."""
    root = make_tree(tmp_path, raw=CONTENT, file_bytes=CONTENT)
    vf.main(["--root", str(root)])
    assert "line one" not in capsys.readouterr().out
