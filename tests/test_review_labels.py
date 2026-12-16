"""Tests for span recovery and the human label-review round trip."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from data.gen.generate_templated import generate
from data.gen.instruct_schema import LabelSource, read_jsonl, write_jsonl
from data.gen.spans import SpanNotFound, locate_span
from scripts.review_labels import apply, export


def test_locate_exact() -> None:
    """Verify locate exact."""
    assert locate_span("SKILLS\nPython, Docker", "Docker") == (15, 21)


def test_locate_tolerates_reflowed_whitespace() -> None:
    """Verify locate tolerates reflowed whitespace."""
    document = "Built services\nin Python daily"
    start, end = locate_span(document, "services in Python")
    assert document[start:end] == "services\nin Python"


def test_locate_prefers_occurrence_nearest_hint() -> None:
    """Verify locate prefers occurrence nearest hint."""
    document = "Python here. Later: Python again."
    assert locate_span(document, "Python", near=25)[0] == 20
    assert locate_span(document, "Python", near=0)[0] == 0


def test_locate_rejects_absent_quote() -> None:
    """Verify locate rejects absent quote."""
    with pytest.raises(SpanNotFound):
        locate_span("SKILLS\nPython", "Kubernetes")


@pytest.fixture
def review_setup(tmp_path: Path) -> tuple[Path, Path]:
    """Provide review setup for this test."""
    labels = tmp_path / "test.jsonl"
    write_jsonl(generate(4, seed=7), labels)
    review_dir = tmp_path / "review"
    export(labels, review_dir, overwrite=False)
    return labels, review_dir


def _edit(review_dir: Path, example_id: str, mutate) -> None:
    """Provide edit for this test."""
    path = review_dir / f"{example_id}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    mutate(data)
    data["reviewed"] = True
    path.write_text(json.dumps(data), encoding="utf-8")


def test_export_writes_document_and_label(review_setup) -> None:
    """Verify export writes document and label."""
    labels, review_dir = review_setup
    first = read_jsonl(labels)[0]
    assert (review_dir / f"{first.id}.txt").read_text(encoding="utf-8") == first.input
    editable = json.loads((review_dir / f"{first.id}.json").read_text(encoding="utf-8"))
    assert editable["reviewed"] is False
    assert "evidence_text" in editable["label"]["skills"][0]


def test_export_never_clobbers_work_in_progress(review_setup) -> None:
    """Verify export never clobbers work in progress."""
    labels, review_dir = review_setup
    first = read_jsonl(labels)[0]
    _edit(review_dir, first.id, lambda d: d.update(notes="my edits"))
    export(labels, review_dir, overwrite=False)
    kept = json.loads((review_dir / f"{first.id}.json").read_text(encoding="utf-8"))
    assert kept["notes"] == "my edits"


def test_apply_marks_reviewed_examples_human_verified(review_setup) -> None:
    """Verify apply marks reviewed examples human verified."""
    labels, review_dir = review_setup
    first = read_jsonl(labels)[0]
    _edit(review_dir, first.id, lambda d: d["label"]["skills"].pop())

    assert apply(labels, review_dir) == 0
    updated = {e.id: e for e in read_jsonl(labels)}
    assert updated[first.id].provenance.human_verified is True
    assert updated[first.id].provenance.label_source is LabelSource.HUMAN_VERIFIED
    assert len(updated[first.id].output["skills"]) == len(first.output["skills"]) - 1
    # Unreviewed examples are untouched.
    others = [e for e in updated.values() if e.id != first.id]
    assert not any(e.provenance.human_verified for e in others)


def test_apply_recomputes_offsets_from_edited_text(review_setup) -> None:
    """Verify apply recomputes offsets from edited text."""
    labels, review_dir = review_setup
    first = read_jsonl(labels)[0]

    def widen(data: dict) -> None:
        """Provide widen for this test."""
        skill = data["label"]["skills"][0]
        # A human lengthens the quote; offsets must follow automatically.
        document = first.input
        start = document.index(skill["evidence_text"], skill["start_hint"])
        line_end = document.find("\n", start)
        skill["evidence_text"] = document[start : line_end if line_end != -1 else None]

    _edit(review_dir, first.id, widen)
    assert apply(labels, review_dir) == 0
    updated = next(e for e in read_jsonl(labels) if e.id == first.id)
    assert updated.spans_are_consistent()


def test_apply_is_all_or_nothing_on_a_bad_quote(review_setup) -> None:
    """Verify apply is all or nothing on a bad quote."""
    labels, review_dir = review_setup
    examples = read_jsonl(labels)
    _edit(review_dir, examples[0].id, lambda d: None)  # valid
    _edit(
        review_dir,
        examples[1].id,
        lambda d: d["label"]["skills"][0].update(evidence_text="text that is not there"),
    )
    before = labels.read_text(encoding="utf-8")

    assert apply(labels, review_dir) == 1
    assert labels.read_text(encoding="utf-8") == before


def test_drop_removes_the_example(review_setup) -> None:
    """Verify drop removes the example."""
    labels, review_dir = review_setup
    first = read_jsonl(labels)[0]
    _edit(review_dir, first.id, lambda d: d.update(drop=True))
    assert apply(labels, review_dir) == 0
    remaining = [e.id for e in read_jsonl(labels)]
    assert first.id not in remaining
    assert len(remaining) == 3


def test_apply_ignores_edits_to_the_document_file(review_setup) -> None:
    """Verify apply ignores edits to the document file."""
    labels, review_dir = review_setup
    first = read_jsonl(labels)[0]
    (review_dir / f"{first.id}.txt").write_text("tampered", encoding="utf-8")
    _edit(review_dir, first.id, lambda d: None)
    assert apply(labels, review_dir) == 0
    assert next(e for e in read_jsonl(labels) if e.id == first.id).input == first.input


# --- Locator tolerance and boundaries --------------------------------------


def test_locate_is_case_insensitive_for_ordinary_skills() -> None:
    """Regression: 22 of 24 recorded renderer 'omissions' were this case."""
    document = "Must have experience with time series analysis and Python."
    start, end = locate_span(document, "Time series analysis")
    assert document[start:end] == "time series analysis"


def test_locate_prefers_exact_case_when_both_exist() -> None:
    """Verify locate prefers exact case when both exist."""
    document = "python scripts, then Python services"
    start, _ = locate_span(document, "Python")
    assert start == document.index("Python")


def test_locate_tolerates_hyphenation() -> None:
    """Verify locate tolerates hyphenation."""
    document = "Strong test-driven development habits."
    start, end = locate_span(document, "Test driven development")
    assert document[start:end] == "test-driven development"


def test_locate_respects_word_boundaries() -> None:
    """'C' must not match inside 'Collaborated'; 'Java' not inside 'JavaScript'."""
    with pytest.raises(SpanNotFound):
        locate_span("Collaborated on JavaScript services", "C")
    with pytest.raises(SpanNotFound):
        locate_span("Collaborated on JavaScript services", "Java")


def test_locate_matches_symbol_edged_skills() -> None:
    """Verify locate matches symbol edged skills."""
    assert locate_span("Languages: C++, C#", "C++") == (11, 14)
    document = "Built ASP.NET services"
    start, end = locate_span(document, ".NET")
    assert document[start:end] == ".NET"


def test_short_quotes_stay_case_sensitive() -> None:
    # Case-insensitive 'r' or 'c' would match far too much.
    """Verify short quotes stay case sensitive."""
    with pytest.raises(SpanNotFound):
        locate_span("an r-value and a c-string", "R")
    assert locate_span("statistics in R and Python", "R") == (14, 15)


def test_export_flags_short_skill_spans(tmp_path: Path) -> None:
    """C, R and Go are matched case-sensitively, so their spans need a human eye."""
    from app.llm.schema import EvidenceSpan, ExtractedSkill, ResumeExtraction
    from data.gen.instruct_schema import dump_output
    from scripts.review_labels import to_editable

    document = "Languages: R, Python, C++"
    example = generate(1, seed=1)[0]
    example.input = document
    example.output = dump_output(
        ResumeExtraction(
            skills=[
                ExtractedSkill(name="R", evidence_span=EvidenceSpan(start=11, end=12, text="R")),
                ExtractedSkill(name="Python", evidence_span=EvidenceSpan(start=14, end=20, text="Python")),
                ExtractedSkill(name="C++", evidence_span=EvidenceSpan(start=22, end=25, text="C++")),
            ]
        )
    )
    editable = to_editable(example)
    # R only: Python is long enough, C++ is anchored by its symbols.
    assert editable["CHECK_SHORT_SKILL_SPANS"] == ["R"]


def test_export_omits_the_flag_when_no_short_skills(review_setup) -> None:
    """Verify export omits the flag when no short skills."""
    labels, review_dir = review_setup
    import json

    for path in review_dir.glob("*.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        names = [s["name"] for s in data["label"]["skills"]]
        if not any(len(n) < 3 and n.isalnum() for n in names):
            assert "CHECK_SHORT_SKILL_SPANS" not in data
