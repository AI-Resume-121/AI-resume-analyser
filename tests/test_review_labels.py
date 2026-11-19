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
    assert locate_span("SKILLS\nPython, Docker", "Docker") == (15, 21)


def test_locate_tolerates_reflowed_whitespace() -> None:
    document = "Built services\nin Python daily"
    start, end = locate_span(document, "services in Python")
    assert document[start:end] == "services\nin Python"


def test_locate_prefers_occurrence_nearest_hint() -> None:
    document = "Python here. Later: Python again."
    assert locate_span(document, "Python", near=25)[0] == 20
    assert locate_span(document, "Python", near=0)[0] == 0


def test_locate_rejects_absent_quote() -> None:
    with pytest.raises(SpanNotFound):
        locate_span("SKILLS\nPython", "Kubernetes")


@pytest.fixture
def review_setup(tmp_path: Path) -> tuple[Path, Path]:
    labels = tmp_path / "test.jsonl"
    write_jsonl(generate(4, seed=7), labels)
    review_dir = tmp_path / "review"
    export(labels, review_dir, overwrite=False)
    return labels, review_dir


def _edit(review_dir: Path, example_id: str, mutate) -> None:
    path = review_dir / f"{example_id}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    mutate(data)
    data["reviewed"] = True
    path.write_text(json.dumps(data), encoding="utf-8")


def test_export_writes_document_and_label(review_setup) -> None:
    labels, review_dir = review_setup
    first = read_jsonl(labels)[0]
    assert (review_dir / f"{first.id}.txt").read_text(encoding="utf-8") == first.input
    editable = json.loads((review_dir / f"{first.id}.json").read_text(encoding="utf-8"))
    assert editable["reviewed"] is False
    assert "evidence_text" in editable["label"]["skills"][0]


def test_export_never_clobbers_work_in_progress(review_setup) -> None:
    labels, review_dir = review_setup
    first = read_jsonl(labels)[0]
    _edit(review_dir, first.id, lambda d: d.update(notes="my edits"))
    export(labels, review_dir, overwrite=False)
    kept = json.loads((review_dir / f"{first.id}.json").read_text(encoding="utf-8"))
    assert kept["notes"] == "my edits"


def test_apply_marks_reviewed_examples_human_verified(review_setup) -> None:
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
    labels, review_dir = review_setup
    first = read_jsonl(labels)[0]

    def widen(data: dict) -> None:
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
    labels, review_dir = review_setup
    first = read_jsonl(labels)[0]
    _edit(review_dir, first.id, lambda d: d.update(drop=True))
    assert apply(labels, review_dir) == 0
    remaining = [e.id for e in read_jsonl(labels)]
    assert first.id not in remaining
    assert len(remaining) == 3


def test_apply_ignores_edits_to_the_document_file(review_setup) -> None:
    labels, review_dir = review_setup
    first = read_jsonl(labels)[0]
    (review_dir / f"{first.id}.txt").write_text("tampered", encoding="utf-8")
    _edit(review_dir, first.id, lambda d: None)
    assert apply(labels, review_dir) == 0
    assert next(e for e in read_jsonl(labels) if e.id == first.id).input == first.input
