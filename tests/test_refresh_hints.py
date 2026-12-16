"""``refresh-hints`` must redo the finder's suggestions without touching review work.

Built on synthetic templated examples in temporary directories; the real
review directory and the frozen test split are never read.
"""

from __future__ import annotations

import json

import pytest

from data.gen.instruct_schema import write_jsonl
from scripts.review_labels import HINTS, export, is_pristine, refresh_hints


@pytest.fixture
def review(tmp_path):
    """Provide review for this test."""
    from data.gen.generate_templated import generate

    labels = tmp_path / "labels.jsonl"
    write_jsonl(generate(4, seed=11), labels)
    review_dir = tmp_path / "review"
    export(labels, review_dir, overwrite=False)
    return labels, review_dir


def _files(review_dir):
    """Provide files for this test."""
    return sorted(review_dir.glob("*.json"))


def _edit(path, change):
    """Provide edit for this test."""
    data = json.loads(path.read_text(encoding="utf-8"))
    change(data)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _poison_hints(path):
    """Make the hints stale, as a pre-fix export would have left them."""
    _edit(path, lambda d: d.__setitem__(HINTS, [
        {"skill": "StaleSkill", "where": "body", "quote": "...", "add_to_gold": False}
    ]))


def test_pristine_file_gets_fresh_hints(review) -> None:
    """Verify pristine file gets fresh hints."""
    labels, review_dir = review
    target = _files(review_dir)[0]
    _poison_hints(target)
    records = {r["id"]: r for r in refresh_hints(labels, review_dir)}
    record = records[target.stem]
    assert record["action"] == "refreshed"
    assert record["removed"] == 1
    hints = json.loads(target.read_text(encoding="utf-8")).get(HINTS, [])
    assert all(h["skill"] != "StaleSkill" for h in hints)


@pytest.mark.parametrize(
    ("reason", "change"),
    [
        ("reviewed", lambda d: d.__setitem__("reviewed", True)),
        ("drop", lambda d: d.__setitem__("drop", True)),
        ("notes", lambda d: d.__setitem__("notes", "check the second span")),
        ("edited", lambda d: d["label"]["skills"].pop()),
    ],
)
def test_file_with_review_work_is_byte_identical(review, reason, change) -> None:
    """Verify file with review work is byte identical."""
    labels, review_dir = review
    target = _files(review_dir)[0]
    _poison_hints(target)
    _edit(target, change)
    before = target.read_bytes()
    record = {r["id"]: r for r in refresh_hints(labels, review_dir)}[target.stem]
    assert record["action"] == f"kept ({reason})"
    assert target.read_bytes() == before


def test_ticked_hint_is_never_discarded(review) -> None:
    """Verify ticked hint is never discarded."""
    labels, review_dir = review
    target = _files(review_dir)[0]
    _edit(target, lambda d: d.__setitem__(HINTS, [
        {"skill": "Ticked", "where": "body", "quote": "...", "add_to_gold": True}
    ]))
    before = target.read_bytes()
    record = {r["id"]: r for r in refresh_hints(labels, review_dir)}[target.stem]
    assert record["action"] == "kept (add_to_gold ticked)"
    assert target.read_bytes() == before


def test_untouched_export_is_not_rewritten(review) -> None:
    """Verify untouched export is not rewritten."""
    labels, review_dir = review
    before = {p.name: p.read_bytes() for p in _files(review_dir)}
    records = refresh_hints(labels, review_dir)
    assert {r["action"] for r in records} == {"unchanged"}
    assert {p.name: p.read_bytes() for p in _files(review_dir)} == before


def test_missing_file_is_written(review) -> None:
    """Verify missing file is written."""
    labels, review_dir = review
    target = _files(review_dir)[0]
    target.unlink()
    records = {r["id"]: r for r in refresh_hints(labels, review_dir)}
    assert records[target.stem]["action"] == "refreshed"
    assert target.exists()


def test_pristine_rule_ignores_only_the_hint_list() -> None:
    """Verify pristine rule ignores only the hint list."""
    fresh = {"id": "x", "reviewed": False, "drop": False, "notes": "", "label": {"a": 1},
             HINTS: [{"skill": "A", "where": "body", "add_to_gold": False}]}
    stale = {**fresh, HINTS: []}
    assert is_pristine(stale, fresh) == (True, "")
    assert is_pristine({**stale, "label": {"a": 2}}, fresh) == (False, "edited")
