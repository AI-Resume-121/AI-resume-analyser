"""Tests for the surrogate regeneration safety rules.

Every test works on temporary files built from synthetic templated examples;
nothing here touches ``data/external/``. The regeneration step itself is never
reached: these tests pin down when the script must refuse or do nothing.
"""

from __future__ import annotations

import os
import sys

import pytest

from data.gen.instruct_schema import write_jsonl
from scripts import regenerate_surrogates as regen


def _examples(cleared: int, total: int = 3):
    """Provide examples for this test."""
    from data.gen.generate_templated import generate

    examples = generate(total, seed=11)
    for index, example in enumerate(examples):
        example.provenance.local_only = True
        example.provenance.human_cleared = index < cleared
    return examples


@pytest.fixture
def paths(tmp_path, monkeypatch):
    """Provide paths for this test."""
    target = tmp_path / "real_resumes_surrogate.jsonl"
    guard = tmp_path / "surrogate.py"
    guard.write_text("# guard", encoding="utf-8")
    monkeypatch.setattr(regen, "TARGET", target)
    monkeypatch.setattr(regen, "BACKUP", tmp_path / "backup.jsonl")
    monkeypatch.setattr(regen, "GUARD_SOURCE", guard)
    monkeypatch.setattr(sys, "argv", ["regenerate_surrogates.py"])
    return target, guard


def _age(path, seconds_before):
    """Provide age for this test."""
    stamp = os.stat(path).st_mtime - seconds_before
    os.utime(path, (stamp, stamp))


def test_counts_flags_without_text(paths) -> None:
    """Verify counts flags without text."""
    target, _ = paths
    write_jsonl(_examples(cleared=1), target)
    assert regen.flags(target) == {"rows": 3, "human_cleared": 1, "local_only": 3}


def test_no_output_means_nothing_to_do(paths, capsys) -> None:
    """Verify no output means nothing to do."""
    assert regen.main() == 0
    assert "nothing to regenerate" in capsys.readouterr().out


def test_output_written_after_the_fix_is_left_alone(paths, capsys) -> None:
    """Verify output written after the fix is left alone."""
    target, guard = paths
    write_jsonl(_examples(cleared=0), target)
    _age(guard, 3600)
    assert regen.main() == 0
    assert "nothing to do" in capsys.readouterr().out
    assert not regen.BACKUP.exists()


def test_refuses_when_any_row_is_human_cleared(paths, capsys) -> None:
    """A person cleared that exact text; a script must not change it."""
    target, _ = paths
    write_jsonl(_examples(cleared=1), target)
    _age(target, 3600)
    before = target.read_bytes()
    assert regen.main() == 1
    assert "REFUSED" in capsys.readouterr().out
    assert target.read_bytes() == before
    assert not regen.BACKUP.exists()


def test_check_mode_writes_nothing(paths, monkeypatch, capsys) -> None:
    """Verify check mode writes nothing."""
    target, _ = paths
    write_jsonl(_examples(cleared=0), target)
    _age(target, 3600)
    before = target.read_bytes()
    monkeypatch.setattr(sys, "argv", ["regenerate_surrogates.py", "--check"])
    assert regen.main() == 0
    assert "would regenerate" in capsys.readouterr().out
    assert target.read_bytes() == before
    assert not regen.BACKUP.exists()


def test_output_never_contains_document_text(paths, capsys) -> None:
    """Verify output never contains document text."""
    target, _ = paths
    examples = _examples(cleared=1)
    write_jsonl(examples, target)
    _age(target, 3600)
    regen.main()
    out = capsys.readouterr().out
    assert all(example.input[:40] not in out for example in examples)
