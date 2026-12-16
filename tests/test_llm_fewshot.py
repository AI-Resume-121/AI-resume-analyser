"""Offline tests for the few-shot and second-family runner. No call is made."""

from __future__ import annotations

import json

import pytest

from data.gen.instruct_schema import read_jsonl
from training import llm_fewshot as fs
from training.llm_baseline import build_messages_v2, is_job

#: D26 fingerprints of the frozen v2 prompt.
V2_FROZEN = {"resume": "8e05bf512b6546e8", "job": "e7125e973feaf9ef"}


@pytest.fixture(scope="module")
def train_rows():
    """Provide train rows for this test."""
    return read_jsonl(fs.TRAIN_PATH)


@pytest.fixture(scope="module")
def exemplars(train_rows):
    """Provide exemplars for this test."""
    return fs.select_exemplars(train_rows)


def test_exemplars_are_fixed_per_kind_and_from_train(exemplars, train_rows) -> None:
    """Verify exemplars are fixed per kind and from train."""
    train_ids = {r.id for r in train_rows}
    assert {k: len(v) for k, v in exemplars.items()} == {"resume": 4, "job": 4}
    for kind, rows in exemplars.items():
        assert all(r.id in train_ids for r in rows)
        assert all(is_job(r.instruction) == (kind == "job") for r in rows)


def test_exemplar_draw_does_not_depend_on_file_order(exemplars, train_rows) -> None:
    """Verify exemplar draw does not depend on file order."""
    again = fs.select_exemplars(list(reversed(train_rows)))
    assert {k: [r.id for r in v] for k, v in again.items()} == \
           {k: [r.id for r in v] for k, v in exemplars.items()}


def test_exemplar_quotes_are_verbatim_in_their_documents(exemplars) -> None:
    """Verify exemplar quotes are verbatim in their documents."""
    for rows in exemplars.values():
        for row in rows:
            answer = json.loads(fs.exemplar_answer(row))["skills"]
            assert answer and all(item["quote"] in row.input for item in answer)


def test_zero_shot_sends_the_frozen_v2_prompt(exemplars) -> None:
    """Verify zero shot sends the frozen v2 prompt."""
    system = next(s for s in fs.SYSTEMS if s.name == "mistral_zeroshot")
    assert fs.fingerprints(system, exemplars) == V2_FROZEN


def test_few_shot_target_turn_is_the_unchanged_v2_turn(exemplars) -> None:
    """Verify few shot target turn is the unchanged v2 turn."""
    document = "Some synthetic resume text."
    messages = fs.build_messages_fewshot("ResumeExtraction", document, exemplars["resume"])
    v2 = build_messages_v2("ResumeExtraction", document)
    assert messages[0] == v2[0] and messages[-1] == v2[1]
    assert [m["role"] for m in messages[1:-1]] == ["user", "assistant"] * 4


def test_both_few_shot_systems_send_the_same_prompt(exemplars) -> None:
    """Verify both few shot systems send the same prompt."""
    few = [s for s in fs.SYSTEMS if s.few_shot]
    assert len(few) == 2
    assert fs.fingerprints(few[0], exemplars) == fs.fingerprints(few[1], exemplars)


def test_result_paths_never_collide_with_the_frozen_records() -> None:
    """Verify result paths never collide with the frozen records."""
    paths = {s.result_path.name for s in fs.SYSTEMS}
    assert len(paths) == 3
    assert not paths & {"llm_zeroshot_val.json", "llm_zeroshot_v2_val.json"}


def test_mistral_runs_use_the_second_family_purpose() -> None:
    """Verify mistral runs use the second family purpose."""
    for system in fs.SYSTEMS:
        expected = "second_family_evaluation" if system.model == fs.MISTRAL else "evaluation"
        assert system.purpose == expected


def test_runner_never_names_the_test_split() -> None:
    """Verify runner never names the test split."""
    source = open(fs.__file__, encoding="utf-8").read()
    assert "test.jsonl" not in source
