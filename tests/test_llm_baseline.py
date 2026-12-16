"""Tests for the zero-shot LLM baseline's scoring and spend logic.

No test here calls a gateway. Responses are hand-written strings, so these pin
down how a response is *scored*, which is the part that must not drift.
"""

from __future__ import annotations

import json
from decimal import Decimal

import pytest

from training.llm_baseline import (
    SYSTEM_PROMPT,
    build_messages,
    is_job,
    score_response,
    would_breach,
)

RESUME_INSTRUCTION = "Extract ... Return JSON matching the ResumeExtraction schema."
JOB_INSTRUCTION = "Extract ... Return JSON matching the JobExtraction schema."
DOCUMENT = "Built services with Java and Spark for five years."


def key_of(name: str) -> str:
    """Provide key of for this test."""
    return name.strip().lower()


def response(skills: list[dict]) -> str:
    """Provide response for this test."""
    return json.dumps({"skills": skills})


def skill(name: str, text: str, start: int, end: int, **extra) -> dict:
    """Provide skill for this test."""
    return {"name": name, "evidence_span": {"start": start, "end": end, "text": text},
            **extra}


# --- prompt ------------------------------------------------------------------


def test_instruction_selects_the_schema() -> None:
    """Verify instruction selects the schema."""
    assert is_job(JOB_INSTRUCTION)
    assert not is_job(RESUME_INSTRUCTION)


def test_prompt_is_zero_shot_and_carries_the_document() -> None:
    """Verify prompt is zero shot and carries the document."""
    messages = build_messages(RESUME_INSTRUCTION, DOCUMENT)
    assert [m["role"] for m in messages] == ["system", "user"]
    assert messages[0]["content"] == SYSTEM_PROMPT
    user = messages[1]["content"]
    assert DOCUMENT in user
    assert "ResumeExtraction" in user
    assert user.count(DOCUMENT) == 1, "no worked example may be included"


# --- validity ------------------------------------------------------------------


def test_prose_without_json_is_unparseable() -> None:
    """Verify prose without json is unparseable."""
    scored = score_response("Sure! Here are the skills.", RESUME_INSTRUCTION,
                            DOCUMENT, key_of)
    assert not scored.parsed and not scored.schema_valid
    assert scored.error_type.startswith("unparseable")
    assert scored.predicted == set()


def test_fenced_json_still_parses() -> None:
    """Verify fenced json still parses."""
    text = "```json\n" + response([skill("Java", "Java", 20, 24)]) + "\n```"
    assert score_response(text, RESUME_INSTRUCTION, DOCUMENT, key_of).schema_valid


def test_parseable_but_off_schema_is_invalid() -> None:
    """A requirement on a resume violates the contract, so it is not valid."""
    text = response([skill("Java", "Java", 20, 24, requirement="must_have")])
    scored = score_response(text, RESUME_INSTRUCTION, DOCUMENT, key_of)
    assert scored.parsed and not scored.schema_valid
    assert scored.error_type.startswith("schema")
    assert scored.predicted == set(), "an invalid response must predict nothing"


def test_job_skill_without_requirement_is_invalid() -> None:
    """Verify job skill without requirement is invalid."""
    text = response([skill("Java", "Java", 20, 24)])
    assert not score_response(text, JOB_INSTRUCTION, DOCUMENT, key_of).schema_valid


def test_error_type_never_carries_text() -> None:
    """Validation messages quote skill names; only the type may be kept."""
    text = response([skill("SecretSkillName", "Java", 20, 24, requirement="must_have")])
    scored = score_response(text, RESUME_INSTRUCTION, DOCUMENT, key_of)
    assert "SecretSkillName" not in scored.error_type


# --- grounding -----------------------------------------------------------------


def test_grounded_skill_is_not_a_hallucination() -> None:
    """Verify grounded skill is not a hallucination."""
    text = response([skill("Java", "Java", 20, 24)])
    scored = score_response(text, RESUME_INSTRUCTION, DOCUMENT, key_of)
    assert (scored.skills, scored.ungrounded, scored.not_verbatim) == (1, 0, 0)
    assert scored.offsets_inconsistent == 0
    assert scored.predicted == {"java"}


def test_invented_evidence_is_a_hallucination() -> None:
    """Verify invented evidence is a hallucination."""
    text = response([skill("Kubernetes", "Kubernetes", 0, 10)])
    scored = score_response(text, RESUME_INSTRUCTION, DOCUMENT, key_of)
    assert scored.ungrounded == 1 and scored.not_verbatim == 1


def test_correct_quote_with_wrong_offsets_is_grounded_but_flagged() -> None:
    """Miscounted offsets are a separate failure from inventing text."""
    text = response([skill("Java", "Java", 0, 4)])
    scored = score_response(text, RESUME_INSTRUCTION, DOCUMENT, key_of)
    assert scored.ungrounded == 0
    assert scored.offsets_inconsistent == 1


def test_case_differs_is_grounded_under_canonical_rule_not_strict() -> None:
    """Verify case differs is grounded under canonical rule not strict."""
    text = response([skill("Java", "JAVA", 20, 24)])
    scored = score_response(text, RESUME_INSTRUCTION, DOCUMENT, key_of)
    assert scored.not_verbatim == 1
    assert scored.ungrounded == 0


# --- spend -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("spent", "worst", "breach"),
    [("7.50", "0.40", False), ("7.50", "0.50", False), ("7.50", "0.51", True),
     ("0", "8.01", True)],
)
def test_run_cap_is_checked_before_the_call(spent, worst, breach) -> None:
    """Verify run cap is checked before the call."""
    assert would_breach(Decimal(spent), Decimal(worst), Decimal("8")) is breach


# --- v2: name plus verbatim quote ---------------------------------------------

from training.llm_baseline import (  # noqa: E402
    build_messages_v2,
    score_quotes,
    v1_pairs,
    v2_pairs,
)


def v2(items: list[dict]) -> str:
    """Provide v2 for this test."""
    return json.dumps({"skills": items})


def test_v2_prompt_asks_for_no_offsets_and_no_schema() -> None:
    """Verify v2 prompt asks for no offsets and no schema."""
    user = build_messages_v2(RESUME_INSTRUCTION, DOCUMENT)[1]["content"]
    assert DOCUMENT in user
    assert "ResumeExtraction" not in user and "evidence_span" not in user
    assert '"quote"' in user


def test_v2_invalid_only_when_json_does_not_parse() -> None:
    """Verify v2 invalid only when json does not parse."""
    assert not score_quotes("no json here", DOCUMENT, key_of, v2_pairs).parsed
    assert score_quotes(v2([]), DOCUMENT, key_of, v2_pairs).parsed
    assert score_quotes('{"other": 1}', DOCUMENT, key_of, v2_pairs).parsed


def test_v2_grounded_quote_is_not_a_hallucination() -> None:
    """Verify v2 grounded quote is not a hallucination."""
    s = score_quotes(v2([{"name": "Java", "quote": "Java and Spark"}]),
                     DOCUMENT, key_of, v2_pairs)
    assert (s.skills, s.ungrounded, s.not_verbatim) == (1, 0, 0)
    assert s.predicted == {"java"}


def test_v2_unfound_quote_is_ungrounded_but_still_predicted() -> None:
    """It must cost precision, not vanish from the count."""
    s = score_quotes(v2([{"name": "Kubernetes", "quote": "ran Kubernetes clusters"}]),
                     DOCUMENT, key_of, v2_pairs)
    assert s.ungrounded == 1
    assert s.predicted == {"kubernetes"}


def test_v2_missing_quote_is_ungrounded() -> None:
    """Verify v2 missing quote is ungrounded."""
    s = score_quotes(v2([{"name": "Java"}]), DOCUMENT, key_of, v2_pairs)
    assert s.ungrounded == 1 and s.not_verbatim == 1


def test_v2_item_without_a_name_is_skipped_and_counted() -> None:
    """Verify v2 item without a name is skipped and counted."""
    s = score_quotes(v2([{"quote": "Java"}, {"name": "Spark", "quote": "Spark"}]),
                     DOCUMENT, key_of, v2_pairs)
    assert s.malformed_items == 1 and s.skills == 1


def test_v1_post_hoc_ignores_offsets() -> None:
    """Wrong offsets failed v1's schema; under the post-hoc rule they are ignored."""
    text = response([skill("Java", "Java", 0, 0)])  # end == start: invalid in v1
    assert not score_response(text, RESUME_INSTRUCTION, DOCUMENT, key_of).schema_valid
    s = score_quotes(text, DOCUMENT, key_of, v1_pairs)
    assert s.parsed and s.ungrounded == 0 and s.predicted == {"java"}


def test_v1_record_cannot_be_rerun(monkeypatch) -> None:
    """Verify v1 record cannot be rerun."""
    import sys

    from training import llm_baseline

    monkeypatch.setattr(sys, "argv", ["llm_baseline.py", "--version", "v1"])
    with pytest.raises(SystemExit, match="frozen"):
        llm_baseline.main()
