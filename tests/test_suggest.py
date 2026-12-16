"""Gap suggestions: what the LLM is given, validation, one regeneration, fallback."""

from __future__ import annotations

import json

from app.llm.client import ChatReply, LlmCallFailed
from app.suggest import (
    Evidence,
    Gap,
    LlmSuggester,
    TemplateSuggester,
    build_messages,
    prompt_fingerprint,
    validate,
)

GAPS = [Gap("kafka", "Kafka", "must_have", "Requirements: Kafka and stream processing"),
        Gap("kubernetes", "Kubernetes", "nice_to_have", "Kubernetes is a plus")]
MATCHED = [Evidence("Python", "Built ETL pipelines in Python, mail me at asha@example.com")]

GOOD = {"suggestions": [
    {"skill_id": "kafka", "action": "learn",
     "text": "If you have not used Kafka yet, a small streaming project would give you evidence."},
    {"skill_id": "kubernetes", "action": "add_if_true",
     "text": "If you have deployed your pipelines on Kubernetes, add where and how you did it."},
]}


class Script:
    """A fake client that returns its replies in order."""

    def __init__(self, *replies, model="deepseek/deepseek-v4.1-flash-1017"):
        """Initialize Script with its inputs and dependencies."""
        self.replies, self.model, self.sent = list(replies), model, []

    def chat(self, messages, *, max_tokens):
        """Provide chat for this test."""
        self.sent.append(messages)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return ChatReply(reply, 10, 10, self.model)


class Budget:
    def __init__(self, exceeded=False):
        """Initialize Budget with its inputs and dependencies."""
        self.exceeded, self.reserved = exceeded, 0

    def reserve(self, *args):
        """Provide reserve for this test."""
        if self.exceeded:
            from data.gen.spend_ledger import BudgetExceeded
            raise BudgetExceeded("cap")
        self.reserved += 1

    def record(self, *args):
        """Provide record for this test."""
        pass


def test_llm_sees_only_gaps_matched_quotes_and_jd_lines() -> None:
    """Verify llm sees only gaps matched quotes and jd lines."""
    messages = build_messages(GAPS, MATCHED)
    payload = json.loads(messages[-1]["content"])
    assert set(payload) == {"gaps", "matched"}
    assert [g["skill_id"] for g in payload["gaps"]] == ["kafka", "kubernetes"]
    assert payload["gaps"][0]["job_line"] == GAPS[0].jd_quote
    assert "asha@example.com" not in messages[-1]["content"]  # quotes are scrubbed


def test_valid_reply_is_used() -> None:
    """Verify valid reply is used."""
    client = Script(json.dumps(GOOD))
    result = LlmSuggester(client, Budget()).suggest(GAPS, MATCHED, use_llm=True)
    assert result.source == "llm" and result.attempts == 1 and result.dropped == 0
    assert [s.action for s in result.items] == ["learn", "add_if_true"]


def test_validation_rules() -> None:
    """Verify validation rules."""
    def problems(item):
        """Provide problems for this test."""
        return validate(json.dumps({"suggestions": [item]}), GAPS)[1]

    ok = GOOD["suggestions"][0]
    assert not [p for p in problems(ok) if "item" in p]
    assert problems({**ok, "skill_id": "rust"})
    assert problems({**ok, "action": "add"})
    assert problems({**ok, "text": "Learn Kafka now, it is required for this role ok."})
    assert problems({**ok, "text": "If you have used Kafka, say it raised throughput 40%."})
    assert problems({**ok, "text": "If so."})
    assert validate("not json", GAPS)[1]


def test_invalid_reply_is_regenerated_once_then_dropped() -> None:
    """Verify invalid reply is regenerated once then dropped."""
    bad = {"suggestions": [GOOD["suggestions"][0],
                           {**GOOD["suggestions"][1], "text": "You know Kubernetes well, add it."}]}
    client = Script(json.dumps(bad), json.dumps(bad))
    budget = Budget()
    result = LlmSuggester(client, budget).suggest(GAPS, MATCHED, use_llm=True)
    assert result.attempts == 2 and budget.reserved == 2
    assert [s.skill_id for s in result.items] == ["kafka"] and result.dropped == 1
    assert "start with a condition" in client.sent[1][-1]["content"]
    assert result.warning


def test_regeneration_can_fix_the_reply() -> None:
    """Verify regeneration can fix the reply."""
    client = Script("sorry, here you go", json.dumps(GOOD))
    result = LlmSuggester(client, Budget()).suggest(GAPS, MATCHED, use_llm=True)
    assert result.attempts == 2 and len(result.items) == 2 and result.dropped == 0


def test_failures_fall_back_to_conditional_templates() -> None:
    """Verify failures fall back to conditional templates."""
    for suggester in (LlmSuggester(Script(LlmCallFailed("LLM call timed out")), Budget()),
                      LlmSuggester(Script(json.dumps(GOOD)), Budget(exceeded=True)),
                      LlmSuggester(None, None)):
        result = suggester.suggest(GAPS, MATCHED, use_llm=True)
        assert result.source == "template" and result.warning
        assert len(result.items) == 2
        assert all(s.text.startswith("If you have") for s in result.items)


def test_no_llm_without_permission_and_no_gaps_no_suggestions() -> None:
    """Verify no llm without permission and no gaps no suggestions."""
    client = Script(json.dumps(GOOD))
    assert LlmSuggester(client, Budget()).suggest(GAPS, MATCHED, use_llm=False).source == "template"
    assert client.sent == []
    assert TemplateSuggester().suggest([], MATCHED).source == "none"


def test_templates_pass_the_same_validation() -> None:
    """Verify templates pass the same validation."""
    items = TemplateSuggester().suggest(GAPS, MATCHED).items
    reply = json.dumps({"suggestions": [s.__dict__ for s in items]})
    assert validate(reply, GAPS) == (list(items), [])


def test_prompt_fingerprint_is_stable() -> None:
    """Verify prompt fingerprint is stable."""
    assert prompt_fingerprint() == prompt_fingerprint() and len(prompt_fingerprint()) == 16
