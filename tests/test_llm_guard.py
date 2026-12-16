"""Spend guard: daily cap in memory and in the per-day ledger, session and concurrency caps."""

from __future__ import annotations

import json
import threading
from datetime import date

import pytest

from app.llm.client import ChatReply, LlmCallFailed
from app.llm.guard import GuardedClient, SessionBudget, SpendGuard
from data.gen.spend_ledger import BudgetExceeded

DAY = date(2026, 12, 3)
MODEL = "deepseek/deepseek-v4.1-flash-1017"


def guard(tmp_path, cap=1.0, concurrency=2, today=lambda: DAY) -> SpendGuard:
    """Provide guard for this test."""
    return SpendGuard(tmp_path, cap, concurrency, today=today)


def spend(g: SpendGuard, prompt=10_000, completion=2_000) -> None:
    """Provide spend for this test."""
    g.reserve(prompt, completion)
    g.record(prompt, completion, MODEL, completion, "test")


def test_daily_cap_holds_in_memory_when_the_ledger_is_lost(tmp_path) -> None:
    """Verify daily cap holds in memory when the ledger is lost."""
    g = guard(tmp_path, cap=0.5)
    while True:
        try:
            spend(g)
        except BudgetExceeded:
            break
    assert g.spent_today() <= g.cap
    for ledger in tmp_path.glob("*.json"):
        ledger.unlink()  # a restart that kept the process but lost the disk
    with pytest.raises(BudgetExceeded, match="in-memory"):
        spend(g)


def test_daily_cap_holds_in_the_ledger_across_a_restart(tmp_path) -> None:
    """Verify daily cap holds in the ledger across a restart."""
    first = guard(tmp_path, cap=0.5)
    while True:
        try:
            spend(first)
        except BudgetExceeded:
            break
    restarted = guard(tmp_path, cap=0.5)  # fresh memory, same disk
    with pytest.raises(BudgetExceeded, match="ledger"):
        spend(restarted)


def test_cap_is_per_utc_day(tmp_path) -> None:
    """Verify cap is per utc day."""
    today = [DAY]
    g = guard(tmp_path, cap=0.5, today=lambda: today[0])
    while True:
        try:
            spend(g)
        except BudgetExceeded:
            break
    today[0] = date(2026, 12, 4)
    spend(g)  # a new day has a new budget
    assert {p.name for p in tmp_path.glob("*.json")} == {
        "app_spend_2026-12-03.json", "app_spend_2026-12-04.json"}


def test_ledger_records_counts_only(tmp_path) -> None:
    """Verify ledger records counts only."""
    g = guard(tmp_path)
    spend(g)
    entry = json.loads(next(tmp_path.glob("*.json")).read_text(encoding="utf-8"))["entries"][0]
    assert set(entry) >= {"utc", "script", "model", "prompt_tokens", "completion_tokens", "cost_inr"}
    assert entry["script"] == "test"


def test_session_call_cap_is_shared_between_labels(tmp_path) -> None:
    """Verify session call cap is shared between labels."""
    session = SessionBudget(guard(tmp_path), call_cap=3)
    extract, suggest = session.labelled("a"), session.labelled("b")
    extract.reserve(10, 10)
    suggest.reserve(10, 10)
    extract.reserve(10, 10)
    with pytest.raises(BudgetExceeded, match="per-session"):
        suggest.reserve(10, 10)
    assert session.calls == 3


def test_concurrency_cap_refuses_rather_than_queues(tmp_path) -> None:
    """Verify concurrency cap refuses rather than queues."""
    g = guard(tmp_path, concurrency=1)
    entered, release = threading.Event(), threading.Event()

    class Slow:
        def chat(self, messages, *, max_tokens):
            """Provide chat for this test."""
            entered.set()
            release.wait(5)
            return ChatReply("{}", 1, 1, MODEL)

    client = GuardedClient(Slow(), g)
    worker = threading.Thread(target=client.chat, args=([],), kwargs={"max_tokens": 1})
    worker.start()
    entered.wait(5)
    with pytest.raises(LlmCallFailed, match="busy"):
        client.chat([], max_tokens=1)
    release.set()
    worker.join()
    assert client.chat([], max_tokens=1).text == "{}"  # the slot was released


def test_cost_anomaly_trips_the_guard(tmp_path) -> None:
    """Verify cost anomaly trips the guard."""
    g = guard(tmp_path, cap=100.0)
    g.reserve(10, 10)
    g.record(10_000_000, 10_000_000, MODEL, 10, "test")  # far over the single-call ceiling
    assert g.tripped
    with pytest.raises(BudgetExceeded, match="disabled"):
        g.reserve(10, 10)


def test_spend_cap_makes_analysis_fall_back(tmp_path) -> None:
    """End to end: an exhausted daily cap means no call and a non-LLM result."""
    from app.extract.llm import LlmExtractor
    from app.extract.rule import RuleExtractor
    from app.extract.tagger import TaggerExtractor
    from app.service import analyze
    from app.suggest import LlmSuggester
    from tests.test_service import JD, RESUME, StubEmbedder

    class Never:
        calls = 0

        def chat(self, messages, *, max_tokens):
            """Provide chat for this test."""
            Never.calls += 1
            raise AssertionError("no call may be made")

    g = guard(tmp_path, cap=0.0)
    budget = SessionBudget(g, call_cap=8)
    client = GuardedClient(Never(), g)
    result = analyze(RESUME, JD, "llm_fewshot", consent_external=True,
                     extractors={"llm_fewshot": LlmExtractor(client, budget),
                                 "tagger": TaggerExtractor(checkpoint=None),
                                 "rule": RuleExtractor()},
                     suggester=LlmSuggester(client, budget), embedder=StubEmbedder())
    assert Never.calls == 0
    assert result.extractor_used == "rule" and result.fallback_used
    assert result.suggestions_source == "template"
    assert any("spend cap" in w for w in result.warnings)
