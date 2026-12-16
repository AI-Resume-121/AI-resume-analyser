"""The three extraction backends. No network call is ever made."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from app.extract.base import ExtractorUnavailable, evidence_quote
from app.extract.llm import LlmExtractor, locate, parse_reply
from app.extract.rule import RuleExtractor
from app.extract.tagger import TaggerExtractor, decode_spans, merge_overlapping, windows
from app.llm import fewshot
from app.llm.client import ChatReply, LlmCallFailed

D26_FEWSHOT = {"resume": "0e3264948985629c", "job": "37b89a2e7df2dca7"}
CHECKPOINT = Path(__file__).resolve().parents[1] / "training" / "runs" / "tagger_seed11" / "checkpoint-final"

RESUME = "Skills\nPython, SQL and Docker\nExperience\nBuilt pipelines in Airflow."


# --- tagger: behaviour-identical to the scored configuration -------------------

def test_tagger_decoding_matches_training() -> None:
    """Verify tagger decoding matches training."""
    from training.eval_bio import merge_overlapping as train_merge
    from training.train_bio import decode_spans as train_decode

    rng = random.Random(7)
    for _ in range(300):
        n = rng.randint(1, 40)
        labels = [rng.choice([0, 1, 2, 0, 0]) for _ in range(n)]
        offsets = [(0, 0)] + [(i * 3, i * 3 + 2) for i in range(n - 2)] + [(0, 0)]
        assert decode_spans(labels, offsets) == train_decode(labels, offsets)
        spans = {(a, a + rng.randint(1, 9)) for a in rng.sample(range(60), rng.randint(0, 8))}
        assert merge_overlapping(spans) == train_merge(spans)


def test_tagger_windows_match_training_chunks() -> None:
    """Verify tagger windows match training chunks."""
    from training.bio_dataset import chunk_document

    class Tok:
        cls_token_id, sep_token_id = 101, 102

    for length in (1, 150, 200, 201, 360, 361, 999):
        chunks = chunk_document("x", list(range(length)), [(i, i + 1) for i in range(length)],
                                ["O"] * length, Tok())
        expected = [(c.input_ids[1], c.input_ids[-2] + 1) for c in chunks]
        assert windows(length) == expected


def test_tagger_without_checkpoint_is_unavailable(tmp_path) -> None:
    """Verify tagger without checkpoint is unavailable."""
    for missing in (None, tmp_path / "absent"):
        extractor = TaggerExtractor(checkpoint=missing)
        assert not extractor.available()
        with pytest.raises(ExtractorUnavailable):
            extractor.extract(RESUME, "resume")


@pytest.mark.skipif(not CHECKPOINT.is_dir(), reason="local checkpoint (gitignored) absent")
def test_tagger_inference_matches_training_on_a_validation_document() -> None:
    """Same spans as the evaluated inference path, on a synthetic val document."""
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    from data.gen.instruct_schema import read_jsonl
    from training.bio_dataset import convert_split
    from training.eval_bio import predictions_for_split

    row = read_jsonl(Path("data/instruct/splits/val.jsonl"))[0]
    tokenizer = AutoTokenizer.from_pretrained(str(CHECKPOINT))
    model = AutoModelForTokenClassification.from_pretrained(str(CHECKPOINT))
    chunks, _ = convert_split([row], tokenizer)
    expected = predictions_for_split(model, chunks, tokenizer, "cpu", 16)[row.id]
    assert TaggerExtractor(checkpoint=CHECKPOINT).spans(row.input) == expected


# --- rule ---------------------------------------------------------------------

def test_rule_mentions_are_verbatim_with_quotes() -> None:
    """Verify rule mentions are verbatim with quotes."""
    mentions = RuleExtractor().extract(RESUME, "resume")
    names = {m.name for m in mentions}
    assert {"Python", "SQL", "Docker"} <= names
    for m in mentions:
        assert RESUME[m.start:m.end] == m.name and m.quote in RESUME and m.name in m.quote


def test_evidence_quote_stays_on_its_line() -> None:
    """Verify evidence quote stays on its line."""
    text = "first line\nPython here\nlast line"
    start = text.index("Python")
    assert evidence_quote(text, start, start + 6) == "Python here"


# --- the frozen few-shot prompt --------------------------------------------------

def test_served_prompt_has_the_d26_fingerprints() -> None:
    """Verify served prompt has the d26 fingerprints."""
    assert fewshot.fingerprints() == D26_FEWSHOT


def test_served_prompt_equals_the_training_builder() -> None:
    """Verify served prompt equals the training builder."""
    from data.gen.instruct_schema import read_jsonl
    from training.llm_fewshot import TRAIN_PATH, build_messages_fewshot, select_exemplars

    exemplars = select_exemplars(read_jsonl(TRAIN_PATH))
    for kind, instruction in (("resume", "ResumeExtraction"), ("job", "JobExtraction")):
        expected = build_messages_fewshot(instruction, RESUME, exemplars[kind])
        assert fewshot.build_messages(kind, RESUME) == expected


# --- LLM extractor with a fake client ---------------------------------------------

class FakeClient:
    def __init__(self, text="", model="deepseek/deepseek-v4.1-flash-1017", error=None):
        """Initialize FakeClient with its inputs and dependencies."""
        self.text, self.model, self.error, self.sent = text, model, error, []

    def chat(self, messages, *, max_tokens):
        """Provide chat for this test."""
        self.sent.append(messages)
        if self.error:
            raise self.error
        return ChatReply(self.text, 100, 20, self.model)


class FakeBudget:
    def __init__(self, exceeded=False):
        """Initialize FakeBudget with its inputs and dependencies."""
        self.exceeded, self.recorded = exceeded, 0

    def reserve(self, worst_prompt_tokens, max_output_tokens):
        """Provide reserve for this test."""
        if self.exceeded:
            from data.gen.spend_ledger import BudgetExceeded
            raise BudgetExceeded("cap")

    def record(self, *args):
        """Provide record for this test."""
        self.recorded += 1


def reply(*items) -> str:
    """Provide reply for this test."""
    return json.dumps({"skills": [{"name": n, "quote": q} for n, q in items]})


def test_llm_offsets_come_from_the_locator() -> None:
    """Verify llm offsets come from the locator."""
    client = FakeClient(reply(("Python", "Python, SQL"), ("Airflow", "pipelines in Airflow")))
    mentions = LlmExtractor(client, FakeBudget()).extract(RESUME, "resume")
    assert [(m.name, RESUME[m.start:m.end]) for m in mentions] == [("Python", "Python"),
                                                                    ("Airflow", "Airflow")]


def test_llm_ungrounded_items_are_dropped_and_counted() -> None:
    """Verify llm ungrounded items are dropped and counted."""
    client = FakeClient(reply(("Kubernetes", "ran Kubernetes clusters"), ("SQL", "SQL")))
    extractor = LlmExtractor(client, FakeBudget())
    assert [m.name for m in extractor.extract(RESUME, "resume")] == ["SQL"]
    assert extractor.last_ungrounded == 1


def test_llm_receives_scrubbed_text_only() -> None:
    """Verify llm receives scrubbed text only."""
    client = FakeClient(reply(("Python", "Python")))
    document = "Jane Roe, jane.roe@example.com, +91 98765 43210\nSkills\nPython"
    LlmExtractor(client, FakeBudget()).extract(document, "resume")
    sent = client.sent[0][-1]["content"]
    assert "jane.roe@example.com" not in sent and "98765 43210" not in sent


@pytest.mark.parametrize(("client", "budget", "reason"), [
    (None, FakeBudget(), "not configured"),
    (FakeClient(), None, "budget"),
    (FakeClient(error=LlmCallFailed("LLM call timed out after 30 s")), FakeBudget(), "timed out"),
    (FakeClient(reply(("Python", "Python"))), FakeBudget(exceeded=True), "spend cap"),
    (FakeClient("not json at all"), FakeBudget(), "not valid JSON"),
    (FakeClient(reply(("Python", "Python")), model="other/model"), FakeBudget(), "family"),
])
def test_llm_failures_make_the_backend_unavailable(client, budget, reason) -> None:
    """Verify llm failures make the backend unavailable."""
    with pytest.raises(ExtractorUnavailable, match=reason):
        LlmExtractor(client, budget).extract(RESUME, "resume")


def test_spend_cap_stops_before_the_call() -> None:
    """Verify spend cap stops before the call."""
    client = FakeClient(reply(("Python", "Python")))
    with pytest.raises(ExtractorUnavailable):
        LlmExtractor(client, FakeBudget(exceeded=True)).extract(RESUME, "resume")
    assert client.sent == []


def test_parse_reply_accepts_fences_and_bare_lists() -> None:
    """Verify parse reply accepts fences and bare lists."""
    assert parse_reply('```json\n{"skills": [{"name": "Go", "quote": "Go"}]}\n```') == [("Go", "Go")]
    assert parse_reply('[{"name": "SQL"}]') == [("SQL", "")]
    with pytest.raises(ValueError):
        parse_reply("no json")


def test_locate_prefers_the_name_inside_its_quote() -> None:
    """Verify locate prefers the name inside its quote."""
    text = "Python first.\nLater: wrote Python daily."
    start, end = locate(text, "Python", "wrote Python daily")
    assert start == text.index("wrote Python") + len("wrote ")
    assert locate(text, "Rust", "wrote Rust") is None
