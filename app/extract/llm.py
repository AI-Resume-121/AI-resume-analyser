"""LLM extractor: DeepSeek with the frozen few-shot prompt (D26).

The model returns ``{"skills": [{"name", "quote"}]}`` only - no offsets. The
document is PII-scrubbed before it is sent. Offsets are computed here by the
project's locator in the *original* document: first the quote, then the name
inside the quote's span, then the name anywhere. An item that cannot be
located is dropped as ungrounded and counted, never shown as evidence.

Any failure - unconfigured gateway, HTTP error, timeout, spend cap, served
model outside the family, a reply that is not JSON - raises
:class:`ExtractorUnavailable`, and the service falls back.
"""

from __future__ import annotations

import json
import re

from app.core.settings import get_app_settings
from app.extract.base import DocumentKind, ExtractorUnavailable, Mention, evidence_quote
from app.llm import fewshot
from app.llm.client import (
    FAMILY_PREFIX,
    WORST_CASE_CHARS_PER_TOKEN,
    Budget,
    ChatClient,
    LlmCallFailed,
)
from app.parsing.pii_scrubber import scrub
from app.skills.evidence import find_evidence
from app.skills.resources import SkillResources, get_resources

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


def parse_reply(text: str) -> list[tuple[str, str]]:
    """``(name, quote)`` pairs from a v2 reply.

    Raises:
        ValueError: If the reply holds no JSON object or array.
    """
    cleaned = _FENCE.sub("", text.strip())
    start = min((i for i in (cleaned.find("{"), cleaned.find("[")) if i >= 0), default=-1)
    if start < 0:
        raise ValueError("no JSON in reply")
    payload, _ = json.JSONDecoder().raw_decode(cleaned[start:])
    items = payload.get("skills") if isinstance(payload, dict) else payload
    if not isinstance(items, list):
        raise ValueError("reply has no skills list")
    pairs = []
    # Ignore malformed items while preserving valid skill and quote pairs.
    for item in items:
        if not isinstance(item, dict):
            continue
        name, quote = item.get("name"), item.get("quote")
        if isinstance(name, str) and name.strip():
            pairs.append((name.strip(), quote if isinstance(quote, str) else ""))
    return pairs


def locate(document: str, name: str, quote: str) -> tuple[int, int] | None:
    """Offsets of the skill mention, or None when it cannot be grounded."""
    for q_start, q_end in (find_evidence(document, quote) if quote.strip() else []):
        inside = [(s + q_start, e + q_start)
                  for s, e in find_evidence(document[q_start:q_end], name)]
        return inside[0] if inside else (q_start, q_end)
    hits = find_evidence(document, name)
    return hits[0] if hits else None


class LlmExtractor:
    """Few-shot DeepSeek extractor with a spend budget."""

    name = "llm_fewshot"

    def __init__(self, client: ChatClient | None, budget: Budget | None,
                 resources: SkillResources | None = None,
                 max_output_tokens: int | None = None) -> None:
        """Store LLM dependencies and extraction output limits."""
        self.client = client
        self.budget = budget
        self._resources = resources
        self.max_output_tokens = max_output_tokens or get_app_settings().llm_max_output_tokens
        #: Items dropped as ungrounded in the last call; a count, for warnings.
        self.last_ungrounded = 0

    def extract(self, text: str, kind: DocumentKind) -> list[Mention]:
        """Extract grounded skill mentions through the budgeted LLM gateway."""
        from data.gen.spend_ledger import BudgetExceeded

        if self.client is None:
            raise ExtractorUnavailable("LLM gateway not configured")
        if self.budget is None:
            raise ExtractorUnavailable("no spend budget configured")
        # Remove detectable personal information before constructing the remote prompt.
        sent = scrub(text).text
        messages = fewshot.build_messages(kind, sent)
        worst = sum(len(m["content"]) for m in messages) // WORST_CASE_CHARS_PER_TOKEN
        try:
            self.budget.reserve(worst, self.max_output_tokens)
            reply = self.client.chat(messages, max_tokens=self.max_output_tokens)
        except BudgetExceeded:
            raise ExtractorUnavailable("LLM spend cap reached") from None
        except LlmCallFailed as exc:
            raise ExtractorUnavailable(str(exc)) from None
        self.budget.record(reply.prompt_tokens, reply.completion_tokens,
                           reply.served_model, self.max_output_tokens)
        if not reply.served_model.lower().startswith(FAMILY_PREFIX):
            raise ExtractorUnavailable("LLM served a model outside the expected family")
        try:
            pairs = parse_reply(reply.text)
        except ValueError:
            raise ExtractorUnavailable("LLM reply was not valid JSON") from None

        resources = self._resources or get_resources()
        mentions: dict[tuple[int, int], Mention] = {}
        self.last_ungrounded = 0
        # Ground every returned item in the original text and deduplicate by span.
        for name, quote in pairs:
            span = locate(text, name, quote)
            if span is None:
                self.last_ungrounded += 1
                continue
            start, end = span
            mentions.setdefault(span, Mention(
                key=resources.key_of(name), name=text[start:end], start=start, end=end,
                quote=evidence_quote(text, start, end)))
        return sorted(mentions.values(), key=lambda m: m.start)
