"""Suggestions for the skill gaps, LLM-written and validated, or templated.

The LLM is given **only** the gap skills (id, name, required or preferred,
and the JD line that asks for each), the matched skills with their resume
quotes, and nothing else: not the resume, not the rest of the JD. The
quotes are PII-scrubbed first. It must answer, per gap::

    {"suggestions": [{"skill_id": "...", "action": "add_if_true" | "learn",
                      "text": "..."}]}

Every item is validated: a known gap id, once; a known action; text of
bounded length that is **conditional** ("If you have...", "If you haven't
...") and invents no figures. A reply with any invalid item is regenerated
once, with the problems listed; after that the invalid items are dropped and
counted. If the LLM cannot be used (no consent, spend cap, failure), every
gap gets a conditional template instead, and a warning says so.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Literal, Protocol

from app.llm.client import FAMILY_PREFIX, WORST_CASE_CHARS_PER_TOKEN, Budget, ChatClient, LlmCallFailed
from app.parsing.pii_scrubber import scrub

PROMPT_VERSION = "suggest-v1"
ACTIONS = ("add_if_true", "learn")
MIN_TEXT, MAX_TEXT = 20, 280
_CONDITIONAL = re.compile(r"^\s*(?:if|only if|unless|where|when|in case)\b", re.IGNORECASE)
_FIGURE = re.compile(r"\d+\s*%|\b\d{2,}\b")
_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)

SYSTEM_PROMPT = """You write resume suggestions for skill gaps between a resume and a job description.

You are given the gap skills (each with its id, its name, whether the job lists it as required or preferred, and the job-description line that asks for it) and the skills the resume already shows, each with a short quote from the resume.

For EACH gap skill write exactly one suggestion:
- "action": "add_if_true" when the matched skills make it plausible that the candidate has used the gap skill but not written it down; otherwise "learn".
- "text": one or two sentences, at most 280 characters, that START with a condition, e.g. "If you have used X in ..., add ..." for add_if_true, or "If you have not used X yet, ..." for learn.

Never state or imply that the candidate has a skill. Never invent employers, projects, dates, numbers or percentages. Do not repeat the resume quotes.

Answer with JSON only, no prose: {"suggestions": [{"skill_id": "<id>", "action": "add_if_true" | "learn", "text": "<text>"}]}"""


@dataclass(frozen=True)
class Gap:
    skill_id: str
    name: str
    requirement: str  # "must_have" | "nice_to_have"
    jd_quote: str


@dataclass(frozen=True)
class Evidence:
    name: str
    resume_quote: str


@dataclass(frozen=True)
class SuggestionItem:
    skill_id: str
    action: Literal["add_if_true", "learn"]
    text: str


@dataclass(frozen=True)
class SuggestionResult:
    items: tuple[SuggestionItem, ...]
    source: Literal["llm", "template", "none"]
    attempts: int = 0
    dropped: int = 0
    warning: str | None = None


class Suggester(Protocol):
    def suggest(self, gaps: list[Gap], matched: list[Evidence], *, use_llm: bool) -> SuggestionResult:
        """Produce suggestions for skill gaps using the available strategy."""
        ...


def build_messages(gaps: list[Gap], matched: list[Evidence]) -> list[dict[str, str]]:
    """Build a scrubbed prompt from missing skills and matched evidence."""
    payload = {
        "gaps": [{"skill_id": g.skill_id, "name": g.name,
                  "required": g.requirement == "must_have",
                  "job_line": scrub(g.jd_quote).text} for g in gaps],
        "matched": [{"name": m.name, "resume_quote": scrub(m.resume_quote).text} for m in matched],
    }
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False, indent=1)}]


def prompt_fingerprint() -> str:
    """Hash of the fixed part of the prompt, for logs and the decisions record."""
    return hashlib.sha256(f"{PROMPT_VERSION}\n{SYSTEM_PROMPT}".encode()).hexdigest()[:16]


def validate(reply_text: str, gaps: list[Gap]) -> tuple[list[SuggestionItem], list[str]]:
    """Valid items, and one short problem per invalid item (no reply text)."""
    # Strip a Markdown fence and decode the first JSON object in the reply.
    cleaned = _FENCE.sub("", reply_text.strip())
    start = cleaned.find("{")
    if start < 0:
        return [], ["reply was not a JSON object"]
    try:
        payload, _ = json.JSONDecoder().raw_decode(cleaned[start:])
    except ValueError:
        return [], ["reply was not valid JSON"]
    items = payload.get("suggestions") if isinstance(payload, dict) else None
    if not isinstance(items, list):
        return [], ['reply has no "suggestions" list']
    known = {g.skill_id for g in gaps}
    valid: list[SuggestionItem] = []
    problems: list[str] = []
    seen: set[str] = set()
    # Accept only one conditional, nonnumeric suggestion for each known gap.
    for index, item in enumerate(items):
        where = f"item {index}"
        if not isinstance(item, dict):
            problems.append(f"{where}: not an object")
            continue
        skill_id, action, text = item.get("skill_id"), item.get("action"), item.get("text")
        if skill_id not in known:
            problems.append(f"{where}: skill_id is not one of the gap ids")
        elif skill_id in seen:
            problems.append(f"{where}: second suggestion for the same skill_id")
        elif action not in ACTIONS:
            problems.append(f"{where}: action must be add_if_true or learn")
        elif not isinstance(text, str) or not MIN_TEXT <= len(text.strip()) <= MAX_TEXT:
            problems.append(f"{where}: text must be {MIN_TEXT}-{MAX_TEXT} characters")
        elif not _CONDITIONAL.match(text):
            problems.append(f"{where}: text must start with a condition such as 'If you have'")
        elif _FIGURE.search(text):
            problems.append(f"{where}: text must not contain numbers or percentages")
        else:
            seen.add(skill_id)
            valid.append(SuggestionItem(skill_id, action, " ".join(text.split())))
    missing = known - seen
    if missing and not problems:
        problems.append(f"{len(missing)} gap(s) have no suggestion")
    return valid, problems


def template_for(gap: Gap) -> SuggestionItem:
    """A conditional suggestion that needs no model."""
    level = "listed as required" if gap.requirement == "must_have" else "listed as a plus"
    return SuggestionItem(gap.skill_id, "add_if_true",
                          f"If you have used {gap.name}, add it with where and how you used it; "
                          f"if not, note that the role has it {level}.")


class TemplateSuggester:
    def suggest(self, gaps, matched, *, use_llm: bool = False) -> SuggestionResult:
        """Produce suggestions for skill gaps using the available strategy."""
        if not gaps:
            return SuggestionResult((), "none")
        return SuggestionResult(tuple(template_for(g) for g in gaps), "template")


class LlmSuggester:
    """Validated LLM suggestions with one regeneration, templates as fallback."""

    def __init__(self, client: ChatClient | None, budget: Budget | None,
                 max_output_tokens: int = 1024, max_gaps: int = 8) -> None:
        """Store the LLM client, budget, and suggestion limits."""
        self.client = client
        self.budget = budget
        self.max_output_tokens = max_output_tokens
        self.max_gaps = max_gaps

    def _call(self, messages) -> str:
        """Reserve budget, call the LLM, record usage, and verify the model family."""
        worst = sum(len(m["content"]) for m in messages) // WORST_CASE_CHARS_PER_TOKEN
        self.budget.reserve(worst, self.max_output_tokens)
        reply = self.client.chat(messages, max_tokens=self.max_output_tokens)
        self.budget.record(reply.prompt_tokens, reply.completion_tokens,
                           reply.served_model, self.max_output_tokens)
        if not reply.served_model.lower().startswith(FAMILY_PREFIX):
            raise LlmCallFailed("LLM served a model outside the expected family")
        return reply.text

    def suggest(self, gaps, matched, *, use_llm: bool) -> SuggestionResult:
        """Produce suggestions for skill gaps using the available strategy."""
        from data.gen.spend_ledger import BudgetExceeded

        gaps = list(gaps)[: self.max_gaps]
        if not gaps:
            return SuggestionResult((), "none")
        fallback = TemplateSuggester().suggest(gaps, matched)
        # Always prepare a local fallback before risking a remote call.
        if not use_llm:
            return fallback
        if self.client is None or self.budget is None:
            return _with(fallback, "suggestions are templates: LLM not configured")
        messages = build_messages(gaps, list(matched))
        attempts = 0
        try:
            attempts += 1
            valid, problems = validate(self._call(messages), gaps)
            if problems:
                # Give the model one chance to repair a malformed response.
                retry = messages + [{"role": "user", "content": (
                    "Your answer had these problems:\n- " + "\n- ".join(problems)
                    + "\nAnswer again with JSON only, one suggestion per gap.")}]
                attempts += 1
                valid, problems = validate(self._call(retry), gaps)
        except (BudgetExceeded, LlmCallFailed) as exc:
            reason = str(exc) if isinstance(exc, LlmCallFailed) else "LLM spend cap reached"
            return _with(fallback, f"suggestions are templates: {reason}")
        dropped = len(gaps) - len(valid)
        warning = (f"{dropped} suggestion(s) failed validation twice and were dropped"
                   if dropped else None)
        return SuggestionResult(tuple(valid), "llm", attempts, dropped, warning)


def _with(result: SuggestionResult, warning: str) -> SuggestionResult:
    """Copy a suggestion result with an added warning."""
    return SuggestionResult(result.items, result.source, result.attempts, result.dropped, warning)
