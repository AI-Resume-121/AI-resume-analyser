"""Chat client and spend budget for the LLM extractor.

Unlike the data-generation client, this one keeps **no disk cache** (a cache
would persist a user's resume), makes **one attempt** with a short timeout
(the service falls back instead of retrying), and turns every failure into
:class:`LlmCallFailed` with a short reason that never includes a response
body, so nothing the user sent can be echoed into logs or warnings.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Protocol

#: The model the few-shot prompt was frozen with (D26). Fixed, not read from
#: AICREDITS_MODEL, so the served backend is the evaluated one.
MODEL = "deepseek/deepseek-v4.1-flash-1017"
FAMILY_PREFIX = "deepseek"
TEMPERATURE = 0.0
#: Worst-case prompt tokens per character, for the before-call budget check.
WORST_CASE_CHARS_PER_TOKEN = 2


class LlmCallFailed(RuntimeError):
    """The call did not produce a usable reply. The message is a short reason."""


@dataclass(frozen=True, slots=True)
class ChatReply:
    text: str
    prompt_tokens: int | None
    completion_tokens: int | None
    served_model: str


class ChatClient(Protocol):
    def chat(self, messages: list[dict[str, str]], *, max_tokens: int) -> ChatReply: ...


class Budget(Protocol):
    """Stops a call before it can exceed a cap, and records what it cost."""

    def reserve(self, worst_prompt_tokens: int, max_output_tokens: int) -> None:
        """Raise ``BudgetExceeded`` if the worst case would breach a cap."""

    def record(self, prompt_tokens: int | None, completion_tokens: int | None,
               model: str, max_output_tokens: int) -> None: ...


class GatewayChatClient:
    """OpenAI-compatible ``/chat/completions``, one attempt, no cache."""

    def __init__(self, timeout: float, settings=None) -> None:
        from app.core.config import GatewaySettings

        self.settings = settings or GatewaySettings(model=MODEL)
        self.timeout = timeout

    def chat(self, messages: list[dict[str, str]], *, max_tokens: int) -> ChatReply:
        import httpx

        try:
            self.settings.assert_generation_allowed(purpose="serving")
        except RuntimeError as exc:
            reason = "not configured" if "not configured" in str(exc) else "model not allowlisted"
            raise LlmCallFailed(f"LLM gateway {reason}") from None
        url = f"{self.settings.base_url.rstrip('/')}/chat/completions"
        body = {"model": self.settings.model, "messages": messages,
                "temperature": TEMPERATURE, "max_tokens": max_tokens}
        headers = {"Authorization": f"Bearer {self.settings.api_key.get_secret_value()}",
                   "Content-Type": "application/json"}
        try:
            response = httpx.post(url, headers=headers, json=body, timeout=self.timeout)
        except httpx.TimeoutException:
            raise LlmCallFailed(f"LLM call timed out after {self.timeout:g} s") from None
        except httpx.HTTPError as exc:
            raise LlmCallFailed(f"LLM call failed ({type(exc).__name__})") from None
        if response.status_code >= 400:
            raise LlmCallFailed(f"LLM gateway returned HTTP {response.status_code}")
        try:
            payload = response.json()
            text = payload["choices"][0]["message"]["content"]
            usage = payload.get("usage") or {}
        except Exception:
            raise LlmCallFailed("LLM gateway returned an unexpected response shape") from None
        if not isinstance(text, str):
            raise LlmCallFailed("LLM reply had no content")
        return ChatReply(text=text, prompt_tokens=usage.get("prompt_tokens"),
                         completion_tokens=usage.get("completion_tokens"),
                         served_model=str(payload.get("model") or self.settings.model))


class LedgerBudget:
    """The project's ledger logic over the app's own ledger file.

    Stop-before-breach: a call is refused unless its worst case (prompt at two
    characters per token, the full output cap) fits under the cap.
    """

    def __init__(self, path: Path, cap_inr: float) -> None:
        from data.gen.spend_ledger import (
            CALIBRATED_COMPLETION_INR_PER_MTOK,
            CALIBRATED_PROMPT_INR_PER_MTOK,
            ModelPrice,
            SpendLedger,
        )

        path.parent.mkdir(parents=True, exist_ok=True)
        self.ledger = SpendLedger(path=path, cap_inr=Decimal(str(cap_inr)))
        self.price = ModelPrice.from_inr_per_mtok(CALIBRATED_PROMPT_INR_PER_MTOK,
                                                  CALIBRATED_COMPLETION_INR_PER_MTOK)

    def reserve(self, worst_prompt_tokens: int, max_output_tokens: int) -> None:
        self.ledger.assert_room_for(self.price, max_prompt_tokens=worst_prompt_tokens,
                                    max_output_tokens=max_output_tokens)

    def record(self, prompt_tokens, completion_tokens, model, max_output_tokens) -> None:
        self.ledger.record(script="app_llm_fewshot", model=model, price=self.price,
                           prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
                           max_output_tokens=max_output_tokens)
