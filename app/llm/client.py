"""Chat client and budget protocol for the app's LLM calls (guards: app/llm/guard.py).

Unlike the data-generation client, this one keeps **no disk cache** (a cache
would persist a user's resume), makes **one attempt** with a short timeout
(the service falls back instead of retrying), and turns every failure into
:class:`LlmCallFailed` with a short reason that never includes a response
body, so nothing the user sent can be echoed into logs or warnings.
"""

from __future__ import annotations

from dataclasses import dataclass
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
    # Contract for sending messages and receiving a chat reply.
    def chat(self, messages: list[dict[str, str]], *, max_tokens: int) -> ChatReply: ...


class Budget(Protocol):
    """Stops a call before it can exceed a cap, and records what it cost."""

    def reserve(self, worst_prompt_tokens: int, max_output_tokens: int) -> None:
        """Raise ``BudgetExceeded`` if the worst case would breach a cap."""

    # Contract for recording token usage after a chat request.
    def record(self, prompt_tokens: int | None, completion_tokens: int | None,
               model: str, max_output_tokens: int) -> None: ...


class GatewayChatClient:
    """OpenAI-compatible ``/chat/completions``, one attempt, no cache."""

    def __init__(self, timeout: float, settings=None) -> None:
        """Store the gateway client and model configuration."""
        from app.core.config import GatewaySettings

        self.settings = settings or GatewaySettings(model=MODEL)
        self.timeout = timeout

    def chat(self, messages: list[dict[str, str]], *, max_tokens: int) -> ChatReply:
        """Send messages to the configured chat backend and return its reply."""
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
