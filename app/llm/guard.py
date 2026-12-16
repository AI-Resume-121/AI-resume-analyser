"""Spend and load guards for the app's LLM calls.

Three independent limits, all configured through ``APP_*`` settings:

* **daily INR cap, per UTC day**, enforced twice: in memory for this process,
  and in a ledger file per UTC day (``app_spend_<YYYY-MM-DD>.json``) under the
  project's stop-before-breach rule. A call is refused unless its worst case
  fits under the cap on *both* counts. The memory count is what still holds if
  the ledger file is lost or reset (a Space restart can wipe its disk); the
  ledger is what still holds across a restart when the disk survives.
* **per-session call cap**: one browser session (or one API request) may make
  at most this many LLM calls, counted when a call is reserved, so failed calls
  count too.
* **concurrency cap**: at most this many LLM calls in flight; a call that
  finds no free slot is refused at once rather than queued.

Every refusal raises :class:`BudgetExceeded` or :class:`LlmCallFailed`, which
the extractor and the suggester turn into a fallback, never an error page.
A cost anomaly reported by the ledger trips the guard for the rest of the
process. Nothing here sees document text.
"""

from __future__ import annotations

import threading
from contextlib import contextmanager
from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Callable

from app.llm.client import ChatClient, ChatReply, LlmCallFailed


def utc_today() -> date:
    """Return the current UTC date for daily budget accounting."""
    return datetime.now(timezone.utc).date()


class SpendGuard:
    """Process-wide daily cap and concurrency slots."""

    def __init__(self, ledger_dir: Path, daily_cap_inr: float, concurrency: int,
                 *, today: Callable[[], date] = utc_today) -> None:
        """Store the shared spend guard or session budget dependencies."""
        from data.gen.spend_ledger import (
            CALIBRATED_COMPLETION_INR_PER_MTOK,
            CALIBRATED_PROMPT_INR_PER_MTOK,
            ModelPrice,
        )

        self.ledger_dir = ledger_dir
        self.cap = Decimal(str(daily_cap_inr))
        self.price = ModelPrice.from_inr_per_mtok(CALIBRATED_PROMPT_INR_PER_MTOK,
                                                  CALIBRATED_COMPLETION_INR_PER_MTOK)
        self._today = today
        self._lock = threading.Lock()
        self._spent: dict[date, Decimal] = {}
        self._slots = threading.BoundedSemaphore(max(1, concurrency))
        self.tripped: str | None = None

    def _ledger(self, day: date):
        """Open the spend ledger for a given date."""
        from data.gen.spend_ledger import SpendLedger

        self.ledger_dir.mkdir(parents=True, exist_ok=True)
        return SpendLedger(path=self.ledger_dir / f"app_spend_{day.isoformat()}.json",
                           cap_inr=self.cap)

    def spent_today(self) -> Decimal:
        """Return the amount charged in this process today."""
        with self._lock:
            return self._spent.get(self._today(), Decimal(0))

    def reserve(self, worst_prompt_tokens: int, max_output_tokens: int) -> None:
        """Check the applicable spend and call caps before an LLM call."""
        from data.gen.spend_ledger import BudgetExceeded

        with self._lock:
            if self.tripped:
                raise BudgetExceeded(f"LLM disabled for this process: {self.tripped}")
            day = self._today()
            try:
                ledger = self._ledger(day)
            except Exception as exc:  # unreadable ledger: fail closed
                raise BudgetExceeded("app spend ledger unreadable") from exc
            worst = self.price.cost_inr(worst_prompt_tokens, max_output_tokens,
                                        overhead_inr=ledger.per_call_overhead_inr)
            # Check both the process-local estimate and the persisted ledger cap.
            if self._spent.get(day, Decimal(0)) + worst > self.cap:
                raise BudgetExceeded("daily LLM spend cap reached (in-memory count)")
            try:
                ledger.assert_room_for(self.price, max_prompt_tokens=worst_prompt_tokens,
                                       max_output_tokens=max_output_tokens)
            except BudgetExceeded:
                raise BudgetExceeded("daily LLM spend cap reached (ledger)") from None

    def record(self, prompt_tokens: int | None, completion_tokens: int | None,
               model: str, max_output_tokens: int, script: str) -> None:
        """Charge an LLM call to the applicable ledger."""
        from data.gen.spend_ledger import DEFAULT_PER_CALL_OVERHEAD_INR, CostAnomaly

        with self._lock:
            day = self._today()
            # Charged as the ledger charges: missing usage costs the full output cap.
            completion = completion_tokens if completion_tokens is not None else max_output_tokens
            cost = self.price.cost_inr(prompt_tokens or 0, completion,
                                       overhead_inr=DEFAULT_PER_CALL_OVERHEAD_INR)
            self._spent[day] = self._spent.get(day, Decimal(0)) + cost
            try:
                self._ledger(day).record(script=script, model=model, price=self.price,
                                         prompt_tokens=prompt_tokens,
                                         completion_tokens=completion_tokens,
                                         max_output_tokens=max_output_tokens)
            except CostAnomaly:
                self.tripped = "cost anomaly reported by the ledger"
            except Exception:
                # The memory count above still holds the cap for this process.
                pass

    @contextmanager
    def slot(self):
        """Hold a concurrency slot for the duration of a call."""
        if not self._slots.acquire(blocking=False):
            raise LlmCallFailed("LLM busy: too many concurrent calls")
        try:
            yield
        finally:
            self._slots.release()


class SessionBudget:
    """The :class:`~app.llm.client.Budget` one session spends through.

    :meth:`labelled` gives a view with another ledger label that shares this
    session's call counter, so extraction and suggestions draw on one cap.
    """

    def __init__(self, guard: SpendGuard, call_cap: int, script: str = "app_llm",
                 _counter: list[int] | None = None) -> None:
        """Store the shared spend guard or session budget dependencies."""
        self.guard = guard
        self.call_cap = call_cap
        self.script = script
        self._counter = _counter if _counter is not None else [0]

    @property
    def calls(self) -> int:
        """Return the shared count of reserved session calls."""
        return self._counter[0]

    def labelled(self, script: str) -> SessionBudget:
        """Create a budget view with a new ledger label and shared counter."""
        return SessionBudget(self.guard, self.call_cap, script, self._counter)

    def reserve(self, worst_prompt_tokens: int, max_output_tokens: int) -> None:
        """Check the applicable spend and call caps before an LLM call."""
        from data.gen.spend_ledger import BudgetExceeded

        if self._counter[0] >= self.call_cap:
            raise BudgetExceeded("per-session LLM call cap reached")
        self.guard.reserve(worst_prompt_tokens, max_output_tokens)
        self._counter[0] += 1

    def record(self, prompt_tokens, completion_tokens, model, max_output_tokens) -> None:
        """Charge an LLM call to the applicable ledger."""
        self.guard.record(prompt_tokens, completion_tokens, model, max_output_tokens,
                          self.script)


class GuardedClient:
    """A :class:`ChatClient` that takes a concurrency slot for each call."""

    def __init__(self, client: ChatClient, guard: SpendGuard) -> None:
        """Store the shared spend guard or session budget dependencies."""
        self.client = client
        self.guard = guard

    def chat(self, messages, *, max_tokens: int) -> ChatReply:
        """Forward a chat request while holding a concurrency slot."""
        with self.guard.slot():
            return self.client.chat(messages, max_tokens=max_tokens)
