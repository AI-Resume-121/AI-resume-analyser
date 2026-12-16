"""A persistent, cumulative spend ledger in INR with a hard cap.

The cap is on the **ledger total**, not on one run. A per-run cap is easy to
defeat by accident: re-running a script after a crash, or running it twice with
different arguments, would each start from zero. So every call is appended to a
file on disk, and the limit is checked against the running total.

Design choices, all in the direction of underspending:

* **Decimal, rounded up.** Money is never a float here, and every cost is
  rounded *up* to four decimal places, so the ledger can only ever overstate
  what has been spent.
* **Worst case before the call, actual after.** The stop rule projects the next
  call at its maximum possible size (full prompt plus the entire output token
  budget), because the real size is unknown until the response arrives. The
  ledger then records what the API actually reported.
* **A conservative USD rate.** Converting at a *high* INR-per-USD rate yields a
  *lower* USD allowance, so an exchange-rate error cannot overspend.
* **Unknown overheads are charged anyway.** A per-call overhead covers any
  gateway minimum charge or markup we cannot see. It defaults to a small
  non-zero value rather than zero, since assuming no markup is the one
  assumption that could breach the cap.

The ledger lives under ``data/private/`` and is gitignored: it records model
names and token counts, which are operational details, not project artefacts.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal, ROUND_UP
from pathlib import Path
from typing import Any, Final

from app.core.config import PROJECT_ROOT

LEDGER_PATH: Final[Path] = PROJECT_ROOT / "data" / "private" / "spend_ledger.json"

#: Hard cumulative cap across every run of every generation script, in INR.
#: Raised from 50 to 100 on 2026-11-22 at the owner's instruction: credit is
#: not the constraint, the owner will say when about INR 10 is left, and the cap
#: now exists to stop a *bug* draining the account rather than to ration spend.
DEFAULT_CAP_INR: Final[Decimal] = Decimal("100")

#: No single call should cost anywhere near this. A normal generation call costs
#: INR 0.03-0.12 at calibrated prices; anything above this ceiling means a
#: pricing mistake or a pathological response, and the run stops at once.
MAX_SINGLE_CALL_INR: Final[Decimal] = Decimal("1.00")

#: A call costing more than this multiple of the run's median is anomalous.
ANOMALY_FACTOR: Final[Decimal] = Decimal("10")

#: Calls needed before the median is trusted for the anomaly test.
ANOMALY_MIN_HISTORY: Final[int] = 5

#: Conservative USD -> INR rate. A higher rate means a lower USD allowance, so
#: erring high errs toward underspending. The real market rate is lower.
DEFAULT_USD_TO_INR: Final[Decimal] = Decimal("100")

#: Charged per call on top of token costs, covering any gateway minimum or
#: markup not visible to us. Non-zero on purpose: assuming zero markup is the
#: assumption that could breach the cap.
#:
#: Calibrated on 2026-11-21 from the dashboard: 58 calls (36 of them 403
#: refusals) cost INR 0.28 in total, which matches token-only pricing - no
#: per-call charge was detectable. The earlier default of INR 0.02 made the
#: ledger overstate spend 11x (INR 3.13 recorded vs INR 0.28 billed), enough to
#: halt generation at a ninth of real capacity. A token value is kept purely as
#: a hedge against an undocumented minimum: 1,000 calls add INR 1.
DEFAULT_PER_CALL_OVERHEAD_INR: Final[Decimal] = Decimal("0.001")

#: Measured-basis planning prices, INR per million tokens. From DeepSeek's
#: published flash rates at the conservative 100 INR/USD. Checked against the
#: dashboard: they predict INR 0.385 for the 9,851 tokens actually billed at
#: INR 0.28, so they overestimate by ~37% - the safe direction.
CALIBRATED_PROMPT_INR_PER_MTOK: Final[Decimal] = Decimal("15")
CALIBRATED_COMPLETION_INR_PER_MTOK: Final[Decimal] = Decimal("60")

#: Used when the gateway reports no price at all. Deliberately far above any
#: plausible real rate: a cap computed from a too-low price does not cap.
#: 200 INR/Mtok == USD 2.00/Mtok at the conservative rate above.
PESSIMISTIC_INR_PER_MTOK: Final[Decimal] = Decimal("200")

_CENTS = Decimal("0.0001")


class BudgetExceeded(RuntimeError):
    """Raised when a call would push the cumulative total past the cap.

    Also the base class of every other stop condition below, so a generator
    that handles this one handles all of them: each means "stop spending now".
    """


class CostAnomaly(BudgetExceeded):
    """Raised when one call costs far more than the run's normal calls."""


class RunawayStop(BudgetExceeded):
    """Raised on repeated call failures or when a run exceeds its call budget."""


def _round_up(value: Decimal) -> Decimal:
    """Round to four decimal places, always upward."""
    return value.quantize(_CENTS, rounding=ROUND_UP)


@dataclass(frozen=True, slots=True)
class ModelPrice:
    """Prices for one model, normalised to INR per million tokens.

    Attributes:
        prompt_inr_per_mtok: Input price.
        completion_inr_per_mtok: Output price.
        basis: How these were obtained - ``gateway_inr``, ``gateway_usd``
            (converted) or ``pessimistic_default``. Printed with every estimate
            so a number is never mistaken for a measured price.
        usd_to_inr: Rate used, when the basis is ``gateway_usd``.
    """

    prompt_inr_per_mtok: Decimal
    completion_inr_per_mtok: Decimal
    basis: str
    usd_to_inr: Decimal | None = None

    @classmethod
    def pessimistic(cls) -> ModelPrice:
        """The fallback price for a gateway that reports none."""
        return cls(
            prompt_inr_per_mtok=PESSIMISTIC_INR_PER_MTOK,
            completion_inr_per_mtok=PESSIMISTIC_INR_PER_MTOK,
            basis="pessimistic_default",
        )

    @classmethod
    def from_usd_per_mtok(
        cls, prompt_usd: Decimal, completion_usd: Decimal,
        *, usd_to_inr: Decimal = DEFAULT_USD_TO_INR,
    ) -> ModelPrice:
        """Convert gateway-reported USD prices to INR."""
        return cls(
            prompt_inr_per_mtok=prompt_usd * usd_to_inr,
            completion_inr_per_mtok=completion_usd * usd_to_inr,
            basis="gateway_usd",
            usd_to_inr=usd_to_inr,
        )

    @classmethod
    def from_inr_per_mtok(cls, prompt_inr: Decimal, completion_inr: Decimal) -> ModelPrice:
        """Use gateway-reported INR prices directly, with no conversion."""
        return cls(
            prompt_inr_per_mtok=prompt_inr,
            completion_inr_per_mtok=completion_inr,
            basis="gateway_inr",
        )

    def cost_inr(
        self, prompt_tokens: int, completion_tokens: int,
        *, overhead_inr: Decimal = DEFAULT_PER_CALL_OVERHEAD_INR,
    ) -> Decimal:
        """Cost of one call, rounded up, including the per-call overhead."""
        tokens = (
            Decimal(prompt_tokens) * self.prompt_inr_per_mtok
            + Decimal(completion_tokens) * self.completion_inr_per_mtok
        ) / Decimal(1_000_000)
        return _round_up(tokens + overhead_inr)

    def describe(self) -> str:
        """One-line summary naming the unit and basis."""
        rate = (
            f", converted at {self.usd_to_inr} INR/USD"
            if self.basis == "gateway_usd" and self.usd_to_inr is not None
            else ""
        )
        return (
            f"INR {self.prompt_inr_per_mtok}/Mtok in, "
            f"INR {self.completion_inr_per_mtok}/Mtok out "
            f"[{self.basis}{rate}]"
        )


@dataclass
class SpendLedger:
    """Append-only record of API spend, capped on its cumulative total."""

    path: Path = LEDGER_PATH
    cap_inr: Decimal = DEFAULT_CAP_INR
    per_call_overhead_inr: Decimal = DEFAULT_PER_CALL_OVERHEAD_INR
    entries: list[dict[str, Any]] = field(default_factory=list)
    max_single_call_inr: Decimal = MAX_SINGLE_CALL_INR
    anomaly_factor: Decimal = ANOMALY_FACTOR
    #: Costs recorded by *this* process, for the anomaly test. Kept separate
    #: from ``entries`` so earlier runs' probes cannot skew this run's median.
    _run_costs: list[Decimal] = field(default_factory=list, repr=False)

    def __post_init__(self) -> None:
        """Initialize derived fields after SpendLedger is created."""
        self.load()

    def load(self) -> None:
        """Read the ledger from disk, tolerating absence but not corruption.

        A corrupt ledger raises rather than resetting to zero: silently
        restarting the count is the one failure mode that could overspend.
        """
        if not self.path.exists():
            self.entries = []
            return
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            self.entries = list(payload["entries"])
        except Exception as exc:
            raise RuntimeError(
                f"spend ledger at {self.path} is unreadable ({exc}). Refusing to "
                "continue: treating it as empty would restart the cumulative "
                "count and could exceed the cap. Inspect or delete it deliberately."
            ) from exc

    @property
    def total_inr(self) -> Decimal:
        """Cumulative spend across every recorded call."""
        return sum((Decimal(e["cost_inr"]) for e in self.entries), Decimal(0))

    @property
    def remaining_inr(self) -> Decimal:
        """Headroom left under the cap; never negative."""
        return max(self.cap_inr - self.total_inr, Decimal(0))

    def assert_room_for(
        self, price: ModelPrice, *, max_prompt_tokens: int, max_output_tokens: int
    ) -> None:
        """Raise unless the next call fits, costed at its maximum size.

        Projecting the worst case rather than an average is what makes the cap
        hold on the final call: an average-sized projection can be beaten by a
        single verbose response.
        """
        worst_case = price.cost_inr(
            max_prompt_tokens, max_output_tokens, overhead_inr=self.per_call_overhead_inr
        )
        if self.total_inr + worst_case > self.cap_inr:
            raise BudgetExceeded(
                f"stopping before this call: ledger total INR {self.total_inr} "
                f"+ worst-case INR {worst_case} would exceed the INR {self.cap_inr} "
                f"cap (headroom INR {self.remaining_inr}). "
                f"{len(self.entries)} call(s) recorded so far."
            )

    def record(
        self, *, script: str, model: str, price: ModelPrice,
        prompt_tokens: int | None, completion_tokens: int | None,
        max_output_tokens: int,
    ) -> Decimal:
        """Append one call and persist immediately. Returns its cost.

        Missing token counts are charged at the full output budget, because a
        gateway that reports no usage must not be assumed free.
        """
        prompt = prompt_tokens if prompt_tokens is not None else 0
        completion = (
            completion_tokens if completion_tokens is not None else max_output_tokens
        )
        cost = price.cost_inr(prompt, completion, overhead_inr=self.per_call_overhead_inr)

        self.entries.append(
            {
                "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "script": script,
                "model": model,
                "prompt_tokens": prompt,
                "completion_tokens": completion,
                "usage_reported": completion_tokens is not None,
                "price_basis": price.basis,
                "inr_per_mtok_prompt": str(price.prompt_inr_per_mtok),
                "inr_per_mtok_completion": str(price.completion_inr_per_mtok),
                "overhead_inr": str(self.per_call_overhead_inr),
                "cost_inr": str(cost),
                "cumulative_inr": str(self.total_inr + cost),
            }
        )
        self.save()
        self._check_anomaly(cost, script=script, model=model)
        self._run_costs.append(cost)
        return cost

    def _check_anomaly(self, cost: Decimal, *, script: str, model: str) -> None:
        """Raise if this call's cost is implausible. The call is already recorded.

        Recording first and raising second keeps the ledger truthful: the money
        was spent either way, and an anomaly must not also hide itself.
        """
        if cost > self.max_single_call_inr:
            raise CostAnomaly(
                f"single call cost INR {cost} (> INR {self.max_single_call_inr} ceiling) "
                f"in {script} for {model}; stopping. Check the price basis."
            )
        if len(self._run_costs) >= ANOMALY_MIN_HISTORY:
            ordered = sorted(self._run_costs)
            median = ordered[len(ordered) // 2]
            if median > 0 and cost > median * self.anomaly_factor:
                raise CostAnomaly(
                    f"call cost INR {cost}, {cost / median:.0f}x this run's median "
                    f"INR {median} ({script}, {model}); stopping."
                )

    def save(self) -> None:
        """Write the ledger atomically.

        Written to a temporary file and renamed, so an interrupted write cannot
        leave a truncated ledger that would later read as a smaller total.
        """
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "currency": "INR",
            "cap_inr": str(self.cap_inr),
            "per_call_overhead_inr": str(self.per_call_overhead_inr),
            "total_inr": str(self.total_inr),
            "entries": self.entries,
        }
        handle = tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=self.path.parent, delete=False, suffix=".tmp"
        )
        try:
            with handle:
                json.dump(payload, handle, indent=2)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(handle.name, self.path)
        except BaseException:
            Path(handle.name).unlink(missing_ok=True)
            raise

    def summary(self) -> str:
        """One-line status for script output."""
        return (
            f"ledger: {len(self.entries)} call(s), INR {self.total_inr} spent, "
            f"INR {self.remaining_inr} of INR {self.cap_inr} cap remaining"
        )


@dataclass
class RunGuard:
    """Stops a run that is failing or looping, independently of cost.

    Cost checks alone miss the cheap failure modes: an outage where every call
    errors at zero cost, or a retry loop issuing thousands of small calls. This
    counts calls and consecutive failures and stops on either limit.
    """

    max_calls: int = 500
    max_consecutive_failures: int = 3
    calls: int = 0
    consecutive_failures: int = 0

    def before_call(self) -> None:
        """Raise if this run has already made its maximum number of calls."""
        if self.calls >= self.max_calls:
            raise RunawayStop(
                f"run reached its limit of {self.max_calls} calls; stopping. "
                "A run this long suggests a retry loop or a wrong target."
            )
        self.calls += 1

    def success(self) -> None:
        """Reset the failure streak after a call that returned a response."""
        self.consecutive_failures = 0

    def failure(self, error: Exception) -> None:
        """Count a failed call; raise once failures repeat."""
        self.consecutive_failures += 1
        if self.consecutive_failures >= self.max_consecutive_failures:
            raise RunawayStop(
                f"{self.consecutive_failures} consecutive call failures, last: "
                f"{error}; stopping rather than retrying into an outage."
            )
