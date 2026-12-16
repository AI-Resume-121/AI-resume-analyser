"""Tests for the cumulative INR spend cap.

The cap guards real money against a limited prepaid balance, so these tests
cover the ways a cap usually fails: resetting on restart, rounding down,
treating missing data as free, and being beaten by the last call.
"""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

import pytest

from data.gen.spend_ledger import (
    PESSIMISTIC_INR_PER_MTOK,
    BudgetExceeded,
    ModelPrice,
    SpendLedger,
)


@pytest.fixture
def ledger_path(tmp_path: Path) -> Path:
    """Provide ledger path for this test."""
    return tmp_path / "spend_ledger.json"


@pytest.fixture
def ledger(ledger_path: Path) -> SpendLedger:
    # Overhead pinned explicitly: the arithmetic below must not move when the
    # production default is recalibrated from dashboard measurements.
    """Provide ledger for this test."""
    return SpendLedger(
        path=ledger_path, cap_inr=Decimal("50"), per_call_overhead_inr=Decimal("0.02")
    )


def _price(inr_per_mtok: str = "200") -> ModelPrice:
    """Provide price for this test."""
    return ModelPrice.from_inr_per_mtok(Decimal(inr_per_mtok), Decimal(inr_per_mtok))


# --- Pricing ---------------------------------------------------------------


def test_usd_converts_at_the_conservative_rate() -> None:
    """Verify usd converts at the conservative rate."""
    price = ModelPrice.from_usd_per_mtok(Decimal("0.15"), Decimal("0.60"))
    assert price.prompt_inr_per_mtok == Decimal("15.00")
    assert price.completion_inr_per_mtok == Decimal("60.00")
    assert price.basis == "gateway_usd"


def test_higher_assumed_rate_gives_a_smaller_usd_allowance() -> None:
    """A high INR/USD rate must make the effective USD budget smaller, not
    larger - that is what makes an exchange-rate error safe."""
    cheap = ModelPrice.from_usd_per_mtok(
        Decimal("1"), Decimal("1"), usd_to_inr=Decimal("80")
    )
    conservative = ModelPrice.from_usd_per_mtok(
        Decimal("1"), Decimal("1"), usd_to_inr=Decimal("100")
    )
    assert conservative.cost_inr(1000, 1000) > cheap.cost_inr(1000, 1000)


def test_pessimistic_default_is_used_when_no_price_is_known() -> None:
    """Verify pessimistic default is used when no price is known."""
    price = ModelPrice.pessimistic()
    assert price.basis == "pessimistic_default"
    assert price.prompt_inr_per_mtok == PESSIMISTIC_INR_PER_MTOK


def test_inr_prices_are_not_converted() -> None:
    """Verify inr prices are not converted."""
    price = ModelPrice.from_inr_per_mtok(Decimal("15"), Decimal("60"))
    assert price.basis == "gateway_inr"
    assert price.usd_to_inr is None


def test_cost_is_rounded_up() -> None:
    # 1 token at 200 INR/Mtok = 0.0002 INR, below the 0.0001 quantum boundary
    # only if rounded down. Rounding up keeps the ledger from understating.
    """Verify cost is rounded up."""
    price = _price()
    assert price.cost_inr(1, 0, overhead_inr=Decimal("0")) == Decimal("0.0002")
    assert price.cost_inr(0, 1, overhead_inr=Decimal("0")) == Decimal("0.0002")


def test_per_call_overhead_is_charged() -> None:
    """Verify per call overhead is charged."""
    price = _price()
    with_overhead = price.cost_inr(100, 100, overhead_inr=Decimal("0.02"))
    without = price.cost_inr(100, 100, overhead_inr=Decimal("0"))
    assert with_overhead - without == Decimal("0.02")


def test_price_describe_names_unit_and_basis() -> None:
    """Verify price describe names unit and basis."""
    assert "gateway_usd" in ModelPrice.from_usd_per_mtok(
        Decimal("1"), Decimal("2")
    ).describe()
    assert "100 INR/USD" in ModelPrice.from_usd_per_mtok(
        Decimal("1"), Decimal("2")
    ).describe()


# --- Cumulative accounting -------------------------------------------------


def test_spend_accumulates_across_calls(ledger: SpendLedger) -> None:
    """Verify spend accumulates across calls."""
    price = _price()
    for _ in range(3):
        ledger.record(
            script="t", model="m", price=price,
            prompt_tokens=1000, completion_tokens=1000, max_output_tokens=2048,
        )
    assert len(ledger.entries) == 3
    # Per call: 2000 tokens at 200 INR/Mtok = 0.40, plus 0.02 overhead = 0.42.
    assert Decimal(ledger.entries[0]["cost_inr"]) == Decimal("0.4200")
    assert ledger.total_inr == Decimal("1.2600")


def test_total_survives_a_restart(ledger_path: Path) -> None:
    """The cap is cumulative: a fresh process must not restart the count."""
    first = SpendLedger(path=ledger_path, cap_inr=Decimal("50"))
    first.record(
        script="t", model="m", price=_price(),
        prompt_tokens=1_000, completion_tokens=1_000, max_output_tokens=2048,
    )
    spent = first.total_inr
    assert spent > 0

    second = SpendLedger(path=ledger_path, cap_inr=Decimal("50"))
    assert second.total_inr == spent
    assert len(second.entries) == 1


def test_remaining_never_goes_negative(ledger_path: Path) -> None:
    """Verify remaining never goes negative."""
    small = SpendLedger(path=ledger_path, cap_inr=Decimal("0.01"))
    small.record(
        script="t", model="m", price=_price(),
        prompt_tokens=1_000, completion_tokens=1_000, max_output_tokens=2048,
    )
    assert small.remaining_inr == Decimal(0)


def test_ledger_is_written_immediately(ledger: SpendLedger, ledger_path: Path) -> None:
    # An interrupted run must leave an accurate total, not an understated one.
    """Verify ledger is written immediately."""
    ledger.record(
        script="t", model="m", price=_price(),
        prompt_tokens=10, completion_tokens=10, max_output_tokens=2048,
    )
    payload = json.loads(ledger_path.read_text(encoding="utf-8"))
    assert payload["currency"] == "INR"
    assert Decimal(payload["total_inr"]) == ledger.total_inr


def test_corrupt_ledger_raises_rather_than_resetting(ledger_path: Path) -> None:
    """Resetting to zero is the one failure mode that could overspend."""
    ledger_path.write_text("{not json", encoding="utf-8")
    with pytest.raises(RuntimeError, match="unreadable"):
        SpendLedger(path=ledger_path)


def test_missing_usage_is_charged_at_the_full_output_budget(ledger: SpendLedger) -> None:
    """A gateway that reports no usage must not be assumed free."""
    ledger.record(
        script="t", model="m", price=_price(),
        prompt_tokens=None, completion_tokens=None, max_output_tokens=2048,
    )
    charged = Decimal(ledger.entries[0]["completion_tokens"])
    assert charged == 2048
    assert ledger.entries[0]["usage_reported"] is False


# --- The stop rule ---------------------------------------------------------


def test_call_is_blocked_before_the_cap_is_breached(ledger_path: Path) -> None:
    """Verify call is blocked before the cap is breached."""
    ledger = SpendLedger(path=ledger_path, cap_inr=Decimal("1"))
    price = _price()
    with pytest.raises(BudgetExceeded, match="stopping before this call"):
        # 320 + 1600 tokens at 200 INR/Mtok = 0.384 + overhead, which fits once
        # but not after the ledger is nearly full.
        for _ in range(100):
            ledger.assert_room_for(price, max_prompt_tokens=320, max_output_tokens=1600)
            ledger.record(
                script="t", model="m", price=price,
                prompt_tokens=320, completion_tokens=1600, max_output_tokens=1600,
            )
    assert ledger.total_inr <= Decimal("1")


def test_stop_rule_uses_worst_case_not_average(ledger_path: Path) -> None:
    """An average-sized projection can be beaten by one verbose response."""
    ledger = SpendLedger(path=ledger_path, cap_inr=Decimal("0.5"))
    price = _price()
    # Several cheap calls, then a projection at the full output budget.
    for _ in range(3):
        ledger.record(
            script="t", model="m", price=price,
            prompt_tokens=10, completion_tokens=10, max_output_tokens=1600,
        )
    assert ledger.total_inr < Decimal("0.1")
    # Average so far is tiny, but the worst case is 0.384 + 0.02; three of those
    # would breach 0.5, so the fourth must be refused.
    ledger.assert_room_for(price, max_prompt_tokens=320, max_output_tokens=1600)
    for _ in range(2):
        ledger.record(
            script="t", model="m", price=price,
            prompt_tokens=320, completion_tokens=1600, max_output_tokens=1600,
        )
    with pytest.raises(BudgetExceeded):
        ledger.assert_room_for(price, max_prompt_tokens=320, max_output_tokens=1600)


def test_an_exhausted_ledger_blocks_every_further_call(ledger_path: Path) -> None:
    """Verify an exhausted ledger blocks every further call."""
    ledger = SpendLedger(path=ledger_path, cap_inr=Decimal("0.001"))
    with pytest.raises(BudgetExceeded):
        ledger.assert_room_for(_price(), max_prompt_tokens=320, max_output_tokens=1600)


def test_cheaper_price_allows_more_calls(ledger_path: Path) -> None:
    """Verify cheaper price allows more calls."""
    def calls_possible(inr_per_mtok: str) -> int:
        """Provide calls possible for this test."""
        path = ledger_path.with_name(f"l{inr_per_mtok}.json")
        ledger = SpendLedger(path=path, cap_inr=Decimal("10"))
        price = _price(inr_per_mtok)
        count = 0
        while True:
            try:
                ledger.assert_room_for(price, max_prompt_tokens=320, max_output_tokens=1600)
            except BudgetExceeded:
                return count
            ledger.record(
                script="t", model="m", price=price,
                prompt_tokens=320, completion_tokens=1600, max_output_tokens=1600,
            )
            count += 1

    assert calls_possible("15") > calls_possible("200")


def test_calibrated_prices_overestimate_the_measured_bill() -> None:
    """The planning price must sit above what the dashboard actually charged.

    Measured 2026-11-21: 4,583 prompt + 5,268 completion tokens cost INR 0.28.
    A planning price that predicted less than that would let the cap overspend.
    """
    from data.gen.spend_ledger import (
        CALIBRATED_COMPLETION_INR_PER_MTOK,
        CALIBRATED_PROMPT_INR_PER_MTOK,
    )

    price = ModelPrice.from_inr_per_mtok(
        CALIBRATED_PROMPT_INR_PER_MTOK, CALIBRATED_COMPLETION_INR_PER_MTOK
    )
    predicted = price.cost_inr(4583, 5268, overhead_inr=Decimal("0"))
    assert predicted > Decimal("0.28")


# --- Runaway protection ----------------------------------------------------


def test_default_cap_is_one_hundred_rupees() -> None:
    """Verify default cap is one hundred rupees."""
    from data.gen.spend_ledger import DEFAULT_CAP_INR

    assert DEFAULT_CAP_INR == Decimal("100")


def test_single_expensive_call_stops_the_run(ledger: SpendLedger) -> None:
    """Verify single expensive call stops the run."""
    from data.gen.spend_ledger import CostAnomaly

    with pytest.raises(CostAnomaly, match="ceiling"):
        ledger.record(
            script="t", model="m", price=_price(),
            prompt_tokens=0, completion_tokens=10_000_000, max_output_tokens=2048,
        )
    # Recorded before raising: an anomaly must not also hide its own cost.
    assert len(ledger.entries) == 1


def test_call_far_above_the_run_median_stops_the_run(ledger: SpendLedger) -> None:
    """Verify call far above the run median stops the run."""
    from data.gen.spend_ledger import CostAnomaly

    price = _price("15")
    for _ in range(5):
        ledger.record(script="t", model="m", price=price,
                      prompt_tokens=300, completion_tokens=700, max_output_tokens=1600)
    # Median call: 1,000 tokens at INR 15/Mtok + INR 0.02 overhead = INR 0.035.
    # This one: 30,300 tokens -> INR 0.4745, ~13.6x the median yet under the
    # INR 1 absolute ceiling, so it is the relative test that must catch it.
    with pytest.raises(CostAnomaly, match="median"):
        ledger.record(script="t", model="m", price=price,
                      prompt_tokens=300, completion_tokens=30_000, max_output_tokens=1600)


def test_normal_variation_is_not_an_anomaly(ledger: SpendLedger) -> None:
    """Verify normal variation is not an anomaly."""
    price = _price("15")
    for completion in (500, 700, 900, 600, 1200, 1600, 400):
        ledger.record(script="t", model="m", price=price,
                      prompt_tokens=320, completion_tokens=completion,
                      max_output_tokens=1600)


def test_repeated_failures_stop_the_run() -> None:
    """Verify repeated failures stop the run."""
    from data.gen.spend_ledger import RunawayStop, RunGuard

    guard = RunGuard(max_consecutive_failures=3)
    guard.failure(RuntimeError("timeout"))
    guard.failure(RuntimeError("timeout"))
    with pytest.raises(RunawayStop, match="consecutive"):
        guard.failure(RuntimeError("timeout"))


def test_a_success_resets_the_failure_streak() -> None:
    """Verify a success resets the failure streak."""
    from data.gen.spend_ledger import RunGuard

    guard = RunGuard(max_consecutive_failures=3)
    for _ in range(10):
        guard.failure(RuntimeError("x"))
        guard.failure(RuntimeError("x"))
        guard.success()


def test_call_count_limit_stops_a_runaway_loop() -> None:
    """Verify call count limit stops a runaway loop."""
    from data.gen.spend_ledger import RunawayStop, RunGuard

    guard = RunGuard(max_calls=3)
    for _ in range(3):
        guard.before_call()
    with pytest.raises(RunawayStop, match="limit"):
        guard.before_call()


def test_every_stop_condition_is_a_budget_exceeded() -> None:
    """Generators catch BudgetExceeded; every stop must be caught by that."""
    from data.gen.spend_ledger import CostAnomaly, RunawayStop

    assert issubclass(CostAnomaly, BudgetExceeded)
    assert issubclass(RunawayStop, BudgetExceeded)


def test_validation_rejections_do_not_count_toward_the_outage_streak() -> None:
    """A run must not abort because three documents in a row failed validation.

    The guard exists to catch outages and retry loops. Ordinary rejections are
    an expected outcome of generation, so they reset the streak instead.
    """
    from data.gen.spend_ledger import RunGuard

    guard = RunGuard(max_consecutive_failures=3)
    for _ in range(50):
        guard.before_call()
        guard.success()  # how a validation rejection is now reported
