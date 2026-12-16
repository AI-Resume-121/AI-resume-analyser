"""Costs the whole generation plan against the INR cap. Makes no API call.

    python scripts/spend_plan.py
    python scripts/spend_plan.py --training 80
    python scripts/spend_plan.py --prompt-inr-per-mtok 15 --completion-inr-per-mtok 60

Prints three stages - the dry run, the paired test renderings, the training
examples - under the pessimistic default price and, when given, the
gateway-reported price. If the total exceeds the cap it proposes a smaller
training count and re-costs the plan.

The paired test renderings are never reduced: they are the only part of the
evaluation that separates author style from task difficulty, and 15 pairs is
already the minimum for a paired comparison. Training examples are the elastic
part, because a fine-tune degrades gradually with fewer of them while a broken
comparison cannot be repaired by anything.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.gen.spend_ledger import (  # noqa: E402
    DEFAULT_CAP_INR,
    DEFAULT_PER_CALL_OVERHEAD_INR,
    DEFAULT_USD_TO_INR,
    ModelPrice,
    SpendLedger,
)

#: Expected token counts per call. Prompt sizes are measured from the rendered
#: templates; output sizes are estimates until the dry run replaces them.
DRY_RUN_CALLS = 10          # 5 blueprints x 2 renderers
PAIRED_CALLS = 30           # 15 blueprints x 2 renderers
PAIRED_PROMPT_TOKENS = 320
PAIRED_OUTPUT_TOKENS = 700
#: Training examples emit labels as well as document text, so they are longer.
TRAINING_PROMPT_TOKENS = 400
TRAINING_OUTPUT_TOKENS = 1800

#: Row (e) of the evaluation: the teacher, prompt-only, over all 60 test
#: examples. Rows (a)-(d) run the local Qwen model and cost nothing; row (e) is
#: a hosted API call per test document, and an earlier version of this plan
#: omitted it entirely. The prompt carries a whole document plus the schema, so
#: it is much larger than a generation prompt.
ROW_E_CALLS = 60
ROW_E_PROMPT_TOKENS = 1500
ROW_E_OUTPUT_TOKENS = 800


@dataclass(frozen=True, slots=True)
class Stage:
    """One costed stage of the plan."""

    label: str
    calls: int
    prompt_tokens: int
    output_tokens: int
    reducible: bool

    def cost(self, price: ModelPrice, overhead: Decimal) -> Decimal:
        """Estimate this plan's cost from call count and token pricing."""
        return Decimal(self.calls) * price.cost_inr(
            self.prompt_tokens, self.output_tokens, overhead_inr=overhead
        )


def build_stages(
    training: int, *, paired_blueprints: int = 15, attempt_factor: float = 1.0,
    include_dry_run: bool = True,
) -> list[Stage]:
    """The remaining stages, in the order they would run.

    ``paired_blueprints`` covers over-generation: at a pair yield below 100%,
    more blueprints than the 15 needed must be rendered. ``attempt_factor`` is
    the mean calls per rendering, which exceeds 1 because a rejected rendering
    is retried. The dry run is omitted once it has run, since the ledger
    already holds its real cost.
    """
    paired_calls = round(paired_blueprints * 2 * attempt_factor)
    stages = []
    if include_dry_run:
        stages.append(
            Stage("(a) 5-blueprint dry run", DRY_RUN_CALLS, PAIRED_PROMPT_TOKENS, PAIRED_OUTPUT_TOKENS, False)
        )
    return stages + [
        Stage(f"(b) paired: {paired_blueprints} blueprints x2 x{attempt_factor}", paired_calls,
              PAIRED_PROMPT_TOKENS, PAIRED_OUTPUT_TOKENS, False),
        Stage(f"(c) {training} training free-form", training, TRAINING_PROMPT_TOKENS, TRAINING_OUTPUT_TOKENS, True),
        Stage("(e) row (e) teacher eval, 60 docs", ROW_E_CALLS, ROW_E_PROMPT_TOKENS, ROW_E_OUTPUT_TOKENS, False),
    ]


def print_plan(
    stages: list[Stage], prices: dict[str, ModelPrice], overhead: Decimal, cap: Decimal,
    already_spent: Decimal,
) -> dict[str, Decimal]:
    """Print the cost table. Returns the total per price basis."""
    names = list(prices)
    width = max(len(s.label) for s in stages) + 2

    header = "stage".ljust(width) + "calls  " + "  ".join(f"{n:>18}" for n in names)
    print(header)
    print("-" * len(header))

    totals = {name: Decimal(0) for name in names}
    for stage in stages:
        row = stage.label.ljust(width) + f"{stage.calls:>5}  "
        cells = []
        for name in names:
            cost = stage.cost(prices[name], overhead)
            totals[name] += cost
            cells.append(f"INR {cost:>14.4f}")
        print(row + "  ".join(cells))

    print("-" * len(header))
    print("TOTAL".ljust(width) + f"{sum(s.calls for s in stages):>5}  "
          + "  ".join(f"INR {totals[n]:>14.4f}" for n in names))
    if already_spent > 0:
        print("already on ledger".ljust(width) + "       "
              + "  ".join(f"INR {already_spent:>14.4f}" for _ in names))
        print("TOTAL incl. ledger".ljust(width) + "       "
              + "  ".join(f"INR {totals[n] + already_spent:>14.4f}" for n in names))
    print()
    for name in names:
        print(f"  {name}: {prices[name].describe()}")
    print(f"  per-call overhead charged: INR {overhead} "
          "(covers any gateway minimum or markup not visible to us)")
    print(f"  cap: INR {cap} cumulative across ALL runs")
    return totals


def main() -> int:
    """Cost the plan. Returns 1 if it does not fit under the cap."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--training", type=int, default=150)
    parser.add_argument("--reduced-training", type=int, default=80,
                        help="Fallback count proposed if the full plan does not fit.")
    parser.add_argument("--cap-inr", type=Decimal, default=DEFAULT_CAP_INR)
    parser.add_argument("--overhead-inr", type=Decimal, default=DEFAULT_PER_CALL_OVERHEAD_INR)
    parser.add_argument("--prompt-inr-per-mtok", type=Decimal, default=None,
                        help="Gateway-reported input price, INR per million tokens.")
    parser.add_argument("--completion-inr-per-mtok", type=Decimal, default=None,
                        help="Gateway-reported output price, INR per million tokens.")
    parser.add_argument("--prompt-usd-per-mtok", type=Decimal, default=None,
                        help="Gateway-reported input price in USD; converted at --usd-to-inr.")
    parser.add_argument("--completion-usd-per-mtok", type=Decimal, default=None,
                        help="Gateway-reported output price in USD; converted at --usd-to-inr.")
    parser.add_argument("--usd-to-inr", type=Decimal, default=DEFAULT_USD_TO_INR)
    parser.add_argument("--paired-blueprints", type=int, default=15,
                        help="Blueprints to render, including over-generation.")
    parser.add_argument("--attempt-factor", type=float, default=1.0,
                        help="Mean calls per rendering, including retries.")
    parser.add_argument("--dry-run-done", action="store_true",
                        help="Omit stage (a); its real cost is already on the ledger.")
    args = parser.parse_args()

    prices: dict[str, ModelPrice] = {"pessimistic": ModelPrice.pessimistic()}
    if args.prompt_inr_per_mtok is not None and args.completion_inr_per_mtok is not None:
        prices["gateway (INR)"] = ModelPrice.from_inr_per_mtok(
            args.prompt_inr_per_mtok, args.completion_inr_per_mtok
        )
    elif args.prompt_usd_per_mtok is not None and args.completion_usd_per_mtok is not None:
        prices["gateway (USD->INR)"] = ModelPrice.from_usd_per_mtok(
            args.prompt_usd_per_mtok, args.completion_usd_per_mtok, usd_to_inr=args.usd_to_inr
        )

    ledger = SpendLedger(cap_inr=args.cap_inr, per_call_overhead_inr=args.overhead_inr)
    print(f"{ledger.summary()}\n")

    totals = print_plan(
        build_stages(args.training, paired_blueprints=args.paired_blueprints, attempt_factor=args.attempt_factor, include_dry_run=not args.dry_run_done), prices, args.overhead_inr, args.cap_inr, ledger.total_inr
    )

    # Decide on the measured basis when one is given. The pessimistic column is
    # a placeholder for when nothing is known; once the dashboard has priced
    # real calls it is reference only, and deciding on it would reject plans
    # that comfortably fit.
    measured = [name for name in totals if name != "pessimistic"]
    basis = measured[0] if measured else "pessimistic"
    worst = totals[basis] + ledger.total_inr
    worst_basis = basis
    print()
    if measured:
        print(f"verdict basis: {basis} (pessimistic shown for reference only)")

    if worst <= args.cap_inr:
        print(f"FITS: worst case INR {worst:.4f} <= cap INR {args.cap_inr} "
              f"(basis: {worst_basis}). Full plan with {args.training} training examples.")
        return 0

    print(f"DOES NOT FIT: worst case INR {worst:.4f} > cap INR {args.cap_inr} "
          f"(basis: {worst_basis}).")
    print(f"\nRe-costed with (c) reduced to {args.reduced_training}; (b) is never reduced:\n")
    reduced = print_plan(
        build_stages(args.reduced_training, paired_blueprints=args.paired_blueprints, attempt_factor=args.attempt_factor, include_dry_run=not args.dry_run_done), prices, args.overhead_inr, args.cap_inr,
        ledger.total_inr,
    )
    reduced_worst = reduced[basis] + ledger.total_inr
    print()
    if reduced_worst <= args.cap_inr:
        print(f"REDUCED PLAN FITS: INR {reduced_worst:.4f} <= cap INR {args.cap_inr}.")
    else:
        print(f"REDUCED PLAN STILL DOES NOT FIT: INR {reduced_worst:.4f} > INR {args.cap_inr}. "
              "Reduce (c) further or raise the cap.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
