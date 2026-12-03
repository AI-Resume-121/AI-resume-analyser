"""Aggregate statistics from the spend ledger, and nothing else.

    python scripts/ledger_stats.py

The ledger lives in ``data/private/``. This script loads it through
:class:`data.gen.spend_ledger.SpendLedger`, the same loader every paid script
uses, and prints exactly six aggregates: the call count, the mean, median and
p95 of prompt and completion tokens per call, and the total in INR.

It deliberately prints no per-call row, timestamp, script name, model name or
price field. The point is to give a measured token basis for cost estimates
without opening the private directory to anything finer-grained.

p95 uses the nearest-rank method: the smallest value with at least 95% of
calls at or below it. It is always an observed value, never an interpolation.
"""

from __future__ import annotations

import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.gen.spend_ledger import SpendLedger  # noqa: E402


def nearest_rank(values: list[int], quantile: float) -> int:
    """The nearest-rank quantile of ``values``. Raises on an empty list."""
    if not values:
        raise ValueError("no values")
    ordered = sorted(values)
    rank = max(1, math.ceil(quantile * len(ordered)))
    return ordered[rank - 1]


def describe(label: str, values: list[int]) -> str:
    """One line: mean, median and p95 of a token column."""
    return (
        f"{label:22} mean {statistics.fmean(values):8.1f}   "
        f"median {statistics.median(values):8.1f}   "
        f"p95 {nearest_rank(values, 0.95):6d}"
    )


def main() -> int:
    """Print the six aggregates. Returns an exit code."""
    ledger = SpendLedger()
    prompt = [int(entry["prompt_tokens"]) for entry in ledger.entries]
    completion = [int(entry["completion_tokens"]) for entry in ledger.entries]

    print(f"calls                  {len(ledger.entries)}")
    if ledger.entries:
        print(describe("prompt tokens/call", prompt))
        print(describe("completion tokens/call", completion))
    print(f"total INR              {ledger.total_inr}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
