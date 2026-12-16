"""Tests for the interval statistics used to report validation results.

Both functions here exist to stop a specific overclaim: a normal interval at
n=3 understates uncertainty, and an unpaired bootstrap over two systems scored
on the same documents discards the pairing and widens the interval until a real
difference looks like noise.
"""

from __future__ import annotations

import statistics

import pytest

from training.eval_bio import T_975, merge_overlapping, paired_bootstrap, set_prf, t_interval


# --- Student-t interval -----------------------------------------------------


def test_t_quantile_for_three_seeds_is_the_published_value() -> None:
    """t(0.975, 2) = 4.302653. Using 1.96 here would be wrong by 2.2x."""
    assert T_975[2] == pytest.approx(4.302653, abs=1e-6)


def test_t_interval_is_wider_than_the_normal_interval() -> None:
    """Verify t interval is wider than the normal interval."""
    values = [0.8979, 0.8973, 0.8913]
    interval = t_interval(values)
    deviation = statistics.stdev(values)
    normal_half = 1.96 * deviation / len(values) ** 0.5
    assert interval["half_width"] > normal_half
    assert interval["df"] == 2
    assert interval["t_quantile"] == pytest.approx(4.302653, abs=1e-6)


def test_t_interval_brackets_the_mean() -> None:
    """Verify t interval brackets the mean."""
    interval = t_interval([0.80, 0.85, 0.90])
    assert interval["low"] < interval["mean"] < interval["high"]
    assert interval["mean"] == pytest.approx(0.85)


def test_t_interval_degrades_safely_on_one_value() -> None:
    """Verify t interval degrades safely on one value."""
    assert t_interval([0.5]) == {"mean": 0.5, "n": 1}


# --- Paired bootstrap -------------------------------------------------------


def test_paired_bootstrap_is_reproducible_under_a_fixed_seed() -> None:
    """Verify paired bootstrap is reproducible under a fixed seed."""
    first = {f"d{i}": 0.9 for i in range(30)}
    second = {f"d{i}": 0.8 for i in range(30)}
    a = paired_bootstrap(first, second, resamples=2000, seed=7)
    b = paired_bootstrap(first, second, resamples=2000, seed=7)
    assert a == b


def test_paired_bootstrap_detects_a_consistent_difference() -> None:
    """A uniform 0.1 gap should exclude zero and never reverse sign."""
    first = {f"d{i}": 0.9 for i in range(40)}
    second = {f"d{i}": 0.8 for i in range(40)}
    result = paired_bootstrap(first, second, resamples=2000, seed=7)
    assert result["observed_difference"] == pytest.approx(0.1)
    assert result["low"] > 0
    assert result["sign_reversal_share"] == 0.0


def test_paired_bootstrap_reports_noise_as_noise() -> None:
    """Alternating signs average to zero; the interval must straddle zero."""
    first = {f"d{i}": 0.9 if i % 2 else 0.7 for i in range(40)}
    second = {f"d{i}": 0.7 if i % 2 else 0.9 for i in range(40)}
    result = paired_bootstrap(first, second, resamples=4000, seed=7)
    assert result["low"] < 0 < result["high"]


def test_paired_bootstrap_uses_only_shared_documents() -> None:
    """Verify paired bootstrap uses only shared documents."""
    result = paired_bootstrap(
        {"a": 0.9, "b": 0.9, "c": 0.9}, {"a": 0.8, "b": 0.8}, resamples=500, seed=1
    )
    assert result["documents"] == 2


def test_paired_bootstrap_on_no_overlap_reports_zero_documents() -> None:
    """Verify paired bootstrap on no overlap reports zero documents."""
    assert paired_bootstrap({"a": 1.0}, {"b": 1.0})["documents"] == 0


# --- Set scoring and span merging -------------------------------------------


def test_set_prf_on_a_perfect_match() -> None:
    """Verify set prf on a perfect match."""
    assert set_prf({"a", "b"}, {"a", "b"}) == (1.0, 1.0, 1.0)


def test_set_prf_counts_an_extra_prediction_against_precision() -> None:
    """Verify set prf counts an extra prediction against precision."""
    precision, recall, _ = set_prf({"a"}, {"a", "b"})
    assert precision == 0.5 and recall == 1.0


def test_set_prf_treats_two_empty_sets_as_correct() -> None:
    """A document with no skills and no predictions is not a failure."""
    assert set_prf(set(), set()) == (1.0, 1.0, 1.0)


def test_set_prf_scores_zero_when_nothing_was_predicted() -> None:
    """Verify set prf scores zero when nothing was predicted."""
    assert set_prf({"a"}, set()) == (0.0, 0.0, 0.0)


def test_overlapping_spans_from_adjacent_chunks_collapse() -> None:
    """Chunks overlap by design, so the same entity is predicted twice."""
    assert merge_overlapping({(10, 16), (10, 18)}) == {(10, 18)}


def test_distinct_spans_are_kept_apart() -> None:
    """Verify distinct spans are kept apart."""
    assert merge_overlapping({(0, 5), (10, 15)}) == {(0, 5), (10, 15)}
