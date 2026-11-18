"""The check of the future lab's methods: measures by hand, against SciPy, and on a known model."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from qrlab.core.errors import ValidationError
from qrlab.lab import (
    band_hits,
    coverage_test,
    crps,
    independent,
    origins,
    pit,
    pit_test,
    portfolio_log_outcome,
    simulate_typed,
    typed_moments,
)
from qrlab.simulation import MAX_CELLS

YEARS = pd.date_range("2001-12-31", periods=10, freq="YE")


def test_pit_bands_and_crps_by_hand() -> None:
    sample = np.arange(1.0, 11.0)
    assert pit(sample, 3.5) == pytest.approx(0.3)
    assert pit(sample, 10.0) == 1.0
    assert pit(sample, 0.0) == 0.0
    grid = np.arange(0.0, 101.0)  # quantiles fall on whole numbers
    assert band_hits(grid, 70.0, [50.0, 90.0]) == {50.0: True, 90.0: True}
    assert band_hits(grid, 80.0, [50.0, 90.0]) == {50.0: False, 90.0: True}
    # Two points, 0 and 1, against 0: E|X - y| = 0.5, E|X - X'| = 2/4, so 0.5 - 0.25.
    assert crps(np.array([1.0, 0.0]), 0.0) == pytest.approx(0.25)
    assert crps(np.array([2.0, 2.0, 2.0]), 2.0) == pytest.approx(0.0)


def test_crps_of_a_normal_sample_against_the_closed_form() -> None:
    """CRPS(N(mu, s), y) = s [z (2 Phi(z) - 1) + 2 phi(z) - 1 / sqrt(pi)], z = (y - mu) / s."""
    rng = np.random.default_rng(11)
    sample = rng.normal(0.05, 0.2, 200_000)
    y = 0.3
    z = (y - 0.05) / 0.2
    exact = 0.2 * (z * (2 * stats.norm.cdf(z) - 1) + 2 * stats.norm.pdf(z) - 1 / math.sqrt(math.pi))
    assert crps(sample, y) == pytest.approx(exact, rel=0.01)


def test_the_tests_against_scipy() -> None:
    hits = [True] * 7 + [False] * 3
    assert coverage_test(hits, 0.9) == pytest.approx(stats.binomtest(7, 10, 0.9).pvalue)
    values = [0.05, 0.2, 0.33, 0.5, 0.61, 0.9]
    assert pit_test(values) == pytest.approx(stats.kstest(values, "uniform").pvalue)
    with pytest.raises(ValidationError, match="at least two independent origins"):
        coverage_test([True], 0.5)
    with pytest.raises(ValidationError, match="at least two independent origins"):
        pit_test([0.5])


def test_origins_end_their_window_one_period_before_by_hand() -> None:
    found = origins(YEARS, window=3, expanding=False, step=1, horizon=2)
    # The first decision is taken at the end of the fourth year (position 3): the window is
    # positions 0 to 2, the horizon starts at position 4 and must end by position 9.
    assert [(o.window_first, o.window_last, o.origin, o.first) for o in found] == [
        (0, 2, 3, 4), (1, 3, 4, 5), (2, 4, 5, 6), (3, 5, 6, 7), (4, 6, 7, 8),
    ]  # fmt: skip
    for item in found:
        assert item.window_last + 1 == item.origin
        assert item.first == item.origin + 1
    assert independent(found) == [True, False, True, False, True]
    growing = origins(YEARS, window=3, expanding=True, step=2, horizon=1)
    assert [(o.window_first, o.window_last, o.first) for o in growing] == [
        (0, 2, 4), (0, 4, 6), (0, 6, 8),
    ]  # fmt: skip
    assert independent(growing) == [True, True, True]
    with pytest.raises(ValidationError, match="at least two periods"):
        origins(YEARS, window=1, expanding=False, step=1, horizon=1)
    with pytest.raises(ValidationError, match="whole number of periods"):
        origins(YEARS, window=3, expanding=False, step=1, horizon=0)
    with pytest.raises(ValidationError, match="no origin fits"):
        origins(YEARS, window=12, expanding=False, step=1, horizon=1)
    assert origins(YEARS, window=3, expanding=False, step=1, horizon=7) == []


def test_portfolio_outcomes_by_hand() -> None:
    returns = np.array([[[0.10, 0.0], [-0.05, 0.02]]])  # one path, two periods
    weights = np.array([0.5, 0.5])
    nominal = portfolio_log_outcome(returns, weights, None)
    assert nominal[0] == pytest.approx(math.log(1.05) + math.log(1 - 0.015))
    real = portfolio_log_outcome(returns, weights, np.array([[0.01, 0.02]]))
    assert real[0] == pytest.approx(nominal[0] - math.log(1.01) - math.log(1.02))
    constant = portfolio_log_outcome(returns, weights, 0.01)
    assert constant[0] == pytest.approx(nominal[0] - 2 * math.log(1.01))
    with pytest.raises(ValidationError, match="-100 %"):
        portfolio_log_outcome(np.array([[[-1.0]]]), np.array([1.0]), None)


def _check(volatility: float) -> tuple[float, float]:
    """Truth: 300 annual log returns of a N(5 %, 15 %) block. Check a typed model of them."""
    truth = np.random.default_rng(2026).normal(0.05, 0.15, 300)
    model = typed_moments(
        pd.Series({"x": 0.05}), pd.Series({"x": volatility}),
        pd.DataFrame([[1.0]], index=["x"], columns=["x"]), periods_per_year=1,
    )  # fmt: skip
    hits, pits = [], []
    for i, realised in enumerate(truth):
        scenario = simulate_typed(
            model, engine="normal", dof=None, paths=2000, periods=1,
            rng=np.random.default_rng([7, i]), periods_per_year=1, max_cells=MAX_CELLS,
        )  # fmt: skip
        simulated = np.log1p(scenario.returns.returns[:, 0, 0])
        hits.append(band_hits(simulated, float(realised), [90.0])[90.0])
        pits.append(pit(simulated, float(realised)))
    return float(np.mean(hits)), coverage_test(hits, 0.9)


def test_the_check_of_the_check() -> None:
    """A correct model passes; one with half the true volatility fails, clearly."""
    coverage, p_value = _check(0.15)
    assert 0.85 < coverage < 0.95
    assert p_value > 0.01
    coverage, p_value = _check(0.075)
    assert coverage < 0.7  # half the volatility: 2 Phi(1.645 / 2) - 1, about 59 % of the truth
    assert p_value < 1e-6
