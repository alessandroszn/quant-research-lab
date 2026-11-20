"""The future lab's copula method (design note 16.3, step 16.3b).

Each margin is the window's own values, drawn by the inverse of its empirical distribution at
the copula's uniform; the dependence is the stated family fitted to the window's ranks.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from qrlab.core.errors import ValidationError
from qrlab.lab import (
    INFLATION,
    Scenario,
    empirical_quantiles,
    shifted_scenario,
    simulate_copula,
    simulate_estimated,
)
from qrlab.risk.copula import elliptical_tau, fit_copula, pseudo_observations


def _window(rng: np.random.Generator, n: int = 120) -> pd.DataFrame:
    """Monthly returns of two blocks moved by one factor, and an inflation of their own."""
    factor = rng.standard_t(5, n)
    frame = pd.DataFrame(
        {
            "equity": 0.006 + 0.04 * factor / math.sqrt(5 / 3),
            "bonds": 0.002 + 0.01 * (0.5 * factor + rng.standard_normal(n)),
            INFLATION: 0.002 + 0.001 * (0.3 * factor + rng.standard_normal(n)),
        },
        index=pd.date_range("2010-01-31", periods=n, freq="ME", name="date"),
    )
    return frame


def _simulate(window: pd.DataFrame, family: str, seed: int = 7, paths: int = 400) -> Scenario:
    return simulate_copula(
        window, family=family, paths=paths, periods=60, rng=np.random.default_rng(seed),
        periods_per_year=12, max_cells=10_000_000,
    )  # fmt: skip


# ------------------------------------------------------------------------------ by hand
def test_the_empirical_quantile_by_hand() -> None:
    # Sorted, the window is [-0.01, 0.00, 0.02, 0.03]; the draw takes the value at floor(u n),
    # so each value has probability 1/4: u in [0, 0.25) gives -0.01, [0.25, 0.5) gives 0.00 ...
    # and u = 1 (a rounding at the edge) the largest.
    values = np.array([0.03, -0.01, 0.02, 0.00])
    u = np.array([0.0, 0.1, 0.2499, 0.25, 0.6, 0.99, 1.0])
    np.testing.assert_array_equal(
        empirical_quantiles(values, u), [-0.01, -0.01, -0.01, 0.0, 0.02, 0.03, 0.03]
    )
    grid = np.array([[0.1, 0.9], [0.5, 0.75]])
    assert empirical_quantiles(values, grid).shape == (2, 2)
    assert values.tolist() == [0.03, -0.01, 0.02, 0.00]  # the input is untouched


# ------------------------------------------------------------------------------ the method
def test_the_margins_are_the_window_s_own(rng: np.random.Generator) -> None:
    window = _window(rng)
    scenario = _simulate(window, "t")
    assert scenario.method == "copula"
    returns = scenario.returns
    assert returns.assets == ("equity", "bonds")
    assert returns.returns.shape == (400, 60, 2)
    assert returns.engine == "copula"
    inflation = scenario.inflation
    assert inflation is not None
    assert inflation.shape == (400, 60)
    columns = {"equity": returns.returns[..., 0], "bonds": returns.returns[..., 1],
               INFLATION: inflation}  # fmt: skip
    for name, drawn in columns.items():
        history = window[name].to_numpy()
        # Every draw is one of the window's values: nothing beyond the window can happen.
        assert np.isin(drawn, history).all(), name
        assert drawn.min() >= history.min()
        assert drawn.max() <= history.max()
        # Each value is drawn about 1/n of the time: the window's quantiles come back.
        for level in (10, 50, 90):
            target = np.sort(history)[math.floor(level / 100 * len(history))]
            assert np.percentile(drawn, level, method="inverted_cdf") == pytest.approx(
                target, abs=np.ptp(history) * 0.03
            ), (name, level)


def test_the_pairs_keep_the_fitted_dependence(rng: np.random.Generator) -> None:
    window = _window(rng)
    for family in ("gaussian", "t"):
        scenario = _simulate(window, family)
        fit = scenario.copula
        assert fit is not None
        assert scenario.inflation is not None
        assert fit.family == family
        reference = fit_copula(pseudo_observations(window), family)
        assert fit.loglik == pytest.approx(reference.loglik)
        drawn = scenario.returns.returns
        tau = stats.kendalltau(drawn[:100, :, 0].ravel(), drawn[:100, :, 1].ravel()).statistic
        assert tau == pytest.approx(elliptical_tau(fit.rho("equity", "bonds")), abs=0.03)
        with_inflation = stats.kendalltau(
            drawn[:100, :, 0].ravel(),
            scenario.inflation[:100].ravel(),
        ).statistic
        assert with_inflation == pytest.approx(
            elliptical_tau(fit.rho("equity", INFLATION)), abs=0.03
        )


def test_the_assumptions_are_the_window_s(rng: np.random.Generator) -> None:
    window = _window(rng)
    scenario = _simulate(window, "t")
    estimated = simulate_estimated(
        window, engine="normal", dof=None, paths=10, periods=12, rng=np.random.default_rng(1),
        periods_per_year=12, max_cells=10_000_000,
    )  # fmt: skip
    table = scenario.assumptions
    columns = ["annual_mean_log_return", "annual_volatility", "standard_error_of_mean", "periods"]
    pd.testing.assert_frame_equal(table[columns], estimated.assumptions[columns])
    assert table["source"].iloc[0] == (
        "the window's own values from 2010-01 to 2019-12, tied by a t copula"
    )
    pd.testing.assert_frame_equal(scenario.correlation, estimated.correlation)
    assert scenario.period_means is not None
    assert estimated.period_means is not None
    pd.testing.assert_series_equal(scenario.period_means, estimated.period_means)


def test_the_same_seed_gives_the_same_paths(rng: np.random.Generator) -> None:
    window = _window(rng)
    first = _simulate(window, "gaussian", seed=3)
    again = _simulate(window, "gaussian", seed=3)
    other = _simulate(window, "gaussian", seed=4)
    np.testing.assert_array_equal(first.returns.returns, again.returns.returns)
    assert not np.array_equal(first.returns.returns, other.returns.returns)


def test_the_volatility_change_is_a_new_draw_from_a_stretched_window(
    rng: np.random.Generator,
) -> None:
    # Stretching each block's log returns by 1.25 around their mean keeps their ranks, so the
    # copula, the uniforms and the drawn positions stay the same: the change on the same draws
    # equals drawing again, with the same seed, from the stretched window.
    window = _window(rng)
    scenario = _simulate(window, "t")
    changed = shifted_scenario(scenario, "vol_up", periods_per_year=12)
    assert changed is not None
    logs = np.log1p(window[["equity", "bonds"]])
    stretched = window.copy()
    stretched[["equity", "bonds"]] = np.expm1(logs.mean() + 1.25 * (logs - logs.mean()))
    again = _simulate(stretched, "t")
    np.testing.assert_allclose(
        changed.returns.returns,
        again.returns.returns,
        rtol=0,
        atol=1e-12,
    )


def test_clayton_on_positive_dependence_only(rng: np.random.Generator) -> None:
    window = _window(rng)
    noise = 0.0005 * rng.standard_normal(120)
    positive = window.assign(**{INFLATION: 0.002 + 0.01 * window["equity"] + noise})
    scenario = _simulate(positive, "clayton")
    assert scenario.copula is not None
    assert scenario.copula.theta is not None
    negative = window.assign(bonds=-window["equity"] + 0.001 * rng.standard_normal(120))
    with pytest.raises(ValidationError, match="equity / bonds has a negative Kendall's tau"):
        _simulate(negative, "clayton")


def test_what_is_refused(rng: np.random.Generator) -> None:
    window = _window(rng)
    with pytest.raises(ValidationError, match="59 periods; the copula method needs at least 60"):
        _simulate(window.iloc[:59], "t")
    with pytest.raises(ValidationError, match="cells exceed max_cells"):
        simulate_copula(
            window, family="t", paths=400, periods=60, rng=np.random.default_rng(1),
            periods_per_year=12, max_cells=1000,
        )  # fmt: skip
    gap = window.copy()
    gap.iloc[5, 0] = np.nan
    with pytest.raises(ValidationError, match="no value for 2010-06-30"):
        _simulate(gap, "t")


def test_the_sizes_must_be_positive(rng: np.random.Generator) -> None:
    window = _window(rng)
    with pytest.raises(ValidationError, match="paths must be a positive int, got 0"):
        simulate_copula(
            window, family="t", paths=0, periods=60, rng=np.random.default_rng(1),
            periods_per_year=12, max_cells=1000,
        )  # fmt: skip
