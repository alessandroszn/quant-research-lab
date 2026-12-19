"""Risk contributions and construction on building blocks, by hand and against the library."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from qrlab.core.errors import ValidationError
from qrlab.core.returns import ReturnKind
from qrlab.core.series import NanPolicy
from qrlab.lab import (
    View,
    black_litterman_returns,
    black_litterman_table,
    constraint_binding,
    constraint_breaks,
    construct,
    estimate_covariance,
    excess_returns,
    frontier_table,
    risk_table,
    stability_table,
    turnover,
    window_moments,
)
from qrlab.optimization import Constraints, minimum_variance
from qrlab.risk import CovarianceEstimate, effective_number_of_bets, ledoit_wolf_covariance
from qrlab.stats import stationary_bootstrap_indices

NAMES = ["a", "b"]


def _cov(matrix: list[list[float]]) -> CovarianceEstimate:
    return CovarianceEstimate(pd.DataFrame(matrix, index=NAMES, columns=NAMES), "sample", 60, 0)


# Two uncorrelated blocks with volatilities 20 % and 10 % a period.
UNCORRELATED = _cov([[0.04, 0.0], [0.0, 0.01]])
LONG_ONLY = Constraints(long_only=True, bounds={}, groups={}, turnover=None, current=None)


def _constraints(
    bounds: dict[str, tuple[float, float]] | None = None,
    groups: dict[str, tuple[tuple[str, ...], float, float]] | None = None,
) -> Constraints:
    return Constraints(
        long_only=True, bounds=bounds or {}, groups=groups or {}, turnover=None, current=None
    )


def _window(rows: dict[str, list[float]]) -> pd.DataFrame:
    n = len(next(iter(rows.values())))
    return pd.DataFrame(rows, index=pd.date_range("2000-01-31", periods=n, freq="ME"))


def test_window_moments_by_hand() -> None:
    # Mean 0.01; deviations 0, 0.02, -0.02, 0: s = sqrt(0.0008 / 3) = 0.0163299.
    window = _window({"a": [0.01, 0.03, -0.01, 0.01]})
    m = window_moments(window, periods_per_year=12).loc["a"]
    s = math.sqrt(0.0008 / 3)
    assert m["annual_mean"] == pytest.approx(0.12, abs=1e-12)
    assert m["annual_volatility"] == pytest.approx(s * math.sqrt(12), abs=1e-12)  # 0.0565685
    assert m["standard_error_of_mean"] == pytest.approx(s / 2 * 12, abs=1e-12)  # 0.0979796
    assert m["periods"] == 4


def test_volatility_contributions_by_hand() -> None:
    # Sigma w = (0.6*0.04 + 0.4*0.01, 0.6*0.01 + 0.4*0.0225) = (0.028, 0.015);
    # variance 0.6*0.028 + 0.4*0.015 = 0.0228; contributions w_i (Sigma w)_i / vol.
    cov = _cov([[0.04, 0.01], [0.01, 0.0225]])
    window = _window({"a": [-0.10, -0.05] + [0.01] * 18, "b": [0.02, -0.04] + [0.0] * 18})
    table, totals = risk_table(
        pd.Series({"a": 0.6, "b": 0.4}), cov, window, confidence=0.9, periods_per_year=4
    )
    vol = math.sqrt(0.0228)
    assert totals["annual_volatility"] == pytest.approx(vol * 2, abs=1e-12)
    assert table["volatility_contribution"].tolist() == pytest.approx(
        [0.0168 / vol * 2, 0.006 / vol * 2], abs=1e-12
    )
    assert table["volatility_contribution"].sum() == pytest.approx(totals["annual_volatility"])
    assert table["volatility_share"].tolist() == pytest.approx([0.0168 / 0.0228, 0.006 / 0.0228])
    # At 90 % the tail is the 2 worst of 20 periods: -0.052 and -0.046, so ES = 0.049;
    # a gives -(0.6 * -0.10 + 0.6 * -0.05) / 2 = 0.045, b gives -(0.008 - 0.016) / 2 = 0.004.
    assert totals["es_per_period"] == pytest.approx(0.049, abs=1e-12)
    assert table["es_contribution"].tolist() == pytest.approx([0.045, 0.004], abs=1e-12)
    assert table["es_share"].sum() == pytest.approx(1.0)
    assert totals["effective_bets"] == pytest.approx(
        effective_number_of_bets(cov, pd.Series({"a": 0.6, "b": 0.4}))
    )


def test_weights_not_held_are_zero_and_two_equal_bets_count_two() -> None:
    cov = _cov([[0.01, 0.0], [0.0, 0.01]])
    window = _window({"a": [0.01, -0.02, 0.03, 0.0], "b": [0.0, 0.01, -0.01, 0.02]})
    _, totals = risk_table(
        pd.Series({"a": 0.5, "b": 0.5}), cov, window, confidence=0.75, periods_per_year=12
    )
    assert totals["effective_bets"] == pytest.approx(2.0)  # exp(ln 2): two equal bets
    table, _ = risk_table(pd.Series({"a": 1.0}), cov, window, confidence=0.75, periods_per_year=12)
    assert table["weight"].tolist() == [1.0, 0.0]


def test_the_methods_on_two_uncorrelated_blocks_by_hand() -> None:
    # Minimum variance: w_a = s_b^2 / (s_a^2 + s_b^2) = 0.01 / 0.05 = 0.2.
    mv = construct("minimum_variance", UNCORRELATED, constraints=LONG_ONLY, excess=None)
    assert mv.weights.tolist() == pytest.approx([0.2, 0.8], abs=1e-8)
    # A bound that binds: a at least 30 %.
    bound = _constraints({"a": (0.3, 1.0)})
    assert construct(
        "minimum_variance", UNCORRELATED, constraints=bound, excess=None
    ).weights.tolist() == pytest.approx([0.3, 0.7], abs=1e-8)
    # Equal risk budgets: w proportional to 1/sigma = (5, 10), so (1/3, 2/3).
    rp = construct("risk_parity", UNCORRELATED, constraints=bound, excess=None)
    assert rp.weights.tolist() == pytest.approx([1 / 3, 2 / 3], abs=1e-8)
    # HRP on two uncorrelated blocks: inverse variance, (25, 100), so (0.2, 0.8).
    hrp = construct("hrp", UNCORRELATED, constraints=bound, excess=None)
    assert hrp.weights.tolist() == pytest.approx([0.2, 0.8], abs=1e-8)
    # HRP does not take the bound: the check names what it breaks.
    assert constraint_breaks(hrp.weights, bound) == "a 20.0% outside [30%, 100%]"
    assert constraint_breaks(rp.weights, bound) == ""
    # Maximum diversification with mu = sigma: (1/3, 2/3), and (0.5, 0.5) when a >= 50 %.
    md = construct("maximum_diversification", UNCORRELATED, constraints=LONG_ONLY, excess=None)
    assert md.weights.tolist() == pytest.approx([1 / 3, 2 / 3], abs=1e-7)
    half = _constraints({"a": (0.5, 1.0)})
    assert construct(
        "maximum_diversification", UNCORRELATED, constraints=half, excess=None
    ).weights.tolist() == pytest.approx([0.5, 0.5], abs=1e-8)
    # Maximum Sharpe with excess (0.04, 0.02): (1/3, 2/3); with a group b <= 60 %: (0.4, 0.6).
    excess = pd.Series({"a": 0.04, "b": 0.02})
    ms = construct("maximum_sharpe", UNCORRELATED, constraints=LONG_ONLY, excess=excess)
    assert ms.weights.tolist() == pytest.approx([1 / 3, 2 / 3], abs=1e-7)
    group = _constraints(groups={"bonds": (("b",), 0.0, 0.6)})
    capped = construct("maximum_sharpe", UNCORRELATED, constraints=group, excess=excess)
    assert capped.weights.tolist() == pytest.approx([0.4, 0.6], abs=1e-8)
    assert constraint_breaks(ms.weights, group) == "bonds 66.7% outside [0%, 60%]"
    assert constraint_breaks(capped.weights, group) == ""


def test_construct_refusals() -> None:
    with pytest.raises(ValidationError, match="needs expected returns and a risk-free rate"):
        construct("maximum_sharpe", UNCORRELATED, constraints=LONG_ONLY, excess=None)
    with pytest.raises(ValidationError, match="unknown method 'frontier'"):
        construct("frontier", UNCORRELATED, constraints=LONG_ONLY, excess=None)


def test_the_frontier_end_points() -> None:
    # Per-period expected (0.04, 0.02); with a at most 50 % the highest return is
    # 0.5 * 0.04 + 0.5 * 0.02 = 0.03; the lowest-risk end is minimum variance, (0.2, 0.8).
    expected = pd.Series({"a": 0.04, "b": 0.02})
    cap = _constraints({"a": (0.0, 0.5)})
    table = frontier_table(expected, UNCORRELATED, cap, points=5, periods_per_year=1)
    assert len(table) == 5
    first, last = table.iloc[0], table.iloc[-1]
    assert first["annual_return"] == pytest.approx(0.2 * 0.04 + 0.8 * 0.02, abs=1e-9)
    assert first["annual_volatility"] == pytest.approx(math.sqrt(0.04 * 0.04 + 0.64 * 0.01))
    assert [first["a"], first["b"]] == pytest.approx([0.2, 0.8], abs=1e-7)
    mv = minimum_variance(UNCORRELATED, cap).weights
    assert [first["a"], first["b"]] == pytest.approx(mv.tolist(), abs=1e-7)
    assert last["annual_return"] == pytest.approx(0.03, abs=1e-9)
    assert [last["a"], last["b"]] == pytest.approx([0.5, 0.5], abs=1e-6)
    # The returns rise evenly, (0.03 - 0.024) / 4 = 0.0015 a step, and the volatility never
    # falls along the frontier.
    assert np.diff(table["annual_return"]).tolist() == pytest.approx([0.0015] * 4, abs=1e-9)
    assert (np.diff(table["annual_volatility"]) >= -1e-12).all()
    # Annual figures: P = 12 multiplies the return by 12 and the volatility by sqrt(12).
    monthly = frontier_table(expected, UNCORRELATED, cap, points=5, periods_per_year=12)
    assert monthly["annual_return"].tolist() == pytest.approx(
        (table["annual_return"] * 12).tolist()
    )
    assert monthly["annual_volatility"].tolist() == pytest.approx(
        (table["annual_volatility"] * math.sqrt(12)).tolist()
    )


def test_a_frontier_with_a_group_and_a_bound_that_holds() -> None:
    # b at least 70 % as a group: the highest return is 0.3 * 0.04 + 0.7 * 0.02 = 0.026, and
    # minimum variance (0.2, 0.8) already meets the group.
    expected = pd.Series({"a": 0.04, "b": 0.02})
    group = _constraints({"a": (0.0, 0.9)}, {"bonds": (("b",), 0.7, 1.0)})
    table = frontier_table(expected, UNCORRELATED, group, points=3, periods_per_year=1)
    assert table["annual_return"].tolist() == pytest.approx([0.024, 0.025, 0.026], abs=1e-9)
    assert table["b"].tolist() == pytest.approx([0.8, 0.75, 0.7], abs=1e-6)
    # The bound on a holds for every point; only a broken group is named.
    weights = pd.Series({"a": 0.5, "b": 0.5})
    assert constraint_breaks(weights, group) == "bonds 50.0% outside [70%, 100%]"


def test_frontier_refusals() -> None:
    expected = pd.Series({"a": 0.04, "b": 0.02})
    with pytest.raises(ValidationError, match="at least 2 points"):
        frontier_table(expected, UNCORRELATED, LONG_ONLY, points=1, periods_per_year=1)
    impossible = _constraints(groups={"g": (("a",), 0.6, 1.0), "h": (("b",), 0.6, 1.0)})
    with pytest.raises(ValidationError, match="infeasible"):
        frontier_table(expected, UNCORRELATED, impossible, points=3, periods_per_year=1)


def test_estimate_covariance(rng: np.random.Generator) -> None:
    window = _window({"a": list(rng.normal(0, 0.04, 24)), "b": list(rng.normal(0, 0.02, 24))})
    lw = estimate_covariance(window, "ledoit_wolf")
    direct = ledoit_wolf_covariance(window, kind=ReturnKind.SIMPLE, missing=NanPolicy.RAISE)
    pd.testing.assert_frame_equal(lw.matrix, direct.matrix)
    assert estimate_covariance(window, "sample").matrix.to_numpy() == pytest.approx(
        window.cov().to_numpy()
    )
    with pytest.raises(ValidationError, match="covariance must be one of"):
        estimate_covariance(window, "ewma")
    with pytest.raises(ValidationError, match=r"the window has 2 periods; .* needs at least 3"):
        estimate_covariance(window.iloc[:2], "sample")


def test_excess_returns() -> None:
    window = _window({"a": [0.01, 0.03], "b": [0.0, 0.02]})
    assert excess_returns(window, None, None) is None
    from_window = excess_returns(window, None, 0.001)
    assert from_window is not None
    assert from_window.tolist() == pytest.approx([0.019, 0.009])  # means 0.02 and 0.01
    typed = excess_returns(window, pd.Series({"b": 0.005, "a": 0.004}), 0.001)
    assert typed is not None
    assert typed.tolist() == pytest.approx([0.003, 0.004])  # in the window's block order


def _random_window(rng: np.random.Generator, n: int = 60) -> pd.DataFrame:
    common = rng.normal(0, 0.02, n)
    return _window(
        {
            "a": list(0.006 + common + rng.normal(0, 0.03, n)),
            "b": list(0.003 + 0.5 * common + rng.normal(0, 0.01, n)),
            "c": list(0.001 + rng.normal(0, 0.002, n)),
        }
    )


def test_stability_is_reproducible_and_matches_each_resample(rng: np.random.Generator) -> None:
    window = _random_window(rng)
    cap = _constraints(groups={"ab": (("a", "b"), 0.2, 0.8)})
    settings = {
        "estimator": "sample",
        "constraints": cap,
        "typed_expected": None,
        "risk_free": 0.001,
        "resamples": 100,
        "mean_block_length": 3.0,
    }
    methods = ["minimum_variance", "risk_parity", "maximum_sharpe"]
    first = stability_table(window, methods, rng=np.random.default_rng(7), **settings)  # type: ignore[arg-type]
    again = stability_table(window, methods, rng=np.random.default_rng(7), **settings)  # type: ignore[arg-type]
    pd.testing.assert_frame_equal(first, again)
    assert len(first) == 3 * 3
    # Re-run the 100 resamples one by one: the percentiles are those of the methods run alone.
    indices = stationary_bootstrap_indices(
        len(window), mean_block_length=3.0, n_resamples=100, rng=np.random.default_rng(7)
    )
    alone, groups = [], []
    for rows in indices:
        sample = window.iloc[rows].set_axis(window.index)
        cov = estimate_covariance(sample, "sample")
        result = construct("minimum_variance", cov, constraints=cap, excess=None)
        alone.append(result.weights["a"])
        groups.append(result.weights["a"] + result.weights["b"])
    row = first[(first["method"] == "minimum_variance") & (first["block"] == "a")].iloc[0]
    assert [row["p5"], row["p50"], row["p95"]] == pytest.approx(
        np.percentile(alone, [5, 50, 95]).tolist(), abs=1e-12
    )
    assert row["spread"] == pytest.approx(row["p95"] - row["p5"])
    assert row["resamples"] == 100
    assert row["failed"] == 0
    # The constrained method keeps the group within [20 %, 80 %] on every resample.
    assert min(groups) >= 0.2 - 1e-8
    assert max(groups) <= 0.8 + 1e-8


def test_stability_counts_failures(rng: np.random.Generator) -> None:
    window = _random_window(rng)
    # A risk-free rate near the best mean: on some resamples no block beats it.
    rf = float(window.mean().max()) - 0.0005
    table = stability_table(
        window,
        ["maximum_sharpe"],
        estimator="ledoit_wolf",
        constraints=LONG_ONLY,
        typed_expected=None,
        risk_free=rf,
        resamples=100,
        mean_block_length=2.0,
        rng=np.random.default_rng(3),
    )
    failed = int(table["failed"].iloc[0])
    assert 0 < failed < 100
    # Typed expected returns do not change across resamples; a risk-free above them all fails
    # on every resample, and the percentiles are then empty.
    typed = pd.Series({"a": 0.001, "b": 0.001, "c": 0.001})
    none = stability_table(
        window,
        ["maximum_sharpe"],
        estimator="sample",
        constraints=LONG_ONLY,
        typed_expected=typed,
        risk_free=0.002,
        resamples=100,
        mean_block_length=2.0,
        rng=np.random.default_rng(3),
    )
    assert (none["failed"] == 100).all()
    assert none["p50"].isna().all()


def test_constraint_binding_names_the_limits_reached() -> None:
    constraints = _constraints({"a": (0.2, 0.5)}, {"bonds": (("b",), 0.5, 0.8)})
    assert constraint_binding(pd.Series({"a": 0.2, "b": 0.8}), constraints) == (
        "a at its min 20%; bonds at its max 80%"
    )
    assert constraint_binding(pd.Series({"a": 0.5, "b": 0.5}), constraints) == (
        "a at its max 50%; bonds at its min 50%"
    )
    assert constraint_binding(pd.Series({"a": 0.3, "b": 0.7}), constraints) == ""


# ------------------------------------------------------------------------------ 22.10d
# Note 22.10d: volatilities 20 % and 10 %, correlation 0.15, per year.
CORRELATED = [[0.04, 0.006], [0.006, 0.01]]
MARKET = pd.Series({"a": 0.6, "b": 0.4})
SPREAD = View({"a": 1.0, "b": -1.0}, 0.02)


def _turnover(most: float, start: tuple[float, float] = (0.6, 0.4)) -> Constraints:
    current = pd.Series(dict(zip(NAMES, start, strict=True)))
    return Constraints(long_only=True, bounds={}, groups={}, turnover=most, current=current)


@pytest.mark.parametrize("periods", [1, 12, 52])
def test_black_litterman_by_hand_on_any_frequency(periods: int) -> None:
    covariance = _cov([[x / periods for x in row] for row in CORRELATED])
    found = black_litterman_returns(
        covariance, market=MARKET, risk_aversion=2.5, tau=0.05, views=[SPREAD],
        periods_per_year=periods,
    )  # fmt: skip
    assert found.prior.tolist() == pytest.approx([0.066, 0.019], abs=1e-12)
    assert found.posterior.tolist() == pytest.approx([0.053921053, 0.020421053], abs=1e-9)
    # The view's spread lands halfway between the market's 4.7 % and the view's 2 %.
    assert found.posterior["a"] - found.posterior["b"] == pytest.approx(0.0335, abs=1e-12)
    table = black_litterman_table(found, market=MARKET, views=[SPREAD], risk_free=0.02)
    assert table.loc["a", "total_posterior"] == pytest.approx(0.073921053, abs=1e-9)
    assert table.loc["b", "market_weight"] == 0.4
    assert table.loc["view_1", "target"] == 0.02
    assert table.loc["view_1", "posterior"] == pytest.approx(0.0335, abs=1e-12)


def test_black_litterman_without_views_is_the_prior() -> None:
    found = black_litterman_returns(
        _cov(CORRELATED), market=MARKET, risk_aversion=2.5, tau=0.05, views=[],
        periods_per_year=1,
    )  # fmt: skip
    assert found.posterior.tolist() == pytest.approx(found.prior.tolist(), abs=1e-15)


@pytest.mark.parametrize(
    ("market", "views", "aversion", "message"),
    [
        (pd.Series({"a": 0.6, "b": 0.5}), [], 2.5, "sum to 1"),
        (pd.Series({"a": 1.0}), [], 2.5, "every chosen block"),
        (MARKET, [View({"c": 1.0}, 0.01)], 2.5, "not chosen"),
        (MARKET, [View({"a": 0.0}, 0.01)], 2.5, "coefficient"),
        (MARKET, [], 0.0, "risk_aversion"),
    ],
)
def test_black_litterman_refusals(
    market: pd.Series, views: list[View], aversion: float, message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        black_litterman_returns(
            _cov(CORRELATED), market=market, risk_aversion=aversion, tau=0.05, views=views,
            periods_per_year=1,
        )  # fmt: skip


@pytest.mark.parametrize(
    ("budgets", "weights"), [((0.9, 0.1), [0.6, 0.4]), ((0.8, 0.2), [0.5, 0.5])]
)
def test_risk_budgets_by_hand(budgets: tuple[float, float], weights: list[float]) -> None:
    shares = pd.Series(dict(zip(NAMES, budgets, strict=True)))
    found = construct(
        "risk_budgeting", UNCORRELATED, constraints=LONG_ONLY, excess=None, budgets=shares
    )
    assert found.weights.tolist() == pytest.approx(weights, abs=1e-10)


def test_equal_budgets_are_risk_parity_and_budgets_are_required() -> None:
    equal = pd.Series({"a": 0.5, "b": 0.5})
    budgeted = construct(
        "risk_budgeting", UNCORRELATED, constraints=LONG_ONLY, excess=None, budgets=equal
    )
    parity = construct("risk_parity", UNCORRELATED, constraints=LONG_ONLY, excess=None)
    assert budgeted.weights.tolist() == pytest.approx(parity.weights.tolist(), abs=1e-12)
    with pytest.raises(ValidationError, match="risk_budgets"):
        construct("risk_budgeting", UNCORRELATED, constraints=LONG_ONLY, excess=None)


def test_turnover_by_hand() -> None:
    covariance = _cov(CORRELATED)
    found = construct("minimum_variance", covariance, constraints=_turnover(0.2), excess=None)
    assert found.weights.tolist() == pytest.approx([0.5, 0.5], abs=1e-7)
    assert turnover(found.weights, _turnover(0.2)) == pytest.approx(0.2, abs=1e-7)
    assert constraint_binding(found.weights, _turnover(0.2)) == "turnover at its max 20%"
    free = construct("minimum_variance", covariance, constraints=_turnover(2.0), excess=None)
    assert free.weights.tolist() == pytest.approx([0.004 / 0.038, 0.034 / 0.038], abs=1e-7)
    stay = construct("minimum_variance", covariance, constraints=_turnover(0.0), excess=None)
    assert stay.weights.tolist() == pytest.approx([0.6, 0.4], abs=1e-7)


def test_methods_the_turnover_cannot_bind_say_they_break_it() -> None:
    covariance = _cov(CORRELATED)
    limit = _turnover(0.2)
    excess = pd.Series({"a": 0.04, "b": 0.02})
    for method in ("maximum_sharpe", "maximum_diversification", "risk_parity", "hrp"):
        found = construct(method, covariance, constraints=limit, excess=excess)
        free = construct(method, covariance, constraints=LONG_ONLY, excess=excess)
        assert found.weights.tolist() == pytest.approx(free.weights.tolist(), abs=1e-9)
        moved = turnover(found.weights, limit)
        assert moved is not None
        broken = constraint_breaks(found.weights, limit)
        assert (f"turnover {moved:.1%} above 20%" in broken) == (moved > 0.2 + 1e-8)
    assert turnover(pd.Series({"a": 0.6, "b": 0.4}), LONG_ONLY) is None


def test_a_frontier_with_a_turnover_limit() -> None:
    # From (0.6, 0.4) with 20 %: a lies in [0.5, 0.7]. Lowest risk (0.5, 0.5), highest return
    # (0.7, 0.3) with per-period expected (0.04, 0.02): 0.034.
    expected = pd.Series({"a": 0.04, "b": 0.02})
    table = frontier_table(expected, _cov(CORRELATED), _turnover(0.2), points=3, periods_per_year=1)
    assert table["a"].tolist() == pytest.approx([0.5, 0.6, 0.7], abs=1e-6)
    assert table["annual_return"].iloc[-1] == pytest.approx(0.034, abs=1e-9)


def test_stability_recomputes_black_litterman_on_each_resample(rng: np.random.Generator) -> None:
    window = pd.DataFrame(rng.normal(0.005, 0.03, (60, 2)), columns=NAMES,
                          index=pd.date_range("2000-01-31", periods=60, freq="ME"))  # fmt: skip

    def expected_of(covariance: CovarianceEstimate) -> pd.Series:
        found = black_litterman_returns(covariance, market=MARKET, risk_aversion=2.5, tau=0.05,
                                        views=[SPREAD], periods_per_year=12)  # fmt: skip
        return (found.posterior + 0.02) / 12

    seen: list[pd.Series] = []

    def spy(covariance: CovarianceEstimate) -> pd.Series:
        seen.append(expected_of(covariance))
        return seen[-1]

    table = stability_table(
        window, ["maximum_sharpe"], estimator="sample", constraints=LONG_ONLY,
        typed_expected=None, risk_free=0.02 / 12, resamples=100, mean_block_length=3.0,
        rng=np.random.default_rng(1), expected_of=spy,
    )  # fmt: skip
    assert len(seen) == 100
    assert not seen[0].equals(seen[1])
    assert set(table["method"]) == {"maximum_sharpe"}
