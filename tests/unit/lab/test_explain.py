"""The three questions on a portfolio's results: by hand, and against statsmodels (22.19)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from qrlab.core.errors import ValidationError
from qrlab.lab.explain import (
    BLOCK_LENGTHS,
    attribution_table,
    close_factors,
    exposures,
    monthly_cost,
    net_of_cost,
    rolling_exposures,
    sharpe_differences,
)
from qrlab.metrics import sharpe_difference_interval


def _months(n: int) -> pd.DatetimeIndex:
    return pd.date_range("2000-01-31", periods=n, freq="ME", name="date")


def _factors(rng: np.random.Generator, n: int = 120) -> pd.DataFrame:
    draws = rng.normal(0.004, 0.03, size=(n, 2))
    return pd.DataFrame(draws, index=_months(n), columns=["market", "bonds"])


def _exposures(y: pd.DataFrame, x: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    return exposures(y, x, hac_lags=6, confidence=0.95)


# --------------------------------------------------------------------------------- costs
def test_a_yearly_cost_by_month() -> None:
    # Twelve months of the monthly cost leave 1 - 0.02 of the value.
    assert (1.0 - monthly_cost(0.02)) ** 12 == pytest.approx(0.98, abs=1e-15)
    year = net_of_cost(pd.Series(0.0, index=_months(12)), 0.02)
    assert (1.0 + year).to_numpy().prod() == pytest.approx(0.98)
    assert monthly_cost(0.0) == 0.0
    with pytest.raises(ValidationError, match="yearly cost"):
        monthly_cost(1.0)


# ------------------------------------------------------------------------------- factors
def test_a_built_portfolio_gives_back_its_numbers(rng: np.random.Generator) -> None:
    x = _factors(rng)
    y = pd.DataFrame({"mix": 0.5 * x["market"] + 0.3 * x["bonds"] + 0.001})
    found, rest = _exposures(y, x)
    assert found["factor"].tolist() == ["market", "bonds"]
    assert found["sensitivity"].tolist() == pytest.approx([0.5, 0.3])
    row = rest.iloc[0]
    assert row["unexplained"] == pytest.approx(0.012)  # 0.1 % a month
    assert row["r_squared"] == pytest.approx(1.0)
    assert row["months"] == 120
    assert found["contribution"].sum() == pytest.approx(row["explained"])
    assert row["explained"] + row["unexplained"] == pytest.approx(row["excess_return"])


def test_the_regression_is_statsmodels(rng: np.random.Generator) -> None:
    x = _factors(rng)
    noise = rng.normal(0.0, 0.01, size=(120, 2))
    y = pd.DataFrame({"a": x["market"] + noise[:, 0], "b": 0.4 * x["bonds"] + noise[:, 1]})
    found, rest = _exposures(y, x)
    fit = sm.OLS(y["a"], sm.add_constant(x)).fit(
        cov_type="HAC", cov_kwds={"maxlags": 6, "use_correction": True}, use_t=True
    )
    low, high = fit.conf_int(0.05).loc["market"]
    first = found.iloc[0]
    assert first["standard_error"] == pytest.approx(fit.bse["market"])
    assert (first["lower"], first["upper"]) == (pytest.approx(low), pytest.approx(high))
    assert rest["pvalue"].iloc[0] == pytest.approx(fit.pvalues["const"])
    # Holm on two: the smaller doubles (at most 1), the larger is at least that
    p = rest["pvalue"].to_numpy()
    small = min(1.0, 2.0 * p.min())
    expected = [small if v == p.min() else max(small, v) for v in p]
    assert rest["adjusted_pvalue"].tolist() == pytest.approx(expected)


def test_moving_windows_are_the_regression_on_each(rng: np.random.Generator) -> None:
    x = _factors(rng, 60)
    y = pd.DataFrame({"mix": 0.5 * x["market"] + rng.normal(0.0, 0.01, 60)})
    moving = rolling_exposures(y, x, window=36, hac_lags=6, confidence=0.95)
    assert len(moving) == 25
    assert moving.index[0] == x.index[35]
    last, _ = _exposures(y.iloc[-36:], x.iloc[-36:])
    row = moving.iloc[-1]
    assert row["market"] == pytest.approx(last["sensitivity"].iloc[0])
    assert row["market_lower"] == pytest.approx(last["lower"].iloc[0])
    assert row["bonds_upper"] == pytest.approx(last["upper"].iloc[1])
    with pytest.raises(ValidationError, match="window of 61"):
        rolling_exposures(y, x, window=61, hac_lags=6, confidence=0.95)
    with pytest.raises(ValidationError, match="at least one factor"):
        _exposures(y, x[[]])


def test_factors_that_move_together(rng: np.random.Generator) -> None:
    x = _factors(rng)
    x["twin"] = -x["market"]
    ((first, second, correlation),) = close_factors(x, above=0.9)
    assert (first, second) == ("market", "twin")
    assert correlation == pytest.approx(-1.0)


# --------------------------------------------------------------------------- attribution
WORLD = ["world", "small", "bonds", "gold"]


def _wide(values: list[float], n: int = 1) -> pd.DataFrame:
    return pd.DataFrame([values] * n, index=_months(n), columns=WORLD)


def _attribution(n: int = 1, **costs: float) -> pd.Series:
    table = attribution_table(
        {"mix": _wide([0.0, 0.5, 0.3, 0.2], n)},
        _wide([0.6, 0.0, 0.4, 0.0], n),
        _wide([0.02, 0.04, 0.01, 0.03], n),
        _wide([0.01, 0.01, 0.0, 0.01], n),
        classes={"world": "equity", "small": "equity", "bonds": "bonds", "gold": "gold"},
        currencies={"world": "USD", "small": "USD", "bonds": "EUR", "gold": "USD"},
        costs={k: v for k, v in costs.items() if k != "reference"},
        reference_cost=costs.get("reference", 0.0),
    )
    assert set(table["portfolio"]) == {"mix"}
    return table.set_index(["part", "segment"])["effect"]


def test_the_note_s_month() -> None:
    found = _attribution()
    expected = {
        ("weights", "equity"): -0.0004,
        ("weights", "bonds"): 0.0006,
        ("weights", "gold"): 0.0028,
        ("choices", "equity"): 0.0100,
        ("currency", "USD"): 0.00114,
        ("total", ""): 0.01414,
    }
    assert dict(found) == {k: pytest.approx(v) for k, v in expected.items()}  # nothing for euros


def test_many_months_and_costs_still_add_up() -> None:
    found = _attribution(24, mix=0.01, reference=0.002)
    total = found.pop(("total", ""))
    assert found.sum() == pytest.approx(total, abs=1e-12)
    grown = (1.03626**24 * 0.99**2) - (1.02212**24 * 0.998**2)
    assert total == pytest.approx(grown)
    assert found["costs", ""] < 0.0


# --------------------------------------------------------------------------- luck
def _pair(rng: np.random.Generator, n: int = 120) -> tuple[pd.DataFrame, pd.Series]:
    base = rng.normal(0.004, 0.03, n)
    y = pd.DataFrame({"mix": base + rng.normal(0.002, 0.02, n)}, index=_months(n))
    return y, pd.Series(base, index=y.index, name="reference")


def test_the_difference_and_what_the_sample_could_show(rng: np.random.Generator) -> None:
    y, other = _pair(rng)
    found = sharpe_differences(
        y, other, block_length=4, hac_lags=6, resamples=199, confidence=0.95, seed=7
    )
    row = found.table.iloc[0]
    direct = sharpe_difference_interval(
        y["mix"], other, confidence=0.95, block_length=4, hac_lags=6, n_resamples=199,
        rng=np.random.default_rng([7, 4]),
    )  # fmt: skip
    root = math.sqrt(12.0)
    assert row["sharpe_difference"] == pytest.approx(direct.difference * root)
    assert row["sharpe"] - row["reference_sharpe"] == pytest.approx(row["sharpe_difference"])
    assert row["pvalue"] == row["adjusted_pvalue"] == direct.pvalue  # one test: nothing to correct
    assert row["smallest_visible"] == pytest.approx(2.801585 * row["standard_error"], rel=1e-6)
    needed = row["years"] * (row["smallest_visible"] / row["sharpe_difference"]) ** 2
    assert row["years_needed"] == pytest.approx(needed)
    lengths = found.by_length
    assert lengths["block_length"].tolist() == sorted({*BLOCK_LENGTHS, 4})
    assert lengths.set_index("block_length").loc[4, "pvalue"] == direct.pvalue


def test_a_portfolio_equal_to_the_reference_is_refused(rng: np.random.Generator) -> None:
    _, other = _pair(rng)
    with pytest.raises(ValidationError, match="no difference to test"):
        sharpe_differences(
            other.to_frame("mix"), other, block_length=1, hac_lags=1, resamples=99,
            confidence=0.95, seed=1,
        )  # fmt: skip


def test_with_equal_sharpe_ratios_it_rejects_one_time_in_twenty() -> None:
    rng = np.random.default_rng(20261226)
    runs, rejected, index = 400, 0, _months(120)
    for _ in range(runs):
        draws = rng.multivariate_normal([0.2, 0.2], [[1.0, 0.5], [0.5, 1.0]], size=120) * 0.03
        a, b = (pd.Series(draws[:, k], index=index) for k in (0, 1))
        found = sharpe_difference_interval(
            a, b, confidence=0.95, block_length=1, hac_lags=0, n_resamples=199, rng=rng
        )
        rejected += found.pvalue <= 0.05
    # 5 % of 400 is 20, with a standard error of 4.4: within three of them
    assert abs(rejected - 0.05 * runs) < 3.0 * math.sqrt(runs * 0.05 * 0.95)
