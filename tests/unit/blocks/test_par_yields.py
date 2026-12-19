"""Bond blocks from published yields (design note 22.4): hand-calculated examples first."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from qrlab.blocks.par_yields import (
    curve_bond_returns,
    exact_par_bond_returns,
    par_bond_returns,
    par_to_zero,
    yield_bond_returns,
    zero_to_par,
)
from qrlab.core.errors import ValidationError

DAYS = 31 / 365.25  # 31 December 2025 to 31 January 2026


def _row(**rates: float) -> pd.DataFrame:
    return pd.DataFrame(
        {float(k[1:]): [v] for k, v in rates.items()}, index=[pd.Timestamp("2026-01-30")]
    )


# --- the bootstrap (method A) ---------------------------------------------------------------


def test_annual_bootstrap_matches_the_hand_example() -> None:
    # par 2 % at one year, 3 % at two: DF1 = 1/1.02, DF2 = (1 - 0.03/1.02)/1.03 = 0.942319
    zero = par_to_zero(_row(y1=0.02, y2=0.03), coupons_per_year=1, maturities=(1, 2))
    assert zero.loc[:, 1].iloc[0] == pytest.approx(math.log(1.02), abs=1e-12)
    df2 = (1 - 0.03 / 1.02) / 1.03
    assert df2 == pytest.approx(0.942319, abs=1e-6)
    assert zero.loc[:, 2].iloc[0] == pytest.approx(-math.log(df2) / 2, abs=1e-12)
    assert zero.loc[:, 2].iloc[0] == pytest.approx(0.0297058827, abs=1e-10)  # 3.0152 % a year
    assert math.expm1(zero.loc[:, 2].iloc[0]) == pytest.approx(0.0301515040, abs=1e-10)


def test_semi_annual_bootstrap_interpolates_and_holds_the_first_yield() -> None:
    # coupon dates 0.5, 1, 1.5, 2 at par 2 % (held), 2 %, 2.5 % (linear), 3 %; q = y / 2
    zero = par_to_zero(_row(y1=0.02, y2=0.03), coupons_per_year=2, maturities=(1, 2))
    d05 = 1 / 1.01
    d1 = (1 - 0.01 * d05) / 1.01
    d15 = (1 - 0.0125 * (d05 + d1)) / 1.0125
    d2 = (1 - 0.015 * (d05 + d1 + d15)) / 1.015
    assert d2 == pytest.approx(0.9418661549, abs=1e-10)
    assert zero.loc[:, 1].iloc[0] == pytest.approx(-math.log(d1), abs=1e-12)
    assert zero.loc[:, 2].iloc[0] == pytest.approx(0.0299460503, abs=1e-10)


def test_a_flat_par_curve_gives_a_flat_zero_curve() -> None:
    zero = par_to_zero(_row(y1=0.04, y5=0.04, y10=0.04), coupons_per_year=1, maturities=(1, 5, 10))
    assert np.allclose(zero.to_numpy(), math.log(1.04), atol=1e-12)
    semi = par_to_zero(_row(y1=0.04, y10=0.04), coupons_per_year=2, maturities=(3, 10))
    assert np.allclose(semi.to_numpy(), 2 * math.log(1.02), atol=1e-12)


def test_round_trip_zero_to_par_to_zero(rng: np.random.Generator) -> None:
    maturities = tuple(range(1, 31))
    base = 0.01 + 0.03 * (1 - np.exp(-np.arange(1, 31) / 8.0))
    zeros = pd.DataFrame(
        base + rng.normal(0, 0.002, size=(5, 30)).cumsum(axis=1) / 30,
        index=pd.date_range("2020-01-31", periods=5, freq="ME"),
        columns=maturities,
    )
    par = zero_to_par(zeros, coupons_per_year=1)
    back = par_to_zero(par, coupons_per_year=1, maturities=maturities)
    assert np.allclose(back.to_numpy(), zeros.to_numpy(), atol=1e-12)


def test_negative_par_yields_are_accepted() -> None:
    zero = par_to_zero(_row(y1=-0.005, y2=-0.002), coupons_per_year=1, maturities=(2,))
    df1 = 1 / 0.995
    df2 = (1 + 0.002 * df1) / 0.998
    assert zero.loc[:, 2].iloc[0] == pytest.approx(-math.log(df2) / 2, abs=1e-12)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"coupons_per_year": 4, "maturities": (2,)}, "coupons_per_year"),
        ({"coupons_per_year": 1, "maturities": (3,)}, "beyond"),
        ({"coupons_per_year": 1, "maturities": (0,)}, "whole number"),
        ({"coupons_per_year": 1, "maturities": ()}, "at least one"),
    ],
)
def test_bootstrap_refuses_bad_arguments(kwargs: dict[str, object], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        par_to_zero(_row(y1=0.02, y2=0.03), **kwargs)  # type: ignore[arg-type]


def test_bootstrap_refuses_a_missing_or_unsorted_curve() -> None:
    with pytest.raises(ValidationError, match="missing"):
        par_to_zero(_row(y1=0.02, y2=math.nan), coupons_per_year=1, maturities=(2,))
    unsorted = pd.DataFrame({2.0: [0.03], 1.0: [0.02]}, index=[pd.Timestamp("2026-01-30")])
    with pytest.raises(ValidationError, match="increasing"):
        par_to_zero(unsorted, coupons_per_year=1, maturities=(2,))


# --- the par bond held for a month (method B) -------------------------------------------------


def _two_months(y0: float, y1: float) -> pd.DataFrame:
    index = pd.DatetimeIndex(["2025-12-31", "2026-01-31"])
    return pd.DataFrame({"yield": [y0, y1], "observed": index}, index=index)


def test_par_bond_month_matches_the_hand_example() -> None:
    # 10-year annual-coupon par bond at 3.00 %, sold 31 days later at 3.10 %:
    # sum_{i=1}^{10} 3 / 1.031^(i - d) + 100 / 1.031^(10 - d), d = 31 / 365.25
    out = par_bond_returns(
        _two_months(0.03, 0.031), column="yield", maturity=10, coupons_per_year=1
    )
    price = sum(0.03 / 1.031 ** (i - DAYS) for i in range(1, 11)) + 1.031 ** -(10 - DAYS)
    assert out.iloc[0] == pytest.approx(price - 1.0, abs=1e-14)
    assert out.iloc[0] == pytest.approx(-0.0059143770, abs=1e-10)
    assert out.index[0] == pd.Timestamp("2026-01-31")


def test_par_bond_without_a_move_earns_its_yield_for_the_days_held() -> None:
    for coupons in (1, 2):
        out = par_bond_returns(
            _two_months(0.03, 0.03), column="yield", maturity=10, coupons_per_year=coupons
        )
        assert out.iloc[0] == pytest.approx(1.03**DAYS - 1.0, abs=1e-14)  # 0.2512 %


def test_semi_annual_par_bond_matches_the_hand_example() -> None:
    q = 1.03**0.5 - 1.0  # the coupon of a half year that prices the bond at par at 3 % a year
    out = par_bond_returns(
        _two_months(0.03, 0.031), column="yield", maturity=10, coupons_per_year=2
    )
    price = sum(q / 1.031 ** (k / 2 - DAYS) for k in range(1, 21)) + 1.031 ** -(10 - DAYS)
    assert out.iloc[0] == pytest.approx(price - 1.0, abs=1e-14)
    assert out.iloc[0] == pytest.approx(-0.0058519766, abs=1e-10)


def test_par_bond_gains_when_the_yield_falls() -> None:
    up = par_bond_returns(_two_months(0.03, 0.031), column="yield", maturity=5, coupons_per_year=1)
    down = par_bond_returns(
        _two_months(0.03, 0.029), column="yield", maturity=5, coupons_per_year=1
    )
    assert down.iloc[0] > 1.03**DAYS - 1.0 > up.iloc[0]


def test_par_bond_refuses_a_holding_period_that_reaches_a_coupon() -> None:
    index = pd.DatetimeIndex(["2025-01-31", "2025-08-31"])
    frame = pd.DataFrame({"yield": [0.03, 0.03], "observed": index}, index=index)
    with pytest.raises(ValidationError, match="coupon"):
        par_bond_returns(frame, column="yield", maturity=10, coupons_per_year=2)


# --- the block builders -------------------------------------------------------------------------


def _daily(values: dict[float, float], start: str, end: str) -> pd.DataFrame:
    days = pd.bdate_range(start, end)
    return pd.DataFrame({m: [v] * len(days) for m, v in values.items()}, index=days)


def test_curve_block_on_a_flat_curve_earns_the_flat_rate() -> None:
    daily = _daily({1.0: 0.03, 2.0: 0.03, 3.0: 0.03}, "2024-01-01", "2024-06-28")
    out = curve_bond_returns(daily, maturity=2, coupons_per_year=1, closed_month=True)
    assert list(out.index) == list(pd.date_range("2024-02-29", "2024-05-31", freq="ME"))
    index = pd.DatetimeIndex(daily.index)
    observed = index.to_series().groupby(index.to_period("M")).max()
    days = observed.diff().dt.days.iloc[1:5].to_numpy(dtype=float)  # last business days
    expected = np.expm1(math.log(1.03) * days / 365.25)
    assert np.allclose(out.to_numpy(), expected, atol=1e-12)


def test_curve_block_drops_a_month_still_running_on_target2() -> None:
    daily = _daily({1.0: 0.03, 2.0: 0.03}, "2024-01-01", "2024-06-14")
    out = curve_bond_returns(daily, maturity=2, coupons_per_year=1, closed_month=False)
    assert out.index[-1] == pd.Timestamp("2024-05-31")


def test_yield_block_needs_a_value_in_the_last_week_of_every_month() -> None:
    days = pd.bdate_range("2024-01-01", "2024-04-30")
    series = pd.Series(0.03, index=days)
    out = yield_bond_returns(series, maturity=10, coupons_per_year=1)
    assert out.index[-1] == pd.Timestamp("2024-04-30")
    stale = series.drop(series.loc["2024-02-20":"2024-02-29"].index)
    with pytest.raises(ValidationError, match="2024-02"):
        yield_bond_returns(stale, maturity=10, coupons_per_year=1)


def test_yield_block_leaves_out_a_month_still_running() -> None:
    days = pd.bdate_range("2024-01-01", "2024-05-15")
    out = yield_bond_returns(pd.Series(0.03, index=days), maturity=3, coupons_per_year=1)
    assert out.index[-1] == pd.Timestamp("2024-04-30")


def test_on_a_flat_curve_the_par_bond_equals_its_exact_price() -> None:
    # A flat zero curve z has par yield e^z - 1 at every maturity, so pricing at the next
    # month's yield (method B) is pricing on the next curve: the two must agree.
    observed = pd.DatetimeIndex(["2025-12-31", "2026-01-31", "2026-02-28"])
    z = np.array([0.03, 0.035, 0.028])
    zeros = pd.DataFrame(np.repeat(z[:, None], 12, axis=1), index=observed, columns=range(1, 13))
    exact = exact_par_bond_returns(zeros, observed, maturity=10)
    yields = pd.DataFrame({"yield": np.expm1(z), "observed": observed}, index=observed)
    method_b = par_bond_returns(yields, column="yield", maturity=10, coupons_per_year=1)
    assert np.allclose(exact.to_numpy(), method_b.to_numpy(), atol=1e-13)


def test_exact_par_bond_differs_from_method_b_on_a_sloped_curve() -> None:
    observed = pd.DatetimeIndex(["2025-12-31", "2026-01-31"])
    slope = 0.02 + 0.002 * np.arange(1, 13)
    zeros = pd.DataFrame([slope, slope], index=observed, columns=range(1, 13))
    exact = exact_par_bond_returns(zeros, observed, maturity=10)
    par = zero_to_par(zeros, coupons_per_year=1)[10]
    yields = pd.DataFrame({"yield": par.to_numpy(), "observed": observed}, index=observed)
    method_b = par_bond_returns(yields, column="yield", maturity=10, coupons_per_year=1)
    # unchanged upward curve: the exact bond rolls down it and earns more than its yield
    assert exact.iloc[0] > method_b.iloc[0]
