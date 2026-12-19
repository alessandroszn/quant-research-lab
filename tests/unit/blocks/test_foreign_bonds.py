"""US, UK and Swiss bonds and pound cash, by hand (design note 22.2a)."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from qrlab.blocks import (
    CATALOGUE,
    MAX_FIXING_GAP_DAYS,
    closed_month_bond_returns,
    monthly_curve_bond_returns,
    sonia_returns,
)
from qrlab.core.errors import ValidationError


def _rates(values: dict[str, float]) -> pd.Series:
    return pd.Series(list(values.values()), index=pd.DatetimeIndex(list(values))) / 100.0


def test_the_us_ten_years_of_november_2026() -> None:
    """From the file of 2026-12-16; 31 days, 30 October to 30 November.

    delta = 31 / 365.25 = 0.084873; rate at the sale 4.9667 - 0.084873 * 0.0501 = 4.962448;
    log return (4.9324 * 10 - 4.962448 * 9.915127) / 100 = 0.00120701; return 0.120774 %.
    """
    nine = _rates({"2026-10-30": 4.9, "2026-11-30": 4.9166, "2026-12-11": 5.0})
    ten = _rates({"2026-10-30": 4.9324, "2026-11-30": 4.9667, "2026-12-11": 5.1})
    returns = closed_month_bond_returns(nine, ten, maturity=10)
    assert returns.index.tolist() == [pd.Timestamp("2026-11-30")]
    assert returns.iloc[0] == pytest.approx(0.00120774128, abs=1e-10)
    assert returns.name == "bond_10y"


def test_a_month_counts_only_when_the_next_has_started() -> None:
    """November 2026 ends on a Monday: a file that stops on Friday the 27th looks finished."""
    days = {"2026-09-30": 4.0, "2026-10-30": 4.1, "2026-11-27": 4.2}
    short, long = _rates(days), _rates(days)
    returns = closed_month_bond_returns(short, long, maturity=2)
    assert returns.index.tolist() == [pd.Timestamp("2026-10-31")]
    started = _rates({**days, "2026-12-01": 4.3})
    returns = closed_month_bond_returns(started, started, maturity=2)
    assert returns.index.tolist() == [pd.Timestamp("2026-10-31"), pd.Timestamp("2026-11-30")]
    with pytest.raises(ValidationError, match="two finished months"):
        closed_month_bond_returns(short.iloc[1:], long.iloc[1:], maturity=2)
    with pytest.raises(ValidationError, match="no observation in month 2026-10-31"):
        closed_month_bond_returns(started.drop(started.index[1]), started, maturity=2)


def test_the_swiss_ten_years_of_november_2026() -> None:
    """Published 0.505, then 0.568 (9 y) and 0.583 (10 y), annual: -0.71333 % once converted.

    Read as continuous rates they would give -0.71731 %.
    """
    months = pd.DatetimeIndex(["2026-10-31", "2026-11-30"])
    nine = pd.Series([math.log1p(0.00489), math.log1p(0.00568)], index=months)
    ten = pd.Series([math.log1p(0.00505), math.log1p(0.00583)], index=months)
    returns = monthly_curve_bond_returns(nine, ten, maturity=10)
    assert returns.iloc[0] == pytest.approx(-0.00713328265, abs=1e-10)


NOVEMBER = {
    "2026-10-30": 3.7348, "2026-11-02": 3.7352, "2026-11-03": 3.7342, "2026-11-04": 3.7335,
    "2026-11-05": 3.9824, "2026-11-06": 3.9852, "2026-11-09": 3.9842, "2026-11-10": 3.9837,
    "2026-11-11": 3.9845, "2026-11-12": 3.9846, "2026-11-13": 3.9832, "2026-11-16": 3.9833,
    "2026-11-17": 3.9840, "2026-11-18": 3.9840, "2026-11-19": 3.9841, "2026-11-20": 3.9837,
    "2026-11-23": 3.9847, "2026-11-24": 3.9861, "2026-11-25": 3.9855, "2026-11-26": 3.9857,
    "2026-11-27": 3.9859, "2026-11-30": 3.9854,
}  # fmt: skip
"""SONIA licensed under the Open Government Licence v3.0, copyright the Bank of England."""


def test_pound_cash_of_november_2026() -> None:
    """30 days, ACT/365: Friday the 30th earns for Saturday the 31st and Sunday the 1st."""
    cash = sonia_returns(_rates(NOVEMBER))
    assert cash.index.tolist() == [pd.Timestamp("2026-11-30")]
    assert cash.iloc[0] == pytest.approx(0.003245565292, abs=1e-11)
    by_hand = 1.0
    for day, following in zip(list(NOVEMBER)[:-1], list(NOVEMBER)[1:], strict=True):
        start = max(pd.Timestamp(day), pd.Timestamp("2026-10-31"))
        nights = (pd.Timestamp(following) - start).days
        by_hand *= 1 + NOVEMBER[day] / 100 * nights / 365
    assert cash.iloc[0] == pytest.approx(by_hand - 1, rel=1e-12)


def test_a_holiday_is_bridged_and_a_longer_gap_raises() -> None:
    """Easter 2026: Thursday 2 April earns five nights, to Tuesday the 7th.

    The 30 nights of April: 5 at Easter, 3 on each of the weekends after the 10th, 17th and
    24th, and 16 fixings of one night (31 March, 1, 7-9, 13-16, 20-23 and 27-29 April).
    """
    days = pd.bdate_range("2026-03-20", "2026-05-08")
    easter = days.drop(pd.DatetimeIndex(["2026-04-03", "2026-04-06"]))
    cash = sonia_returns(pd.Series(0.0365, index=easter))  # 0.01 % a day
    assert cash.loc["2026-04-30"] == pytest.approx(1.0005 * 1.0003**3 * 1.0001**16 - 1, rel=1e-9)
    assert MAX_FIXING_GAP_DAYS == 5
    longer = easter.drop(pd.DatetimeIndex(["2026-04-07"]))
    with pytest.raises(ValidationError, match="no SONIA from 2026-04-02 to 2026-04-08"):
        sonia_returns(pd.Series(0.0365, index=longer))


def test_pound_cash_refusals() -> None:
    with pytest.raises(ValidationError, match="no SONIA"):
        sonia_returns(pd.Series(dtype=float, index=pd.DatetimeIndex([])))
    with pytest.raises(ValidationError, match="one whole month"):
        sonia_returns(pd.Series(0.04, index=pd.bdate_range("2026-11-02", "2026-11-20")))


def test_the_catalogue_has_the_twelve_blocks() -> None:
    expected = {
        **{f"us_gov_{y}y": "USD" for y in (2, 5, 10, 20)},
        **{f"uk_gov_{y}y": "GBP" for y in (2, 5, 10, 20)},
        **{f"swiss_gov_{y}y": "CHF" for y in (2, 5, 10)},
        "uk_cash": "GBP",
    }
    for name, currency in expected.items():
        block = CATALOGUE[name]
        assert block.currency == currency
        assert block.construction == ("published" if name == "uk_cash" else "model")
    assert "swiss_gov_20y" not in CATALOGUE  # the 19-year rate starts in August 2025
    firsts = {name: CATALOGUE[name].first_month for name in expected}
    assert firsts["us_gov_2y"] == firsts["us_gov_5y"] == "1961-07"
    assert (firsts["us_gov_10y"], firsts["us_gov_20y"]) == ("1971-09", "1981-08")
    assert firsts["uk_gov_5y"] == firsts["uk_gov_10y"] == "1970-02"
    assert (firsts["uk_gov_2y"], firsts["uk_gov_20y"]) == ("1973-01", "1992-03")
    assert firsts["swiss_gov_10y"] == "1988-02"
    assert firsts["uk_cash"] == "1997-02"
