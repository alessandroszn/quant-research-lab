"""Monthly series of the building blocks, checked by hand (design note 14.1)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from qrlab.blocks import (
    DAYS_PER_YEAR,
    bond_returns,
    cash_returns,
    convert_returns,
    deflate,
    inflation_returns,
    market_returns,
    monthly_curve_bond_returns,
    price_returns,
    published_returns,
    unfinished_month,
)
from qrlab.core.errors import ValidationError

FEB_2024 = pd.DatetimeIndex(["2024-01-31", "2024-02-29"])


def _weekdays(start: str, end: str, rate: float) -> pd.Series:
    days = pd.bdate_range(start, end)
    return pd.Series(rate, index=days)


def test_a_market_is_its_excess_return_plus_the_risk_free_rate() -> None:
    months = pd.DatetimeIndex(["2024-01-31", "2024-02-29", "2024-03-31"])
    factors = pd.DataFrame(
        {"Mkt-RF": [np.nan, 0.0100, -0.0250], "RF": [np.nan, 0.0020, 0.0030]}, index=months
    )
    market = market_returns(factors)
    assert market.index.tolist() == months[1:].tolist()  # the empty first month is dropped
    assert market.tolist() == pytest.approx([0.0120, -0.0220])
    gap = factors.copy()
    gap.loc[months[1], "Mkt-RF"] = 0.01
    gap.loc[months[2], "Mkt-RF"] = np.nan
    with pytest.raises(ValidationError, match="no value for 2024-03"):
        market_returns(gap.iloc[1:].assign(**{"Mkt-RF": [0.01, np.nan]}))
    with pytest.raises(ValidationError, match="lacks column 'RF'"):
        market_returns(factors[["Mkt-RF"]])
    with pytest.raises(ValidationError, match="no market return"):
        market_returns(factors.iloc[:1])


def test_a_published_column_is_used_unchanged() -> None:
    months = pd.DatetimeIndex(["2024-01-31", "2024-02-29", "2024-03-31"])
    frame = pd.DataFrame({"Lo 30": [np.nan, 0.0125, -0.0119], "RF": 0.0036}, index=months)
    small = published_returns(frame, "Lo 30")
    assert small.index.tolist() == months[1:].tolist()  # the empty first month is dropped
    assert small.tolist() == [0.0125, -0.0119]
    assert published_returns(frame, "RF").tolist() == [0.0036] * 3
    gap = pd.DataFrame({"Lo 30": [0.01, np.nan, 0.02]}, index=months)
    with pytest.raises(ValidationError, match="Lo 30: no value for 2024-02"):
        published_returns(gap, "Lo 30")
    with pytest.raises(ValidationError, match="lacks column 'Hi 30'"):
        published_returns(frame, "Hi 30")
    with pytest.raises(ValidationError, match="Lo 30: no return"):
        published_returns(frame.iloc[:1], "Lo 30")


def test_a_ten_year_zero_from_two_curve_points() -> None:
    """Priced by hand: P = exp(-z T), with the 9.92-year rate interpolated linearly."""
    days = pd.DatetimeIndex(["2024-01-30", "2024-01-31", "2024-02-28", "2024-02-29"])
    short = pd.Series([0.0280, 0.0290, 0.0299, 0.0300], index=days)  # 9 years
    long = pd.Series([0.0290, 0.0300, 0.0309, 0.0310], index=days)  # 10 years
    returns = bond_returns(short, long, maturity=10)
    delta = 29 / DAYS_PER_YEAR  # 31 January to 29 February
    start_price = math.exp(-0.0300 * 10)
    z_end = 0.0310 - delta * (0.0310 - 0.0300)  # the 10 - delta years rate, linearly
    end_price = math.exp(-z_end * (10 - delta))
    assert returns.name == "bond_10y"
    assert returns.index.tolist() == [pd.Timestamp("2024-02-29")]
    assert returns.iloc[0] == pytest.approx(end_price / start_price - 1, rel=1e-12)


@pytest.mark.parametrize(
    ("last", "unfinished"),
    [
        ("2026-12-15", "2026-12-31"),  # a file downloaded on 16 December
        ("2024-12-31", None),
        ("2024-12-30", None),  # the ECB did not publish the curve on 31 December 2024
        ("2024-12-27", "2024-12-31"),  # Monday 30 and Tuesday 31 are missing
        ("2026-11-27", None),  # a Friday: only Monday 30 is missing
        ("2026-11-26", "2026-11-30"),
        ("2024-03-27", None),  # Thursday 28 is the last business day: Good Friday is 29 March
        ("2024-03-26", "2024-03-31"),
        ("2024-06-28", None),  # a Friday, and the month ends on Sunday
        ("2001-12-14", None),  # before 2002 the library has no TARGET2 calendar
    ],
)
def test_a_month_is_finished_with_at_most_one_business_day_missing(
    last: str, unfinished: str | None
) -> None:
    days = pd.DatetimeIndex(["2001-10-31", last])
    expected = None if unfinished is None else pd.Timestamp(unfinished)
    assert unfinished_month(days) == expected


def test_a_file_without_observations_has_no_last_month() -> None:
    with pytest.raises(ValidationError, match="no observation day"):
        unfinished_month(pd.DatetimeIndex([]))


def test_a_bond_has_no_return_for_a_month_still_running() -> None:
    """The file ends on 15 December 2026: November is the last month, and does not change."""
    short = _weekdays("2026-10-01", "2026-12-15", 0.029)
    long = _weekdays("2026-10-01", "2026-12-15", 0.030)
    short.loc["2026-11-30":] = 0.028
    long.loc["2026-11-30":] = 0.029
    short.loc["2026-12-15"] = long.loc["2026-12-15"] = 0.010  # would be a large "December"
    returns = bond_returns(short, long, maturity=10)
    assert returns.index.tolist() == [pd.Timestamp("2026-11-30")]
    delta = 31 / DAYS_PER_YEAR  # Friday 30 October to Monday 30 November
    z_end = 0.029 - delta * (0.029 - 0.028)
    by_hand = math.exp(0.030 * 10 - z_end * (10 - delta)) - 1
    assert returns.iloc[0] == pytest.approx(by_hand, rel=1e-12)
    # The month counts as soon as one business day at most is missing: Wednesday 30 December.
    to_the_30th = _weekdays("2026-10-01", "2026-12-30", 0.03)
    whole = bond_returns(to_the_30th, to_the_30th, maturity=10)
    assert whole.index[-1] == pd.Timestamp("2026-12-31")
    with pytest.raises(ValidationError, match="two finished months"):
        bond_returns(short.loc["2026-11-02":], long.loc["2026-11-02":], maturity=10)


def test_a_conversion_stops_before_a_month_still_running() -> None:
    days = pd.DatetimeIndex(["2026-10-30", "2026-11-30", "2026-12-15"])
    fx = pd.DataFrame({"USD": [1.10, 1.00, 2.00]}, index=days)
    months = pd.DatetimeIndex(["2026-11-30", "2026-12-31"])
    usd = pd.Series([0.02, 0.02], index=months, name="us_equity")
    eur = convert_returns(usd, fx, source="USD", target="EUR")
    assert eur.index.tolist() == [months[0]]
    assert eur.iloc[0] == pytest.approx(1.02 * 1.10 - 1)


def test_cash_compounds_each_fixing_over_its_calendar_days() -> None:
    """February 2024 at 3.6 %: 4 Fridays carry 3 days each, 17 other days carry 1."""
    estr = _weekdays("2024-01-31", "2024-02-29", 0.036)
    cash = cash_returns(None, estr)
    assert cash.index.tolist() == [pd.Timestamp("2024-02-29")]
    expected = (1 + 0.036 * 3 / 360) ** 4 * (1 + 0.036 / 360) ** 17 - 1
    assert cash.iloc[0] == pytest.approx(expected, rel=1e-12)


def test_eonia_until_september_2019_then_estr() -> None:
    """October 2019: 30 September's EONIA for 1 day, then €STR from 1 October."""
    eonia = _weekdays("2019-08-01", "2019-10-31", -0.0045)  # its October values are ignored
    estr = _weekdays("2019-08-01", "2019-10-31", -0.0055)  # its September values are ignored
    cash = cash_returns(eonia, estr)
    october = cash.loc["2019-10-31"]
    expected = (1 - 0.0045 / 360) * (1 - 0.0055 * 3 / 360) ** 4 * (1 - 0.0055 / 360) ** 18 - 1
    assert october == pytest.approx(expected, rel=1e-12)
    september = cash.loc["2019-09-30"]
    assert september < 0
    assert september == pytest.approx(  # all EONIA: (31 Aug, 30 Sep] has no €STR in it
        cash_returns(eonia, None).loc["2019-09-30"], rel=1e-12
    )


def test_before_2002_the_publication_days_are_the_business_days() -> None:
    """February 1999 at 3 %: no fixing on Monday 15 February, so Friday 12 covers 4 days."""
    eonia = _weekdays("1999-01-04", "1999-03-01", 0.03).drop(pd.Timestamp("1999-02-15"))
    cash = cash_returns(eonia, None)
    day = 0.03 / 360
    # (31 Jan, 28 Feb]: 29 January covers Sunday 31 January; 15 single days; Fridays 5 and 19
    # carry 3 days, 12 carries 4, 26 carries 2 (26 and 27).
    expected = (1 + day) ** 16 * (1 + 3 * day) ** 2 * (1 + 4 * day) * (1 + 2 * day) - 1
    assert cash.loc["1999-02-28"] == pytest.approx(expected, rel=1e-12)


def test_across_2002_the_calendar_switches_to_target2() -> None:
    """January 2002 at 3 %: 31 December's fixing covers New Year's Day, a TARGET2 holiday."""
    eonia = _weekdays("2001-11-01", "2002-02-01", 0.03).drop(pd.Timestamp("2002-01-01"))
    cash = cash_returns(eonia, None)
    day = 0.03 / 360
    # [31 Dec, 31 Jan): 31 December for 2 days, Fridays 4, 11, 18 and 25 for 3, 17 single days.
    expected = (1 + 2 * day) * (1 + 3 * day) ** 4 * (1 + day) ** 17 - 1
    assert cash.loc["2002-01-31"] == pytest.approx(expected, rel=1e-12)


def test_cash_refusals() -> None:
    with pytest.raises(ValidationError, match="no overnight rate"):
        cash_returns(None, None)
    with pytest.raises(ValidationError, match="at least one whole month"):
        cash_returns(None, _weekdays("2024-02-01", "2024-02-20", 0.03))
    missing = _weekdays("2024-01-31", "2024-02-29", 0.03).drop(pd.Timestamp("2024-02-14"))
    with pytest.raises(ValidationError, match="no rate for business day 2024-02-14"):
        cash_returns(None, missing)  # from 2002 TARGET2 says it was a business day


def test_a_dollar_return_in_euros_and_in_francs() -> None:
    """1 USD went from 1/1.10 to 1/1.00 EUR: +10 %, so 2 % in dollars is 12.2 % in euros."""
    fx = pd.DataFrame({"USD": [1.10, 1.00], "CHF": [0.95, 0.95]}, index=FEB_2024)
    usd = pd.Series([0.02], index=FEB_2024[1:], name="us_equity")
    eur = convert_returns(usd, fx, source="USD", target="EUR")
    assert eur.name == "us_equity"
    assert eur.iloc[0] == pytest.approx(1.02 * 1.10 - 1)
    chf = convert_returns(usd, fx, source="USD", target="CHF")  # 1 USD = q_CHF / q_USD francs
    assert chf.iloc[0] == pytest.approx(1.02 * (0.95 / 1.00) / (0.95 / 1.10) - 1)
    back = convert_returns(eur, fx, source="EUR", target="USD")
    assert back.iloc[0] == pytest.approx(0.02)
    assert convert_returns(usd, fx, source="USD", target="USD") is usd
    with pytest.raises(ValidationError, match="no ECB reference rate for GBP"):
        convert_returns(usd, fx, source="USD", target="GBP")


def test_inflation_and_real_returns() -> None:
    hicp = pd.Series([100.0, 101.0, 101.0], index=pd.date_range("2024-01-31", periods=3, freq="ME"))
    inflation = inflation_returns(hicp)
    assert inflation.tolist() == pytest.approx([0.01, 0.0])
    nominal = pd.Series([0.0302, 0.01], index=inflation.index, name="b")
    real = deflate(nominal, inflation)
    assert real.name == "b"
    assert real.tolist() == pytest.approx([1.0302 / 1.01 - 1, 0.01])  # 2 %, then 1 %
    with pytest.raises(ValidationError, match="inflation: no value for 2024-02"):
        inflation_returns(hicp.drop(pd.Timestamp("2024-02-29")))


def test_a_ten_year_zero_on_a_monthly_curve() -> None:
    """Month-end rates only: the year fraction runs from 31 January to 29 February."""
    months = pd.DatetimeIndex(["2024-01-31", "2024-02-29"])
    short = pd.Series([0.0300, 0.0310], index=months)  # 9 years
    long = pd.Series([0.0310, 0.0320], index=months)  # 10 years
    returns = monthly_curve_bond_returns(short, long, maturity=10)
    delta = 29 / DAYS_PER_YEAR
    z_end = 0.0320 - delta * (0.0320 - 0.0310)
    expected = math.exp(-z_end * (10 - delta)) / math.exp(-0.0310 * 10) - 1
    assert returns.name == "bond_10y"
    assert returns.index.tolist() == [pd.Timestamp("2024-02-29")]
    assert returns.iloc[0] == pytest.approx(expected, rel=1e-12)
    # The common months only; a month missing inside them raises.
    later = pd.Series([0.0320], index=pd.DatetimeIndex(["2024-03-31"]))
    assert len(monthly_curve_bond_returns(short, pd.concat([long, later]), maturity=10)) == 1
    gap = pd.DatetimeIndex(["2024-01-31", "2024-03-31"])
    with pytest.raises(ValidationError, match="9-year rate: no value for 2024-02"):
        monthly_curve_bond_returns(
            pd.Series([0.03, 0.03], index=gap), pd.Series([0.03, 0.03], index=gap), maturity=10
        )
    with pytest.raises(ValidationError, match="share no month"):
        monthly_curve_bond_returns(short, later, maturity=10)


def test_an_own_series_by_hand() -> None:
    """Last price of each month, if it falls in the month's last week; a running month is cut."""
    days = pd.DatetimeIndex(
        ["2024-01-15", "2024-01-31", "2024-02-28", "2024-02-29", "2024-03-28", "2024-04-15"]
    )
    prices = pd.Series([90.0, 100.0, 102.0, np.nan, 99.96, 101.0], index=days, name="gold")
    returns, cut = price_returns(prices)
    assert cut  # April's last price is on the 15th: the month is still running
    assert returns.name == "gold"
    assert returns.index.tolist() == [pd.Timestamp("2024-02-29"), pd.Timestamp("2024-03-31")]
    # February: the empty 29th is skipped, 28 February counts; March: Thursday 28 March.
    assert returns.tolist() == pytest.approx([102.0 / 100.0 - 1, 99.96 / 102.0 - 1])
    complete, cut = price_returns(prices.iloc[:5])
    assert not cut
    assert len(complete) == 2


def test_own_series_refusals() -> None:
    days = pd.DatetimeIndex(["2024-01-31", "2024-02-20", "2024-03-29", "2024-04-30"])
    with pytest.raises(ValidationError, match="gold: no price in the last week of 2024-02"):
        price_returns(pd.Series([1.0, 1.1, 1.2, 1.3], index=days, name="gold"))
    ends = pd.DatetimeIndex(["2024-01-31", "2024-02-29"])
    with pytest.raises(ValidationError, match="prices must be positive"):
        price_returns(pd.Series([1.0, 0.0], index=ends, name="gold"))
    with pytest.raises(ValidationError, match="at least two months"):
        price_returns(pd.Series([1.0], index=ends[:1], name="gold"))
    with pytest.raises(ValidationError, match="no observation in month 2024-02"):
        price_returns(pd.Series([1.0, 1.1], index=days[[0, 2]], name="gold"))
