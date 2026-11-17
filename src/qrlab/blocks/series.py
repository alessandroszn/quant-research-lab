"""Monthly return series of building blocks, from parsed source data (design note 14.1).

Every function here is pure: parsed :class:`~qrlab.data.provenance.Dataset` frames in, a
monthly series of simple returns out, indexed by calendar month end. Nothing is filled: a
missing month raises, naming it.

- :func:`market_returns`: a Ken French market, ``Mkt-RF + RF`` (US dollars, total return).
- :func:`zero_coupon_returns` and :func:`bond_returns`: **a model**, a constant-maturity
  zero-coupon bond on the ECB's AAA curve, rolled each month (study 4's model, moved here);
  :func:`monthly_curve_bond_returns`: the same model on a monthly curve (the Bundesbank's,
  14.1b).
- :func:`cash_returns`: euro overnight cash, EONIA spliced with €STR, compounded ACT/360.
- :func:`convert_returns`: the same returns in another currency, with month-end ECB rates.
- :func:`deflate` and :func:`inflation_returns`: real terms with the euro-area HICP.
- :func:`price_returns`: monthly returns of the owner's own price series (14.1b).
"""

from __future__ import annotations

import math
from datetime import date

import numpy as np
import pandas as pd

from qrlab.core.calendar import BusinessCalendar, target2_calendar
from qrlab.core.errors import ValidationError
from qrlab.core.rates import overnight_returns
from qrlab.core.series import NanPolicy, validate_frame

__all__ = [
    "DAYS_PER_YEAR",
    "ESTR_START",
    "bond_returns",
    "cash_returns",
    "convert_returns",
    "deflate",
    "inflation_returns",
    "market_returns",
    "month_end_observations",
    "monthly_curve_bond_returns",
    "price_returns",
    "zero_coupon_returns",
]

DAYS_PER_YEAR = 365.25
"""Year fraction of the bond model: days between two curve observations over 365.25."""
ESTR_START = date(2019, 10, 1)
"""The cash block uses EONIA before this day and €STR from it (no spread adjustment)."""
_TARGET2_FROM = 2002  # the library's TARGET2 calendar starts here
LAST_WEEK_DAYS = 7
"""A month-end price must fall in the month's last seven calendar days (weekends, holidays)."""


def month_end_observations(daily: pd.DataFrame) -> pd.DataFrame:
    """Last observation of each calendar month, labelled by month end, with its date.

    Rows with any missing value are skipped first; a month inside the range without any
    complete observation raises (nothing is forward-filled).
    """
    frame = validate_frame(daily, nan_policy=NanPolicy.DROP, name="daily")
    if frame.empty:
        raise ValidationError("no complete daily observations")
    index = pd.DatetimeIndex(frame.index)
    labels = index.normalize() + pd.offsets.MonthEnd(0)
    last = frame.groupby(labels).tail(1)
    out = last.copy()
    out.index = pd.DatetimeIndex(pd.DatetimeIndex(last.index).normalize() + pd.offsets.MonthEnd(0))
    out["observed"] = pd.DatetimeIndex(last.index)
    expected = pd.date_range(out.index[0], out.index[-1], freq="ME")
    missing = expected.difference(out.index)
    if len(missing):
        raise ValidationError(f"no observation in month {missing[0].date()}")
    return out


def zero_coupon_returns(
    curve: pd.DataFrame, *, short: str, long: str, maturity: float
) -> pd.Series:
    """Monthly returns of a constant-maturity zero rolled each month.

    ``curve`` comes from :func:`month_end_observations`: continuously compounded spot rates (in
    decimals) at maturities ``maturity - 1`` (column ``short``) and ``maturity`` (column
    ``long``), plus the ``observed`` dates.
    """
    if not (math.isfinite(maturity) and maturity > 1.0):
        raise ValidationError("maturity must be a number of years greater than 1")
    for column in (short, long, "observed"):
        if column not in curve.columns:
            raise ValidationError(f"curve lacks column {column!r}")
    if len(curve) < 2:
        raise ValidationError("need at least two month ends")
    z_long = curve[long].to_numpy(dtype=np.float64)
    z_short = curve[short].to_numpy(dtype=np.float64)
    days = np.diff(pd.DatetimeIndex(curve["observed"]).to_numpy()).astype("timedelta64[D]")
    delta = days.astype(np.float64) / DAYS_PER_YEAR
    if not ((delta > 0) & (delta < 1)).all():
        raise ValidationError("observations must be less than a year apart and increasing")
    remaining = maturity - delta
    z_end = z_long[1:] - delta * (z_long[1:] - z_short[1:])
    log_return = z_long[:-1] * maturity - z_end * remaining
    return pd.Series(np.expm1(log_return), index=curve.index[1:], name="bond")


def market_returns(factors: pd.DataFrame) -> pd.Series:
    """Return a Ken French market's total return, ``Mkt-RF + RF``, monthly in decimals.

    Leading months without a value are dropped (a file can start before its market does); a
    missing month after the first raises.
    """
    for column in ("Mkt-RF", "RF"):
        if column not in factors.columns:
            raise ValidationError(f"the factor file lacks column {column!r}")
    total = (factors["Mkt-RF"] + factors["RF"]).rename("market")
    first = total.first_valid_index()
    if first is None:
        raise ValidationError("the factor file has no market return")
    total = total.loc[first:]
    _check_months(total, "market")
    return total


def bond_returns(curve_short: pd.Series, curve_long: pd.Series, *, maturity: int) -> pd.Series:
    """Return the monthly model returns of a ``maturity``-year AAA zero-coupon bond.

    ``curve_short`` and ``curve_long`` are the daily spot rates at ``maturity - 1`` and
    ``maturity`` years, from :func:`qrlab.data.ecb.parse_yield_curve`.
    """
    curve = pd.concat({"short": curve_short, "long": curve_long}, axis=1, join="inner")
    month_ends = month_end_observations(curve)
    returns = zero_coupon_returns(month_ends, short="short", long="long", maturity=maturity)
    return returns.rename(f"bond_{maturity}y")


def monthly_curve_bond_returns(
    curve_short: pd.Series, curve_long: pd.Series, *, maturity: int
) -> pd.Series:
    """Return the monthly model returns of a ``maturity``-year zero on a monthly curve.

    ``curve_short`` and ``curve_long`` are month-end spot rates at ``maturity - 1`` and
    ``maturity`` years, continuously compounded, labelled by calendar month end (from
    :func:`qrlab.data.bundesbank.parse_bundesbank_curve`). The file gives no observation day,
    so the year fraction between two values runs from month end to month end. A month
    missing from either maturity inside their common span raises.
    """
    curve = pd.concat({"short": curve_short, "long": curve_long}, axis=1, join="inner")
    if curve.empty:
        raise ValidationError("the two maturities share no month")
    _check_months(curve["short"], f"{maturity - 1}-year rate")
    _check_months(curve["long"], f"{maturity}-year rate")
    curve["observed"] = pd.DatetimeIndex(curve.index)
    returns = zero_coupon_returns(curve, short="short", long="long", maturity=maturity)
    return returns.rename(f"bond_{maturity}y")


def price_returns(prices: pd.Series) -> tuple[pd.Series, bool]:
    """Return monthly simple returns of a price series, and whether its last month was cut.

    Each month's price is its last one (empty cells are skipped). It must fall in the
    month's last :data:`LAST_WEEK_DAYS` calendar days, so a month end on a weekend or a
    holiday is fine but a stale price is not: such a month raises, except the last month of
    the file, which is a month still running and is left out (the flag says so).
    """
    frame = month_end_observations(prices.rename("price").to_frame())
    observed = pd.DatetimeIndex(frame["observed"]).normalize()
    stale = (pd.DatetimeIndex(frame.index) - observed).days >= LAST_WEEK_DAYS
    cut = bool(stale[-1])
    if cut:
        frame, stale = frame.iloc[:-1], stale[:-1]
    if stale.any():
        month = pd.DatetimeIndex(frame.index)[stale][0]
        raise ValidationError(f"{prices.name}: no price in the last week of {month:%Y-%m}")
    values = frame["price"]
    if (values <= 0).any():
        raise ValidationError(f"{prices.name}: prices must be positive")
    if len(values) < 2:
        raise ValidationError(f"{prices.name}: needs month-end prices in at least two months")
    returns = (values / values.shift(1) - 1.0).iloc[1:]
    returns.name = prices.name
    return returns, cut


def cash_returns(eonia: pd.Series | None, estr: pd.Series | None) -> pd.Series:
    """Return euro overnight cash, compounded ACT/360 over each calendar month.

    EONIA is used before :data:`ESTR_START` and €STR from it. Each fixing earns simple
    interest for the calendar days until the next business day. From 2002 the business days
    are TARGET2's, so a missing fixing raises; before 2002 they are the days EONIA was
    published (the library's TARGET2 calendar starts in 2002). The first month returned is
    the first whole month after the first fixing.
    """
    parts = []
    if eonia is not None:
        parts.append(eonia[pd.DatetimeIndex(eonia.index) < pd.Timestamp(ESTR_START)])
    if estr is not None:
        parts.append(estr[pd.DatetimeIndex(estr.index) >= pd.Timestamp(ESTR_START)])
    rates = pd.concat(parts).dropna() if parts else pd.Series(dtype=float)
    if rates.empty:
        raise ValidationError("no overnight rate: give EONIA, €STR or both")
    index = pd.DatetimeIndex(rates.index).normalize()
    first, last = index[0], index[-1]
    ends = pd.date_range(first + pd.offsets.MonthEnd(0), last, freq="ME")
    if len(ends) < 2:
        raise ValidationError("the overnight rates must cover at least one whole month")
    calendar = _cash_calendar(index, last_year=int(last.year) + 1)
    returns = overnight_returns(rates, ends, day_count=360, calendar=calendar)
    return returns.rename("cash")


def _cash_calendar(fixings: pd.DatetimeIndex, *, last_year: int) -> BusinessCalendar:
    """TARGET2 from 2002; before, the weekdays without a fixing are the closing days."""
    first_year = int(fixings[0].year)
    if first_year >= _TARGET2_FROM:
        return target2_calendar(range(first_year, last_year + 1))
    later: set[date] = set()
    if last_year >= _TARGET2_FROM:
        later = set(target2_calendar(range(_TARGET2_FROM, last_year + 1)).holidays)
    published = set(fixings.date)
    early_end = min(fixings[-1], pd.Timestamp(date(_TARGET2_FROM - 1, 12, 31)))
    early = pd.date_range(fixings[0], early_end, freq="B")
    closed = {d for d in early.date if d not in published}
    return BusinessCalendar(
        name="EONIA publication days (to 2001) and TARGET2 (from 2002)",
        holidays=frozenset(closed | later),
        years=range(first_year, last_year + 1),
    )


def convert_returns(returns: pd.Series, fx: pd.DataFrame, *, source: str, target: str) -> pd.Series:
    r"""Return ``returns`` in ``source`` currency as returns in ``target`` currency.

    ``fx`` holds the ECB reference rates (units of each currency per 1 EUR, daily). One unit
    of ``source`` is worth ``q[target] / q[source]`` units of ``target`` (``q[EUR] = 1``), at
    each month's last fixing; so :math:`(1 + r)\,v_t / v_{t-1} - 1`. The first month needs
    the previous month's rate.
    """
    if source == target:
        return returns
    for code in (source, target):
        if code != "EUR" and code not in fx.columns:
            raise ValidationError(f"no ECB reference rate for {code}")
    quotes = pd.DataFrame(index=fx.index)
    for code in (source, target):
        quotes[code] = 1.0 if code == "EUR" else fx[code]
    month_ends = month_end_observations(quotes)
    value = (month_ends[target] / month_ends[source]).rename("value")
    growth = value / value.shift(1)
    joined = pd.concat({"r": returns, "g": growth}, axis=1, join="inner").dropna()
    converted = (1.0 + joined["r"]) * joined["g"] - 1.0
    converted.name = returns.name
    return converted


def inflation_returns(hicp: pd.Series) -> pd.Series:
    """Return the month-on-month change of a price index (labelled by month end)."""
    index = hicp.dropna()
    _check_months(index, "inflation")
    return (index / index.shift(1) - 1.0).iloc[1:].rename("inflation")


def deflate(returns: pd.Series, inflation: pd.Series) -> pd.Series:
    r"""Return real returns, :math:`(1 + r) / (1 + \pi) - 1`, on the months both have."""
    joined = pd.concat({"r": returns, "p": inflation}, axis=1, join="inner").dropna()
    real = (1.0 + joined["r"]) / (1.0 + joined["p"]) - 1.0
    real.name = returns.name
    return real


def _check_months(series: pd.Series, name: str) -> None:
    """Every calendar month from the first to the last is there, with a value."""
    index = pd.DatetimeIndex(series.index)
    expected = pd.date_range(index[0], index[-1], freq="ME")
    missing = expected.difference(index)
    if len(missing) or series.isna().any():
        month = missing[0] if len(missing) else series[series.isna()].index[0]
        raise ValidationError(f"{name}: no value for {pd.Timestamp(month):%Y-%m}")
