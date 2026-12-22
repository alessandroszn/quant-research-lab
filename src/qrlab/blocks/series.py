"""Monthly return series of building blocks, from parsed source data (design note 14.1).

Every function here is pure: parsed :class:`~qrlab.data.provenance.Dataset` frames in, a
monthly series of simple returns out, indexed by calendar month end. Nothing is filled: a
missing month raises, naming it.

- :func:`market_returns`: a Ken French market, ``Mkt-RF + RF`` (US dollars, total return);
  :func:`published_returns`: one published return column, unchanged (22.1).
- :func:`zero_coupon_returns` and :func:`bond_returns`: **a model**, a constant-maturity
  zero-coupon bond on the ECB's AAA curve, rolled each month (study 4's model, moved here);
  :func:`monthly_curve_bond_returns`: the same model on a monthly curve (the Bundesbank's,
  14.1b; the Bank of England's and the Swiss National Bank's, 22.2);
  :func:`closed_month_bond_returns`: on a daily curve published late (the Federal Reserve's, 22.2).
- :func:`cash_returns`: euro overnight cash, EONIA spliced with €STR, compounded ACT/360;
  :func:`sonia_returns`: pound overnight cash, ACT/365 (22.2).
- :func:`convert_returns`: the same returns in another currency, with month-end ECB rates;
  :func:`hedge_parts`: the same returns hedged into it with one-month forwards priced from the
  two currencies' cash (22.8).
- :func:`deflate` and :func:`inflation_returns`: real terms with a price index (the euro-area
  HICP, the US CPI-U or the UK CPI, 22.2); :func:`complete_us_cpi` gives the US index its one
  unpublished month.
- :func:`reference_cpi` and :func:`tips_returns`: US inflation-linked bonds, a real zero on the
  Federal Reserve's TIPS curve indexed to the Treasury's reference CPI (22.2).
- :func:`implied_gold_price` and :func:`gold_returns`: gold, the month-end price of a fine ounce
  implied by central banks' reserves, the Eurosystem's to 2010 and the Swiss National Bank's from
  2011 (22.3).
- :func:`price_returns`: monthly returns of the owner's own price series (14.1b).

A month still running in a daily ECB file gives no return: :func:`unfinished_month` says
which one it is.
"""

from __future__ import annotations

import math
from collections.abc import Collection
from datetime import date
from decimal import ROUND_DOWN, ROUND_HALF_UP, Decimal

import numpy as np
import pandas as pd

from qrlab.core.calendar import BusinessCalendar, target2_calendar
from qrlab.core.errors import ValidationError
from qrlab.core.rates import overnight_returns
from qrlab.core.series import NanPolicy, validate_frame

__all__ = [
    "DAYS_PER_YEAR",
    "ESTR_START",
    "GOLD_SWITCH",
    "MAX_FIXING_GAP_DAYS",
    "US_CPI_OCTOBER_2025",
    "bond_returns",
    "cash_returns",
    "closed_month_bond_returns",
    "complete_us_cpi",
    "convert_returns",
    "deflate",
    "gold_returns",
    "hedge_parts",
    "implied_gold_price",
    "inflation_returns",
    "market_returns",
    "month_end_observations",
    "monthly_curve_bond_returns",
    "price_returns",
    "published_cash_returns",
    "published_returns",
    "reference_cpi",
    "sonia_returns",
    "tips_returns",
    "unfinished_month",
    "zero_coupon_returns",
]

DAYS_PER_YEAR = 365.25
"""Year fraction of the bond model: days between two curve observations over 365.25."""
MAX_FIXING_GAP_DAYS = 5
"""The most calendar days between two SONIA fixings (Easter, Christmas and New Year take five)."""
ESTR_START = date(2019, 10, 1)
"""The cash block uses EONIA before this day and €STR from it (no spread adjustment)."""
_SATURDAY = 5
_TARGET2_FROM = 2002  # the library's TARGET2 calendar starts here
US_CPI_OCTOBER_2025 = 325.604
"""The CPI-U the Bureau did not publish (the 2025 lapse in appropriations), as the Treasury set it.

31 CFR 356, appendix B: the last index times its change over the year before, to the twelfth root,
324.800 * (324.800 / 315.301) ** (1 / 12) = 325.604, the value of the Treasury's reference CPI for
1 January 2026 (325.60400). Inflation of October and November 2025 together does not depend on
it."""
_OCTOBER_2025 = pd.Timestamp("2025-10-31")
_LAG_MONTHS = 3  # the reference CPI of a day starts from the index of three months before
LAST_WEEK_DAYS = 7
GOLD_SWITCH = pd.Timestamp("2011-01-31")
"""The first month whose gold return is the Swiss National Bank's; before it, the Eurosystem's.

The SNB valued its gold at market prices only at quarter ends until 2010, and the ECB's file of
Eurosystem reserves ends in February 2023: each source is used where it is monthly (design note
22.3)."""
"""A month-end price must fall in the month's last seven calendar days (weekends, holidays)."""
MAX_MISSING_DAYS = 1
"""A finished month of a daily ECB file lacks at most this many of its last TARGET2 days: the
curve of 31 December was not published in 2015, 2018, 2019, 2020 and 2024."""


def unfinished_month(days: pd.DatetimeIndex) -> pd.Timestamp | None:
    """Return the last month of a daily ECB file, by its month end, if it is still running.

    ``days`` are the file's observation days. The month is still running when more than
    :data:`MAX_MISSING_DAYS` TARGET2 business days follow the last observation before the
    month's end. The library's TARGET2 calendar starts in 2002: a file that ends earlier is
    taken as finished.
    """
    if len(days) == 0:
        raise ValidationError("no observation day")
    last = pd.Timestamp(days.max()).normalize()
    end = last + pd.offsets.MonthEnd(0)
    if last == end or last.year < _TARGET2_FROM:
        return None
    calendar = target2_calendar(range(last.year, last.year + 1))
    missing = calendar.business_days((last + pd.Timedelta(days=1)).date(), end.date())
    return end if len(missing) > MAX_MISSING_DAYS else None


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


def _finished_month_ends(daily: pd.DataFrame) -> pd.DataFrame:
    """:func:`month_end_observations` without a last month that is still running."""
    month_ends = month_end_observations(daily)
    running = unfinished_month(pd.DatetimeIndex(month_ends["observed"]))
    return month_ends if running is None else month_ends.iloc[:-1]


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


def published_returns(frame: pd.DataFrame, column: str) -> pd.Series:
    """Return one monthly return column of a parsed file, as published.

    Leading months without a value are dropped; a missing month after the first raises.
    """
    if column not in frame.columns:
        raise ValidationError(f"the file lacks column {column!r}")
    returns = frame[column]
    first = returns.first_valid_index()
    if first is None:
        raise ValidationError(f"{column}: no return in the file")
    returns = returns.loc[first:]
    _check_months(returns, column)
    return returns


def bond_returns(curve_short: pd.Series, curve_long: pd.Series, *, maturity: int) -> pd.Series:
    """Return the monthly model returns of a ``maturity``-year AAA zero-coupon bond.

    ``curve_short`` and ``curve_long`` are the daily spot rates at ``maturity - 1`` and
    ``maturity`` years, from :func:`qrlab.data.ecb.parse_yield_curve`. A last month still
    running (:func:`unfinished_month`) is left out.
    """
    curve = pd.concat({"short": curve_short, "long": curve_long}, axis=1, join="inner")
    month_ends = _finished_month_ends(curve)
    if len(month_ends) < 2:
        raise ValidationError("the curve must cover at least two finished months")
    returns = zero_coupon_returns(month_ends, short="short", long="long", maturity=maturity)
    return returns.rename(f"bond_{maturity}y")


def closed_month_bond_returns(
    curve_short: pd.Series, curve_long: pd.Series, *, maturity: int
) -> pd.Series:
    """Return the monthly model returns of a ``maturity``-year zero on a daily curve published late.

    As :func:`bond_returns`, but **a month counts only when the curve holds a day of the next
    one**: the last month of the file is always left out. A file updated once a week can stop on
    the Friday before a month end and look finished. No holiday calendar is needed.
    """
    curve = pd.concat({"short": curve_short, "long": curve_long}, axis=1, join="inner")
    month_ends = month_end_observations(curve).iloc[:-1]
    if len(month_ends) < 2:
        raise ValidationError("the curve must cover at least two finished months")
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


def sonia_returns(sonia: pd.Series) -> pd.Series:
    """Return pound overnight cash, SONIA compounded ACT/365 over each calendar month.

    :func:`published_cash_returns` with at most :data:`MAX_FIXING_GAP_DAYS` calendar days between
    two fixings (Easter and Christmas take five).
    """
    return published_cash_returns(
        sonia, name="SONIA", day_count=365, max_gap_days=MAX_FIXING_GAP_DAYS
    )


def published_cash_returns(
    rates: pd.Series,
    *,
    name: str,
    day_count: int,
    max_gap_days: int,
    known_gaps: Collection[date] = (),
) -> pd.Series:
    """Return overnight cash, a daily rate compounded over each calendar month.

    Each fixing earns simple interest for the calendar days until the next one. The library has no
    calendar of the rate's market, so the business days are the weekdays the rate was published:
    **two fixings more than** ``max_gap_days`` **calendar days apart raise**, except the gaps that
    start on a day of ``known_gaps`` (a long holiday, checked by hand). A single missing fixing
    inside that span cannot be told from a holiday. Values on a weekend are left out. The first
    month returned is the first whole month after the first fixing.
    """
    found = rates.dropna()
    found = found[pd.DatetimeIndex(found.index).day_of_week < _SATURDAY]
    if found.empty:
        raise ValidationError(f"no {name} fixing")
    index = pd.DatetimeIndex(found.index).normalize()
    gaps = np.diff(index.to_numpy()).astype("timedelta64[D]").astype(int)
    known = np.array([day in known_gaps for day in index[:-1].date], dtype=bool)
    wide = (gaps > max_gap_days) & ~known
    if wide.any():
        at = int(np.argmax(wide))
        raise ValidationError(f"no {name} from {index[at]:%Y-%m-%d} to {index[at + 1]:%Y-%m-%d}")
    ends = pd.date_range(index[0] + pd.offsets.MonthEnd(0), index[-1], freq="ME")
    if len(ends) < 2:
        raise ValidationError(f"{name} must cover at least one whole month")
    days = set(index.date)
    closed = {d for d in pd.bdate_range(index[0], index[-1]).date if d not in days}
    calendar = BusinessCalendar(
        name=f"{name} publication days",
        holidays=frozenset(closed),
        years=range(index[0].year - 1, index[-1].year + 1),
    )
    return overnight_returns(found, ends, day_count=day_count, calendar=calendar).rename("cash")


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
    the previous month's rate; a last month still running (:func:`unfinished_month`) has none.
    """
    if source == target:
        return returns
    for code in (source, target):
        if code != "EUR" and code not in fx.columns:
            raise ValidationError(f"no ECB reference rate for {code}")
    quotes = pd.DataFrame(index=fx.index)
    for code in (source, target):
        quotes[code] = 1.0 if code == "EUR" else fx[code]
    month_ends = _finished_month_ends(quotes)
    value = (month_ends[target] / month_ends[source]).rename("value")
    growth = value / value.shift(1)
    joined = pd.concat({"r": returns, "g": growth}, axis=1, join="inner").dropna()
    converted = (1.0 + joined["r"]) * joined["g"] - 1.0
    converted.name = returns.name
    return converted


def hedge_parts(
    returns: pd.Series,
    fx: pd.DataFrame,
    *,
    source: str,
    target: str,
    home_cash: pd.Series,
    foreign_cash: pd.Series,
    ratio: float,
    cost: float,
    periods_per_year: int,
) -> pd.DataFrame:
    r"""Return a block hedged into ``target`` with one-month forwards, and the hedge's parts.

    A forward sold at each month's start on a share ``ratio`` of the block's value then, at the
    covered-interest-parity premium of the two cash returns of that month,
    :math:`f = (1 + c_{home}) / (1 + c_{foreign}) - 1`, settled in cash at the month's end:

    .. math:: r_h = (1 + r)(1 + s) - 1 - h\,(s - f) - h\,c / \text{ppy},

    with :math:`s` the change of one unit of ``source`` in ``target`` (ECB month-end rates). The
    month's own return stays unhedged (:math:`r s`). Columns: ``unhedged``, ``spot``,
    ``forward_premium``, ``hedge_result`` (:math:`-h(s - f)`), ``cost`` and ``hedged``, on the
    months the block, the rates and both cash returns share.
    """
    if not 0.0 <= ratio <= 1.0:
        raise ValidationError(f"a hedge ratio must be between 0 and 1, got {ratio}")
    if not (0.0 <= cost < 1.0 and math.isfinite(cost)):
        raise ValidationError(f"a hedge's cost must be at least 0 and below 1 a year, got {cost}")
    if source == target:
        raise ValidationError(f"a block in {target} needs no hedge into {target}")
    unhedged = convert_returns(returns, fx, source=source, target=target)
    spot = convert_returns(pd.Series(0.0, index=returns.index), fx, source=source, target=target)
    parts = pd.concat(
        {"unhedged": unhedged, "spot": spot, "home": home_cash, "foreign": foreign_cash},
        axis=1,
        join="inner",
    ).dropna()
    premium = (1.0 + parts["home"]) / (1.0 + parts["foreign"]) - 1.0
    result = -ratio * (parts["spot"] - premium)
    charge = pd.Series(ratio * cost / periods_per_year, index=parts.index)
    out = pd.DataFrame(
        {
            "unhedged": parts["unhedged"],
            "spot": parts["spot"],
            "forward_premium": premium,
            "hedge_result": result,
            "cost": charge,
            "hedged": parts["unhedged"] + result - charge,
        }
    )
    out.index.name = returns.index.name
    return out


def inflation_returns(hicp: pd.Series) -> pd.Series:
    """Return the month-on-month change of a price index (labelled by month end)."""
    index = hicp.dropna()
    _check_months(index, "inflation")
    return (index / index.shift(1) - 1.0).iloc[1:].rename("inflation")


def complete_us_cpi(cpi: pd.Series) -> pd.Series:
    """Return the US CPI-U with October 2025 set to :data:`US_CPI_OCTOBER_2025` when it is missing.

    Only that month is set; any other missing month stays missing, and the inflation built from
    it raises.
    """
    unpublished = (pd.DatetimeIndex(cpi.index) == _OCTOBER_2025) & cpi.isna().to_numpy()
    return cpi.mask(pd.Series(unpublished, index=cpi.index), US_CPI_OCTOBER_2025)


def reference_cpi(cpi: pd.Series, days: pd.DatetimeIndex) -> pd.Series:
    r"""Return the Treasury's reference CPI of each day in ``days``.

    For day :math:`t` of a month of :math:`D` days, with :math:`I_3` and :math:`I_2` the index of
    three and two months before (31 CFR 356, appendix B):

    .. math:: \text{Ref CPI} = I_3 + \frac{t - 1}{D}\,(I_2 - I_3),

    truncated to six decimals and then rounded to five, as the Treasury does. ``cpi`` is labelled
    by month end; a month it lacks raises, naming it.
    """
    values = []
    for day in pd.DatetimeIndex(days):
        month_end = day.normalize() + pd.offsets.MonthEnd(0)
        older = month_end - pd.offsets.MonthEnd(_LAG_MONTHS)
        newer = month_end - pd.offsets.MonthEnd(_LAG_MONTHS - 1)
        for needed in (older, newer):
            if needed not in cpi.index or math.isnan(float(cpi.loc[needed])):
                raise ValidationError(
                    f"reference CPI of {day:%Y-%m-%d}: no CPI for {pd.Timestamp(needed):%Y-%m}"
                )
        start, end = float(cpi.loc[older]), float(cpi.loc[newer])
        exact = start + (day.day - 1) / day.days_in_month * (end - start)
        truncated = Decimal(repr(exact)).quantize(Decimal("0.000001"), rounding=ROUND_DOWN)
        values.append(float(truncated.quantize(Decimal("0.00001"), rounding=ROUND_HALF_UP)))
    return pd.Series(values, index=pd.DatetimeIndex(days), name="reference_cpi")


def tips_returns(
    curve_short: pd.Series, curve_long: pd.Series, cpi: pd.Series, *, maturity: int
) -> pd.Series:
    r"""Return the monthly model returns of a ``maturity``-year US inflation-linked zero.

    A real zero on the Federal Reserve's daily TIPS curve, rolled as
    :func:`closed_month_bond_returns` rolls a nominal one (a month counts once the file holds a
    day of the next), with its principal indexed to the reference CPI of each observation day:

    .. math:: (1 + r^{\text{real}}) \cdot \frac{\text{Ref CPI}_{\text{end}}}
              {\text{Ref CPI}_{\text{start}}} - 1.

    Left out: the floor that protects the principal at maturity and the one-day settlement.
    """
    curve = pd.concat({"short": curve_short, "long": curve_long}, axis=1, join="inner")
    month_ends = month_end_observations(curve).iloc[:-1]
    if len(month_ends) < 2:
        raise ValidationError("the curve must cover at least two finished months")
    real = zero_coupon_returns(month_ends, short="short", long="long", maturity=maturity)
    reference = reference_cpi(cpi, pd.DatetimeIndex(month_ends["observed"])).to_numpy()
    growth = reference[1:] / reference[:-1]
    out = (1.0 + real.to_numpy()) * growth - 1.0
    return pd.Series(out, index=real.index, name=f"tips_{maturity}y")


def implied_gold_price(value: pd.Series, ounces: pd.Series) -> pd.Series:
    """Return the price of a fine ounce, ``value / ounces``, month by month.

    ``value`` and ``ounces`` are month-end stocks on the same months, every month from the first
    to the last, with the same scale (millions of a currency and millions of ounces). Months
    that differ, a missing month or value, and a count that is not positive raise.
    """
    if not value.index.equals(ounces.index):
        raise ValidationError("gold: the value and the fine ounces cover different months")
    if value.empty:
        raise ValidationError("gold: no month with a value and fine ounces")
    _check_months(value, "gold value")
    _check_months(ounces, "gold ounces")
    if (ounces.to_numpy() <= 0).any() or (value.to_numpy() <= 0).any():
        raise ValidationError("gold: values and fine ounces must be positive")
    return (value / ounces).rename("gold")


def gold_returns(eurosystem: pd.Series, snb: pd.Series, fx: pd.DataFrame) -> pd.Series:
    r"""Return gold's monthly returns in US dollars, joined at :data:`GOLD_SWITCH`.

    ``eurosystem`` is the Eurosystem's implied price in euros, ``snb`` the Swiss National Bank's
    in dollars (:func:`implied_gold_price`), and ``fx`` the ECB reference rates. To the month
    before the switch the returns are the Eurosystem's, in dollars at each month's last ECB
    fixing (:func:`convert_returns`); from it, the SNB's. Each return compares two prices of the
    same source, so the switch adds no jump. Both sources must reach the month before the switch.
    """
    before = GOLD_SWITCH - pd.offsets.MonthEnd(1)
    early = eurosystem.loc[:before]
    late = snb.loc[before:]
    if early.empty or pd.Timestamp(early.index[-1]) != before:
        raise ValidationError(f"gold: the Eurosystem's prices must reach {before:%Y-%m}")
    if late.empty or pd.Timestamp(late.index[0]) != before:
        raise ValidationError(
            f"gold: the Swiss National Bank's prices must start by {before:%Y-%m}"
        )
    if len(early) < 2:
        raise ValidationError("gold: the Eurosystem's prices need at least two months")
    in_euros = (early / early.shift(1) - 1.0).iloc[1:]
    first = in_euros.index[0]
    in_dollars = convert_returns(in_euros, fx, source="EUR", target="USD")
    if in_dollars.empty or in_dollars.index[0] != first:
        raise ValidationError(f"gold: no ECB dollar rate for the month before {first:%Y-%m}")
    out: pd.Series = pd.concat([in_dollars, (late / late.shift(1) - 1.0).iloc[1:]]).rename("gold")
    _check_months(out, "gold")
    return out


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
