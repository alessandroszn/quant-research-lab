"""Returns of several price files on the days they all hold (design note 22.5, step 22.5b).

The risk report reads the owner's price files directly. Their calendars differ (exchanges,
fund holidays) and some repeat the last price on a closed day, so the returns are built in
stated steps:

1. **Each file alone**: its dates sorted, empty cells skipped, positive prices. With
   ``repeated = "drop"``, a day whose price equals the previous one is removed, so the next
   return spans both days; ``"keep"`` keeps the zero return.
2. **The days every file holds.** Nothing is filled: a carried price would add a false zero
   return. A return then spans the same gap for every series.
3. **The currency**: a file in another currency is converted at the ECB reference rate of the
   same day, through the euro (rates per 1 EUR). A day without a rate is dropped and counted.
4. **The frequency**: ``daily``; ``weekly``, the last common day of each week (Monday to
   Sunday), the last week counted only if it reaches Friday; ``monthly``, the month-end rule of
   :func:`qrlab.blocks.price_returns` (a stale month end raises, the unfinished last month is
   left out).

Nothing here reads a file: the caller passes the prices and the ECB rates.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from qrlab.blocks.series import price_returns
from qrlab.core.errors import ValidationError

__all__ = ["FREQUENCIES", "PRICE_TYPES", "REPEATED", "Aligned", "PriceFile", "aligned_returns"]

FREQUENCIES = ("daily", "weekly", "monthly")
REPEATED = ("keep", "drop")
PRICE_TYPES = ("nav", "total_return", "price")
NATIVE = "native"
_FRIDAY = 4
COVERAGE_COLUMNS = (
    "first_date", "last_date", "rows", "rows_used", "repeated_prices", "repeated_dropped",
    "weekend_rows", "longest_gap_days", "price_type", "currency", "converted",
)  # fmt: skip


@dataclass(frozen=True)
class PriceFile:
    """One price column of an owner's file: its prices by date, currency and price type."""

    prices: pd.Series
    currency: str
    price_type: str


@dataclass(frozen=True)
class Aligned:
    """The returns of the files on their common days, and what was used and lost."""

    returns: pd.DataFrame
    coverage: pd.DataFrame
    common_days: int  # the days every file holds, before the ECB rates
    outside_span: int  # days before the latest first date or after the earliest last date
    lost_to_calendars: int  # days inside that span that some file holds but not all
    first_common: str  # the first and last common day, "%Y-%m-%d"
    last_common: str
    lost_to_fx: int  # common days without an ECB rate, when a file is converted
    last_cut: bool  # the last week or month was still running and is left out


def _clean(key: str, item: PriceFile) -> pd.Series:
    if item.price_type not in PRICE_TYPES:
        raise ValidationError(f"{key}: price_type must be one of {list(PRICE_TYPES)}")
    prices = item.prices.dropna().astype(float)
    index = pd.DatetimeIndex(prices.index).normalize()
    if index.has_duplicates:
        raise ValidationError(f"{key}: a date appears twice")
    prices = pd.Series(prices.to_numpy(), index=index, name=key).sort_index()
    if len(prices) < 2:
        raise ValidationError(f"{key}: needs at least two prices")
    if not (prices > 0).all() or not np.isfinite(prices.to_numpy()).all():
        raise ValidationError(f"{key}: prices must be positive")
    return prices


def _rate(fx: pd.DataFrame, currency: str, days: pd.DatetimeIndex) -> pd.Series:
    """Return units of ``currency`` per 1 EUR on ``days`` (1 for the euro), NaN where absent."""
    if currency == "EUR":
        return pd.Series(1.0, index=days)
    if currency not in fx.columns:
        raise ValidationError(f"no ECB rate for {currency}")
    rates = fx[currency].astype(float)
    rates.index = pd.DatetimeIndex(rates.index).normalize()
    return rates.reindex(days)


def _weekly(prices: pd.DataFrame) -> tuple[pd.DataFrame, bool]:
    index = pd.DatetimeIndex(prices.index)
    weeks = index.to_period("W-SUN")
    last = prices.groupby(weeks).tail(1)
    cut = pd.DatetimeIndex(last.index)[-1].day_of_week < _FRIDAY
    if cut:
        last = last.iloc[:-1]
    return last, bool(cut)


def aligned_returns(
    files: Mapping[str, PriceFile],
    *,
    frequency: str,
    repeated: str,
    currency: str,
    fx: pd.DataFrame | None,
) -> Aligned:
    """Return the simple returns of ``files`` on their common days, in ``currency``.

    Parameters
    ----------
    files
        Price columns by key, in the order of the returns' columns.
    frequency
        ``"daily"``, ``"weekly"`` or ``"monthly"`` (module note).
    repeated
        ``"keep"`` or ``"drop"`` a day whose price equals the previous one.
    currency
        The returns' currency (an ISO code), or ``"native"`` when every file shares one.
    fx
        ECB reference rates per 1 EUR by day, one column per currency; needed only when a file
        is converted.

    Raises
    ------
    ValidationError
        No file; an unknown frequency, rule or price type; a file with fewer than two positive
        prices or a repeated date; ``native`` with files in several currencies; a conversion
        without rates or without the currency's rate; fewer than two common days; a stale month
        end (monthly).
    """
    if not files:
        raise ValidationError("give at least one price file")
    if frequency not in FREQUENCIES:
        raise ValidationError(f"frequency must be one of {list(FREQUENCIES)}")
    if repeated not in REPEATED:
        raise ValidationError(f"repeated must be one of {list(REPEATED)}")
    currencies = list(dict.fromkeys(item.currency for item in files.values()))
    if currency == NATIVE:
        if len(currencies) > 1:
            raise ValidationError(
                f"currency = native needs one currency: the files in {' and '.join(currencies)}"
            )
        currency = currencies[0]
    converted = {key: item.currency != currency for key, item in files.items()}
    if any(converted.values()) and fx is None:
        raise ValidationError("the ECB rates are needed: a file is in another currency")
    rows: dict[str, dict[str, object]] = {}
    clean: dict[str, pd.Series] = {}
    for key, item in files.items():
        prices = _clean(key, item)
        same = prices.eq(prices.shift(1))
        index = pd.DatetimeIndex(prices.index)
        gaps = np.diff(index.to_numpy()) / np.timedelta64(1, "D")
        rows[key] = {
            "first_date": f"{index[0]:%Y-%m-%d}",
            "last_date": f"{index[-1]:%Y-%m-%d}",
            "rows": len(prices),
            "repeated_prices": int(same.sum()),
            "repeated_dropped": repeated == "drop",
            "weekend_rows": int((index.day_of_week >= 5).sum()),
            "longest_gap_days": int(np.max(gaps)),
            "price_type": item.price_type,
            "currency": item.currency,
            "converted": converted[key],
        }
        if repeated == "drop":
            prices = prices[~same]
            if len(prices) < 2:
                raise ValidationError(f"{key}: needs at least two prices once repeated ones go")
        clean[key] = prices
    union = pd.DatetimeIndex(sorted(set().union(*(set(p.index) for p in clean.values()))))
    common = union
    for prices in clean.values():
        common = common.intersection(pd.DatetimeIndex(prices.index))
    span_start = max(prices.index[0] for prices in clean.values())
    span_end = min(prices.index[-1] for prices in clean.values())
    outside = int(((union < span_start) | (union > span_end)).sum())
    if len(common) < 2:
        raise ValidationError("the files have fewer than two days in common")
    frame = pd.DataFrame({key: prices.reindex(common) for key, prices in clean.items()})
    lost_to_fx = 0
    if any(converted.values()):
        assert fx is not None
        target = _rate(fx, currency, common)
        factors = {}
        for key, item in files.items():
            if converted[key]:
                factors[key] = target / _rate(fx, item.currency, common)
        have = pd.DataFrame(factors).notna().all(axis=1)
        lost_to_fx = int((~have).sum())
        frame, factors = frame.loc[have], {k: v.loc[have] for k, v in factors.items()}
        for key, factor in factors.items():
            frame[key] = frame[key] * factor
    if len(frame) < 2:
        raise ValidationError("the files have fewer than two days in common, with their rates")
    last_cut = False
    if frequency == "daily":
        returns = (frame / frame.shift(1) - 1.0).iloc[1:]
    elif frequency == "weekly":
        weekly, last_cut = _weekly(frame)
        returns = (weekly / weekly.shift(1) - 1.0).iloc[1:]
    else:
        parts = {key: price_returns(frame[key].rename(key)) for key in frame.columns}
        returns = pd.DataFrame({key: part[0] for key, part in parts.items()})
        last_cut = any(part[1] for part in parts.values())
    if returns.empty:
        raise ValidationError(f"no {frequency} return: the common days span a single period")
    for key in rows:
        rows[key]["rows_used"] = len(frame)
    coverage = pd.DataFrame.from_dict(rows, orient="index").reindex(columns=list(COVERAGE_COLUMNS))
    coverage.index.name = "series"
    returns.index = pd.DatetimeIndex(returns.index, name="date")
    return Aligned(
        returns=returns,
        coverage=coverage,
        common_days=len(common),
        outside_span=outside,
        lost_to_calendars=len(union) - len(common) - outside,
        first_common=f"{common[0]:%Y-%m-%d}",
        last_common=f"{common[-1]:%Y-%m-%d}",
        lost_to_fx=lost_to_fx,
        last_cut=last_cut,
    )
