"""Monthly returns of a fund's prices, by calendar month end (design notes 22.19b to 22.21)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from qrlab.experiments.kinds._portfolio_benchmark import MONTH_END_DAYS

__all__ = ["calendar_ends", "early_ends", "last_run", "monthly_returns"]


def calendar_ends(index: pd.Index) -> pd.DatetimeIndex:
    """Return the last calendar day of each date's month."""
    return pd.DatetimeIndex(index) + pd.offsets.MonthEnd(0)


def monthly_returns(level: pd.Series, *, max_age_days: int) -> pd.Series:
    """Return a level's monthly returns, by calendar month end; ``NaN`` where one is missing.

    A month counts when its last level is at most
    :data:`~qrlab.experiments.kinds._portfolio_benchmark.MONTH_END_DAYS` days before its end, or
    at most ``max_age_days`` when the level goes on in a later month (design note 22.21).
    """
    last, ends = _closes(level, max_age_days)
    if len(last) == 0:
        return pd.Series([], index=pd.DatetimeIndex([]), dtype="float64")
    known = level.loc[last].set_axis(ends)
    known = known.reindex(pd.date_range(known.index[0], known.index[-1], freq="ME"))
    return (known / known.shift(1) - 1.0).iloc[1:]


def early_ends(level: pd.Series, *, max_age_days: int) -> pd.DatetimeIndex:
    """Return the months :func:`monthly_returns` closes with a level from before their last days."""
    last, ends = _closes(level, max_age_days)
    return ends[(ends - last).days > MONTH_END_DAYS]


def _closes(level: pd.Series, max_age_days: int) -> tuple[pd.DatetimeIndex, pd.DatetimeIndex]:
    """Return the day of the last level of each month that counts, and the month's end."""
    index = pd.DatetimeIndex(level.index)
    if len(index) == 0:
        return index, index
    last = pd.DatetimeIndex(pd.Series(index, index=index).groupby(index.to_period("M")).last())
    ends = calendar_ends(last)
    age = (ends - last).days
    goes_on = np.arange(len(last)) < len(last) - 1
    counts = (age <= MONTH_END_DAYS) | (goes_on & (age <= max_age_days))
    return last[counts], ends[counts]


def last_run(known: pd.Series) -> pd.DatetimeIndex:
    """Return the last unbroken run of months that are known."""
    index = pd.DatetimeIndex(known.index)
    good = np.flatnonzero(known.to_numpy())
    if len(good) == 0:
        return index[:0]
    gaps = np.flatnonzero(np.diff(good) > 1)
    first = good[gaps[-1] + 1] if len(gaps) else good[0]
    return index[first : good[-1] + 1]
