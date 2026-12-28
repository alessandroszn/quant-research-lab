"""Monthly returns of a fund's prices, by calendar month end (design notes 22.19b and 22.20)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from qrlab.experiments.kinds._portfolio_benchmark import MONTH_END_DAYS

__all__ = ["calendar_ends", "last_run", "monthly_returns"]


def calendar_ends(index: pd.Index) -> pd.DatetimeIndex:
    """Return the last calendar day of each date's month."""
    return pd.DatetimeIndex(index) + pd.offsets.MonthEnd(0)


def monthly_returns(level: pd.Series) -> pd.Series:
    """Return a level's monthly returns, by calendar month end; ``NaN`` where one is missing.

    A month counts when its last level is at most
    :data:`~qrlab.experiments.kinds._portfolio_benchmark.MONTH_END_DAYS` days before its end.
    """
    none = pd.Series([], index=pd.DatetimeIndex([]), dtype="float64")
    if len(level) == 0:
        return none
    period = pd.DatetimeIndex(level.index).to_period("M")
    last = pd.DatetimeIndex(pd.Series(level.index, index=level.index).groupby(period).last())
    ends = calendar_ends(last)
    close = (ends - last).days <= MONTH_END_DAYS
    known = level.loc[last[close]].set_axis(ends[close])
    if len(known) == 0:
        return none
    known = known.reindex(pd.date_range(known.index[0], known.index[-1], freq="ME"))
    return (known / known.shift(1) - 1.0).iloc[1:]


def last_run(known: pd.Series) -> pd.DatetimeIndex:
    """Return the last unbroken run of months that are known."""
    index = pd.DatetimeIndex(known.index)
    good = np.flatnonzero(known.to_numpy())
    if len(good) == 0:
        return index[:0]
    gaps = np.flatnonzero(np.diff(good) > 1)
    first = good[gaps[-1] + 1] if len(gaps) else good[0]
    return index[first : good[-1] + 1]
