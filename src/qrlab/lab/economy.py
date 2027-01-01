"""Series that describe an economy, and how they stood when a portfolio fell (note 22.22, D).

House prices, debts, commodities or stress are read next to a portfolio's worst falls. Everything
here **describes**: nothing is tested, and nothing here says that one thing caused, or could have
warned of, another. A handful of falls is far too few for that, the series were chosen knowing how
history went, and most of them are published months later and then revised.

Two kinds of series are told apart. An **index** (prices) means something only against another
date: its changes are relative, and several are compared from 100 on a day they all have. A
**share** (debt over income) means something by itself: its changes are differences.
"""

from __future__ import annotations

import pandas as pd

from qrlab.core.errors import ValidationError
from qrlab.core.series import NanPolicy, validate_frame
from qrlab.metrics import drawdown_episodes

__all__ = ["around_falls", "changes", "from_100", "worst_falls"]


def _checked(frame: pd.DataFrame) -> pd.DataFrame:
    return validate_frame(frame, nan_policy=NanPolicy.KEEP, name="series")


def from_100(levels: pd.DataFrame) -> pd.DataFrame:
    """Return every index as 100 on the first date they all have, and what comes after it."""
    whole = _checked(levels).dropna()
    if whole.empty:
        raise ValidationError(f"{', '.join(map(str, levels.columns))} have no date in common")
    base = whole.index[0]
    out: pd.DataFrame = 100.0 * levels.loc[base:] / levels.loc[base]
    return out


def _on(series: pd.Series, when: pd.Timestamp) -> float:
    """Return the last value on or before ``when``; NaN when there is none."""
    known = series.loc[:when]
    return float("nan") if known.empty else float(known.iloc[-1])


def _change(now: float, before: float, *, relative: bool) -> float:
    return now / before - 1.0 if relative else now - before


def _years_before(when: pd.Timestamp, years: int) -> pd.Timestamp:
    return when - pd.DateOffset(years=years) + pd.offsets.MonthEnd(0)


def changes(series: pd.DataFrame, *, relative: bool) -> pd.DataFrame:
    """Return, for each column, where it stands and how it got there.

    Columns: ``first`` and ``last`` (dates), ``latest``, ``year`` and ``five_years`` (change over
    the last one and five years, missing when the series is shorter), ``whole`` (change since its
    first value), ``highest_on`` and ``highest``. With ``relative`` changes are ratios minus 1,
    otherwise differences. Each column is read over its own dates.
    """
    frame = _checked(series)
    rows = {}
    for name in frame.columns:
        own = frame[name].dropna()
        if own.empty:
            raise ValidationError(f"{name} has no value")
        last, latest = own.index[-1], float(own.iloc[-1])
        rows[name] = {
            "first": own.index[0],
            "last": last,
            "latest": latest,
            "year": _change(latest, _on(own, _years_before(last, 1)), relative=relative),
            "five_years": _change(latest, _on(own, _years_before(last, 5)), relative=relative),
            "whole": _change(latest, float(own.iloc[0]), relative=relative),
            "highest_on": own.idxmax(),
            "highest": float(own.max()),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def worst_falls(returns: pd.Series, count: int) -> pd.DataFrame:
    """Return the ``count`` deepest falls of a portfolio, the deepest first.

    Columns ``began`` (the month end it fell from), ``lowest``, ``recovered`` (missing when it
    has not) and ``depth``. A fall from the first month began at the end of the month before.
    """
    if count < 1:
        raise ValidationError(f"count must be at least 1, got {count}")
    found = drawdown_episodes(returns)
    before = pd.Timestamp(returns.index[0]) + pd.offsets.MonthEnd(-1)
    falls = pd.DataFrame(
        {
            "began": found["peak"].fillna(before),
            "lowest": found["trough"],
            "recovered": found["recovery"],
            "depth": found["depth"],
        }
    )
    return falls.nsmallest(count, "depth", keep="first").reset_index(drop=True)


def around_falls(series: pd.DataFrame, falls: pd.DataFrame, *, relative: bool) -> pd.DataFrame:
    """Return how each column stood at each fall: one row per fall and column.

    ``fall`` counts from 1 in the order of ``falls``. ``at_start`` is the last value on or before
    the month the fall began; ``year_before`` its change over the year before; ``during`` its
    change from there to the last value on or before the lowest month; ``higher_than`` the share
    of the column's earlier values that were lower. The value is the one of that date as it is
    known today, not as it was published then.
    """
    frame = _checked(series)
    rows = []
    for number, fall in enumerate(falls.itertuples(index=False), start=1):
        began, lowest = pd.Timestamp(fall.began), pd.Timestamp(fall.lowest)  # type: ignore[arg-type]
        for name in frame.columns:
            own = frame[name].dropna()
            start = _on(own, began)
            past = own.loc[:began].iloc[:-1]
            year = _on(own, _years_before(began, 1))
            rows.append(
                {
                    "fall": number,
                    "line": name,
                    "at_start": start,
                    "year_before": _change(start, year, relative=relative),
                    "during": _change(_on(own, lowest), start, relative=relative),
                    "higher_than": float((past < start).mean()) if len(past) else float("nan"),
                }
            )
    return pd.DataFrame(rows)
