"""What share factors paid, area by area, and whether luck explains it (design note 22.22, D).

One row for each series: its average return a year, its volatility, and the test that the average
is zero, with errors robust to autocorrelation (Newey and West). Many series are looked at together,
so the p-values are also corrected for how many. :func:`before_and_after` compares two periods.
"""

from __future__ import annotations

import math

import pandas as pd

from qrlab.core.errors import ValidationError
from qrlab.core.series import NanPolicy, validate_frame
from qrlab.stats.multiple_testing import Correction, adjust_pvalues
from qrlab.stats.regression import INTERCEPT, CovType, ols

__all__ = ["MIN_MONTHS", "before_and_after", "premia", "unbroken"]

MIN_MONTHS = 36
"""The fewest months a premium is measured on, and each side of a comparison."""
_YEAR = 12


def unbroken(series: pd.Series) -> pd.Series:
    """Return the months after the last hole of a monthly series, up to its last value."""
    held = series.loc[: series.last_valid_index()] if series.notna().any() else series.iloc[:0]
    holes = held.index[held.isna()]
    return held if not len(holes) else held.loc[held.index > holes[-1]]


def _months(series: pd.Series, name: str, at_least: int) -> pd.Series:
    if len(series) < at_least:
        raise ValidationError(f"{name}: {len(series)} months, at least {at_least} are needed")
    if float(series.std()) == 0.0:
        raise ValidationError(f"{name}: every month is the same")
    return series


def premia(
    returns: pd.DataFrame, *, hac_lags: int, correction: Correction, alpha: float
) -> pd.DataFrame:
    """Return the premium of each column of monthly returns, over its own unbroken months.

    Columns ``first_month``, ``last_month``, ``months``, ``premium`` (mean times 12),
    ``volatility`` (times the root of 12), ``sharpe``, ``tvalue`` and ``pvalue`` of a zero mean,
    ``adjusted_pvalue`` for the number of columns, and ``significant`` at ``alpha`` after it.
    """
    frame = validate_frame(returns, nan_policy=NanPolicy.KEEP, name="returns")
    rows = {}
    for name in frame.columns:
        own = _months(unbroken(frame[name]), str(name), MIN_MONTHS)
        fit = ols(
            own, pd.DataFrame({INTERCEPT: 1.0}, index=own.index), add_intercept=False,
            cov_type=CovType.HAC, hac_lags=hac_lags,
        )  # fmt: skip
        mean, deviation = float(own.mean()), float(own.std())
        rows[name] = {
            "first_month": f"{own.index[0]:%Y-%m}",
            "last_month": f"{own.index[-1]:%Y-%m}",
            "months": len(own),
            "premium": mean * _YEAR,
            "volatility": deviation * math.sqrt(_YEAR),
            "sharpe": mean / deviation * math.sqrt(_YEAR),
            "tvalue": float(fit.tvalues.iloc[0]),
            "pvalue": float(fit.pvalues.iloc[0]),
        }
    out = pd.DataFrame.from_dict(rows, orient="index")
    corrected = adjust_pvalues(out["pvalue"], method=correction, alpha=alpha)
    return out.assign(adjusted_pvalue=corrected.adjusted, significant=corrected.rejected)


def before_and_after(returns: pd.DataFrame, split: pd.Timestamp, *, hac_lags: int) -> pd.DataFrame:
    """Compare each column's premium before ``split`` and from it on.

    The month that holds ``split`` is the first of the second period. ``difference`` is after
    minus before, a year; its test comes from a regression on a constant and a mark for the second
    period, with the same robust errors. A column with too few months on a side raises.
    """
    frame = validate_frame(returns, nan_policy=NanPolicy.KEEP, name="returns")
    first = pd.Timestamp(split).to_period("M")
    rows = {}
    for name in frame.columns:
        own = unbroken(frame[name])
        later = pd.Series(pd.DatetimeIndex(own.index).to_period("M") >= first, index=own.index)
        for side, words in ((~later, "before"), (later, "from")):
            _months(own[side], f"{name} {words} {first}", MIN_MONTHS)
        fit = ols(
            own, pd.DataFrame({"later": later.astype(float)}), add_intercept=True,
            cov_type=CovType.HAC, hac_lags=hac_lags,
        )  # fmt: skip
        rows[name] = {
            "months_before": int((~later).sum()),
            "months_after": int(later.sum()),
            "premium_before": float(own[~later].mean()) * _YEAR,
            "premium_after": float(own[later].mean()) * _YEAR,
            "difference": float(fit.params["later"]) * _YEAR,
            "tvalue": float(fit.tvalues["later"]),
            "pvalue": float(fit.pvalues["later"]),
        }
    return pd.DataFrame.from_dict(rows, orient="index")
