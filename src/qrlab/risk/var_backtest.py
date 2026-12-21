r"""Out-of-sample VaR forecasts and their backtests (Kupiec 1995; Christoffersen 1998).

**Forecasts.** :func:`var_forecasts` computes, for each date :math:`t` after the first
``window`` returns, the VaR of the ``window`` returns strictly **before** :math:`t`. A change in
:math:`r_t` can never move the forecast for :math:`t`.

**Hits.** :math:`I_t = 1` when the loss :math:`-r_t` is strictly greater than the forecast.

**Kupiec (proportion of failures).** With :math:`n` forecasts, :math:`x` hits, :math:`p=1-\alpha`
and :math:`\hat p = x/n`:
:math:`LR_{pof} = -2\ln\frac{(1-p)^{n-x}p^x}{(1-\hat p)^{n-x}\hat p^x} \sim \chi^2(1)`.

**Christoffersen (independence).** From the transition counts :math:`n_{ij}` (hit :math:`i`
followed by hit :math:`j`), :math:`\pi_0 = n_{01}/(n_{00}+n_{01})`,
:math:`\pi_1 = n_{11}/(n_{10}+n_{11})` and the pooled :math:`\pi`:
:math:`LR_{ind} = -2[\ell(\pi) - \ell(\pi_0, \pi_1)] \sim \chi^2(1)`, and conditional coverage
:math:`LR_{cc} = LR_{pof} + LR_{ind} \sim \chi^2(2)`. :math:`0\ln 0 = 0` throughout.

Not rejecting is not proof that the model is right; a test can only reject.

**The Basel zones** (Basel Framework, MAR99.17). With :math:`F` the binomial distribution
function of the number of exceptions in :math:`n` days at the stated coverage, :math:`x`
exceptions are *green* while :math:`F(x) < 95\,\%`, *amber* from :math:`F(x) \ge 95\,\%` and
*red* from :math:`F(x) \ge 99.99\,\%`. The rule is Basel's for daily returns at 99 %; at 250
days amber starts at 5 and red at 10.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy

from qrlab.core.errors import ValidationError
from qrlab.core.series import NanPolicy, require_same_index, validate_series
from qrlab.metrics.errors import UndefinedMetricError

__all__ = [
    "TrafficLight",
    "VarBacktest",
    "rolling_windows",
    "traffic_light",
    "var_backtest",
    "var_forecasts",
]

AMBER, RED = 0.95, 0.9999
"""Cumulative probabilities at which the amber and the red zone begin (MAR99.17)."""
BASEL_CONFIDENCE = 0.99


@dataclass(frozen=True)
class VarBacktest:
    """Exceedances and test statistics of a VaR backtest."""

    n: int
    exceedances: int
    expected: float
    hit_rate: float
    kupiec_lr: float
    kupiec_pvalue: float
    independence_lr: float
    independence_pvalue: float
    conditional_coverage_lr: float
    conditional_coverage_pvalue: float
    transitions: tuple[int, int, int, int]  # n00, n01, n10, n11
    notes: tuple[str, ...]


@dataclass(frozen=True)
class TrafficLight:
    """The Basel zone of a number of exceptions, and where the zones begin."""

    zone: str  # green, amber or red
    exceedances: int
    n: int
    cumulative_probability: float  # of that number of exceptions or fewer
    amber_from: int
    red_from: int
    basel: bool  # whether the confidence is Basel's 99 %


def rolling_windows(returns: pd.Series, *, window: int) -> Iterator[pd.Series]:
    """Yield, for each date after the first ``window``, the ``window`` returns before it."""
    if type(window) is not int or window < 2:
        raise ValidationError(f"window must be an int >= 2, got {window!r}")
    series = validate_series(returns, nan_policy=NanPolicy.RAISE, name="returns")
    if len(series) <= window:
        raise ValidationError(f"{len(series)} returns leave no forecast after a window of {window}")
    for t in range(window, len(series)):
        yield series.iloc[t - window : t]


def var_forecasts(
    returns: pd.Series, *, window: int, model: Callable[[pd.Series], float]
) -> pd.Series:
    """Return one-step VaR forecasts, each from the ``window`` returns before its date.

    ``model`` maps a window of returns to a VaR, e.g.
    ``lambda r: historical_var(r, confidence=0.99)``.
    """
    values = [float(model(sample)) for sample in rolling_windows(returns, window=window)]
    return pd.Series(values, index=returns.index[window:], name="var")


def var_backtest(returns: pd.Series, forecasts: pd.Series, *, confidence: float) -> VarBacktest:
    """Backtest VaR ``forecasts`` against realised ``returns`` on the same dates."""
    if type(confidence) is not float or not 0.0 < confidence < 1.0:
        raise ValidationError(f"confidence must be a float in (0, 1), got {confidence!r}")
    realised = validate_series(returns, nan_policy=NanPolicy.RAISE, name="returns")
    var = validate_series(forecasts, nan_policy=NanPolicy.RAISE, name="forecasts")
    require_same_index(realised, var)
    if len(realised) < 2:
        raise ValidationError("a backtest needs at least two forecasts")
    hits = (-realised.to_numpy() > var.to_numpy()).astype(int)
    n, x = len(hits), int(hits.sum())
    p = 1.0 - confidence
    kupiec = -2.0 * (_loglik(p, n - x, x) - _loglik(x / n, n - x, x))
    pairs = list(itertools.pairwise(int(h) for h in hits))
    n00 = sum(1 for a, b in pairs if (a, b) == (0, 0))
    n01 = sum(1 for a, b in pairs if (a, b) == (0, 1))
    n10 = sum(1 for a, b in pairs if (a, b) == (1, 0))
    n11 = sum(1 for a, b in pairs if (a, b) == (1, 1))
    notes: list[str] = []
    if n10 + n11 == 0 or n00 + n01 == 0:
        independence = 0.0
        notes.append("no transitions out of one of the states: independence is not testable")
    else:
        pi0, pi1 = n01 / (n00 + n01), n11 / (n10 + n11)
        pi = (n01 + n11) / len(pairs)
        independence = -2.0 * (
            _loglik(pi, n00 + n10, n01 + n11) - _loglik(pi0, n00, n01) - _loglik(pi1, n10, n11)
        )
    independence = max(independence, 0.0)
    kupiec = max(kupiec, 0.0)
    coverage = kupiec + independence
    return VarBacktest(
        n=n,
        exceedances=x,
        expected=n * p,
        hit_rate=x / n,
        kupiec_lr=kupiec,
        kupiec_pvalue=float(scipy.stats.chi2.sf(kupiec, 1)),
        independence_lr=independence,
        independence_pvalue=float(scipy.stats.chi2.sf(independence, 1)),
        conditional_coverage_lr=coverage,
        conditional_coverage_pvalue=float(scipy.stats.chi2.sf(coverage, 2)),
        transitions=(n00, n01, n10, n11),
        notes=tuple(notes),
    )


def traffic_light(exceedances: int, n: int, *, confidence: float) -> TrafficLight:
    """Return the Basel zone of ``exceedances`` in ``n`` one-step VaR forecasts.

    Raises :class:`~qrlab.metrics.UndefinedMetricError` when ``n`` is so small that even no
    exception at all would not be green.
    """
    if type(confidence) is not float or not 0.0 < confidence < 1.0:
        raise ValidationError(f"confidence must be a float in (0, 1), got {confidence!r}")
    if type(exceedances) is not int or type(n) is not int or not 0 <= exceedances <= n or n < 1:
        raise ValidationError(
            f"exceedances must be a whole number from 0 to n >= 1, got {exceedances!r} of {n!r}"
        )
    cumulative = scipy.stats.binom.cdf(np.arange(n + 1), n, 1.0 - confidence)
    amber_from, red_from = (int(np.argmax(cumulative >= level)) for level in (AMBER, RED))
    if amber_from == 0:
        raise UndefinedMetricError(
            f"{n} forecasts at confidence {confidence} are too few for a green zone"
        )
    zone = "green" if exceedances < amber_from else "amber" if exceedances < red_from else "red"
    return TrafficLight(
        zone=zone,
        exceedances=exceedances,
        n=n,
        cumulative_probability=float(cumulative[exceedances]),
        amber_from=amber_from,
        red_from=red_from,
        basel=confidence == BASEL_CONFIDENCE,
    )


def _loglik(q: float, zeros: int, ones: int) -> float:
    """Return zeros * ln(1 - q) + ones * ln(q), with 0 ln 0 = 0.

    Every caller passes a ``q`` that is 0 only when ``ones`` is 0 and 1 only when ``zeros`` is 0.
    """
    total = 0.0
    if zeros:
        total += zeros * math.log1p(-q)
    if ones:
        total += ones * math.log(q)
    return total
