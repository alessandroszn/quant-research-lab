r"""Backtests of expected shortfall (Acerbi and Székely 2014; design note 19.1).

With returns :math:`X_t`, forecasts :math:`VaR_t` and :math:`ES_t` (positive losses), the tail
probability :math:`\alpha = 1 - \text{confidence}`, hits :math:`I_t = 1` when
:math:`X_t < -VaR_t`, and :math:`N = \sum I_t` over :math:`T` dates:

.. math::

    Z_1 = \frac{1}{N}\sum_t \frac{X_t I_t}{ES_t} + 1, \qquad
    Z_2 = \frac{1}{T\alpha}\sum_t \frac{X_t I_t}{ES_t} + 1, \qquad
    Z_2 = 1 - (1 - Z_1)\frac{N}{T\alpha}.

Both are 0 on average when the forecasts are right and negative when the ES is too small.
:math:`Z_1` looks at the size of the losses beyond the VaR and not at their number;
:math:`Z_2` at both together. The tests are one-sided: an ES that is too large passes.

**P-values are simulated** from the forecasts themselves, on independent dates. Only the tail
of a forecast matters (the paper, section 2.1): for :math:`u` uniform on (0, 1), the date is a
hit when :math:`u < \alpha` and its return is then the forecast's quantile at :math:`u`. So a
date is a hit with probability exactly :math:`\alpha` and loses :math:`ES_t` on average, also
for the historical forecast, whose distribution has atoms. With :math:`M` draws the p-value is
:math:`(1 + \#\{Z^{(i)} \le Z\})/(M + 1)`. Draws with no hit have no :math:`Z_1`: they are left
out of its p-value and counted.

**The p-values take the forecasts as given**, not as estimates. With few returns in the tail a
historical ES is too small on average, and :math:`Z_1` then rejects more often than its level.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy

from qrlab.core.errors import ValidationError
from qrlab.core.series import NanPolicy, require_same_index, validate_series
from qrlab.metrics.risk import historical_es, historical_var, parametric_es, parametric_var
from qrlab.risk.evt import Evt, gpd_quantile_loss
from qrlab.risk.garch import GarchFit, GarchSpec, garch_var_es, rolling_garch_fits
from qrlab.risk.var_backtest import rolling_windows
from qrlab.risk.var_methods import cornish_fisher, cornish_fisher_quantile, ewma_standardise

__all__ = [
    "MIN_DRAWS",
    "EsBacktest",
    "TailLaw",
    "cornish_fisher_tail_law",
    "es_backtest",
    "evt_tail_law",
    "filtered_historical_tail_law",
    "garch_filtered_historical_tail_law",
    "garch_tail_law",
    "garch_tail_laws",
    "historical_tail_law",
    "normal_tail_law",
    "rolling_tail_laws",
]

MIN_DRAWS = 999
_TIE = 1e-12  # equal statistics summed in another order still count as equal


@dataclass(frozen=True)
class TailLaw:
    r"""One forecast: its VaR and ES (positive losses) and the tail behind them.

    ``quantile`` maps tail probabilities :math:`0 < u \le 1 - \text{confidence}` to returns.
    Its value at :math:`1 - \text{confidence}` is minus the VaR and its mean over the tail is
    minus the ES. ``es`` is NaN when the ES does not exist.
    """

    confidence: float
    var: float
    es: float
    quantile: Callable[[np.ndarray], np.ndarray]

    def __post_init__(self) -> None:
        """Refuse a confidence outside (0, 1) or a VaR that is not finite."""
        _check_confidence(self.confidence)
        if not math.isfinite(self.var):
            raise ValidationError(f"a tail law needs a finite VaR, got {self.var!r}")


@dataclass(frozen=True)
class EsBacktest:
    """Acerbi and Székely's statistics; NaN, with a note, where one is not defined."""

    n: int
    exceedances: int
    expected: float
    z1: float
    z1_pvalue: float
    z2: float
    z2_pvalue: float
    draws: int
    draws_without_exceedance: int
    notes: tuple[str, ...]


# ----------------------------------------------------------------- one law per method
def historical_tail_law(returns: pd.Series, *, confidence: float) -> TailLaw:
    r"""Return the historical forecast: at ``u``, the order statistic :math:`\lceil nu \rceil`."""
    var = historical_var(returns, confidence=confidence)
    es = historical_es(returns, confidence=confidence)
    ordered = np.sort(returns.to_numpy(dtype=np.float64))
    n = len(ordered)
    last = math.ceil(round(n * (1.0 - confidence), 10)) - 1  # the VaR's, as historical_var

    def quantile(u: np.ndarray) -> np.ndarray:
        position = np.ceil(n * np.asarray(u)).astype(np.int64) - 1
        out: np.ndarray = ordered[np.clip(position, 0, last)]
        return out

    return TailLaw(confidence, var, es, quantile)


def normal_tail_law(returns: pd.Series, *, confidence: float) -> TailLaw:
    """Return the normal forecast with the sample mean and ``ddof=1`` deviation."""
    var = parametric_var(returns, confidence=confidence)
    es = parametric_es(returns, confidence=confidence)
    values = returns.to_numpy(dtype=np.float64)
    mean, std = float(np.mean(values)), float(np.std(values, ddof=1))
    return TailLaw(confidence, var, es, lambda u: mean + std * scipy.stats.norm.ppf(u))


def cornish_fisher_tail_law(returns: pd.Series, *, confidence: float) -> TailLaw:
    """Return the Cornish-Fisher forecast, where its expansion is a quantile on the tail."""
    fit = cornish_fisher(returns, confidence=confidence)

    def quantile(u: np.ndarray) -> np.ndarray:
        z: np.ndarray = scipy.stats.norm.ppf(u)
        return fit.mean + fit.std * cornish_fisher_quantile(z, fit.skewness, fit.excess_kurtosis)

    return TailLaw(confidence, fit.var, fit.es, quantile)


def filtered_historical_tail_law(
    returns: pd.Series, *, confidence: float, decay: float, warmup: int
) -> TailLaw:
    """Return the filtered-historical forecast (EWMA filter) for the next period."""
    z, next_volatility = ewma_standardise(returns, decay=decay, warmup=warmup)
    law = historical_tail_law(z, confidence=confidence)
    return _rescaled(law, location=0.0, scale=next_volatility)


def evt_tail_law(evt: Evt, *, confidence: float, location: float) -> TailLaw:
    r"""Return the forecast of an EVT fit made at the same ``confidence``.

    ``location`` is the :math:`\mu` given to :func:`~qrlab.risk.scaled_evt`: the GARCH mean for
    :func:`~qrlab.risk.garch_evt`, 0 for :func:`~qrlab.risk.evt_var_es` and
    :func:`~qrlab.risk.filtered_evt`. A location or confidence that does not give the fit's
    VaR is refused.
    """
    _check_confidence(confidence)
    tail, fit = evt.tail, evt.tail.fit
    scale = 1.0 if evt.next_volatility is None else evt.next_volatility
    beyond = tail.n_exceed / tail.n

    def quantile(u: np.ndarray) -> np.ndarray:
        loss = gpd_quantile_loss(
            np.asarray(u) / beyond, threshold=tail.threshold, xi=fit.xi, beta=fit.beta
        )
        return location - scale * loss

    var = -float(quantile(np.array([1.0 - confidence]))[0])
    if not math.isclose(var, evt.var, rel_tol=1e-9, abs_tol=1e-12):
        raise ValidationError(
            f"location {location!r} at confidence {confidence!r} does not give the fit's VaR: "
            f"{var:.6g} against {evt.var:.6g}"
        )
    return TailLaw(confidence, evt.var, evt.es, quantile)


def garch_tail_law(fit: GarchFit, *, confidence: float) -> TailLaw:
    """Return the parametric GARCH forecast for the period after the last return."""
    var, es = garch_var_es(fit, confidence=confidence)
    mean, volatility = fit.params.get("mu", 0.0), fit.next_volatility
    if fit.spec.distribution == "normal":
        return TailLaw(confidence, var, es, lambda u: mean + volatility * scipy.stats.norm.ppf(u))
    nu = fit.params["nu"]
    scale = volatility * math.sqrt((nu - 2.0) / nu)
    return TailLaw(confidence, var, es, lambda u: mean + scale * scipy.stats.t.ppf(u, nu))


def garch_filtered_historical_tail_law(fit: GarchFit, *, confidence: float) -> TailLaw:
    """Return the forecast from the empirical tail of the GARCH residuals, rescaled."""
    law = historical_tail_law(fit.standardised, confidence=confidence)
    return _rescaled(law, location=fit.params.get("mu", 0.0), scale=fit.next_volatility)


def _rescaled(law: TailLaw, *, location: float, scale: float) -> TailLaw:
    """Return the law of ``location + scale * X`` for ``X`` of ``law``."""
    return TailLaw(
        law.confidence,
        -location + scale * law.var,
        -location + scale * law.es,
        lambda u: location + scale * law.quantile(u),
    )


# ------------------------------------------------------------------- one law per date
def rolling_tail_laws(
    returns: pd.Series, *, window: int, model: Callable[[pd.Series], TailLaw]
) -> pd.Series:
    """Return one-step forecasts, each from the ``window`` returns before its date.

    ``model`` maps a window of returns to a :class:`TailLaw`, e.g.
    ``lambda r: historical_tail_law(r, confidence=0.975)``.
    """
    laws = [model(sample) for sample in rolling_windows(returns, window=window)]
    return pd.Series(laws, index=returns.index[window:], name="tail_law", dtype=object)


def garch_tail_laws(
    returns: pd.Series,
    *,
    window: int,
    refit_every: int,
    spec: GarchSpec,
    model: Callable[[GarchFit], TailLaw],
) -> pd.Series:
    """Return one-step GARCH forecasts, re-estimated as :func:`~qrlab.risk.garch_forecasts`."""
    fits = rolling_garch_fits(returns, window=window, refit_every=refit_every, spec=spec)
    laws = [model(fit) for fit in fits]
    return pd.Series(laws, index=returns.index[window:], name="tail_law", dtype=object)


# ------------------------------------------------------------------------- the tests
def es_backtest(
    returns: pd.Series,
    laws: pd.Series,
    *,
    confidence: float,
    draws: int,
    rng: np.random.Generator,
) -> EsBacktest:
    """Backtest the ES of ``laws`` against realised ``returns`` on the same dates.

    Parameters
    ----------
    returns
        Realised simple returns.
    laws
        One :class:`TailLaw` per date, e.g. from :func:`rolling_tail_laws`.
    confidence
        The confidence of every law.
    draws
        Simulated histories behind the p-values, at least :data:`MIN_DRAWS`.
    rng
        The generator of the draws.

    Returns
    -------
    EsBacktest
        With NaN statistics and a note when an ES does not exist, or a VaR or ES is not a
        loss, on any date: leaving such dates out would choose the dates by the forecast.
    """
    _check_confidence(confidence)
    if type(draws) is not int or draws < MIN_DRAWS:
        raise ValidationError(f"draws must be a whole number >= {MIN_DRAWS}, got {draws!r}")
    realised = validate_series(returns, nan_policy=NanPolicy.RAISE, name="returns")
    given: object = laws
    if not isinstance(given, pd.Series) or not all(isinstance(law, TailLaw) for law in laws):
        raise ValidationError("laws must be a Series of TailLaw")
    require_same_index(realised, laws)
    if len(realised) < 2:
        raise ValidationError("a backtest needs at least two forecasts")
    forecasts: list[TailLaw] = list(laws)
    if any(law.confidence != confidence for law in forecasts):
        raise ValidationError(f"the confidence of the laws is not {confidence!r} on every date")

    values = realised.to_numpy(dtype=np.float64)
    var = np.array([law.var for law in forecasts])
    es = np.array([law.es for law in forecasts])
    hits = -values > var
    n, count = len(values), int(hits.sum())
    expected = n * (1.0 - confidence)
    reason = _not_testable(var, es, realised.index)
    if reason:
        nan = math.nan
        return EsBacktest(n, count, expected, nan, nan, nan, nan, draws, 0, (reason,))

    total = float(np.sum(values[hits] / es[hits]))
    z2 = total / expected + 1.0
    counts, totals = _simulate(forecasts, 1.0 - confidence, draws, rng)
    z2_pvalue = _pvalue(z2, totals / expected + 1.0)
    some = counts > 0
    z1 = z1_pvalue = math.nan
    notes: tuple[str, ...] = ()
    if count == 0:
        notes = ("no exceedance: Z1 is not defined",)
    else:
        z1 = total / count + 1.0
        if some.any():
            z1_pvalue = _pvalue(z1, totals[some] / counts[some] + 1.0)
        else:
            notes = ("no simulated path has an exceedance: Z1 has no p-value",)
    without = draws - int(some.sum())
    return EsBacktest(n, count, expected, z1, z1_pvalue, z2, z2_pvalue, draws, without, notes)


def _simulate(
    laws: list[TailLaw], alpha: float, draws: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Return each simulated history's number of hits and sum of ``X / ES`` over them."""
    counts, totals = np.zeros(draws, dtype=np.int64), np.zeros(draws)
    for law in laws:
        u = 1.0 - rng.random(draws)  # in (0, 1]: a normal quantile at 0 is infinite
        hit = np.flatnonzero(u < alpha)
        counts[hit] += 1
        totals[hit] += law.quantile(u[hit]) / law.es
    return counts, totals


def _pvalue(statistic: float, simulated: np.ndarray) -> float:
    return (1 + int(np.sum(simulated <= statistic + _TIE))) / (len(simulated) + 1)


def _not_testable(var: np.ndarray, es: np.ndarray, index: pd.Index) -> str:
    """Return why the ES tests cannot run, or an empty text."""
    for bad, what in (
        (~np.isfinite(es), "the ES does not exist"),
        (~((var > 0.0) & (es > 0.0)), "the VaR or ES is not a loss"),
    ):
        if bad.any():
            first = index[int(np.argmax(bad))]
            day = first.date() if isinstance(first, pd.Timestamp) else first
            return f"not run: {what} on {int(bad.sum())} of {len(es)} dates (the first is {day})"
    return ""


def _check_confidence(confidence: object) -> None:
    if type(confidence) is not float or not 0.0 < confidence < 1.0:
        raise ValidationError(f"confidence must be a float in (0, 1), got {confidence!r}")
