r"""Extreme value theory for tail risk: peaks over threshold (design note 16.1).

Losses are :math:`L = -r`. With :math:`n` losses and a stated ``threshold_quantile`` :math:`q`,
the :math:`N_u = \lfloor n(1-q) \rfloor` largest losses are the tail and the threshold
:math:`u` is the next largest loss; the exceedances are :math:`y = L - u`. Above :math:`u` the
losses follow a generalised Pareto distribution (Pickands-Balkema-de Haan) with shape
:math:`\xi` and scale :math:`\beta > 0`, fitted by maximum likelihood from probability-weighted
moment starting values (Hosking and Wallis 1987). Standard errors come from the observed
information (the inverse Hessian of the log-likelihood); the usual asymptotics need
:math:`\xi > -1/2`.

Tail estimators (McNeil, Frey and Embrechts 2015, section 5.2), with :math:`\alpha` the
confidence and :math:`t = (n/N_u)(1-\alpha)`:

.. math::

    \mathrm{VaR}_\alpha = u + \frac{\beta}{\xi}\left(t^{-\xi} - 1\right), \qquad
    \mathrm{ES}_\alpha = \frac{\mathrm{VaR}_\alpha + \beta - \xi u}{1 - \xi},

ES existing only for :math:`\xi < 1`; at :math:`\xi = 0` the exponential limits
:math:`\mathrm{VaR}_\alpha = u - \beta \ln t` and :math:`\mathrm{ES}_\alpha = \mathrm{VaR}_\alpha +
\beta`. Their standard errors are by the delta method, with :math:`u` held fixed.

**Conditional EVT** (McNeil and Frey 2000): the same fit on the returns standardised by the
EWMA volatility filter of :func:`~qrlab.risk.filtered_historical`; VaR and ES are then scaled by
the next period's volatility.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import optimize

from qrlab.core.errors import ValidationError
from qrlab.metrics._inputs import returns_array
from qrlab.metrics.errors import UndefinedMetricError
from qrlab.risk.var_methods import ewma_standardise

__all__ = [
    "MIN_EXCEEDANCES",
    "MIN_FIT",
    "THRESHOLD_QUANTILES",
    "Evt",
    "EvtTail",
    "GpdFit",
    "evt_stability",
    "evt_tail",
    "evt_var_es",
    "filtered_evt",
    "fit_gpd",
    "gpd_quantile_loss",
    "gpd_var_es",
    "hill",
    "mean_excess",
    "scaled_evt",
]

MIN_FIT = 10
"""The fewest exceedances a fit accepts; :func:`evt_tail` asks for a stated, larger number."""
_ZERO_XI = 1e-6  # within this, the exponential limit is used
_OUTSIDE = 1e300  # the objective outside the support, finite on purpose
THRESHOLD_QUANTILES = (0.80, 0.99)
"""The range a ``threshold_quantile`` must lie in."""
MIN_EXCEEDANCES = 25
"""The fewest exceedances a stated ``min_exceedances`` may ask for."""


@dataclass(frozen=True)
class GpdFit:
    """A generalised Pareto fit: shape, scale, their standard errors and covariance."""

    xi: float
    beta: float
    se_xi: float
    se_beta: float
    cov: float  # covariance of the two estimates
    loglik: float
    n_exceed: int


@dataclass(frozen=True)
class EvtTail:
    """The tail of a loss series: threshold, counts, the fit and the Hill estimate."""

    threshold: float
    n: int
    n_exceed: int
    fit: GpdFit
    hill_xi: float | None


@dataclass(frozen=True)
class Evt:
    """EVT VaR and ES (positive losses) with their standard errors and the tail behind them."""

    var: float
    es: float  # NaN when xi >= 1
    se_var: float
    se_es: float
    tail: EvtTail
    note: str
    next_volatility: float | None = None  # conditional EVT only


def fit_gpd(exceedances: np.ndarray) -> GpdFit:
    """Fit a generalised Pareto distribution to exceedances by maximum likelihood."""
    y = np.asarray(exceedances, dtype=np.float64)
    if len(y) < MIN_FIT:
        raise ValidationError(f"a tail fit needs at least {MIN_FIT} exceedances, got {len(y)}")
    if not np.all(np.isfinite(y)) or np.any(y < 0.0):
        raise ValidationError("exceedances must be finite and positive (above the threshold)")
    if np.ptp(y) == 0.0:
        raise UndefinedMetricError("the exceedances are all equal: no tail to fit")
    xi0, beta0 = _pwm(y)
    largest = float(np.max(y))
    if 1.0 + xi0 * largest / beta0 <= 0.0:  # the start's support (up to beta/|xi|) is too short
        beta0 = -2.0 * xi0 * largest  # room for twice the largest exceedance
    start = (xi0, beta0)

    def objective(theta: np.ndarray) -> float:
        # Outside the support the likelihood is zero; a finite stand-in keeps Nelder-Mead's
        # stopping rule from computing inf - inf when several vertices fall there.
        value = _negloglik(float(theta[0]), math.exp(float(theta[1])), y)
        return value if math.isfinite(value) else _OUTSIDE

    result = optimize.minimize(
        objective,
        x0=np.array([start[0], math.log(start[1])]),
        method="Nelder-Mead",
        options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 20_000, "maxfev": 40_000},
    )
    xi, beta = float(result.x[0]), math.exp(float(result.x[1]))
    if not result.success or not result.fun < _OUTSIDE:
        reason = result.message if not result.success else "it ended outside the support"
        raise UndefinedMetricError(f"the tail fit did not converge: {reason}")
    if xi <= -0.5:
        raise UndefinedMetricError(
            f"the fitted shape is {xi:.3f}: at or below -1/2 the fit's standard errors do not hold"
        )
    cov = _covariance(xi, beta, y)
    return GpdFit(xi, beta, math.sqrt(cov[0, 0]), math.sqrt(cov[1, 1]), float(cov[0, 1]),
                  -float(result.fun), len(y))  # fmt: skip


def _negloglik(xi: float, beta: float, y: np.ndarray) -> float:
    """Return minus the log-likelihood (infinite outside the support)."""
    if not beta > 0.0:
        return math.inf
    n = len(y)
    if abs(xi) < 1e-12:
        return n * math.log(beta) + float(np.sum(y)) / beta
    z = 1.0 + xi * y / beta
    if np.any(z <= 0.0):
        return math.inf
    return n * math.log(beta) + (1.0 + 1.0 / xi) * float(np.sum(np.log(z)))


def _pwm(y: np.ndarray) -> tuple[float, float]:
    r"""Return probability-weighted moment estimates (Hosking and Wallis 1987) as (xi, beta).

    For sorted, non-negative, not all equal exceedances, :math:`a_0 - 2a_1 = \overline{(2p-1)x}`
    is positive (Chebyshev's sum inequality: both factors increase, and the weights' mean is
    :math:`0.3/n`), so both estimates are finite and the scale positive.
    """
    x = np.sort(y)
    n = len(x)
    p = (np.arange(1, n + 1) - 0.35) / n
    a0 = float(np.mean(x))
    a1 = float(np.mean((1.0 - p) * x))
    denominator = a0 - 2.0 * a1
    assert denominator > 0.0, "positive for non-constant, non-negative exceedances"
    xi = 2.0 - a0 / denominator
    beta = 2.0 * a0 * a1 / denominator
    return min(max(xi, -0.4), 0.9), beta  # a start inside the fit's range


def _covariance(xi: float, beta: float, y: np.ndarray) -> np.ndarray:
    """Return the inverse of the observed information, by central differences."""
    steps = np.array([1e-4, 1e-4 * beta])
    point = np.array([xi, beta])

    def f(theta: np.ndarray) -> float:
        return _negloglik(float(theta[0]), float(theta[1]), y)

    hessian = np.empty((2, 2))
    for i in range(2):
        for j in range(2):
            ei, ej = np.eye(2)[i] * steps[i], np.eye(2)[j] * steps[j]
            hessian[i, j] = (
                f(point + ei + ej) - f(point + ei - ej) - f(point - ei + ej) + f(point - ei - ej)
            ) / (4.0 * steps[i] * steps[j])
    if not np.all(np.isfinite(hessian)) or np.linalg.det(hessian) <= 0 or hessian[0, 0] <= 0:
        raise UndefinedMetricError("the fit's information matrix is not positive definite")
    return np.asarray(np.linalg.inv(hessian), dtype=np.float64)


def gpd_var_es(
    *, threshold: float, xi: float, beta: float, n: int, n_exceed: int, confidence: float
) -> tuple[float, float]:
    """Return the tail VaR and ES (ES is NaN for ``xi >= 1``)."""
    tail = n_exceed / n
    if not 1.0 - confidence < tail:
        raise ValidationError(
            f"confidence {confidence:.4g} is not beyond the threshold: only "
            f"{1 - confidence:.4g} of losses lie above it at that confidence, {tail:.4g} above "
            "the threshold; raise the confidence or the threshold_quantile"
        )
    t = (1.0 - confidence) / tail
    if abs(xi) < _ZERO_XI:
        var = threshold - beta * math.log(t)
        return var, var + beta
    var = threshold + beta / xi * (t ** (-xi) - 1.0)
    es = (var + beta - xi * threshold) / (1.0 - xi) if xi < 1.0 else math.nan
    return var, es


def gpd_quantile_loss(t: np.ndarray, *, threshold: float, xi: float, beta: float) -> np.ndarray:
    """Return the losses exceeded with probability ``t`` given a loss above the threshold."""
    excess: np.ndarray = -np.log(t) if abs(xi) < _ZERO_XI else (t ** (-xi) - 1.0) / xi
    return threshold + beta * excess


def _gradients(
    threshold: float, xi: float, beta: float, n: int, n_exceed: int, confidence: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return the gradients of VaR and ES in (xi, beta)."""
    t = (1.0 - confidence) / (n_exceed / n)
    log_t = math.log(t)
    if abs(xi) < _ZERO_XI:
        d_var = np.array([beta * log_t * log_t / 2.0, -log_t])
        return d_var, d_var + np.array([0.0, 1.0])
    power = t ** (-xi)
    d_var = np.array([
        beta * (-(power - 1.0) / xi**2 - power * log_t / xi),
        (power - 1.0) / xi,
    ])  # fmt: skip
    _, es = gpd_var_es(threshold=threshold, xi=xi, beta=beta, n=n, n_exceed=n_exceed,
                         confidence=confidence)  # fmt: skip
    if not xi < 1.0:
        return d_var, np.array([math.nan, math.nan])
    d_es = np.array([
        (d_var[0] - threshold) / (1.0 - xi) + es / (1.0 - xi),
        (d_var[1] + 1.0) / (1.0 - xi),
    ])  # fmt: skip
    return d_var, d_es


def hill(losses: np.ndarray, *, k: int) -> float | None:
    r"""Return the Hill estimate of :math:`\xi` from the ``k`` largest losses (``None`` if u <= 0).

    :math:`\hat\xi = \frac1k \sum_{i=1}^{k} \ln(L_{(i)} / L_{(k+1)})` with the losses in
    decreasing order; it needs a positive threshold :math:`L_{(k+1)}`.
    """
    ordered = np.sort(np.asarray(losses, dtype=np.float64))[::-1]
    if not 0 < k < len(ordered):
        raise ValidationError(f"k must be between 1 and {len(ordered) - 1}, got {k}")
    u = float(ordered[k])
    if not u > 0.0:
        return None
    return float(np.mean(np.log(ordered[:k] / u)))


def _check_settings(threshold_quantile: float, min_exceedances: int) -> None:
    low, high = THRESHOLD_QUANTILES
    if not low <= threshold_quantile <= high:
        raise ValidationError(
            f"threshold_quantile must be between {low} and {high}, got {threshold_quantile!r}"
        )
    if type(min_exceedances) is not int or min_exceedances < MIN_EXCEEDANCES:
        raise ValidationError(
            f"min_exceedances must be a whole number >= {MIN_EXCEEDANCES}, got {min_exceedances!r}"
        )


def _tail(losses: np.ndarray, threshold_quantile: float, min_exceedances: int) -> EvtTail:
    n = len(losses)
    n_exceed = math.floor(n * (1.0 - threshold_quantile) + 1e-9)
    if n_exceed < min_exceedances:
        needed = math.ceil(min_exceedances / (1.0 - threshold_quantile))
        raise ValidationError(
            f"{n_exceed} exceedances above the {threshold_quantile} quantile of {n} losses; "
            f"need {min_exceedances}: about {needed} returns (monthly histories are rarely "
            "long enough for a tail fit)"
        )
    ordered = np.sort(losses)[::-1]
    threshold = float(ordered[n_exceed])
    fit = fit_gpd(ordered[:n_exceed] - threshold)
    return EvtTail(threshold, n, n_exceed, fit, hill(ordered, k=n_exceed))


def evt_tail(returns: pd.Series, *, threshold_quantile: float, min_exceedances: int) -> EvtTail:
    """Return the tail of a return series' losses above the ``threshold_quantile``."""
    _check_settings(threshold_quantile, min_exceedances)
    values = returns_array(returns, name="returns", min_n=2)
    return _tail(-values, threshold_quantile, min_exceedances)


def _evt(tail: EvtTail, confidence: float, scale: float = 1.0) -> tuple[float, float, float,
                                                                          float, str]:  # fmt: skip
    fit = tail.fit
    args = (tail.threshold, fit.xi, fit.beta, tail.n, tail.n_exceed, confidence)
    var, es = gpd_var_es(threshold=args[0], xi=args[1], beta=args[2], n=args[3],
                         n_exceed=args[4], confidence=args[5])  # fmt: skip
    d_var, d_es = _gradients(*args)
    cov = np.array([[fit.se_xi**2, fit.cov], [fit.cov, fit.se_beta**2]])
    se_var = math.sqrt(max(float(d_var @ cov @ d_var), 0.0))
    se_es = math.sqrt(max(float(d_es @ cov @ d_es), 0.0)) if math.isfinite(es) else math.nan
    notes = []
    if math.isnan(es):
        notes.append(f"ES does not exist: the fitted shape is {fit.xi:.3f} >= 1 (the tail is "
                     "too heavy)")  # fmt: skip
    if 1.0 - confidence < 1.0 / tail.n:
        notes.append(
            f"beyond the data: a loss this rare is 1 in {1 / (1 - confidence):.0f}, the history "
            f"has {tail.n}"
        )
    return var * scale, es * scale, se_var * scale, se_es * scale, "; ".join(notes)


def evt_var_es(
    returns: pd.Series, *, confidence: float, threshold_quantile: float, min_exceedances: int
) -> Evt:
    """Return the EVT VaR and ES of a return series at ``confidence``."""
    tail = evt_tail(returns, threshold_quantile=threshold_quantile,
                    min_exceedances=min_exceedances)  # fmt: skip
    var, es, se_var, se_es, note = _evt(tail, confidence)
    return Evt(var, es, se_var, se_es, tail, note)


def filtered_evt(
    returns: pd.Series,
    *,
    confidence: float,
    decay: float,
    warmup: int,
    threshold_quantile: float,
    min_exceedances: int,
) -> Evt:
    """Return the conditional EVT VaR and ES for the period after the last return."""
    _check_settings(threshold_quantile, min_exceedances)
    z, next_vol = ewma_standardise(returns, decay=decay, warmup=warmup)
    return scaled_evt(z, scale=next_vol, location=0.0, confidence=confidence,
                      threshold_quantile=threshold_quantile,
                      min_exceedances=min_exceedances)  # fmt: skip


def scaled_evt(
    standardised: pd.Series,
    *,
    scale: float,
    location: float,
    confidence: float,
    threshold_quantile: float,
    min_exceedances: int,
) -> Evt:
    r"""Return the EVT VaR and ES of :math:`r = \mu + \sigma z` from standardised returns ``z``.

    The tail is fitted to the losses :math:`-z`; with ``location`` :math:`\mu` and ``scale``
    :math:`\sigma > 0` the next period's VaR is :math:`-\mu + \sigma\,\mathrm{VaR}_z`, and the
    same for ES. The standard errors scale with :math:`\sigma`. This is conditional EVT
    (McNeil and Frey 2000) once a volatility filter has given ``z``, ``scale`` and ``location``.
    """
    _check_settings(threshold_quantile, min_exceedances)
    if not (math.isfinite(scale) and scale > 0.0) or not math.isfinite(location):
        raise ValidationError(
            f"scale must be positive and location finite, got {scale}, {location}"
        )
    z = returns_array(standardised, name="standardised returns", min_n=2)
    tail = _tail(-z, threshold_quantile, min_exceedances)
    var, es, se_var, se_es, note = _evt(tail, confidence, scale=scale)
    return Evt(var - location, es - location, se_var, se_es, tail, note, scale)


def evt_stability(
    returns: pd.Series,
    *,
    confidence: float,
    quantiles: Sequence[float],
    min_exceedances: int,
) -> pd.DataFrame:
    """Return the fit and the VaR and ES at each threshold quantile; a refused one has a note."""
    rows = []
    for q in quantiles:
        row: dict[str, object] = {"threshold_quantile": q}
        try:
            result = evt_var_es(returns, confidence=confidence, threshold_quantile=q,
                                min_exceedances=min_exceedances)  # fmt: skip
        except (ValidationError, UndefinedMetricError) as exc:
            row.update(
                threshold=math.nan,
                exceedances=math.nan,
                xi=math.nan,
                se_xi=math.nan,
                modified_scale=math.nan,
                var=math.nan,
                es=math.nan,
                note=str(exc),
            )
            rows.append(row)  # fmt: skip
            continue
        t = result.tail
        row.update(
            threshold=t.threshold, exceedances=t.n_exceed, xi=t.fit.xi, se_xi=t.fit.se_xi,
            modified_scale=t.fit.beta - t.fit.xi * t.threshold, var=result.var, es=result.es,
            note=result.note,
        )  # fmt: skip
        rows.append(row)
    return pd.DataFrame(rows)


def mean_excess(returns: pd.Series, *, quantiles: Sequence[float]) -> pd.DataFrame:
    """Return the mean excess of the losses over the threshold at each quantile."""
    losses = -returns_array(returns, name="returns", min_n=2)
    ordered = np.sort(losses)[::-1]
    rows = []
    for q in quantiles:
        k = math.floor(len(losses) * (1.0 - q) + 1e-9)
        if not 0 < k < len(ordered):
            rows.append({"threshold_quantile": q, "threshold": math.nan, "exceedances": k,
                         "mean_excess": math.nan})  # fmt: skip
            continue
        u = float(ordered[k])
        rows.append({"threshold_quantile": q, "threshold": u, "exceedances": k,
                     "mean_excess": float(np.mean(ordered[:k] - u))})  # fmt: skip
    return pd.DataFrame(rows)
