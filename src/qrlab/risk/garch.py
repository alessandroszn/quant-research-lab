r"""GARCH and GJR-GARCH volatility (design note 16.2, step 16.2a).

Returns :math:`r_t` with mean :math:`\mu` (estimated, ``mean="constant"``, or 0,
``mean="zero"``) have residuals :math:`\varepsilon_t = r_t - \mu = \sigma_t z_t`, with

.. math::

    \sigma^2_t = \omega + (\alpha + \gamma\,\mathbb 1[\varepsilon_{t-1} < 0])\,
    \varepsilon^2_{t-1} + \beta\,\sigma^2_{t-1},

:math:`\gamma = 0` for GARCH(1,1) (Bollerslev 1986) and free for GJR-GARCH(1,1,1) (Glosten,
Jagannathan and Runkle 1993). The innovations :math:`z_t` are standard normal or Student-t with
:math:`\nu > 2` degrees, scaled to unit variance. Constraints: :math:`\omega > 0`,
:math:`\alpha \ge 0`, :math:`\alpha + \gamma \ge 0`, :math:`\beta \ge 0` and persistence
:math:`\alpha + \gamma/2 + \beta \le 1`.

**Start of the recursion.** The pre-sample :math:`\varepsilon^2_0` and :math:`\sigma^2_0` are a
backcast: the mean of the first 75 squared residuals at the sample mean, with weights
:math:`0.94^i` (the convention of the ``arch`` package, so the two agree to the last digit). The
asymmetric term starts at half the backcast.

**Estimation** by maximum likelihood with SciPy's SLSQP on returns scaled to unit variance,
from the best of a grid of starting values; results are on the returns' scale. Standard errors
are robust (Bollerslev and Wooldridge 1992): the sandwich of the numerical Hessian and the
covariance of the scores, as ``arch`` computes them.
"""

from __future__ import annotations

import itertools
import math
import warnings
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import scipy
from scipy import optimize, special
from statsmodels.tools.numdiff import approx_fprime, approx_hess

from qrlab.core.errors import ValidationError
from qrlab.metrics._inputs import returns_array
from qrlab.metrics.errors import UndefinedMetricError
from qrlab.metrics.risk import historical_es, historical_var
from qrlab.risk.evt import Evt, scaled_evt

__all__ = [
    "DISTRIBUTIONS",
    "MEANS",
    "MIN_OBSERVATIONS",
    "MODELS",
    "GarchFit",
    "GarchSpec",
    "fit_garch",
    "garch_backcast",
    "garch_diagnostics",
    "garch_evt",
    "garch_filter",
    "garch_filtered_historical",
    "garch_forecasts",
    "garch_loglik",
    "garch_var_es",
    "garch_variance",
    "parametric_var_es",
    "rolling_garch_fits",
]

MODELS = ("garch", "gjr")
DISTRIBUTIONS = ("normal", "t")
MEANS = ("constant", "zero")
MIN_OBSERVATIONS = 250
"""The fewest returns a fit accepts."""

_TAU, _DECAY = 75, 0.94  # the backcast's window and weights
_NEAR_INTEGRATED = 0.999
_AT_BOUND = 1e-6
_NORMAL_NU = 100.0
_BOUNDS = {
    "mu": (-10.0, 10.0),  # on returns scaled to unit variance
    "omega": (1e-8, 10.0),
    "alpha": (0.0, 1.0),
    "gamma": (-1.0, 2.0),
    "beta": (0.0, 1.0),
    "nu": (2.05, 500.0),
}


@dataclass(frozen=True)
class GarchSpec:
    """What is fitted: ``model`` (garch, gjr), ``distribution`` (normal, t), ``mean``."""

    model: str
    distribution: str
    mean: str

    def __post_init__(self) -> None:
        """Refuse an unknown model, distribution or mean."""
        for name, value, options in (
            ("model", self.model, MODELS),
            ("distribution", self.distribution, DISTRIBUTIONS),
            ("mean", self.mean, MEANS),
        ):
            if value not in options:
                raise ValidationError(f"{name} must be one of {options}, got {value!r}")

    @property
    def names(self) -> tuple[str, ...]:
        """Return the parameters' names in order."""
        names = ["mu"] if self.mean == "constant" else []
        names += ["omega", "alpha"] + (["gamma"] if self.model == "gjr" else []) + ["beta"]
        return tuple(names + (["nu"] if self.distribution == "t" else []))


@dataclass(frozen=True)
class GarchFit:
    """A GARCH fit, or a filter with given parameters, on one return series."""

    spec: GarchSpec
    params: Mapping[str, float]
    std_errors: Mapping[str, float]  # robust; NaN for a parameter at its bound or a filter
    loglik: float
    n: int
    backcast: float
    residuals: pd.Series  # r - mu
    volatility: pd.Series  # sigma_t, known before r_t
    standardised: pd.Series  # z_t = (r_t - mu) / sigma_t
    next_volatility: float  # sigma for the period after the last return
    notes: tuple[str, ...] = field(default=())

    @property
    def persistence(self) -> float:
        r"""Return :math:`\alpha + \gamma/2 + \beta`."""
        p = self.params
        return p["alpha"] + p.get("gamma", 0.0) / 2.0 + p["beta"]

    @property
    def half_life(self) -> float:
        """Return the periods for a volatility shock to halve: ``ln 0.5 / ln(persistence)``."""
        persistence = self.persistence
        if persistence <= 0.0:
            return 0.0
        return math.log(0.5) / math.log(persistence) if persistence < 1.0 else math.inf

    @property
    def long_run_volatility(self) -> float:
        r"""Return :math:`\sqrt{\omega / (1 - \text{persistence})}`, one period."""
        persistence = self.persistence
        if persistence >= 1.0:
            return math.nan
        return math.sqrt(self.params["omega"] / (1.0 - persistence))


# ---------------------------------------------------------------------------- the pieces
def garch_backcast(residuals: np.ndarray) -> float:
    """Return the weighted mean of the first 75 squared residuals, weights ``0.94^i``."""
    tau = min(_TAU, len(residuals))
    weights = _DECAY ** np.arange(tau)
    return float(np.sum(residuals[:tau] ** 2 * weights) / np.sum(weights))


def garch_variance(
    residuals: np.ndarray,
    *,
    omega: float,
    alpha: float,
    gamma: float,
    beta: float,
    backcast: float,
) -> np.ndarray:
    r"""Return :math:`\sigma^2_1, \dots, \sigma^2_{n+1}`: ``n + 1`` values, the last one next.

    The recursion is linear in :math:`\sigma^2`, so it runs as a first-order filter.
    """
    squared = residuals**2
    previous = np.concatenate(([backcast], squared))
    negative = np.concatenate(([0.5 * backcast], squared * (residuals < 0.0)))
    drive = omega + alpha * previous + gamma * negative
    variance, _ = scipy.signal.lfilter([1.0], [1.0, -beta], drive, zi=[beta * backcast])
    return np.asarray(variance, dtype=np.float64)


def garch_loglik(
    residuals: np.ndarray, variance: np.ndarray, *, distribution: str, nu: float | None
) -> np.ndarray:
    """Return each period's log-likelihood of ``residuals`` with conditional ``variance``."""
    ratio = residuals**2 / variance
    if distribution == "normal":
        return np.asarray(-0.5 * (math.log(2.0 * math.pi) + np.log(variance) + ratio))
    assert nu is not None
    constant = (
        special.gammaln((nu + 1.0) / 2.0)
        - special.gammaln(nu / 2.0)
        - 0.5 * math.log(math.pi * (nu - 2.0))
    )
    return np.asarray(
        constant - 0.5 * np.log(variance) - (nu + 1.0) / 2.0 * np.log1p(ratio / (nu - 2.0))
    )


def parametric_var_es(
    *,
    mean: float,
    volatility: float,
    confidence: float,
    distribution: str,
    nu: float | None,
) -> tuple[float, float]:
    r"""Return VaR and ES, as positive losses, of :math:`r = \mu + \sigma z`.

    Normal: :math:`\mathrm{VaR} = -\mu + \sigma z_\alpha`,
    :math:`\mathrm{ES} = -\mu + \sigma \varphi(z_\alpha)/(1-\alpha)`. Student-t scaled to unit
    variance, :math:`s = \sqrt{(\nu-2)/\nu}`, :math:`t_\alpha = t_\nu^{-1}(\alpha)`:
    :math:`\mathrm{VaR} = -\mu + \sigma s t_\alpha`,
    :math:`\mathrm{ES} = -\mu + \sigma s \frac{f_\nu(t_\alpha)}{1-\alpha}
    \frac{\nu + t_\alpha^2}{\nu - 1}`.
    """
    if type(confidence) is not float or not 0.0 < confidence < 1.0:
        raise ValidationError(f"confidence must be a float in (0, 1), got {confidence!r}")
    tail = 1.0 - confidence
    if distribution == "normal":
        z = float(scipy.stats.norm.ppf(confidence))
        return -mean + volatility * z, -mean + volatility * float(scipy.stats.norm.pdf(z)) / tail
    if distribution != "t" or nu is None or not nu > 2.0:
        raise ValidationError("a Student-t needs nu > 2")
    s = math.sqrt((nu - 2.0) / nu)
    t = float(scipy.stats.t.ppf(confidence, nu))
    es = float(scipy.stats.t.pdf(t, nu)) / tail * (nu + t * t) / (nu - 1.0)
    return -mean + volatility * s * t, -mean + volatility * s * es


# ---------------------------------------------------------------------------- the filter
def _residual_base(values: np.ndarray, spec: GarchSpec) -> np.ndarray:
    """Return the residuals the backcast is taken from: at the sample mean, or the returns."""
    return values - values.mean() if spec.mean == "constant" else values


def _build(
    returns: pd.Series,
    values: np.ndarray,
    params: Mapping[str, float],
    spec: GarchSpec,
    std_errors: Mapping[str, float],
    notes: list[str],
) -> GarchFit:
    mu = params.get("mu", 0.0)
    backcast = garch_backcast(_residual_base(values, spec))
    eps = values - mu
    variance = garch_variance(eps, omega=params["omega"], alpha=params["alpha"],
                              gamma=params.get("gamma", 0.0), beta=params["beta"],
                              backcast=backcast)  # fmt: skip
    loglik = garch_loglik(eps, variance[:-1], distribution=spec.distribution,
                          nu=params.get("nu"))  # fmt: skip
    sigma = np.sqrt(variance)
    fit = GarchFit(
        spec=spec,
        params=dict(params),
        std_errors=dict(std_errors),
        loglik=float(loglik.sum()),
        n=len(values),
        backcast=backcast,
        residuals=pd.Series(eps, index=returns.index),
        volatility=pd.Series(sigma[:-1], index=returns.index),
        standardised=pd.Series(eps / sigma[:-1], index=returns.index),
        next_volatility=float(sigma[-1]),
    )
    if fit.persistence > _NEAR_INTEGRATED:
        notes.append(
            f"volatility is close to integrated (persistence {fit.persistence:.4f}): its "
            "long-run level and half-life are not meaningful"
        )
    if spec.distribution == "t" and params["nu"] > _NORMAL_NU:
        notes.append(f"the Student-t is close to normal (nu {params['nu']:.0f} > 100)")
    return GarchFit(**{**fit.__dict__, "notes": tuple(notes)})


def garch_filter(returns: pd.Series, params: Mapping[str, float], spec: GarchSpec) -> GarchFit:
    """Return the volatility, residuals and likelihood of ``returns`` at given parameters."""
    missing = [name for name in spec.names if name not in params]
    if missing:
        raise ValidationError(f"missing parameters: {', '.join(missing)}")
    values = returns_array(returns, name="returns", min_n=2)
    chosen = {name: float(params[name]) for name in spec.names}
    return _build(returns, values, chosen, spec, dict.fromkeys(spec.names, math.nan), [])


# ---------------------------------------------------------------------------- the fit
def _unscaled(theta: np.ndarray, names: tuple[str, ...], scale: float) -> dict[str, float]:
    factors = {"mu": scale, "omega": scale * scale}
    pairs = zip(names, theta, strict=True)
    return {name: float(value) * factors.get(name, 1.0) for name, value in pairs}


def _per_period(theta: np.ndarray, y: np.ndarray, base: float, spec: GarchSpec) -> np.ndarray:
    """Return each period's log-likelihood on the scaled returns ``y``."""
    p = dict(zip(spec.names, theta, strict=True))
    eps = y - p.get("mu", 0.0)
    variance = garch_variance(eps, omega=p["omega"], alpha=p["alpha"],
                              gamma=p.get("gamma", 0.0), beta=p["beta"],
                              backcast=base)[:-1]  # fmt: skip
    if not np.all(np.isfinite(variance)) or np.any(variance <= 0.0):
        return np.full(len(y), -1e10 / len(y))  # outside the model: very unlikely
    return garch_loglik(eps, variance, distribution=spec.distribution, nu=p.get("nu"))


def _starts(y: np.ndarray, spec: GarchSpec) -> list[np.ndarray]:
    """Return a grid of starting values, on unit-variance returns."""
    starts = []
    gammas = (0.0, 0.05, 0.1) if spec.model == "gjr" else (0.0,)
    for alpha, gamma, persistence in itertools.product((0.01, 0.05, 0.1, 0.2), gammas,
                                                       (0.5, 0.7, 0.9, 0.98)):  # fmt: skip
        beta = persistence - alpha - gamma / 2.0  # at least 0.5 - 0.2 - 0.05 = 0.25
        values = {"mu": float(y.mean()), "omega": 1.0 - persistence, "alpha": alpha,
                  "gamma": gamma, "beta": beta, "nu": 8.0}  # fmt: skip
        starts.append(np.array([values[name] for name in spec.names]))
    return starts


def _constraints(spec: GarchSpec) -> optimize.LinearConstraint:
    """Return persistence ``alpha + gamma/2 + beta <= 1`` and, for GJR, ``alpha + gamma >= 0``."""
    names = spec.names
    persistence = np.zeros(len(names))
    persistence[[names.index("alpha"), names.index("beta")]] = 1.0
    rows, lower, upper = [persistence], [-np.inf], [1.0]
    if "gamma" in names:
        persistence[names.index("gamma")] = 0.5
        positive = np.zeros(len(names))
        positive[[names.index("alpha"), names.index("gamma")]] = 1.0
        rows.append(positive)
        lower.append(0.0)
        upper.append(np.inf)
    return optimize.LinearConstraint(np.array(rows), lower, upper)


def _robust_covariance(
    theta: np.ndarray, y: np.ndarray, base: float, spec: GarchSpec
) -> np.ndarray:
    """Return the sandwich covariance of the scaled parameters (Bollerslev-Wooldridge)."""
    n = len(y)

    def total(t: np.ndarray) -> float:
        return float(_per_period(t, y, base, spec).sum())

    hessian = approx_hess(theta, total) / n
    scores = approx_fprime(theta, lambda t: _per_period(t, y, base, spec))
    inverse = np.linalg.inv(hessian)
    return np.asarray(inverse @ np.cov(scores.T) @ inverse / n, dtype=np.float64)


def fit_garch(returns: pd.Series, spec: GarchSpec) -> GarchFit:
    """Fit ``spec`` to ``returns`` by maximum likelihood, with robust standard errors."""
    values = returns_array(returns, name="returns", min_n=2)
    n = len(values)
    if n < MIN_OBSERVATIONS:
        raise ValidationError(
            f"{n} returns; a GARCH fit needs at least {MIN_OBSERVATIONS} (monthly histories are "
            "rarely long enough)"
        )
    scale = float(np.std(values))
    if np.ptp(values) == 0.0 or not scale > 0.0:
        raise UndefinedMetricError("returns have zero variance: no volatility to model")
    y = values / scale
    base = garch_backcast(_residual_base(y, spec))
    names = spec.names

    def objective(theta: np.ndarray) -> float:
        return -float(_per_period(theta, y, base, spec).sum())

    ranked = sorted(_starts(y, spec), key=objective)
    best: optimize.OptimizeResult | None = None
    failure = ""
    for start in ranked[:3]:
        result = optimize.minimize(
            objective,
            start,
            method="SLSQP",
            bounds=[_BOUNDS[name] for name in names],
            constraints=_constraints(spec),
            options={"ftol": 1e-10, "maxiter": 1000},
        )
        if not result.success or not math.isfinite(result.fun):
            failure = str(result.message)
            continue
        if best is None or result.fun < best.fun:
            best = result
    if best is None:
        raise UndefinedMetricError(f"the GARCH fit did not converge: {failure}")
    theta = np.asarray(best.x, dtype=np.float64)
    notes: list[str] = []
    at_bound = [name for name, value in zip(names, theta, strict=True)
                if name in ("alpha", "beta") and value < _AT_BOUND]  # fmt: skip
    try:
        cov = _robust_covariance(theta, y, base, spec)
        variances = np.diag(cov)
    except np.linalg.LinAlgError:
        variances = np.full(len(names), math.nan)
    factors = {"mu": scale, "omega": scale * scale}
    errors = {}
    for name, v in zip(names, variances, strict=True):
        ok = math.isfinite(v) and v > 0.0 and name not in at_bound
        errors[name] = math.sqrt(v) * factors.get(name, 1.0) if ok else math.nan
    for name in at_bound:
        notes.append(f"{name} is at its bound ({_unscaled(theta, names, scale)[name]:.3g}): "
                     "no standard error")  # fmt: skip
    if any(math.isnan(errors[name]) for name in names if name not in at_bound):
        notes.append("some standard errors could not be computed (the information matrix is "
                     "not positive definite)")  # fmt: skip
    return _build(returns, values, _unscaled(theta, names, scale), spec, errors, notes)


# ---------------------------------------------------------------------------- risk
def garch_var_es(fit: GarchFit, *, confidence: float) -> tuple[float, float]:
    """Return the parametric VaR and ES for the period after the last return."""
    return parametric_var_es(mean=fit.params.get("mu", 0.0), volatility=fit.next_volatility,
                             confidence=confidence, distribution=fit.spec.distribution,
                             nu=fit.params.get("nu"))  # fmt: skip


def garch_filtered_historical(fit: GarchFit, *, confidence: float) -> tuple[float, float]:
    """Return VaR and ES from the empirical tail of the standardised residuals, rescaled."""
    mu, sigma = fit.params.get("mu", 0.0), fit.next_volatility
    z = fit.standardised
    return (-mu + sigma * historical_var(z, confidence=confidence),
            -mu + sigma * historical_es(z, confidence=confidence))  # fmt: skip


def garch_evt(
    fit: GarchFit, *, confidence: float, threshold_quantile: float, min_exceedances: int
) -> Evt:
    """Return conditional EVT (McNeil and Frey 2000) on the GARCH standardised residuals."""
    return scaled_evt(fit.standardised, scale=fit.next_volatility,
                      location=fit.params.get("mu", 0.0), confidence=confidence,
                      threshold_quantile=threshold_quantile,
                      min_exceedances=min_exceedances)  # fmt: skip


def garch_diagnostics(fit: GarchFit, *, lags: int) -> pd.DataFrame:
    """Return Ljung-Box (levels, squares) and ARCH-LM on the residuals and on ``z``.

    The p-values on ``z`` do not correct for the estimated parameters: they are approximate.
    """
    if type(lags) is not int or lags < 1:
        raise ValidationError(f"lags must be a whole number >= 1, got {lags!r}")
    # Here, not at the top: slow to load, and only this function uses it (design note 22.13).
    from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch

    rows = []
    for series, x in (("returns", fit.residuals.to_numpy()),
                      ("standardised residuals", fit.standardised.to_numpy())):  # fmt: skip
        level = acorr_ljungbox(x, lags=[lags])
        square = acorr_ljungbox(x**2, lags=[lags])
        with warnings.catch_warnings():  # statsmodels 0.15 announces a NamedTuple result
            warnings.simplefilter("ignore", FutureWarning)
            lm, lm_p, _, _ = het_arch(x, nlags=lags)
        for test, statistic, pvalue in (
            ("Ljung-Box", level["lb_stat"].iloc[0], level["lb_pvalue"].iloc[0]),
            ("Ljung-Box on squares", square["lb_stat"].iloc[0], square["lb_pvalue"].iloc[0]),
            ("ARCH-LM", lm, lm_p),
        ):
            rows.append({"series": series, "test": test, "lags": lags,
                         "statistic": float(statistic), "pvalue": float(pvalue)})  # fmt: skip
    return pd.DataFrame(rows)


def garch_forecasts(
    returns: pd.Series,
    *,
    window: int,
    refit_every: int,
    spec: GarchSpec,
    model: Callable[[GarchFit], float],
) -> pd.Series:
    """Return one-step forecasts, each from the ``window`` returns before its date.

    ``model`` maps each date's fit to a number; :func:`rolling_garch_fits` gives the fits.
    """
    fits = rolling_garch_fits(returns, window=window, refit_every=refit_every, spec=spec)
    return pd.Series([float(model(fit)) for fit in fits], index=returns.index[window:], name="var")


def rolling_garch_fits(
    returns: pd.Series, *, window: int, refit_every: int, spec: GarchSpec
) -> Iterator[GarchFit]:
    """Yield, for each date after the first ``window``, the fit on the returns before it.

    The parameters are re-estimated on the first window and every ``refit_every`` forecasts;
    in between they are held and the volatility is filtered on the moving window.
    """
    if type(refit_every) is not int or refit_every < 1:
        raise ValidationError(f"refit_every must be a whole number >= 1, got {refit_every!r}")
    if type(window) is not int or window < 2:
        raise ValidationError(f"window must be an int >= 2, got {window!r}")
    returns_array(returns, name="returns", min_n=window + 1)
    params: Mapping[str, float] = {}
    for i in range(len(returns) - window):
        sample = returns.iloc[i : i + window]
        if i % refit_every == 0:
            fit = fit_garch(sample, spec)
            params = fit.params
        else:
            fit = garch_filter(sample, params, spec)
        yield fit
