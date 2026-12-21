"""Dynamic conditional correlations, DCC (Engle 2002; design note 16.2, step 16.2b).

Engle's two-step estimator:

1. each asset gets its own GARCH fit (:func:`qrlab.risk.garch.fit_garch`, one stated
   specification for all), and ``z_{i,t}`` are its standardised residuals;
2. with ``Q̄`` the sample correlation of the ``z`` (correlation targeting),

   ``Q_t = (1 - a - b) Q̄ + a z_{t-1} z_{t-1}' + b Q_{t-1}``, ``Q_1 = Q̄``,

   ``R_t = diag(Q_t)^{-1/2} Q_t diag(Q_t)^{-1/2}``,

   and ``a, b >= 0``, ``a + b < 1`` maximise the correlation part of the Gaussian likelihood,
   ``-1/2 sum_t (ln |R_t| + z_t' R_t^{-1} z_t - z_t' z_t)``.

The standard errors of ``a`` and ``b`` are the second step's robust ones: they ignore the first
step's estimation error and so understate the uncertainty, as the outputs say. The gain over
constant correlations (``a = b = 0``) is reported without a p-value: the usual chi-squared
reference does not hold on the boundary.

The recursion is linear element by element, so it runs as a linear filter, as the GARCH
variance does: three assets over 3000 days fit in well under a second.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import scipy
from scipy import optimize
from statsmodels.tools.numdiff import approx_fprime, approx_hess

from qrlab.core.errors import ValidationError
from qrlab.risk.garch import MIN_OBSERVATIONS, GarchFit, GarchSpec, fit_garch

__all__ = [
    "MIN_ASSETS",
    "DccFit",
    "correlation_from",
    "dcc_loglik",
    "dcc_recursion",
    "fit_dcc",
    "fit_dcc_residuals",
]

MIN_ASSETS = 2
"""Correlations need at least two assets."""

_NEAR_INTEGRATED = 0.999
_AT_BOUND = 1e-6
_EDGE = 1e-6  # a + b stays this far below 1


def dcc_recursion(z: np.ndarray, *, a: float, b: float, target: np.ndarray) -> np.ndarray:
    """Return ``Q_1 .. Q_{T+1}`` (``T + 1`` matrices): one per period and the next one.

    ``z`` holds the standardised residuals, one row per period. ``Q_1`` is the target; each
    later ``Q`` uses the previous period's residuals.
    """
    values = np.asarray(z, dtype=np.float64)
    n, k = values.shape
    outer = np.einsum("ti,tj->tij", values, values)  # z_t z_t'
    drive = (1.0 - a - b) * target[None, :, :] + a * outer  # what enters Q_{t+1}
    q = np.empty((n + 1, k, k))
    q[0] = target
    if n:
        start = (b * target).reshape(1, k, k)
        q[1:] = scipy.signal.lfilter([1.0], [1.0, -b], drive, axis=0, zi=start)[0]
    return q


def correlation_from(q: np.ndarray) -> np.ndarray:
    """Return ``R = diag(Q)^{-1/2} Q diag(Q)^{-1/2}`` for each matrix of a stack ``Q``."""
    d = np.sqrt(np.diagonal(q, axis1=-2, axis2=-1))
    return np.asarray(q / (d[..., :, None] * d[..., None, :]), dtype=np.float64)


def dcc_loglik(z: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Return each period's correlation log-likelihood, ``-1/2 (ln|R| + z'R^-1 z - z'z)``."""
    values = np.asarray(z, dtype=np.float64)
    sign, logdet = np.linalg.slogdet(r)
    solved = np.linalg.solve(r, values[..., None])[..., 0]
    quadratic = np.einsum("ti,ti->t", values, solved)
    plain = np.einsum("ti,ti->t", values, values)
    out = -0.5 * (logdet + quadratic - plain)
    return np.where(sign > 0, out, -1e10 / max(len(values), 1))  # not a correlation: unlikely


@dataclass(frozen=True)
class DccFit:
    """A DCC fit: its parameters, the correlations through time and the next period's."""

    assets: tuple[str, ...]
    a: float
    b: float
    std_errors: Mapping[str, float]  # second step only: they understate the uncertainty
    loglik: float  # the correlation part
    loglik_constant: float  # the same with a = b = 0
    target: np.ndarray  # Q-bar
    correlations: np.ndarray  # R_1 .. R_{T+1}
    index: pd.Index  # the dates of the T periods
    fits: Mapping[str, GarchFit] = field(default_factory=dict)  # the first step, per asset
    notes: tuple[str, ...] = ()

    @property
    def gain(self) -> float:
        """The log-likelihood gain over constant correlations (no p-value: see the module)."""
        return self.loglik - self.loglik_constant

    @property
    def persistence(self) -> float:
        """``a + b``: how slowly a shock to correlations fades."""
        return self.a + self.b

    @property
    def next_correlation(self) -> pd.DataFrame:
        """``R_{T+1}``, the correlation matrix for the period after the data."""
        return pd.DataFrame(self.correlations[-1], index=self.assets, columns=self.assets)

    def pair_correlations(self) -> pd.DataFrame:
        """Return each pair's correlation through time, one column ``"x / y"`` per pair."""
        columns = {}
        for i, j in itertools.combinations(range(len(self.assets)), 2):
            name = f"{self.assets[i]} / {self.assets[j]}"
            columns[name] = self.correlations[:-1, i, j]
        return pd.DataFrame(columns, index=self.index)

    def next_covariance(self) -> pd.DataFrame:
        """Return ``D R_{T+1} D``, with ``D`` each asset's next-period GARCH volatility."""
        if set(self.fits) != set(self.assets):
            raise ValidationError("the covariance needs each asset's GARCH fit (use fit_dcc)")
        sigma = np.array([self.fits[a].next_volatility for a in self.assets])
        values = np.outer(sigma, sigma) * self.correlations[-1]
        return pd.DataFrame(values, index=self.assets, columns=self.assets)

    def portfolio_volatility(self, weights: Mapping[str, float]) -> float:
        """Return the next period's portfolio volatility, ``sqrt(w' D R D w)``."""
        if set(weights) != set(self.assets):
            raise ValidationError(
                f"weights must name exactly the assets {list(self.assets)}, got {sorted(weights)}"
            )
        w = np.array([float(weights[a]) for a in self.assets])
        return float(math.sqrt(w @ self.next_covariance().to_numpy() @ w))


def _notes(a: float, b: float) -> list[str]:
    notes = []
    for name, value in (("a", a), ("b", b)):
        if value < _AT_BOUND:
            notes.append(f"{name} is at its bound ({value:.3g}): no standard error")
    if a + b > _NEAR_INTEGRATED:
        notes.append(
            f"a + b is {a + b:.4f}: correlations are close to integrated, their long-run level "
            "is barely pulled back"
        )
    return notes


def _total(theta: np.ndarray, z: np.ndarray, target: np.ndarray) -> np.ndarray:
    a, b = float(theta[0]), float(theta[1])
    if a < 0.0 or b < 0.0 or a + b >= 1.0:  # the optimiser may step outside: very unlikely
        return np.full(len(z), -1e10 / max(len(z), 1))
    q = dcc_recursion(z, a=a, b=b, target=target)
    return dcc_loglik(z, correlation_from(q[:-1]))


def fit_dcc_residuals(standardised: pd.DataFrame) -> DccFit:
    """Fit the DCC's second step to standardised residuals, one column per asset.

    Raises
    ------
    ValidationError
        Fewer than two assets or :data:`~qrlab.risk.garch.MIN_OBSERVATIONS` periods, a value
        that is not finite, or no convergence.
    """
    frame = pd.DataFrame(standardised)
    if frame.shape[1] < MIN_ASSETS:
        raise ValidationError("DCC needs at least two assets")
    if len(frame) < MIN_OBSERVATIONS:
        raise ValidationError(f"{len(frame)} periods; a DCC fit needs at least {MIN_OBSERVATIONS}")
    z = frame.to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(z)):
        raise ValidationError("standardised residuals must be finite")
    target = np.corrcoef(z, rowvar=False)

    def objective(theta: np.ndarray) -> float:
        return -float(_total(theta, z, target).sum())

    starts = [np.array([a, b]) for a, b in itertools.product((0.01, 0.03, 0.06),
                                                              (0.80, 0.90, 0.95))]  # fmt: skip
    ranked = sorted(starts, key=objective)
    constraint = optimize.LinearConstraint(np.array([[1.0, 1.0]]), -np.inf, 1.0 - _EDGE)
    best: optimize.OptimizeResult | None = None
    failure = ""
    for start in ranked[:3]:
        result = optimize.minimize(
            objective,
            start,
            method="SLSQP",
            bounds=[(0.0, 1.0 - _EDGE), (0.0, 1.0 - _EDGE)],
            constraints=constraint,
            options={"ftol": 1e-10, "maxiter": 1000},
        )
        if not result.success or not math.isfinite(result.fun):
            failure = str(result.message)
            continue
        if best is None or result.fun < best.fun:
            best = result
    if best is None:
        raise ValidationError(f"the DCC fit did not converge: {failure}")
    theta = np.asarray(best.x, dtype=np.float64)
    a, b = float(theta[0]), float(theta[1])
    notes = _notes(a, b)
    errors = {"a": math.nan, "b": math.nan}
    try:
        n = len(z)
        hessian = approx_hess(theta, lambda t: float(_total(t, z, target).sum())) / n
        scores = approx_fprime(theta, lambda t: _total(t, z, target))
        inverse = np.linalg.inv(hessian)
        cov = inverse @ np.cov(scores.T) @ inverse / n
        for k, name in enumerate(("a", "b")):
            value = float(cov[k, k])
            if math.isfinite(value) and value > 0 and theta[k] >= _AT_BOUND:
                errors[name] = math.sqrt(value)
    except np.linalg.LinAlgError:
        notes.append("the standard errors could not be computed (the information matrix is "
                     "not invertible)")  # fmt: skip
    r = correlation_from(dcc_recursion(z, a=a, b=b, target=target))
    constant = float(dcc_loglik(z, np.broadcast_to(target, (len(z), *target.shape))).sum())
    return DccFit(
        assets=tuple(str(c) for c in frame.columns),
        a=a,
        b=b,
        std_errors=errors,
        loglik=float(dcc_loglik(z, r[:-1]).sum()),
        loglik_constant=constant,
        target=target,
        correlations=r,
        index=frame.index,
        notes=tuple(notes),
    )


def fit_dcc(returns: pd.DataFrame, spec: GarchSpec) -> DccFit:
    """Fit GARCH to each asset with ``spec``, then the DCC to their standardised residuals.

    Raises
    ------
    ValidationError
        Fewer than two assets, or anything the GARCH or DCC fits refuse.
    """
    frame = pd.DataFrame(returns)
    if frame.shape[1] < MIN_ASSETS:
        raise ValidationError("DCC needs at least two assets")
    fits = {str(column): fit_garch(frame[column], spec) for column in frame.columns}
    standardised = pd.DataFrame({name: fit.standardised for name, fit in fits.items()})
    second = fit_dcc_residuals(standardised)
    return DccFit(
        assets=second.assets,
        a=second.a,
        b=second.b,
        std_errors=second.std_errors,
        loglik=second.loglik,
        loglik_constant=second.loglik_constant,
        target=second.target,
        correlations=second.correlations,
        index=second.index,
        fits=fits,
        notes=second.notes,
    )
