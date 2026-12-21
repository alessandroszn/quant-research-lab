"""Copulas: how assets fall together (design note 16.3, step 16.3a).

A copula separates how each asset moves on its own (its margin) from how the assets move
together. Here it is fitted to **pseudo-observations**: each asset's ranks divided by
``n + 1`` (ties get their average rank), whatever its margin is. This is the canonical
maximum-likelihood approach.

Three families:

- **Gaussian**, a correlation matrix ``P``, estimated by maximum likelihood (on the normal
  scores ``Phi^-1(u)``, with the unit diagonal imposed). It has no tail dependence at any
  ``rho < 1``.
- **Student-t**, ``P`` and degrees of freedom ``nu``. ``P`` comes from Kendall's tau,
  ``sin(pi tau / 2)`` (the standard robust choice), mended to the nearest positive definite
  correlation matrix if it is not one; then ``nu`` by maximum likelihood with ``P`` fixed. Its
  lower and upper tail dependence are both
  ``lambda = 2 t_{nu+1}(-sqrt((nu + 1)(1 - rho)/(1 + rho)))``.
- **Clayton**, one ``theta > 0`` for every pair, by maximum likelihood. It describes positive
  dependence only, with lower tail dependence ``2^{-1/theta}`` and none in the upper tail. A
  negative pair is refused, named.

Kendall's tau is ``(2/pi) arcsin rho`` for the two elliptical families and
``theta / (theta + 2)`` for Clayton.

**The joint crash** at a level ``q``: the chance that both assets of a pair are in their worst
``q``, ``P(U2 <= q | U1 <= q) = C(q, q) / q``. It is checkable against the data, where it is
counted; the limit ``lambda`` (``q -> 0``) is not. The Gaussian's uses Owen's T, the t's a
deterministic quadrature of its conditional distribution, Clayton's its closed form
``(2q^{-theta} - 1)^{-1/theta}``.

**Standard errors** come from the observed information. They treat the ranks as if they were
the true uniforms (Genest, Ghoudi and Rivest 1995), so they understate the uncertainty. In the
tests' simulations the estimates vary about 1.3 times as much as their standard errors say for
the Gaussian's ``rho`` and the t's ``nu``, and about twice as much for Clayton's ``theta``. The t's
matrix comes from Kendall's tau and has none. A correlation near 1 keeps a valid standard
error: the information is taken over an unconstrained factor of ``P`` and carried to ``P`` by
the delta method.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy
from scipy import integrate, optimize, special
from statsmodels.tools.numdiff import approx_fprime, approx_hess

from qrlab.core.errors import ValidationError

__all__ = [
    "FAMILIES",
    "FEW_FOR_NU",
    "MIN_OBSERVATIONS",
    "NU_BOUNDS",
    "THETA_BOUNDS",
    "CopulaFit",
    "JointCrashCount",
    "clayton_joint_crash",
    "clayton_logpdf",
    "clayton_tail_dependence",
    "clayton_tau",
    "copula_uniforms",
    "elliptical_tau",
    "empirical_joint_crash",
    "fit_copula",
    "gaussian_joint_crash",
    "gaussian_logpdf",
    "kendall_tau",
    "nearest_correlation",
    "pseudo_observations",
    "t_joint_crash",
    "t_logpdf",
    "t_tail_dependence",
]

FAMILIES = ("gaussian", "t", "clayton")
"""The copula families, in the order they are reported."""

MIN_OBSERVATIONS = 60
"""The fewest observations a copula is fitted to (five years of months)."""

FEW_FOR_NU = 250
"""Below this many observations, ``nu`` is hard to pin down, and a note says so."""

NU_BOUNDS = (2.01, 200.0)
"""The t copula's degrees of freedom are searched between these."""

THETA_BOUNDS = (1e-6, 100.0)
"""Clayton's ``theta`` is searched between these (``tau`` from about 0 to 0.98)."""

_NEARLY_GAUSSIAN = 100.0  # nu above this: effectively Gaussian
_MANY_TIES = 0.1  # more than this share of tied observations in an asset is noted
_EIGEN_FLOOR = 1e-6  # a mended matrix's smallest eigenvalue
_AT_BOUND = 1e-6  # relative distance from a bound that counts as on it
_GRID = 30  # points of the coarse search over nu and theta


# ------------------------------------------------------------------------------ ranks
def pseudo_observations(data: pd.DataFrame) -> pd.DataFrame:
    """Return each column's ranks divided by ``n + 1``; ties get their average rank.

    Raises
    ------
    ValidationError
        A value that is not finite.
    """
    frame = pd.DataFrame(data)
    values = frame.to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise ValidationError("the data must be finite to be ranked")
    ranks = scipy.stats.rankdata(values, method="average", axis=0) / (len(frame) + 1)
    return pd.DataFrame(ranks, index=frame.index, columns=frame.columns)


def kendall_tau(u: pd.DataFrame) -> pd.DataFrame:
    """Return Kendall's tau (tau-b, which allows for ties) of every pair of columns."""
    frame = pd.DataFrame(u)
    k = frame.shape[1]
    values = frame.to_numpy(dtype=np.float64)
    tau = np.eye(k)
    for i, j in itertools.combinations(range(k), 2):
        tau[i, j] = tau[j, i] = float(scipy.stats.kendalltau(values[:, i], values[:, j]).statistic)
    return pd.DataFrame(tau, index=frame.columns, columns=frame.columns)


def nearest_correlation(matrix: np.ndarray) -> np.ndarray:
    """Return the nearest positive definite correlation matrix (Higham 2002).

    Alternating projections, with Dykstra's correction, onto the matrices whose eigenvalues
    are at least a small floor and onto those with a unit diagonal. A matrix that is already a
    positive definite correlation matrix is returned as it is.
    """
    a = np.asarray(matrix, dtype=np.float64)
    if float(np.min(np.linalg.eigvalsh(a))) >= _EIGEN_FLOOR:
        return a.copy()
    y = a.copy()
    correction = np.zeros_like(a)
    for _ in range(1000):  # pragma: no branch - converges in a few dozen steps
        r = y - correction
        w, v = np.linalg.eigh(r)
        x = (v * np.maximum(w, _EIGEN_FLOOR)) @ v.T
        correction = x - r
        y = x.copy()
        np.fill_diagonal(y, 1.0)
        if np.linalg.norm(y - x) < 1e-12:
            break
    w, v = np.linalg.eigh((y + y.T) / 2)
    x = (v * np.maximum(w, _EIGEN_FLOOR)) @ v.T
    d = np.sqrt(np.diag(x))
    out = x / np.outer(d, d)
    return np.asarray((out + out.T) / 2, dtype=np.float64)


# ------------------------------------------------------------------------------ closed forms
def elliptical_tau(rho: float) -> float:
    """Return Kendall's tau of a Gaussian or t copula, ``(2/pi) arcsin rho``."""
    return 2.0 / math.pi * math.asin(rho)


def clayton_tau(theta: float) -> float:
    """Return Kendall's tau of a Clayton copula, ``theta / (theta + 2)``."""
    return theta / (theta + 2.0)


def t_tail_dependence(rho: float, nu: float) -> float:
    """Return the t copula's tail dependence, ``2 t_{nu+1}(-sqrt((nu + 1)(1 - rho)/(1 + rho)))``."""
    if rho >= 1.0:
        return 1.0
    argument = -math.sqrt((nu + 1.0) * (1.0 - rho) / (1.0 + rho))
    return float(2.0 * special.stdtr(nu + 1.0, argument))


def clayton_tail_dependence(theta: float) -> float:
    """Return the Clayton copula's lower tail dependence, ``2^{-1/theta}``."""
    return float(2.0 ** (-1.0 / theta))


def _check_q(q: float) -> None:
    if not 0.0 < q < 1.0:
        raise ValidationError(f"q must be strictly between 0 and 1, got {q}")


def gaussian_joint_crash(rho: float, q: float) -> float:
    """Return ``C(q, q) / q`` for a Gaussian copula with correlation ``rho``.

    ``Phi2(h, h; rho) = Phi(h) - 2 T(h, sqrt((1 - rho)/(1 + rho)))``, with ``h = Phi^-1(q)``
    and Owen's T.
    """
    _check_q(q)
    h = float(special.ndtri(q))
    a = math.sqrt((1.0 - rho) / (1.0 + rho))
    return float((special.ndtr(h) - 2.0 * special.owens_t(h, a)) / q)


def t_joint_crash(rho: float, nu: float, q: float) -> float:
    """Return ``C(q, q) / q`` for a t copula with correlation ``rho`` and ``nu`` degrees of freedom.

    ``C(q, q) = int_0^q P(U2 <= q | U1 = u) du``. Given ``X1 = s``, the second of a bivariate t is
    a ``t_{nu+1}`` with location ``rho s`` and scale ``sqrt((nu + s^2)(1 - rho^2)/(nu + 1))``. The
    integrand is bounded, and the quadrature is deterministic.
    """
    _check_q(q)
    x = float(special.stdtrit(nu, q))

    def conditional(u: float) -> float:
        s = float(special.stdtrit(nu, u))
        scale = math.sqrt((nu + s * s) * (1.0 - rho * rho) / (nu + 1.0))
        return float(special.stdtr(nu + 1.0, (x - rho * s) / scale))

    value, _ = integrate.quad(conditional, 0.0, q, epsabs=1e-14, epsrel=1e-11, limit=200)
    return float(value / q)


def clayton_joint_crash(theta: float, q: float) -> float:
    """Return ``C(q, q) / q`` for a Clayton copula, ``(2q^{-theta} - 1)^{-1/theta} / q``."""
    _check_q(q)
    return float((2.0 * q ** (-theta) - 1.0) ** (-1.0 / theta) / q)


@dataclass(frozen=True)
class JointCrashCount:
    """The joint crash counted in the data, with the events behind it."""

    probability: float  # events / below; NaN when nothing is below q
    events: int  # observations with both below q
    below: int  # observations with the first below q


def empirical_joint_crash(first: np.ndarray, second: np.ndarray, q: float) -> JointCrashCount:
    """Count ``P(U2 <= q | U1 <= q)`` in two series of pseudo-observations."""
    _check_q(q)
    a = np.asarray(first, dtype=np.float64) <= q
    b = np.asarray(second, dtype=np.float64) <= q
    below = int(a.sum())
    events = int((a & b).sum())
    probability = events / below if below else math.nan
    return JointCrashCount(probability=probability, events=events, below=below)


# ------------------------------------------------------------------------------ densities
def _quadratic(x: np.ndarray, corr: np.ndarray) -> tuple[float, np.ndarray]:
    """Return ``ln |P|`` and each row's ``x' P^-1 x``."""
    sign, logdet = np.linalg.slogdet(corr)
    if sign <= 0:
        return math.nan, np.full(len(x), math.nan)
    solved = np.linalg.solve(corr, x.T).T
    return float(logdet), np.einsum("ti,ti->t", x, solved)


def gaussian_logpdf(u: np.ndarray, corr: np.ndarray) -> np.ndarray:
    """Return the Gaussian copula's log density at each row of ``u``.

    ``-1/2 ln |P| - 1/2 z'(P^-1 - I) z``, with ``z = Phi^-1(u)``.
    """
    z = np.asarray(special.ndtri(np.asarray(u, dtype=np.float64)), dtype=np.float64)
    logdet, quadratic = _quadratic(z, np.asarray(corr, dtype=np.float64))
    return np.asarray(-0.5 * logdet - 0.5 * (quadratic - np.einsum("ti,ti->t", z, z)))


def t_logpdf(u: np.ndarray, corr: np.ndarray, nu: float) -> np.ndarray:
    """Return the t copula's log density at each row of ``u``.

    The multivariate ``t_nu(P)`` log density at ``x = t_nu^-1(u)``, less its margins'.
    """
    x: np.ndarray = np.asarray(special.stdtrit(nu, np.asarray(u, dtype=np.float64)))
    d = x.shape[1]
    logdet, quadratic = _quadratic(x, np.asarray(corr, dtype=np.float64))
    joint = (
        special.gammaln((nu + d) / 2.0)
        - special.gammaln(nu / 2.0)
        - d / 2.0 * math.log(nu * math.pi)
        - 0.5 * logdet
        - (nu + d) / 2.0 * np.log1p(quadratic / nu)
    )
    margins = (
        special.gammaln((nu + 1.0) / 2.0)
        - special.gammaln(nu / 2.0)
        - 0.5 * math.log(nu * math.pi)
        - (nu + 1.0) / 2.0 * np.log1p(x * x / nu)
    )
    return np.asarray(joint - margins.sum(axis=1))


def clayton_logpdf(u: np.ndarray, theta: float) -> np.ndarray:
    """Return the Clayton copula's log density at each row of ``u`` (any dimension ``d``).

    ``sum_{k<d} ln(1 + k theta) - (theta + 1) sum ln u_i
    - (d + 1/theta) ln(sum u_i^{-theta} - d + 1)``. With ``a_i = -theta ln u_i >= 0`` and
    ``m = max a_i``, the last logarithm is ``log1p(sum expm1(a_i))`` while ``m < 1`` (exact
    as ``theta -> 0``), and otherwise ``m + ln(sum e^{a_i - m} - (d - 1) e^{-m})`` (no
    overflow at large ``theta``).
    """
    values = np.asarray(u, dtype=np.float64)
    d = values.shape[1]
    logs = np.log(values)
    a = -theta * logs
    m = a.max(axis=1)
    small = np.log1p(np.expm1(np.minimum(a, 1.0)).sum(axis=1))
    large = m + np.log(np.exp(a - m[:, None]).sum(axis=1) - (d - 1) * np.exp(-m))
    inner = np.where(m < 1.0, small, large)
    constant = sum(math.log1p(k * theta) for k in range(d))
    return np.asarray(constant - (theta + 1.0) * logs.sum(axis=1) - (d + 1.0 / theta) * inner)


# ------------------------------------------------------------------------------ the fit
@dataclass(frozen=True)
class CopulaFit:
    """A copula fitted to pseudo-observations, with what it says about each pair."""

    family: str
    assets: tuple[str, ...]
    correlation: np.ndarray | None  # P, for the Gaussian and the t
    nu: float | None  # the t's degrees of freedom
    theta: float | None  # Clayton's parameter
    std_errors: Mapping[str, float]  # observed information: they understate the uncertainty
    loglik: float
    parameters: int
    n: int
    notes: tuple[str, ...] = ()

    @property
    def aic(self) -> float:
        """``2k - 2 ln L``, on the same pseudo-observations for every family."""
        return 2.0 * self.parameters - 2.0 * self.loglik

    def _pair(self, first: str, second: str) -> tuple[int, int]:
        for name in (first, second):
            if name not in self.assets:
                raise ValidationError(f"unknown asset {name!r}; the fit has {list(self.assets)}")
        return self.assets.index(first), self.assets.index(second)

    def rho(self, first: str, second: str) -> float:
        """Return the pair's entry of ``P`` (Gaussian and t only)."""
        i, j = self._pair(first, second)
        if self.correlation is None:
            raise ValidationError(f"the {self.family} copula has no correlation matrix")
        return float(self.correlation[i, j])

    def tau(self, first: str, second: str) -> float:
        """Return the pair's Kendall's tau implied by the fit."""
        if self.theta is not None:
            self._pair(first, second)
            return clayton_tau(self.theta)
        return elliptical_tau(self.rho(first, second))

    def tail_dependence(self, first: str, second: str) -> float:
        """Return the pair's (lower) tail dependence ``lambda`` implied by the fit."""
        if self.theta is not None:
            self._pair(first, second)
            return clayton_tail_dependence(self.theta)
        rho = self.rho(first, second)
        if self.nu is None:
            return 1.0 if rho >= 1.0 else 0.0
        return t_tail_dependence(rho, self.nu)

    def joint_crash(self, first: str, second: str, q: float) -> float:
        """Return ``P(U2 <= q | U1 <= q)`` for the pair, implied by the fit."""
        if self.theta is not None:
            self._pair(first, second)
            return clayton_joint_crash(self.theta, q)
        rho = self.rho(first, second)
        if self.nu is None:
            return gaussian_joint_crash(rho, q)
        return t_joint_crash(rho, self.nu, q)


def copula_uniforms(
    fit: CopulaFit, *, shape: tuple[int, int], rng: np.random.Generator
) -> np.ndarray:
    """Draw uniforms from a fitted copula, of shape ``shape + (assets,)``.

    - Gaussian: ``Phi(L z)``, with ``L`` the Cholesky factor of ``P``;
    - t: ``t_nu(L z / sqrt(W / nu))``, one ``W ~ chi2(nu)`` shared by the assets of a draw;
    - Clayton (Marshall and Olkin): ``(1 + E_i / V)^(-1/theta)``, ``V ~ Gamma(1/theta)`` shared,
      ``E_i ~ Exp(1)``.

    Raises
    ------
    ValidationError
        A ``shape`` that is not two positive whole numbers.
    """
    if any(type(n) is not int or n < 1 for n in shape):
        raise ValidationError(f"shape must be two positive whole numbers, got {shape}")
    d = len(fit.assets)
    if fit.theta is not None:
        v = rng.gamma(1.0 / fit.theta, 1.0, size=(*shape, 1))
        e = rng.exponential(1.0, size=(*shape, d))
        return np.asarray((1.0 + e / v) ** (-1.0 / fit.theta), dtype=np.float64)
    assert fit.correlation is not None  # Gaussian and t
    z = rng.standard_normal((*shape, d)) @ np.linalg.cholesky(fit.correlation).T
    if fit.nu is None:
        return np.asarray(special.ndtr(z), dtype=np.float64)
    w = np.sqrt(rng.chisquare(fit.nu, size=(*shape, 1)) / fit.nu)
    return np.asarray(special.stdtr(fit.nu, z / w), dtype=np.float64)


def _pairs(assets: tuple[str, ...]) -> list[tuple[int, int, str]]:
    return [
        (i, j, f"{assets[i]} / {assets[j]}")
        for i, j in itertools.combinations(range(len(assets)), 2)
    ]


def _from_cholesky(free: np.ndarray, k: int) -> np.ndarray:
    """Return a correlation matrix from a lower-triangular factor with unit diagonal, rows rescaled.

    Every positive definite correlation matrix has exactly one such ``free`` vector, so the
    optimisation over it is unconstrained.
    """
    factor = np.eye(k)
    factor[np.tril_indices(k, -1)] = free
    factor = factor / np.linalg.norm(factor, axis=1)[:, None]
    p = factor @ factor.T
    np.fill_diagonal(p, 1.0)
    return np.asarray(p)


def _standard_error(loglik: Callable[[float], float], value: float) -> float:
    information = -float(approx_hess(np.array([value]), lambda x: loglik(float(x[0])))[0, 0])
    return (
        math.sqrt(1.0 / information) if information > 0 and math.isfinite(information) else math.nan
    )


def _at_bound(value: float, bounds: tuple[float, float]) -> bool:
    low, high = bounds
    return value <= low * (1.0 + _AT_BOUND) or value >= high * (1.0 - _AT_BOUND)


def _bounded_search(objective: Callable[[float], float], bounds: tuple[float, float]) -> float:
    """Minimise over ``[low, high]``: a coarse grid in logs, then Brent around its best point."""
    grid = np.geomspace(bounds[0], bounds[1], _GRID)
    values = [objective(float(x)) for x in grid]
    best = int(np.argmin(values))
    low = math.log(grid[max(best - 1, 0)])
    high = math.log(grid[min(best + 1, _GRID - 1)])
    result = optimize.minimize_scalar(
        lambda y: objective(math.exp(y)),
        bounds=(low, high),
        method="bounded",
        options={"xatol": 1e-10},
    )
    found = math.exp(float(result.x))
    candidates = [(objective(found), found), (values[best], float(grid[best]))]
    return min(candidates)[1]


def _fit_gaussian(values: np.ndarray, assets: tuple[str, ...]) -> CopulaFit:
    n, k = values.shape
    z = special.ndtri(values)
    plain = float(np.einsum("ti,ti->", z, z))

    def total(free: np.ndarray) -> float:
        logdet, quadratic = _quadratic(z, _from_cholesky(free, k))
        if not math.isfinite(logdet):  # pragma: no cover - the factor keeps P positive definite
            return -1e10
        return float(-0.5 * n * logdet - 0.5 * (quadratic.sum() - plain))

    scores = z.T @ z / n
    d = np.sqrt(np.diag(scores))
    start = np.linalg.cholesky(nearest_correlation(scores / np.outer(d, d)))
    free0 = (start / np.diag(start)[:, None])[np.tril_indices(k, -1)]

    def objective(free: np.ndarray) -> float:
        return -total(free) / float(n)

    def gradient(free: np.ndarray) -> np.ndarray:  # central differences
        out = np.empty_like(free)
        for i in range(len(free)):
            step = np.zeros_like(free)
            step[i] = 1e-6 * max(1.0, abs(float(free[i])))
            out[i] = (objective(free + step) - objective(free - step)) / (2.0 * step[i])
        return out

    result = optimize.minimize(
        objective, free0, method="BFGS", jac=gradient, options={"gtol": 1e-10}
    )
    free = np.asarray(result.x, dtype=np.float64)
    p = _from_cholesky(free, k)
    upper = np.triu_indices(k, 1)
    notes: list[str] = []
    errors: dict[str, float] = {}
    try:
        # The information is taken over the unconstrained factor, which never leaves the
        # positive definite matrices, and carried to the correlations by the delta method
        # (exact at the optimum, where the gradient is zero).
        information = -approx_hess(free, total)
        jacobian = np.atleast_2d(approx_fprime(free, lambda f: _from_cholesky(f, k)[upper]))
        diagonal = np.diag(jacobian @ np.linalg.inv(information) @ jacobian.T)
    except np.linalg.LinAlgError:
        diagonal = np.full(len(free), math.nan)
        notes.append("the standard errors could not be computed (the information matrix is "
                     "not invertible)")  # fmt: skip
    for (_, _, name), value in zip(_pairs(assets), diagonal, strict=True):
        errors[name] = math.sqrt(value) if value > 0 and math.isfinite(value) else math.nan
    return CopulaFit(
        family="gaussian",
        assets=assets,
        correlation=p,
        nu=None,
        theta=None,
        std_errors=errors,
        loglik=float(gaussian_logpdf(values, p).sum()),
        parameters=k * (k - 1) // 2,
        n=n,
        notes=tuple(notes),
    )


def _best_nu(values: np.ndarray, corr: np.ndarray) -> float:
    return _bounded_search(lambda nu: -float(t_logpdf(values, corr, nu).sum()), NU_BOUNDS)


def _fit_t(frame: pd.DataFrame, values: np.ndarray, assets: tuple[str, ...]) -> CopulaFit:
    n, k = values.shape
    notes: list[str] = []
    tau = kendall_tau(frame).to_numpy(dtype=np.float64)
    p = np.sin(math.pi * tau / 2.0)
    np.fill_diagonal(p, 1.0)
    if float(np.min(np.linalg.eigvalsh(p))) < _EIGEN_FLOOR:
        p = nearest_correlation(p)
        notes.append("the matrix from Kendall's tau was not positive definite: it was mended to "
                     "the nearest positive definite correlation matrix")  # fmt: skip
    nu = float(_best_nu(values, p))
    if n < FEW_FOR_NU:
        notes.append(f"nu is hard to pin down below about {FEW_FOR_NU} observations (here {n})")
    if _at_bound(nu, NU_BOUNDS):
        error = math.nan
        notes.append(f"nu is at its bound ({nu:g}): no standard error")
    else:
        error = _standard_error(lambda v: float(t_logpdf(values, p, v).sum()), nu)
    if nu > _NEARLY_GAUSSIAN:
        notes.append(f"nu is {nu:.0f}: the t copula is then effectively Gaussian")
    return CopulaFit(
        family="t",
        assets=assets,
        correlation=p,
        nu=nu,
        theta=None,
        std_errors={"nu": error},
        loglik=float(t_logpdf(values, p, nu).sum()),
        parameters=k * (k - 1) // 2 + 1,
        n=n,
        notes=tuple(notes),
    )


def _fit_clayton(frame: pd.DataFrame, values: np.ndarray, assets: tuple[str, ...]) -> CopulaFit:
    n = len(values)
    tau = kendall_tau(frame).to_numpy(dtype=np.float64)
    for i, j, name in _pairs(assets):
        if tau[i, j] < 0:
            raise ValidationError(
                f"the Clayton copula describes positive dependence only, and {name} has a "
                f"negative Kendall's tau ({tau[i, j]:.3f}): it is not fitted"
            )
    theta = _bounded_search(lambda t: -float(clayton_logpdf(values, t).sum()), THETA_BOUNDS)
    notes: list[str] = []
    if _at_bound(theta, THETA_BOUNDS):
        error = math.nan
        notes.append(f"theta is at its bound ({theta:g}): no standard error")
    else:
        error = _standard_error(lambda t: float(clayton_logpdf(values, t).sum()), theta)
    return CopulaFit(
        family="clayton",
        assets=assets,
        correlation=None,
        nu=None,
        theta=theta,
        std_errors={"theta": error},
        loglik=float(clayton_logpdf(values, theta).sum()),
        parameters=1,
        n=n,
        notes=tuple(notes),
    )


def _tie_notes(frame: pd.DataFrame) -> list[str]:
    notes = []
    for column in frame.columns:
        share = float(frame[column].duplicated(keep=False).mean())
        if share > _MANY_TIES:
            notes.append(f"{column}: {share:.0%} of its observations are ties, which flatten "
                         "its ranks")  # fmt: skip
    return notes


def fit_copula(u: pd.DataFrame, family: str) -> CopulaFit:
    """Fit a copula of ``family`` to pseudo-observations, one column per asset.

    Parameters
    ----------
    u
        Pseudo-observations, strictly between 0 and 1 (see :func:`pseudo_observations`).
    family
        One of :data:`FAMILIES`.

    Raises
    ------
    ValidationError
        An unknown family, fewer than two assets or :data:`MIN_OBSERVATIONS` observations, a
        value outside (0, 1), or, for Clayton, a pair with a negative Kendall's tau.
    """
    if family not in FAMILIES:
        raise ValidationError(f"unknown copula family {family!r}; expected one of {FAMILIES}")
    frame = pd.DataFrame(u)
    if frame.shape[1] < 2:
        raise ValidationError("a copula needs at least two assets")
    if len(frame) < MIN_OBSERVATIONS:
        raise ValidationError(
            f"{len(frame)} observations; a copula fit needs at least {MIN_OBSERVATIONS}"
        )
    values = frame.to_numpy(dtype=np.float64)
    if not np.all((values > 0.0) & (values < 1.0)):
        raise ValidationError(
            "pseudo-observations must be strictly between 0 and 1 (see pseudo_observations)"
        )
    assets = tuple(str(c) for c in frame.columns)
    for i, name in enumerate(assets):
        if np.all(values[:, i] == values[0, i]):
            raise ValidationError(
                f"{name} does not move: all its ranks are tied, so there is no dependence to fit"
            )
    for i, j, name in _pairs(assets):
        if np.array_equal(values[:, i], values[:, j]):
            raise ValidationError(
                f"{name} have the same ranks: a copula between them says nothing; keep one"
            )
    if family == "gaussian":
        fit = _fit_gaussian(values, assets)
    elif family == "t":
        fit = _fit_t(frame, values, assets)
    else:
        fit = _fit_clayton(frame, values, assets)
    ties = _tie_notes(frame)
    if not ties:
        return fit
    return CopulaFit(
        family=fit.family,
        assets=fit.assets,
        correlation=fit.correlation,
        nu=fit.nu,
        theta=fit.theta,
        std_errors=fit.std_errors,
        loglik=fit.loglik,
        parameters=fit.parameters,
        n=fit.n,
        notes=(*fit.notes, *ties),
    )
