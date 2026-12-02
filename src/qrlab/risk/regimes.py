"""Regimes: a Markov-switching model of returns (design note 16.4, step 16.4a).

For ``d`` series and ``K`` regimes (2 or 3, stated by the caller):

- in regime ``k`` the period's values (log returns) are normal with mean ``mu_k`` and
  covariance ``Sigma_k``;
- the regime follows a Markov chain with transition matrix ``P`` (``p_ij``: from ``i`` to
  ``j``), started from its stationary distribution, as statsmodels does.

**The fit** is maximum likelihood:

1. EM (Baum-Welch) from several starts at once: two deterministic ones (the periods split by
   the quantiles of a rolling volatility and of the size of the returns) and the stated number
   of seeded random ones. The filter and the smoother run over all starts in one batched pass.
2. The best start is then polished on the exact likelihood (the stationary start included,
   which EM treats as fixed), by BFGS over an unconstrained parametrisation: the transition
   rows as logits against their diagonal, the means, and each ``Sigma_k`` as ``F + L L'`` with
   ``F`` the floor.

**Units.** The fit runs on the series standardised (each centred and divided by its standard
deviation), where every parameter is of order one and the numerical derivatives are accurate;
the model is unchanged by this, and every result is given back in the original units.

**The floor.** The likelihood is unbounded if one regime's covariance shrinks onto a few
periods, so every ``Sigma_k`` of the standardised series keeps its eigenvalues above 1 % of the
smallest eigenvalue of their sample correlation matrix; a note says when it binds.

**The labels.** Regimes are ordered by the variance of the equal-weight mix of the series,
calmest first, so "regime 1" means the same in every run.

**Standard errors** come from the observed information: a Hessian of the log-likelihood by
central differences, all points evaluated in one batched pass of the filter, carried to the
reported quantities by the delta method. No p-value is given for ``K`` regimes against one:
the extra regimes' parameters are not identified under the null (Hansen 1992), so the usual
chi-squared does not hold. The AIC and BIC are given instead.

**Simulation** (16.4b). :func:`simulate_states` draws regime paths from a chain;
:func:`draw_regime_returns` adds each period's normal draw from the current regime.

**The probabilities.** The filtered probability of a regime uses the periods up to each one;
the smoothed probability uses the whole sample. Both use the parameters estimated on the
whole sample: in sample.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import optimize

from qrlab.core.errors import ValidationError

__all__ = [
    "FLOOR_SHARE",
    "MAX_ITERATIONS",
    "MIN_PER_PARAMETER",
    "REGIMES",
    "TOLERANCE",
    "Filtered",
    "RegimeFit",
    "draw_regime_returns",
    "expected_durations",
    "fit_regimes",
    "hamilton_filter",
    "kim_smoother",
    "parameter_count",
    "simulate_states",
    "stationary_distribution",
]

REGIMES = (2, 3)
"""The numbers of regimes a fit accepts."""

MIN_PER_PARAMETER = 10
"""A fit needs at least this many periods per parameter (a stated rule of thumb)."""

MAX_ITERATIONS = 1000
TOLERANCE = 1e-8
"""EM stops when the log-likelihood changes by less than this, relative to itself."""

FLOOR_SHARE = 0.01
"""Each regime's standardised covariance keeps its eigenvalues above this share of the sample
correlation matrix's smallest."""

_DETERMINISTIC = 2  # the starts that need no random numbers
_REACHED = 1e-3  # a start within this of the best log-likelihood reached it
_FEW_VISITS = 10.0
_CHUNK = 128  # parameter sets per batched pass of the Hessian
_EDGE = 1e-8  # transition probabilities are kept at least this far from 0
_TINY = 1e-300
_LOG_2PI = math.log(2.0 * math.pi)


# ------------------------------------------------------------------------------ the chain
def parameter_count(regimes: int, series: int) -> int:
    """Return ``K d + K d(d+1)/2 + K(K-1)``: the means, covariances and transitions."""
    k, d = regimes, series
    return k * d + k * d * (d + 1) // 2 + k * (k - 1)


def _stationary(transition: np.ndarray) -> np.ndarray:
    """Return the stationary distribution of each chain of a stack ``(..., K, K)``."""
    p = np.asarray(transition, dtype=np.float64)
    k = p.shape[-1]
    a = np.swapaxes(p, -1, -2) - np.eye(k)
    a[..., -1, :] = 1.0
    b = np.zeros((*p.shape[:-2], k, 1))
    b[..., -1, 0] = 1.0
    return np.asarray(np.linalg.solve(a, b)[..., 0], dtype=np.float64)


def stationary_distribution(transition: np.ndarray) -> np.ndarray:
    """Return the chain's long-run shares ``pi``, with ``pi P = pi`` and ``sum pi = 1``."""
    return _stationary(transition)


def expected_durations(transition: np.ndarray) -> np.ndarray:
    """Return each regime's expected duration, ``1 / (1 - p_kk)``, in periods."""
    diagonal = np.diag(np.asarray(transition, dtype=np.float64))
    return np.asarray(1.0 / (1.0 - diagonal), dtype=np.float64)


# ------------------------------------------------------------------------------ filter
@dataclass(frozen=True)
class Filtered:
    """The Hamilton filter's output.

    ``predicted[t]`` is each regime's probability for period ``t`` given the periods before
    it (``predicted[0]`` is the stationary start); ``filtered[t]`` adds period ``t``;
    ``next`` is the forecast for the period after the data.
    """

    loglik: float
    filtered: np.ndarray
    predicted: np.ndarray
    next: np.ndarray


def _log_densities(x: np.ndarray, means: np.ndarray, covs: np.ndarray) -> np.ndarray:
    """Return ``log N(x_t; mu_k, Sigma_k)`` for stacks of parameters: ``(S, T, K)``."""
    d = x.shape[1]
    factor = np.linalg.cholesky(covs)  # (S, K, d, d)
    diff = x[None, None, :, :] - means[:, :, None, :]  # (S, K, T, d)
    z = np.linalg.solve(factor, np.swapaxes(diff, -1, -2))  # (S, K, d, T)
    quadratic = np.einsum("skdt,skdt->skt", z, z)
    logdet = 2.0 * np.log(np.diagonal(factor, axis1=-2, axis2=-1)).sum(axis=-1)  # (S, K)
    out = -0.5 * (quadratic + logdet[..., None] + d * _LOG_2PI)
    return np.asarray(np.swapaxes(out, 1, 2), dtype=np.float64)


def _filter(
    logf: np.ndarray, transition: np.ndarray, start: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run the filter over a stack of parameter sets: log-likelihoods, filtered, predicted."""
    s, t_len, _ = logf.shape
    shift = logf.max(axis=2)
    f = np.exp(logf - shift[..., None])
    filtered = np.empty_like(f)
    predicted = np.empty_like(f)
    scale = np.empty((s, t_len))
    prior = start
    for t in range(t_len):
        predicted[:, t] = prior
        w = prior * f[:, t]
        c = np.maximum(w.sum(axis=1), _TINY)  # every regime ruled out: a vanishing likelihood
        scale[:, t] = c
        filtered[:, t] = w / c[:, None]
        prior = np.matmul(filtered[:, t, None, :], transition)[:, 0]
    with np.errstate(divide="ignore"):
        loglik = shift.sum(axis=1) + np.log(scale).sum(axis=1)
    return loglik, filtered, predicted, prior


def _smooth(
    filtered: np.ndarray, predicted: np.ndarray, transition: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Run the Kim smoother: smoothed probabilities and the expected transition counts."""
    t_len = filtered.shape[1]
    smoothed = np.empty_like(filtered)
    ratio = np.empty_like(filtered)
    # Where a regime had no chance its smoothed probability is 0 too: dividing by 1 there keeps
    # the ratio at 0 instead of 0 / 0.
    safe = np.where(predicted > 0, predicted, 1.0)
    smoothed[:, -1] = filtered[:, -1]
    ratio[:, -1] = smoothed[:, -1] / safe[:, -1]
    for t in range(t_len - 2, -1, -1):
        step = np.matmul(transition, ratio[:, t + 1, :, None])[..., 0]
        smoothed[:, t] = filtered[:, t] * step
        ratio[:, t] = smoothed[:, t] / safe[:, t]
    counts = transition * np.einsum("sti,stj->sij", filtered[:, :-1], ratio[:, 1:])
    return smoothed, counts


def hamilton_filter(
    x: np.ndarray, transition: np.ndarray, means: np.ndarray, covariances: np.ndarray
) -> Filtered:
    """Filter ``x`` (periods by series) through the regimes, from the stationary start."""
    values = np.asarray(x, dtype=np.float64)
    p = np.asarray(transition, dtype=np.float64)[None]
    logf = _log_densities(values, np.asarray(means)[None], np.asarray(covariances)[None])
    loglik, filtered, predicted, after = _filter(logf, p, _stationary(p))
    return Filtered(float(loglik[0]), filtered[0], predicted[0], after[0])


def kim_smoother(result: Filtered, transition: np.ndarray) -> np.ndarray:
    """Return each regime's smoothed probability, given the whole sample."""
    p = np.asarray(transition, dtype=np.float64)[None]
    smoothed, _ = _smooth(result.filtered[None], result.predicted[None], p)
    return np.asarray(smoothed[0], dtype=np.float64)


# ------------------------------------------------------------------------------ parameters
def _pack(transition: np.ndarray, means: np.ndarray, covs: np.ndarray, floor: float) -> np.ndarray:
    """Return the unconstrained vector of one parameter set (see the module note)."""
    k, d = means.shape
    parts = []
    bounded = np.clip(transition, _EDGE, 1.0)  # a chain on its boundary has no finite logit
    for i in range(k):
        others = [j for j in range(k) if j != i]
        parts.append(np.log(bounded[i, others]) - math.log(bounded[i, i]))
    parts.append(means.ravel())
    rows, cols = np.tril_indices(d)
    for j in range(k):
        rest = covs[j] - floor * np.eye(d)
        jitter = 1e-12 * max(float(np.trace(covs[j])), 1e-300)
        factor = np.linalg.cholesky(rest + jitter * np.eye(d))
        parts.append(factor[rows, cols])
    return np.concatenate(parts)


def _unpack(
    theta: np.ndarray, k: int, d: int, floor: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the transition matrices, means and covariances of a stack of vectors."""
    s = theta.shape[0]
    position = 0
    logits = np.zeros((s, k, k))
    for i in range(k):
        others = [j for j in range(k) if j != i]
        logits[:, i, others] = theta[:, position : position + k - 1]
        position += k - 1
    logits -= logits.max(axis=2, keepdims=True)
    weights = np.exp(logits)
    transition = weights / weights.sum(axis=2, keepdims=True)
    means = theta[:, position : position + k * d].reshape(s, k, d)
    position += k * d
    rows, cols = np.tril_indices(d)
    size = len(rows)
    factor = np.zeros((s, k, d, d))
    for j in range(k):
        factor[:, j, rows, cols] = theta[:, position : position + size]
        position += size
    covs = np.matmul(factor, np.swapaxes(factor, -1, -2)) + floor * np.eye(d)
    return transition, means, covs


def _batch_loglik(x: np.ndarray, thetas: np.ndarray, k: int, d: int, floor: float) -> np.ndarray:
    """Return the exact log-likelihood of every parameter vector of ``thetas``."""
    transition, means, covs = _unpack(thetas, k, d, floor)
    loglik, *_ = _filter(_log_densities(x, means, covs), transition, _stationary(transition))
    return loglik


def _hessian(x: np.ndarray, theta: np.ndarray, k: int, d: int, floor: float) -> np.ndarray:
    """Return the log-likelihood's Hessian by central differences, in batched passes."""
    p = len(theta)
    h = np.finfo(float).eps ** 0.25 * np.maximum(1.0, np.abs(theta))
    pairs = [(i, j) for i in range(p) for j in range(i, p)]
    points = []
    for i, j in pairs:
        for si, sj in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            point = theta.copy()
            point[i] += si * h[i]
            point[j] += sj * h[j]
            points.append(point)
    stacked = np.array(points)
    values = np.concatenate(
        [_batch_loglik(x, stacked[i : i + _CHUNK], k, d, floor)
         for i in range(0, len(stacked), _CHUNK)]
    )  # fmt: skip
    hessian = np.empty((p, p))
    for n, (i, j) in enumerate(pairs):
        a, b, c, e = values[4 * n : 4 * n + 4]
        hessian[i, j] = hessian[j, i] = (a - b - c + e) / (4.0 * h[i] * h[j])
    return hessian


# ------------------------------------------------------------------------------ the fit
@dataclass(frozen=True)
class RegimeFit:
    """A regime-switching fit: its parameters, probabilities, errors and comparison."""

    series: tuple[str, ...]
    transition: np.ndarray  # (K, K), rows "from"
    means: np.ndarray  # (K, d), per period
    covariances: np.ndarray  # (K, d, d), per period
    loglik: float
    loglik_one: float  # one regime: the sample mean and covariance
    n: int
    starts: int
    reached: int  # starts within 0.001 of the best log-likelihood
    floor: float  # in standardised units (each series centred and divided by its deviation)
    centre: np.ndarray  # each series' mean, removed before the fit
    scale: np.ndarray  # each series' standard deviation, divided out before the fit
    filtered: pd.DataFrame
    smoothed: pd.DataFrame
    std_errors: Mapping[str, float]
    theta: np.ndarray
    theta_covariance: np.ndarray | None
    notes: tuple[str, ...] = ()

    @property
    def regimes(self) -> int:
        """The number of regimes."""
        return int(self.transition.shape[0])

    @property
    def parameters(self) -> int:
        """The number of free parameters with ``K`` regimes."""
        return parameter_count(self.regimes, len(self.series))

    @property
    def parameters_one(self) -> int:
        """The number with one regime."""
        return parameter_count(1, len(self.series))

    @property
    def aic(self) -> float:
        """``2k - 2 ln L`` with ``K`` regimes."""
        return 2.0 * self.parameters - 2.0 * self.loglik

    @property
    def bic(self) -> float:
        """``k ln n - 2 ln L`` with ``K`` regimes."""
        return self.parameters * math.log(self.n) - 2.0 * self.loglik

    @property
    def aic_one(self) -> float:
        """The AIC of one regime."""
        return 2.0 * self.parameters_one - 2.0 * self.loglik_one

    @property
    def bic_one(self) -> float:
        """The BIC of one regime."""
        return self.parameters_one * math.log(self.n) - 2.0 * self.loglik_one

    @property
    def durations(self) -> np.ndarray:
        """Each regime's expected duration, in periods."""
        return expected_durations(self.transition)

    @property
    def shares(self) -> np.ndarray:
        """Each regime's long-run share of time."""
        return stationary_distribution(self.transition)

    @property
    def next_probabilities(self) -> np.ndarray:
        """Each regime's probability for the period after the data."""
        return np.asarray(self.filtered.to_numpy()[-1] @ self.transition, dtype=np.float64)

    def std_error(self, quantity: Callable[[np.ndarray, np.ndarray, np.ndarray], float]) -> float:
        """Return the delta-method standard error of ``quantity(transition, means, covs)``."""
        if self.theta_covariance is None:
            return math.nan
        k, d = self.regimes, len(self.series)

        def value(theta: np.ndarray) -> np.ndarray:
            transition, means, covs = (a[0] for a in _unpack(theta[None], k, d, self.floor))
            original = self.centre + means * self.scale
            return np.array(
                [quantity(transition, original, covs * np.outer(self.scale, self.scale))]
            )

        gradient = _jacobian(value, self.theta)[0]
        variance = float(gradient @ self.theta_covariance @ gradient)
        return math.sqrt(variance) if variance > 0 else math.nan


def _jacobian(function: Callable[[np.ndarray], np.ndarray], theta: np.ndarray) -> np.ndarray:
    """Return ``d function / d theta`` by central differences: (outputs, parameters)."""
    h = np.finfo(float).eps ** (1 / 3) * np.maximum(1.0, np.abs(theta))
    columns = []
    for i in range(len(theta)):
        up, down = theta.copy(), theta.copy()
        up[i] += h[i]
        down[i] -= h[i]
        columns.append((function(up) - function(down)) / (2.0 * h[i]))
    return np.asarray(np.stack(columns, axis=1), dtype=np.float64)


def _quantities(
    transition: np.ndarray, means: np.ndarray, covs: np.ndarray, names: tuple[str, ...]
) -> dict[str, float]:
    """Return the reported quantities of one parameter set, named (regimes from 1)."""
    k = len(transition)
    out: dict[str, float] = {}
    for i, j in itertools.product(range(k), range(k)):
        out[f"p[{i + 1}->{j + 1}]"] = float(transition[i, j])
    for r in range(k):
        vols = np.sqrt(np.diag(covs[r]))
        for s, name in enumerate(names):
            out[f"mean[{r + 1}] {name}"] = float(means[r, s])
            out[f"vol[{r + 1}] {name}"] = float(vols[s])
        for a, b in itertools.combinations(range(len(names)), 2):
            out[f"corr[{r + 1}] {names[a]} / {names[b]}"] = float(
                covs[r, a, b] / (vols[a] * vols[b])
            )
    durations = expected_durations(transition)
    shares = _stationary(transition)
    for r in range(k):
        out[f"duration[{r + 1}]"] = float(durations[r])
        out[f"share[{r + 1}]"] = float(shares[r])
    return out


def _floored(covs: np.ndarray, floor: float) -> tuple[np.ndarray, np.ndarray]:
    """Return covariances with eigenvalues of at least ``floor``, and where it bound."""
    values, vectors = np.linalg.eigh((covs + np.swapaxes(covs, -1, -2)) / 2.0)
    bound = (values < floor).any(axis=-1)
    values = np.maximum(values, floor)
    fixed = np.matmul(vectors * values[..., None, :], np.swapaxes(vectors, -1, -2))
    return np.asarray(fixed, dtype=np.float64), np.asarray(bound, dtype=bool)


def _grouped(
    x: np.ndarray, groups: np.ndarray, k: int, floor: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return each group's mean and covariance (the whole sample's where a group is thin)."""
    d = x.shape[1]
    means = np.empty((k, d))
    covs = np.empty((k, d, d))
    for r in range(k):
        part = x[groups == r]
        if len(part) <= d + 1:
            part = x
        means[r] = part.mean(axis=0)
        covs[r] = np.atleast_2d(np.cov(part, rowvar=False, ddof=0))
    return means, _floored(covs, floor)[0]


def _starts(
    x: np.ndarray, k: int, random: int, rng: np.random.Generator, floor: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the starting transition matrices, means and covariances: (S, ...)."""
    n, d = x.shape
    mix = x.mean(axis=1)
    window = max(5, min(50, n // 10))
    rolling = pd.Series(mix).rolling(window, min_periods=2, center=True).std().bfill().ffill()
    size = np.abs(mix - mix.mean())
    stay = np.full((k, k), 0.1 / (k - 1))
    np.fill_diagonal(stay, 0.9)
    transitions, all_means, all_covs = [], [], []
    for score in (rolling.to_numpy(), size):
        edges = np.quantile(score, np.linspace(0, 1, k + 1)[1:-1])
        means, covs = _grouped(x, np.searchsorted(edges, score), k, floor)
        transitions.append(stay)
        all_means.append(means)
        all_covs.append(covs)
    centre = x.mean(axis=0)
    sample = np.atleast_2d(np.cov(x, rowvar=False, ddof=0))
    spread = np.sqrt(np.diag(sample))
    for _ in range(random):
        diagonal = rng.uniform(0.6, 0.98, k)
        transition = np.empty((k, k))
        for i in range(k):
            rest = rng.dirichlet(np.ones(k - 1)) * (1.0 - diagonal[i])
            transition[i] = np.insert(rest, i, diagonal[i])
        means = centre + rng.normal(0.0, 0.5, (k, d)) * spread
        scales = np.sort(rng.uniform(0.25, 4.0, k))
        covs = _floored(scales[:, None, None] * sample[None], floor)[0]
        transitions.append(transition)
        all_means.append(means)
        all_covs.append(covs)
    return np.array(transitions), np.array(all_means), np.array(all_covs)


def _em(
    x: np.ndarray, transition: np.ndarray, means: np.ndarray, covs: np.ndarray, floor: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run EM on every start at once; return the parameters, log-likelihoods and convergence."""
    s = transition.shape[0]
    done = np.zeros(s, dtype=bool)
    previous = np.full(s, -np.inf)
    loglik = previous
    for _ in range(MAX_ITERATIONS):
        logf = _log_densities(x, means, covs)
        loglik, filtered, predicted, _ = _filter(logf, transition, _stationary(transition))
        change = np.abs(loglik - previous) <= TOLERANCE * np.abs(loglik)
        done |= change & np.isfinite(loglik)
        if done.all():
            break
        previous = np.where(done, previous, loglik)
        smoothed, counts = _smooth(filtered, predicted, transition)
        weight = smoothed.sum(axis=1)  # (S, K)
        empty = weight < _TINY  # a regime no period is left in keeps its parameters
        safe = np.where(empty, 1.0, weight)
        new_means = np.einsum("stk,td->skd", smoothed, x) / safe[..., None]
        new_means = np.where(empty[..., None], means, new_means)
        diff = x[None, None] - new_means[:, :, None, :]
        new_covs = np.einsum("stk,sktd,skte->skde", smoothed, diff, diff) / safe[..., None, None]
        new_covs = np.where(empty[..., None, None], covs, new_covs)
        new_covs, _ = _floored(new_covs, floor)
        rows = counts.sum(axis=2, keepdims=True)
        new_transition = np.where(rows > 0, counts / np.where(rows > 0, rows, 1.0), transition)
        keep = done[:, None, None]
        transition = np.where(keep, transition, new_transition)
        means = np.where(keep, means, new_means)
        covs = np.where(done[:, None, None, None], covs, new_covs)
    return transition, means, covs, loglik, done


def _order(
    transition: np.ndarray, means: np.ndarray, covs: np.ndarray, mix: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the regimes ordered by the variance of the mix ``mix``, calmest first."""
    order = np.argsort([float(mix @ c @ mix) for c in covs], kind="stable")
    return transition[np.ix_(order, order)], means[order], covs[order]


def _check(frame: pd.DataFrame, regimes: int, starts: int) -> np.ndarray:
    if regimes not in REGIMES:
        raise ValidationError(f"regimes must be 2 or 3, got {regimes}")
    if type(starts) is not int or starts < 0:
        raise ValidationError(f"starts must be a whole number of at least 0, got {starts!r}")
    if frame.shape[1] < 1:
        raise ValidationError("a regime fit needs at least one series")
    values = frame.to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise ValidationError("the series must be finite: no gaps or infinite values")
    n, d = values.shape
    needed = MIN_PER_PARAMETER * parameter_count(regimes, d)
    if n < needed:
        raise ValidationError(
            f"{n} periods; {regimes} regimes on {d} series have "
            f"{parameter_count(regimes, d)} parameters, which needs at least {needed} "
            f"({MIN_PER_PARAMETER} per parameter)"
        )
    return values


def fit_regimes(
    log_returns: pd.DataFrame, *, regimes: int, starts: int, rng: np.random.Generator
) -> RegimeFit:
    """Fit a ``regimes``-state Markov-switching normal model to ``log_returns``.

    Parameters
    ----------
    log_returns
        One column per series, one row per period: log returns, without gaps.
    regimes
        2 or 3.
    starts
        The seeded random starts, on top of the two deterministic ones.
    rng
        The generator of the random starts (seeded by the caller).

    Raises
    ------
    ValidationError
        A number of regimes other than 2 or 3, a negative ``starts``, no series, a value that
        is not finite, fewer than :data:`MIN_PER_PARAMETER` periods per parameter, or no start
        that converges.
    """
    frame = pd.DataFrame(log_returns)
    raw = _check(frame, regimes, starts)
    n, d = raw.shape
    names = tuple(str(c) for c in frame.columns)
    centre = raw.mean(axis=0)
    scale = raw.std(axis=0)
    for name, spread in zip(names, scale, strict=True):
        if not spread > 0:
            raise ValidationError(f"{name} does not move: a regime fit needs it to vary")
    x = (raw - centre) / scale  # every parameter of order one, for the derivatives
    sample = np.atleast_2d(np.cov(x, rowvar=False, ddof=0))
    floor = max(FLOOR_SHARE * float(np.min(np.linalg.eigvalsh(sample))), 1e-12)
    mix = scale / d  # the equal-weight mix of the original series, in standardised units
    notes: list[str] = []
    transition, means, covs, loglik, done = _em(x, *_starts(x, regimes, starts, rng, floor), floor)
    total = len(loglik)
    if not done.any():
        raise ValidationError(f"no start converged in {MAX_ITERATIONS} EM iterations")
    if not done.all():
        notes.append(f"{int((~done).sum())} of {total} starts did not converge in "
                     f"{MAX_ITERATIONS} EM iterations and were not used")  # fmt: skip
    scores = np.where(done, loglik, -np.inf)
    best = int(np.argmax(scores))
    reached = int((scores >= scores[best] - _REACHED).sum())
    first = _order(transition[best], means[best], covs[best], mix)
    theta = _polish(x, _pack(*first, floor), regimes, d, floor)
    p_new, m_new, c_new = (a[0] for a in _unpack(theta[None], regimes, d, floor))
    theta = _pack(*_order(p_new, m_new, c_new, mix), floor)
    inner = tuple(a[0] for a in _unpack(theta[None], regimes, d, floor))

    def original(
        p: np.ndarray, m: np.ndarray, c: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return p, centre + m * scale, c * np.outer(scale, scale)

    final_p, final_m, final_c = original(*inner)
    result = hamilton_filter(raw, final_p, final_m, final_c)
    smoothed = kim_smoother(result, final_p)
    columns = [f"regime {r + 1}" for r in range(regimes)]
    theta_cov: np.ndarray | None = None
    errors = dict.fromkeys(_quantities(final_p, final_m, final_c, names), math.nan)
    information = -_hessian(x, theta, regimes, d, floor)
    try:
        theta_cov = np.linalg.inv(information)
        if not np.all(np.isfinite(theta_cov)) or np.linalg.eigvalsh(information).min() <= 0:
            raise np.linalg.LinAlgError
    except np.linalg.LinAlgError:
        theta_cov = None
        notes.append("the standard errors could not be computed (the information matrix is "
                     "not invertible)")  # fmt: skip
    if theta_cov is not None:

        def value(t: np.ndarray) -> np.ndarray:
            unpacked = (a[0] for a in _unpack(t[None], regimes, d, floor))
            return np.array(list(_quantities(*original(*unpacked), names).values()))

        jacobian = _jacobian(value, theta)
        variances = np.einsum("ip,pq,iq->i", jacobian, theta_cov, jacobian)
        for name, variance in zip(errors, variances, strict=True):
            errors[name] = math.sqrt(variance) if variance > 0 else math.nan
    notes.extend(_notes(inner[2], floor, smoothed, final_p, n))
    single = np.atleast_2d(np.cov(raw, rowvar=False, ddof=0))
    one = float(_log_densities(raw, raw.mean(axis=0)[None, None], single[None, None]).sum())
    return RegimeFit(
        series=names,
        transition=final_p,
        means=final_m,
        covariances=final_c,
        loglik=result.loglik,
        loglik_one=one,
        n=n,
        starts=total,
        reached=reached,
        floor=floor,
        centre=centre,
        scale=scale,
        filtered=pd.DataFrame(result.filtered, index=frame.index, columns=columns),
        smoothed=pd.DataFrame(smoothed, index=frame.index, columns=columns),
        std_errors=errors,
        theta=theta,
        theta_covariance=theta_cov,
        notes=tuple(notes),
    )


def _polish(x: np.ndarray, theta: np.ndarray, k: int, d: int, floor: float) -> np.ndarray:
    """Maximise the exact log-likelihood by BFGS from EM's best start."""
    n = len(x)

    def objective(t: np.ndarray) -> float:
        return -float(_batch_loglik(x, t[None], k, d, floor)[0]) / n

    def gradient(t: np.ndarray) -> np.ndarray:
        h = np.finfo(float).eps ** (1 / 3) * np.maximum(1.0, np.abs(t))
        points = np.concatenate([t + np.diag(h), t - np.diag(h)])
        values = -_batch_loglik(x, points, k, d, floor) / n
        return np.asarray((values[: len(t)] - values[len(t) :]) / (2.0 * h), dtype=np.float64)

    start = objective(theta)
    result = optimize.minimize(
        objective, theta, jac=gradient, method="BFGS", options={"gtol": 1e-9, "maxiter": 500}
    )
    found = np.asarray(result.x, dtype=np.float64)
    return found if math.isfinite(result.fun) and result.fun <= start else theta


def _notes(
    covs: np.ndarray, floor: float, smoothed: np.ndarray, transition: np.ndarray, n: int
) -> list[str]:
    notes = []
    for r, cov in enumerate(covs):
        if np.linalg.eigvalsh(cov).min() <= floor * (1.0 + 1e-6):
            notes.append(f"regime {r + 1}'s covariance sits at its floor ({FLOOR_SHARE:.0%} of "
                         "the sample correlations' smallest eigenvalue): it would otherwise "
                         "collapse onto a few periods")  # fmt: skip
    for r, visits in enumerate(smoothed.sum(axis=0)):
        if visits < _FEW_VISITS:
            notes.append(f"regime {r + 1} is visited about {visits:.1f} periods: too few to "
                         "estimate it well")  # fmt: skip
    for r, duration in enumerate(expected_durations(transition)):
        if duration > n / 2:
            notes.append(f"regime {r + 1} lasts about {duration:.0f} periods on average, as "
                         "long as half the data: its switches are barely seen")  # fmt: skip
        elif duration < 1.5:
            notes.append(f"regime {r + 1} lasts about {duration:.1f} periods on average: it "
                         "switches almost every period, more noise than a regime")  # fmt: skip
    return notes


# ------------------------------------------------------------------------------ simulation
def simulate_states(
    transition: np.ndarray, start: np.ndarray, *, shape: tuple[int, int], rng: np.random.Generator
) -> np.ndarray:
    """Draw regime paths, ``shape`` = (paths, periods): the first from ``start``, then the chain.

    Raises
    ------
    ValidationError
        A ``shape`` that is not two positive whole numbers.
    """
    if any(type(n) is not int or n < 1 for n in shape):
        raise ValidationError(f"shape must be two positive whole numbers, got {shape}")
    p = np.asarray(transition, dtype=np.float64)
    paths, periods = shape
    u = rng.random((paths, periods))
    cumulative = np.cumsum(p, axis=1)
    states = np.empty((paths, periods), dtype=np.int64)
    states[:, 0] = (u[:, 0, None] > np.cumsum(np.asarray(start, dtype=np.float64))).sum(axis=1)
    for t in range(1, periods):
        states[:, t] = (u[:, t, None] > cumulative[states[:, t - 1]]).sum(axis=1)
    return np.minimum(states, len(p) - 1)  # a rounding of the last cumulative sum


def draw_regime_returns(
    fit: RegimeFit, *, start: np.ndarray, shape: tuple[int, int], rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Draw regime paths and each period's normal values from its regime: (states, values).

    ``values`` has shape ``shape + (series,)``, in the fit's units (log returns).
    """
    states = simulate_states(fit.transition, start, shape=shape, rng=rng)
    z = rng.standard_normal((*shape, len(fit.series)))
    factors = np.linalg.cholesky(fit.covariances)  # (K, d, d)
    values = np.einsum("ptij,ptj->pti", factors[states], z) + fit.means[states]
    return states, np.asarray(values, dtype=np.float64)
