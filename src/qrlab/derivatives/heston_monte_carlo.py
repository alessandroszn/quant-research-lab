r"""Heston's model on paths: Andersen's QE scheme and full-truncation Euler (note 17.6, 17.6b).

**QE** (Andersen 2006, *Efficient simulation of the Heston stochastic volatility model*,
working paper, §3.2 and §4.2) steps the variance by moment matching. From :math:`v` over a
step :math:`\Delta`, the CIR process's conditional mean and variance are exact,

.. math::

    m = \theta + (v - \theta)e^{-\kappa\Delta}, \qquad
    s^2 = \frac{v\sigma^2e^{-\kappa\Delta}}{\kappa}(1 - e^{-\kappa\Delta})
        + \frac{\theta\sigma^2}{2\kappa}(1 - e^{-\kappa\Delta})^2,

and with :math:`\psi = s^2/m^2`:

- for :math:`\psi \le \psi_c` = :data:`PSI_CRITICAL`, :math:`v' = a(b + Z_V)^2`, with
  :math:`b^2 = 2/\psi - 1 + \sqrt{2/\psi}\sqrt{2/\psi - 1}` and :math:`a = m/(1 + b^2)`;
- otherwise :math:`v'` is 0 with probability :math:`p = (\psi - 1)/(\psi + 1)`, and
  :math:`\ln\frac{1 - p}{1 - U}/\beta` above it, :math:`\beta = (1 - p)/m`.

Both branches match :math:`m` and :math:`s^2` exactly, so the variance's mean and variance
are exact at any step. One normal :math:`Z_V` drives the variance in both branches, the
uniform being :math:`U = N(Z_V)` (the paper draws one uniform :math:`U_V` and takes
:math:`Z_V = N^{-1}(U_V)`: the same thing). Antithetic pairs take :math:`-Z_V`, so
:math:`1 - U`.

The log-spot follows the exact representation with the integral of the variance taken by
central weights, :math:`\gamma_1 = \gamma_2 = \tfrac12` (eq. (33)):

.. math::

    \ln S' = \ln S + \mu\Delta + K_0 + K_1 v + K_2 v' + \sqrt{K_3 v + K_4 v'}\,Z,

:math:`K_0 = -\rho\kappa\theta\Delta/\sigma`,
:math:`K_{1,2} = \tfrac12\Delta(\kappa\rho/\sigma - \tfrac12) \mp \rho/\sigma`,
:math:`K_3 = K_4 = \tfrac12\Delta(1 - \rho^2)`, and :math:`\mu\Delta` the step's drift from
the discount curve and the dividend yield, :math:`\ln(D(t)/D(t + \Delta)) - q\Delta`.

**QE-M,** the martingale correction (Proposition 7): :math:`K_0` becomes
:math:`K_0^* = -\ln M - (K_1 + \tfrac12K_3)v`, with :math:`A = K_2 + \tfrac12K_4` and
:math:`M = E[e^{Av'}]` in the step's branch,

.. math::

    M = \frac{\exp\big(Ab^2a/(1 - 2Aa)\big)}{\sqrt{1 - 2Aa}} \quad (A < 1/(2a)), \qquad
    M = p + \frac{\beta(1 - p)}{\beta - A} \quad (A < \beta),

so that :math:`E[S'/S] = e^{\mu\Delta}` exactly. Where :math:`M` does not exist, which needs
:math:`\rho > 0` and a long step, the step is refused, naming the condition; it is never
clipped. Two misprints in the paper are corrected here, both checked against its own proofs
and QuantLib's ``HestonProcess``: eq. (42) omits the mass :math:`p` at zero from :math:`M`,
and the summary of :math:`K_0^*` writes :math:`K_1 + \tfrac12\Delta\gamma_1` for
:math:`(K_1 + \tfrac12K_3)v`.

**Full-truncation Euler** (Lord, Koekkoek and van Dijk 2010; Andersen's eqs. (6)-(7)), with
:math:`v^+ = \max(v, 0)`:

.. math::

    \ln S' = \ln S + \mu\Delta - \tfrac12v^+\Delta + \sqrt{v^+\Delta}\,Z_X, \qquad
    v' = v + \kappa(\theta - v^+)\Delta + \sigma\sqrt{v^+\Delta}\,Z_V,

:math:`Z_X = \rho Z_V + \sqrt{1 - \rho^2}\,Z`. Its discounted spot is a martingale on the
steps, and its bias is much larger than QE's (Andersen's Table 2).

**At** :math:`\sigma = 0` the variance is deterministic, and the QE schemes step it and its
integral exactly: :math:`v' = m`, :math:`\int v = \theta\Delta + (v - \theta)(1 -
e^{-\kappa\Delta})/\kappa`, and the log-spot is Gaussian with that variance.

**The bias** is measured by halving the step on the same numbers: a coarse run with half as
many steps is driven by the fine run's normals summed in pairs,
:math:`(Z_1 + Z_2)/\sqrt2`, which are again independent standard normals. So the coarse run
is the scheme itself at twice the step, and the difference of the two runs, path by path, has
a small variance.

**A leverage** (note 21.6) multiplies the volatility, :math:`L\sqrt v` in place of
:math:`\sqrt v`, one number per path held still during the step. In the QE schemes
:math:`K_{1,2} = \tfrac12\Delta(\kappa\rho L/\sigma - \tfrac12L^2) \mp \rho L/\sigma`,
:math:`K_3 = K_4 = \tfrac12\Delta(1 - \rho^2)L^2`, :math:`K_0` is multiplied by :math:`L`, and
the correction follows from them path by path; the integrated variance is multiplied by
:math:`L^2`. The variance itself does not change.

**Barriers** are watched on dates, which are nodes of both runs, or continuously with the
Brownian bridge on each step. Given the step's ends, the log-spot's bridge has the variance
of the step's whole integrated variance, :math:`\Delta(v + v')/2` (:math:`v^+\Delta` under
Euler): the correlated and the independent parts of the noise are both bridges. Treating the
variance as constant within the step is an approximation, measured by the bias and against
QuantLib's two-dimensional grid. A knock-out's rebate watched continuously is refused, as in
17.4's Monte Carlo.

**Jumps** (note 21.3) are drawn exactly, for the whole path at once: how many to expiry
(Poisson), when (uniform) and how large (log-normal). A step adds its own to the log-spot, and
its drift loses :math:`\lambda k\Delta`. They are independent of the diffusion, so they add no
discretisation error to a vanilla or to a barrier on dates. For a barrier watched continuously
the step's bridge is cut at each jump: from the last point to the jump's time, across the jump,
and on to the next, the survival being the product of the pieces' (after Metwally and Atiya
2002). With a deterministic variance that is exact at any step. The fine and the coarse run share
the jumps and their times. Antithetic pairs share the number and the times, and take opposite
noise in the sizes. The jumps have streams of their own, so the diffusion's numbers are the same
with them and without.

**Controls:** a vanilla's control is the discounted terminal spot, of mean
:math:`S e^{-qT}`; a barrier's is the vanilla on the same paths, of mean its COS value. The
estimate with the control is reported beside the plain one: a control's mean is the model's,
not the scheme's, so the controlled estimate also moves part of the scheme's bias.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import ndtr

from qrlab.core.errors import ValidationError
from qrlab.derivatives.contracts import (
    Barrier,
    ExerciseStyle,
    OptionContract,
    OptionType,
    require_plain_barrier,
    require_vanilla,
)
from qrlab.derivatives.heston import HestonParameters, heston
from qrlab.derivatives.jumps import PriceJumps
from qrlab.derivatives.market import CashDividends, DividendYield, Market, finite
from qrlab.derivatives.monte_carlo import (
    Estimate,
    _streams,
    _times,
    check_settings,
    sample_estimate,
)

__all__ = [
    "MAX_EXPECTED_JUMPS",
    "PSI_CRITICAL",
    "SCHEMES",
    "HestonMonteCarloValue",
    "HestonPaths",
    "HestonStep",
    "Scheme",
    "check_heston_contract",
    "heston_monte_carlo",
    "heston_paths",
    "heston_step",
]

Scheme = Literal["qe_m", "qe", "euler"]
SCHEMES: tuple[Scheme, ...] = ("qe_m", "qe", "euler")
"""QE with the martingale correction, QE without it, and full-truncation Euler."""
PSI_CRITICAL = 1.5
"""QE's switch between its quadratic and exponential branches (Andersen's value)."""
MAX_EXPECTED_JUMPS = 200
"""The most jumps a path may expect to expiry."""
Array = NDArray[np.float64]


@dataclass(frozen=True)
class HestonStep:
    """One step of every path.

    ``log_spot`` and ``variance`` are those after the step; ``integrated`` is the step's
    integrated variance, the bridge's variance.
    """

    log_spot: Array
    variance: Array
    integrated: Array


def _scheme(scheme: object) -> None:
    if scheme not in SCHEMES:
        raise ValidationError(f"the scheme must be one of {', '.join(SCHEMES)}, got {scheme!r}")


def heston_step(
    log_spot: ArrayLike,
    variance: ArrayLike,
    *,
    step: float,
    drift: float,
    parameters: HestonParameters,
    scheme: Scheme,
    z_variance: ArrayLike,
    z_spot: ArrayLike,
    leverage: ArrayLike | None = None,
) -> HestonStep:
    r"""Return one step of ``scheme`` for every path (see the module).

    Parameters
    ----------
    log_spot, variance
        Each path's :math:`\ln S` and :math:`v` at the step's start; one dimension. Under
        Euler the variance may be below zero; under QE it may not.
    step
        The step in years, above zero.
    drift
        The step's :math:`\ln(D(t)/D(t + \Delta)) - q\Delta`.
    parameters, scheme
        The model, and ``"qe_m"``, ``"qe"`` or ``"euler"``.
    z_variance, z_spot
        Two independent standard normals per path: :math:`Z_V` drives the variance, the other
        the part of the log-spot independent of it.
    leverage
        One positive factor of the volatility per path, or ``None`` for plain Heston. The QE
        schemes take it, Euler does not.
    """
    _scheme(scheme)
    if not (math.isfinite(step) and step > 0):
        raise ValidationError(f"a step must be above zero, got {step}")
    mu = finite(drift, "drift")
    x = np.asarray(log_spot, dtype=float)
    v = np.asarray(variance, dtype=float)
    zv = np.asarray(z_variance, dtype=float)
    zx = np.asarray(z_spot, dtype=float)
    if x.ndim != 1 or not (v.shape == zv.shape == zx.shape == x.shape):
        raise ValidationError(
            f"a step needs one log-spot, variance and two normals per path, got shapes "
            f"{x.shape}, {v.shape}, {zv.shape} and {zx.shape}"
        )
    ell: Array | float = 1.0
    if leverage is not None:
        if scheme == "euler":
            raise ValidationError("a leverage is taken by the QE schemes, not by Euler's")
        ell = np.asarray(leverage, dtype=float)
        if ell.shape != x.shape:
            raise ValidationError(
                f"a step needs one leverage per path, got shapes {ell.shape} and {x.shape}"
            )
        if not np.all(np.isfinite(ell) & (ell > 0)):
            raise ValidationError("every path's leverage must be finite and above zero")
    if scheme == "euler":
        return _euler(x, v, step, mu, parameters, zv, zx)
    if np.any(v < 0):
        raise ValidationError(f"QE's variance is never below zero, got {float(v.min())}")
    if parameters.sigma == 0:
        return _deterministic(x, v, step, mu, parameters, zx, ell)
    return _qe(x, v, step, mu, parameters, zv, zx, ell, martingale=scheme == "qe_m")


def _euler(x: Array, v: Array, dt: float, mu: float, p: HestonParameters, zv: Array,
           zx: Array) -> HestonStep:  # fmt: skip
    integrated = np.maximum(v, 0.0) * dt
    root = np.sqrt(integrated)
    spot_normal = p.rho * zv + math.sqrt(1.0 - p.rho**2) * zx
    return HestonStep(
        log_spot=x + mu - 0.5 * integrated + root * spot_normal,
        variance=v + p.kappa * (p.theta * dt - integrated) + p.sigma * root * zv,
        integrated=integrated,
    )


def _deterministic(x: Array, v: Array, dt: float, mu: float, p: HestonParameters,
                   zx: Array, ell: Array | float) -> HestonStep:  # fmt: skip
    decay = -math.expm1(-p.kappa * dt)  # 1 - e^(-kappa dt)
    integrated = (p.theta * dt + (v - p.theta) * decay / p.kappa) * ell * ell
    return HestonStep(
        log_spot=x + mu - 0.5 * integrated + np.sqrt(integrated) * zx,
        variance=p.theta + (v - p.theta) * (1.0 - decay),
        integrated=integrated,
    )


def _on(value: Array | float, mask: NDArray[np.bool_]) -> Array | float:
    """Return the masked paths' values, or the one they all share."""
    return value[mask] if isinstance(value, np.ndarray) else value


def _undefined(big_a: Array | float, bound: Array, name: str, branch: str, dt: float) -> None:
    """Refuse a step on which some path's martingale correction does not exist."""
    bad = big_a >= bound
    if np.any(bad):
        worst = int(np.argmax(big_a - bound))
        shown = float(np.broadcast_to(big_a, bound.shape)[worst])
        raise ValidationError(
            f"QE's martingale correction is undefined on a step of {dt:g} years: A = "
            f"{shown:.6g} is not below {name} = {float(bound[worst]):.6g} on the {branch} "
            "branch. It needs a shorter step (with rho <= 0 it always exists)"
        )


def _qe(x: Array, v: Array, dt: float, mu: float, p: HestonParameters, zv: Array, zx: Array,
        ell: Array | float, *, martingale: bool) -> HestonStep:  # fmt: skip
    k, theta, s, rho = p.kappa, p.theta, p.sigma, p.rho
    decay = -math.expm1(-k * dt)
    e = 1.0 - decay
    m = theta + (v - theta) * e
    s2 = v * s * s * e * decay / k + theta * s * s * decay**2 / (2.0 * k)
    psi = s2 / m**2
    k1 = 0.5 * dt * (k * rho / s * ell - 0.5 * ell * ell) - rho / s * ell
    k2 = 0.5 * dt * (k * rho / s * ell - 0.5 * ell * ell) + rho / s * ell
    k3 = 0.5 * dt * (1.0 - rho**2) * ell * ell  # = K4
    big_a = k2 + 0.5 * k3
    quadratic = psi <= PSI_CRITICAL
    after = np.empty_like(v)
    k0 = np.full_like(v, -rho * k * theta * dt / s) * ell
    inverse = 1.0 / psi[quadratic]
    b2 = 2.0 * inverse - 1.0 + np.sqrt(2.0 * inverse) * np.sqrt(2.0 * inverse - 1.0)
    a = m[quadratic] / (1.0 + b2)
    after[quadratic] = a * (np.sqrt(b2) + zv[quadratic]) ** 2
    exponential = ~quadratic
    mass = (psi[exponential] - 1.0) / (psi[exponential] + 1.0)
    beta = (1.0 - mass) / m[exponential]
    z = zv[exponential]
    with np.errstate(divide="ignore"):
        tail = np.log((1.0 - mass) / ndtr(-z)) / beta  # ndtr(-z) = 1 - U, without cancellation
    after[exponential] = np.where(ndtr(z) <= mass, 0.0, tail)
    if martingale:
        shift = (k1 + 0.5 * k3) * v
        a_low, a_high = _on(big_a, quadratic), _on(big_a, exponential)
        _undefined(a_low, 1.0 / (2.0 * a), "1 / (2a)", "quadratic", dt)
        _undefined(a_high, beta, "beta", "exponential", dt)
        twice = 2.0 * a_low * a
        k0[quadratic] = (-a_low * b2 * a / (1.0 - twice) + 0.5 * np.log1p(-twice)
                         - shift[quadratic])  # fmt: skip
        k0[exponential] = (-np.log(mass + beta * (1.0 - mass) / (beta - a_high))
                           - shift[exponential])  # fmt: skip
    return HestonStep(
        log_spot=x + mu + k0 + k1 * v + k2 * after + np.sqrt(k3 * (v + after)) * zx,
        variance=after,
        integrated=0.5 * dt * (v + after) * ell * ell,
    )


# Paths ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class HestonPaths:
    """Paths of the spot and the variance on a grid.

    ``times`` starts at 0; ``spot`` and ``variance`` have one row per path and one column per
    time; ``integrated`` holds each step's integrated variance, one column per step.
    """

    times: Array
    spot: Array
    variance: Array
    integrated: Array


def heston_paths(
    *,
    spot: float,
    times: ArrayLike,
    discount: Callable[[float], float],
    dividend_yield: float,
    parameters: HestonParameters,
    scheme: Scheme,
    z_variance: ArrayLike,
    z_spot: ArrayLike,
) -> HestonPaths:
    """Return Heston paths at ``times`` by ``scheme``, from today's spot and ``v0``.

    Parameters
    ----------
    spot
        The price today, above zero.
    times
        Years after the valuation, strictly increasing; each is a node.
    discount
        The discount factor for a time in years; its forwards and ``dividend_yield`` are the
        drift.
    parameters, scheme
        The model, and ``"qe_m"``, ``"qe"`` or ``"euler"``.
    z_variance, z_spot
        Independent standard normals, one row per path and one column per time.
    """
    grid = _times(np.asarray(times, dtype=float))
    if not (math.isfinite(spot) and spot > 0):
        raise ValidationError(f"spot must be above zero, got {spot}")
    q = finite(dividend_yield, "dividend_yield")
    zv = np.asarray(z_variance, dtype=float)
    zx = np.asarray(z_spot, dtype=float)
    if zv.ndim != 2 or zv.shape[1] != grid.size or zx.shape != zv.shape:
        raise ValidationError(
            f"a path needs two normals per time: {grid.size} times, normals of shapes "
            f"{zv.shape} and {zx.shape}"
        )
    nodes = np.concatenate([[0.0], grid])
    factors = np.array([discount(float(t)) for t in nodes])
    count = zv.shape[0]
    log_spot = np.empty((count, nodes.size))
    variance = np.empty((count, nodes.size))
    integrated = np.empty((count, grid.size))
    log_spot[:, 0] = math.log(spot)
    variance[:, 0] = parameters.v0
    for i in range(grid.size):
        dt = float(nodes[i + 1] - nodes[i])
        out = heston_step(log_spot[:, i], variance[:, i], step=dt,
                          drift=math.log(factors[i] / factors[i + 1]) - q * dt,
                          parameters=parameters, scheme=scheme, z_variance=zv[:, i],
                          z_spot=zx[:, i])  # fmt: skip
        log_spot[:, i + 1], variance[:, i + 1], integrated[:, i] = (
            out.log_spot,
            out.variance,
            out.integrated,
        )
    prices = np.exp(log_spot)
    prices[:, 0] = spot  # today's spot exactly, not through its logarithm
    return HestonPaths(times=nodes, spot=prices, variance=variance,
                       integrated=integrated)  # fmt: skip


# The dated value ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HestonMonteCarloValue:
    """A dated contract's Heston value on paths (see the module).

    - ``price``: the estimate at ``steps`` steps, with the control when one is used;
    - ``plain``: the same paths without the control;
    - ``coarse``: half as many steps on the same numbers, without the control;
    - ``bias``: ``plain`` less ``coarse`` path by path, an estimate of the coarse run's
      discretisation bias;
    - ``vanilla``: the European vanilla's value by COS (the contract's own value when it has
      no barrier, the control's mean when it has one);
    - ``control``: ``"terminal"`` or ``"vanilla"``, ``None`` without one, and
      ``control_correlation`` the price's correlation with it.
    """

    price: Estimate
    plain: Estimate
    coarse: Estimate
    bias: Estimate
    vanilla: float
    control: str | None
    control_correlation: float | None
    scheme: Scheme
    steps: int
    paths: int
    antithetic: bool
    time: float


def _estimate(values: Array, antithetic: bool, control: Array | None = None,
              control_mean: float | None = None) -> tuple[Estimate, float | None]:  # fmt: skip
    mean, error, correlation = sample_estimate(values, antithetic=antithetic, control=control,
                                               control_mean=control_mean)  # fmt: skip
    plain = float(np.var(values, ddof=1)) / values.size
    ratio = plain / error**2 if error > 0 else math.nan
    return Estimate(mean, error, "mean", None, ratio), correlation


def _survival(start: Array, end: Array, level: float, variance: Array, down: bool) -> Array:
    sign = 1.0 if down else -1.0
    product = np.maximum(sign * (start - level), 0.0) * np.maximum(sign * (end - level), 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        alive = -np.expm1(-2.0 * product / variance)  # no variance and both ends alive: 1
    return np.asarray(np.where(product > 0, alive, 0.0), dtype=float)


@dataclass(frozen=True)
class _Landed:
    """One step's jumps: the path, the fraction of the step, the log-size, and the rank on it."""

    path: NDArray[np.int64]
    fraction: Array
    size: Array
    rank: NDArray[np.int64]

    def total(self, paths: int) -> Array:
        """Return each path's sum of the step's jumps, in logarithms."""
        found = np.bincount(self.path, weights=self.size, minlength=paths)
        return np.asarray(found, dtype=np.float64)


class _Steps:
    """A run's jumps on ``steps`` equal steps: each jump in the step its time falls in."""

    def __init__(self, path: NDArray[np.int64], time: Array, size: Array, steps: int) -> None:
        """Sort the jumps by step, then path, then time; ``time`` is a fraction of the expiry."""
        cell = np.minimum((time * steps).astype(np.int64), steps - 1)
        order = np.lexsort((time, path, cell))
        self.path, self.size, cell = path[order], size[order], cell[order]
        self.fraction = np.clip(time[order] * steps - cell, 0.0, 1.0)
        self.cut = np.searchsorted(cell, np.arange(steps + 1))
        new = np.ones(cell.size, dtype=bool)
        new[1:] = (cell[1:] != cell[:-1]) | (self.path[1:] != self.path[:-1])
        first = np.flatnonzero(new)
        self.rank = np.arange(cell.size) - np.repeat(first, np.diff(np.append(first, cell.size)))

    def on(self, step: int) -> _Landed:
        """Return the jumps of one step."""
        at = slice(int(self.cut[step]), int(self.cut[step + 1]))
        return _Landed(self.path[at], self.fraction[at], self.size[at], self.rank[at])


def _draw_jumps(jumps: PriceJumps, time: float, paths: int, antithetic: bool, steps: int,
                rng: np.random.Generator) -> tuple[_Steps, _Steps]:  # fmt: skip
    """Return every jump of every path to expiry, on the fine steps and on the coarse ones."""
    drawn = paths // 2 if antithetic else paths
    path = np.repeat(np.arange(drawn), rng.poisson(jumps.intensity * time, drawn))
    when, noise = rng.random(path.size), rng.standard_normal(path.size)
    if antithetic:
        path = np.concatenate([path, path + drawn])
        when, noise = np.concatenate([when, when]), np.concatenate([noise, -noise])
    size = jumps.log_mean + jumps.volatility * noise
    return _Steps(path, when, size, steps), _Steps(path, when, size, steps // 2)


def _survival_with_jumps(start: Array, step: HestonStep, landed: _Landed, level: float,
                         down: bool, normals: Array) -> Array:  # fmt: skip
    """Return each path's chance of not touching ``level`` in a step whose bridge the jumps cut.

    ``step`` is the diffusion's, without the jumps; ``normals`` are one per jump, and draw the
    bridge just before it.
    """
    at, end = start.copy(), step.log_spot.copy()  # where the path is, and where it would end
    done, alive = np.zeros(start.size), np.ones(start.size)
    for rank in range(int(np.max(landed.rank, initial=-1)) + 1):
        chosen = landed.rank == rank
        path, fraction, size = landed.path[chosen], landed.fraction[chosen], landed.size[chosen]
        piece = fraction - done[path]
        share = np.divide(piece, 1.0 - done[path], out=np.zeros(piece.size),
                          where=done[path] < 1.0)  # fmt: skip
        variance = step.integrated[path]
        before = (at[path] + share * (end[path] - at[path])
                  + np.sqrt(piece * (1.0 - share) * variance) * normals[chosen])  # fmt: skip
        alive[path] *= _survival(at[path], before, level, piece * variance, down)
        at[path], end[path], done[path] = before + size, end[path] + size, fraction
    return alive * _survival(at, end, level, (1.0 - done) * step.integrated, down)


class _Watch:
    """One run's barrier: survival on the bridge, or the first date of a hit."""

    def __init__(self, barrier: Barrier | None, paths: int, every: int) -> None:
        self.barrier = barrier
        self.alive = np.ones(paths)
        self.hit = np.full(paths, -1)  # the node of the first hit on a date, -1 for none
        self.every = every

    def jump(self, start: Array, step: HestonStep, landed: _Landed, node: int,
             rng: np.random.Generator) -> HestonStep:  # fmt: skip
        """Watch a step with its jumps, and return it with them in the log-spot."""
        after = replace(step, log_spot=step.log_spot + landed.total(start.size))
        barrier = self.barrier
        if barrier is not None and barrier.monitoring == "continuous":
            self.alive = self.alive * _survival_with_jumps(
                start, step, landed, math.log(barrier.level), barrier.kind.down,
                rng.standard_normal(landed.path.size))  # fmt: skip
        else:
            self.update(start, after, node)
        return after

    def update(self, start: Array, step: HestonStep, node: int) -> None:
        barrier = self.barrier
        if barrier is None:
            return
        level, down = math.log(barrier.level), barrier.kind.down
        if barrier.monitoring == "continuous":
            self.alive = self.alive * _survival(start, step.log_spot, level, step.integrated,
                                                down)  # fmt: skip
        elif node % self.every == 0:
            touched = step.log_spot <= level if down else step.log_spot >= level
            self.hit = np.where((self.hit < 0) & touched, node, self.hit)


def _payoff(contract: OptionContract, watch: _Watch, log_spot: Array, factors: Array) -> Array:
    sign = 1.0 if contract.option_type is OptionType.CALL else -1.0
    end = float(factors[-1])
    vanilla = end * np.maximum(sign * (np.exp(log_spot) - contract.strike), 0.0)
    barrier = require_plain_barrier(contract, "Heston's paths")
    if barrier is None:
        return vanilla
    rebate = barrier.rebate
    if barrier.monitoring == "continuous":
        alive = watch.alive
        if barrier.kind.knock_out:
            return np.asarray(vanilla * alive, dtype=float)
        return np.asarray(vanilla * (1.0 - alive) + rebate * end * alive, dtype=float)
    hit = watch.hit >= 0
    if barrier.kind.knock_out:
        return np.asarray(np.where(hit, rebate * factors[np.maximum(watch.hit, 0)], vanilla),
                          dtype=float)  # fmt: skip
    return np.asarray(np.where(hit, vanilla, rebate * end), dtype=float)


def _check(contract: OptionContract, market: Market, steps: object,
           jumps: PriceJumps | None = None) -> float:  # fmt: skip
    if contract.style is ExerciseStyle.AMERICAN:
        raise ValidationError(
            "heston_monte_carlo values European options: American exercise under Heston is valued "
            "by heston_least_squares on paths, or by heston_pde_value on a grid"
        )
    require_vanilla(contract, "heston_monte_carlo")
    if isinstance(market.dividends, CashDividends):
        raise ValidationError(
            "cash dividends are refused under Heston: give a dividend yield, so that the "
            "forward is S e^(-qT) / D(T)"
        )
    t = market.time_to(contract.expiry)
    if t <= 0:
        raise ValidationError(
            f"the expiry {contract.expiry} must be after the valuation date {market.valuation_date}"
        )
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 2 or steps % 2:
        raise ValidationError(
            f"steps must be an even integer of at least 2 (the bias is measured on half as "
            f"many), got {steps!r}"
        )
    if jumps is not None and jumps.intensity * t > MAX_EXPECTED_JUMPS:
        raise ValidationError(
            f"the paths take at most {MAX_EXPECTED_JUMPS} jumps expected to expiry, got "
            f"{jumps.intensity * t:g}: so many are no longer rare, and fill the memory"
        )
    barrier = require_plain_barrier(contract, "Heston's paths")
    if barrier is None:
        return t
    down = barrier.kind.down
    if (down and market.spot <= barrier.level) or (not down and market.spot >= barrier.level):
        raise ValidationError(
            f"the spot {market.spot} is at or beyond the barrier {barrier.level}: knocked out or "
            "in already"
        )
    if barrier.monitoring == "continuous":
        if barrier.kind.knock_out and barrier.rebate > 0:
            raise ValidationError(
                "a rebate paid at the hit of a barrier watched continuously is not valued on "
                "paths: watch the barrier on dates"
            )
    elif steps % (2 * barrier.monitoring):
        raise ValidationError(
            f"steps must be a multiple of twice the monitoring dates ({2 * barrier.monitoring}), "
            f"so that every date is a node of both runs, got {steps}"
        )
    return t


def check_heston_contract(
    contract: OptionContract, market: Market, steps: int, jumps: PriceJumps | None = None
) -> None:
    """Refuse, with its reason, a contract :func:`heston_monte_carlo` does not value at ``steps``.

    The same refusals as the valuation's, without drawing a path: a run can check its
    contracts before it starts.
    """
    _check(contract, market, steps, jumps)


def heston_monte_carlo(
    contract: OptionContract,
    market: Market,
    parameters: HestonParameters,
    *,
    scheme: Scheme,
    steps: int,
    paths: int,
    antithetic: bool,
    control_variate: bool,
    seed: int | np.random.SeedSequence,
    jumps: PriceJumps | None = None,
) -> HestonMonteCarloValue:
    """Return a dated European contract's Heston value on paths, with its bias by halving.

    Parameters
    ----------
    contract, market
        A European vanilla or barrier contract, and its market: the rates and the dividend
        yield give the drift and the discounting; the Black-Scholes volatility is not used.
    parameters
        The model.
    scheme
        ``"qe_m"``, ``"qe"`` or ``"euler"`` (see the module).
    steps
        Equal steps to expiry, even; the coarse run takes half as many. With a barrier on
        dates, a multiple of twice its dates.
    paths
        Pseudo-random paths, at least ``MIN_PATHS``; even with ``antithetic`` pairs.
    antithetic, control_variate
        The variance reduction, stated (see the module for the controls).
    seed
        A non-negative integer or a :class:`numpy.random.SeedSequence`.
    jumps
        Jumps in the price, which make the model Bates's (see the module).
    """
    _scheme(scheme)
    t = _check(contract, market, steps, jumps)
    check_settings(paths, "pseudo", antithetic, None)
    rng, jump_rng, bridge_rng = _streams(seed, 3)
    vanilla = heston(replace(contract, barrier=None), market, parameters, jumps).price
    q = market.dividends.rate if isinstance(market.dividends, DividendYield) else 0.0
    dt = t / steps
    nodes = np.arange(steps + 1) * dt
    nodes[-1] = t
    factors = np.array([market.rates.discount(float(s)) for s in nodes])
    fine_drift = np.log(factors[:-1] / factors[1:]) - q * dt
    coarse_drift = np.log(factors[:-2:2] / factors[2::2]) - q * 2.0 * dt
    landed = None
    if jumps is not None:
        landed = _draw_jumps(jumps, t, paths, antithetic, steps, jump_rng)
        fine_drift = fine_drift - jumps.intensity * jumps.average * dt
        coarse_drift = coarse_drift - jumps.intensity * jumps.average * 2.0 * dt
    barrier = require_plain_barrier(contract, "Heston's paths")
    every = (
        1 if barrier is None or barrier.monitoring == "continuous" else steps // barrier.monitoring
    )
    fine_watch = _Watch(barrier, paths, every)
    coarse_watch = _Watch(barrier, paths, every // 2)
    fine = np.full(paths, math.log(market.spot))
    coarse = fine.copy()
    fine_variance = np.full(paths, parameters.v0)
    coarse_variance = fine_variance.copy()
    sums = (np.zeros(paths), np.zeros(paths))
    drawn = paths // 2 if antithetic else paths
    for n in range(steps):
        normals = []
        for _ in range(2):
            z = rng.standard_normal(drawn)
            normals.append(np.concatenate([z, -z]) if antithetic else z)
        zv, zx = normals
        out = heston_step(fine, fine_variance, step=dt, drift=float(fine_drift[n]),
                          parameters=parameters, scheme=scheme, z_variance=zv,
                          z_spot=zx)  # fmt: skip
        if landed is None:
            fine_watch.update(fine, out, n + 1)
        else:
            out = fine_watch.jump(fine, out, landed[0].on(n), n + 1, bridge_rng)
        fine, fine_variance = out.log_spot, out.variance
        sums = (sums[0] + zv, sums[1] + zx)
        if n % 2:
            half = heston_step(coarse, coarse_variance, step=2.0 * dt,
                               drift=float(coarse_drift[n // 2]), parameters=parameters,
                               scheme=scheme, z_variance=sums[0] / math.sqrt(2.0),
                               z_spot=sums[1] / math.sqrt(2.0))  # fmt: skip
            if landed is None:
                coarse_watch.update(coarse, half, (n + 1) // 2)
            else:
                half = coarse_watch.jump(coarse, half, landed[1].on(n // 2), (n + 1) // 2,
                                         bridge_rng)  # fmt: skip
            coarse, coarse_variance = half.log_spot, half.variance
            sums = (np.zeros(paths), np.zeros(paths))
    fine_pay = _payoff(contract, fine_watch, fine, factors)
    coarse_pay = _payoff(contract, coarse_watch, coarse, factors[::2])
    plain, _ = _estimate(fine_pay, antithetic)
    price, correlation, control = plain, None, None
    if control_variate:
        if barrier is None:
            control = "terminal"
            values = factors[-1] * np.exp(fine)
            mean = market.spot * math.exp(-q * t)
        else:
            control = "vanilla"
            values = _payoff(replace(contract, barrier=None), fine_watch, fine, factors)
            mean = vanilla
        price, correlation = _estimate(fine_pay, antithetic, values, mean)
    return HestonMonteCarloValue(
        price=price, plain=plain, coarse=_estimate(coarse_pay, antithetic)[0],
        bias=_estimate(fine_pay - coarse_pay, antithetic)[0], vanilla=vanilla, control=control,
        control_correlation=correlation, scheme=scheme, steps=steps, paths=paths,
        antithetic=antithetic, time=t,
    )  # fmt: skip
