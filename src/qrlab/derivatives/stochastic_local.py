r"""Stochastic local volatility: Heston with a leverage function (design note 21.6).

**The model** multiplies Heston's volatility by a function of the price and time,

.. math::

    \frac{dS}{S} = (r - q)\,dt + L(S, t)\sqrt{v}\,dW, \qquad
    dv = \kappa(\theta - v)\,dt + \sigma\sqrt{v}\,dB, \qquad d\langle W, B\rangle = \rho\,dt,

and reprices the surface when, at every price and date,

.. math::

    L^2(S, t) = \frac{\sigma_{loc}^2(S, t)}{E[v_t \mid S_t = S]},

with :math:`\sigma_{loc}` Dupire's (17.5). The conditional mean depends on :math:`L` itself, so
both are found together, forward in time.

**Mixing** (:func:`mixed_parameters`) scales :math:`\sigma` by a weight from 0 to 1. At 0 the
variance is deterministic and the model is exactly local volatility; at 1 it has all of the
fitted volatility of variance.

**Particles** (:func:`calibrate_leverage`). Many paths move together. Before each step the mean
of :math:`v` given the price is a weighted mean of the paths around it (:func:`conditional_mean`,
a quartic kernel), at :data:`NODES` log-prices between the paths' :data:`TAIL` and 1 -
:data:`TAIL` quantiles, linear between them and constant beyond. The bandwidth is
:data:`BANDWIDTH` times the paths' standard deviation times :math:`N^{-1/5}`, and a window with
fewer than :data:`LEAST` paths is widened to hold them. A weighted mean stays inside its paths'
range, so the variance is never below zero; a fitted line would not.

What is averaged is each path's variance expected over the step,
:math:`\theta + (v - \theta)(1 - e^{-\kappa\Delta})/(\kappa\Delta)`, not the one at its start;
:math:`\sigma_{loc}` is taken at the step's midpoint in time. So a weight of 0 gives log-Euler
under local volatility, step by step.

**The step** is :func:`~qrlab.derivatives.heston_monte_carlo.heston_step` with the leverage held
still during it; the martingale correction has the leverage inside, path by path, so the
discounted price keeps its mean exactly.

**Values** (:func:`leverage_values`) come from new paths, independent of the particles, with the
leverage frozen. Barriers use the Brownian bridge with the step's variance. The bias is measured
by doing the whole thing again with half the steps, the leverage included, on the same random
numbers summed in pairs. The standard errors are the paths' alone: they do not hold the
leverage's own noise.

**The guard** (:func:`repricing_errors`, :func:`within_limit`). Whether this model always has a
solution is an open question (Reisinger and Tsianni, arXiv 2504.14343), and with an extreme
volatility of variance the particles miss the surface by whole volatility points without raising
any error. So a run values the surface's own options and compares: its prices are worth only as
much as that table.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import ArrayLike, NDArray

from qrlab.core.errors import ValidationError
from qrlab.derivatives.black_scholes import black76_implied_volatility, black76_value
from qrlab.derivatives.contracts import BarrierKind, OptionType
from qrlab.derivatives.heston import HestonParameters
from qrlab.derivatives.heston_monte_carlo import _survival, heston_step
from qrlab.derivatives.local_volatility import LocalVolatility
from qrlab.derivatives.monte_carlo import Estimate, sample_estimate

__all__ = [
    "BANDWIDTH",
    "DEVIATIONS",
    "LEAST",
    "MIN_PARTICLES",
    "NODES",
    "TAIL",
    "Leverage",
    "LeverageOption",
    "LeverageValue",
    "RepricingError",
    "calibrate_leverage",
    "conditional_mean",
    "leverage_times",
    "leverage_values",
    "mixed_parameters",
    "repricing_errors",
    "repricing_options",
    "within_limit",
]

Array = NDArray[np.float64]

BANDWIDTH = 1.5
"""The kernel's bandwidth, in standard deviations of the log-price times N^(-1/5)."""
LEAST = 100
"""The fewest paths a conditional mean is taken on."""
NODES = 60
"""The log-prices at which the conditional mean is taken before each step."""
TAIL = 1e-3
"""The share of paths beyond the first and the last of them."""
MIN_PARTICLES = 1_000
"""The fewest particles a calibration takes."""
DEVIATIONS = (-2.0, -1.0, 0.0, 1.0, 2.0)
"""The guard's strikes, in standard deviations from the forward."""
_SAME_TIME = 1e-10
_BLOCK = 16_384  # paths walked together: more leave the processor's cache, and cost more each


def mixed_parameters(parameters: HestonParameters, weight: float) -> HestonParameters:
    """Return ``parameters`` with the volatility of variance times ``weight``, from 0 to 1."""
    if not 0.0 <= weight <= 1.0:
        raise ValidationError(f"a mixing weight must be between 0 and 1, got {weight}")
    return replace(parameters, sigma=parameters.sigma * weight)


def conditional_mean(
    log_spots: ArrayLike,
    values: ArrayLike,
    nodes: ArrayLike,
    *,
    bandwidth: float,
    least: int,
) -> Array:
    r"""Return the mean of ``values`` given the log-spot, at each node (Nadaraya-Watson).

    Each value weighs :math:`(1 - u^2)^2`, :math:`u` its distance from the node in bandwidths,
    and nothing beyond one bandwidth. A window with fewer than ``least`` values is widened to
    the nearest ``least``. The result is always inside the range of the values it averages.

    Parameters
    ----------
    log_spots, values
        One of each per path.
    nodes
        The log-spots at which the mean is wanted.
    bandwidth
        The window's half-width in log-spot, above zero.
    least
        The fewest values in a window, at least 1; all of them when there are fewer.
    """
    x, y = np.asarray(log_spots, dtype=float), np.asarray(values, dtype=float)
    at = np.asarray(nodes, dtype=float)
    if x.ndim != 1 or x.size == 0:
        raise ValidationError("a conditional mean needs at least one log-spot, in one dimension")
    if y.shape != x.shape:
        raise ValidationError(f"one value per log-spot is needed, got {y.shape} and {x.shape}")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y)) and np.all(np.isfinite(at))):
        raise ValidationError("a conditional mean needs finite numbers")
    if not (math.isfinite(bandwidth) and bandwidth > 0):
        raise ValidationError(f"the bandwidth must be above zero, got {bandwidth}")
    if least < 1:
        raise ValidationError(f"least must be at least 1, got {least}")
    order = np.argsort(x, kind="stable")
    x, y = x[order], y[order]
    few = min(least, x.size)
    starts = np.searchsorted(x, at - bandwidth, side="left")
    ends = np.searchsorted(x, at + bandwidth, side="right")
    out = np.empty(at.size)
    for j, (node, a, b) in enumerate(zip(at, starts, ends, strict=True)):
        width = bandwidth
        if b - a < few:
            middle = int(np.searchsorted(x, node))
            near = np.sort(np.abs(x[max(0, middle - few) : middle + few] - node))
            # just beyond the last of them, so that it keeps some weight
            width = max(float(near[few - 1]) * 1.01, bandwidth)
            a = np.searchsorted(x, node - width, side="left")
            b = np.searchsorted(x, node + width, side="right")
        weight = (1.0 - ((x[a:b] - node) / width) ** 2) ** 2
        out[j] = float(weight @ y[a:b]) / float(weight.sum())
    return out


def leverage_times(
    model: LocalVolatility,
    expiries: Sequence[float],
    *,
    steps_per_year: int,
    steps_between_expiries: int,
) -> Array:
    """Return a time grid from 0 to the last of ``expiries``, for a leverage and its bias.

    Every expiry of the surface before that, and each of ``expiries``, is a node. An interval
    between two of them takes ``steps_per_year`` in proportion to its length, at least
    ``steps_between_expiries``, and an even number: every other time is a grid too, with steps
    twice as long. Equal steps for the whole life would leave the first month too few.
    """
    if not expiries:
        raise ValidationError("a time grid needs at least one expiry")
    last = model.surface.expiries[-1]
    for t in expiries:
        if not (math.isfinite(t) and t > 0):
            raise ValidationError(f"an expiry must be above zero, got {t}")
        if t > last + _SAME_TIME:
            raise ValidationError(f"the expiry {t:g} is beyond the surface's last, {last:g}")
    if steps_per_year < 1:
        raise ValidationError(f"steps_per_year must be at least 1, got {steps_per_year}")
    if steps_between_expiries < 2:
        raise ValidationError(
            f"steps_between_expiries must be at least 2, got {steps_between_expiries}"
        )
    end = max(expiries)
    edges = [0.0]
    for t in sorted({*expiries, *(e for e in model.surface.expiries if e < end)}):
        if t - edges[-1] > _SAME_TIME:
            edges.append(float(t))
    pieces = []
    for a, b in itertools.pairwise(edges):
        count = max(steps_between_expiries, math.ceil(steps_per_year * (b - a) - 1e-9))
        count += count % 2
        pieces.append(np.linspace(a, b, count + 1)[:-1])
    return np.concatenate([*pieces, [edges[-1]]])


@dataclass(frozen=True)
class Leverage:
    """A leverage function found by particles, held still on each step.

    ``times`` are the steps' ends, from 0. Before step ``i``, from ``times[i]`` to ``times[i +
    1]``, ``variances[i]`` is the mean variance over the step given the log-spot, at
    ``log_spots[i]``. ``draws`` is how many normals were summed for a step: 2 for the run with
    half the steps.
    """

    model: LocalVolatility
    parameters: HestonParameters
    times: Array
    log_spots: tuple[Array, ...]
    variances: tuple[Array, ...]
    particles: int
    draws: int

    def _middle(self, step: int) -> float:
        return 0.5 * float(self.times[step] + self.times[step + 1])

    def _step_to(self, time: float) -> int:
        if not 0.0 < time <= float(self.times[-1]) + _SAME_TIME:
            raise ValidationError(
                f"the leverage is known up to {float(self.times[-1]):g} years, got {time}"
            )
        return max(int(np.searchsorted(self.times, time - _SAME_TIME, side="left")) - 1, 0)

    def conditional_variance(self, spots: ArrayLike, step: int) -> Array:
        """Return the mean variance over ``step`` given each spot; constant beyond the nodes."""
        x = np.log(np.asarray(spots, dtype=float))
        return np.asarray(np.interp(x, self.log_spots[step], self.variances[step]), dtype=float)

    def at(self, spots: ArrayLike, step: int) -> Array:
        """Return the leverage at each spot during ``step``."""
        local = self.model.variance(spots, self._middle(step))
        return np.asarray(np.sqrt(local / self.conditional_variance(spots, step)), dtype=float)

    def at_time(self, spots: ArrayLike, time: float) -> Array:
        """Return the leverage at each spot, on the step that ends at or holds ``time``."""
        return self.at(spots, self._step_to(time))

    def range_at(self, time: float) -> tuple[float, float]:
        """Return the spots between which that step's leverage comes from the particles.

        From 0 to infinity where every path has the same variance: the leverage needs none.
        """
        nodes = self.log_spots[self._step_to(time)]
        if nodes.size == 1:
            return 0.0, math.inf
        return math.exp(float(nodes[0])), math.exp(float(nodes[-1]))


def _generator(seed: int | np.random.SeedSequence) -> np.random.Generator:
    if isinstance(seed, bool) or not isinstance(seed, int | np.random.SeedSequence):
        raise ValidationError(f"the seed must be a whole number, got {seed!r}")
    if isinstance(seed, int) and seed < 0:
        raise ValidationError(f"the seed must not be below zero, got {seed}")
    return np.random.default_rng(seed)


def _normals(rng: np.random.Generator, paths: int, draws: int) -> tuple[Array, Array]:
    """Return a step's two normals per path, in antithetic pairs; ``draws`` summed to one."""
    z = rng.standard_normal((2, paths // 2))
    if draws == 2:
        z = (z + rng.standard_normal((2, paths // 2))) / math.sqrt(2.0)
    return np.concatenate([z[0], -z[0]]), np.concatenate([z[1], -z[1]])


def _drift(model: LocalVolatility, start: float, end: float) -> float:
    return math.log(model.forward(end) / model.forward(start))


def calibrate_leverage(
    model: LocalVolatility,
    parameters: HestonParameters,
    *,
    times: ArrayLike,
    particles: int,
    seed: int | np.random.SeedSequence,
    halved: bool = False,
) -> Leverage:
    """Return the leverage that reprices ``model``'s surface, by particles (see the module).

    Parameters
    ----------
    model
        The local volatility, with its spot and carry.
    parameters
        Heston's, the volatility of variance already mixed (:func:`mixed_parameters`).
    times
        The steps' ends, from 0 and increasing (:func:`leverage_times`).
    particles
        The paths that move together, at least :data:`MIN_PARTICLES` and even.
    seed
        A non-negative integer or a :class:`numpy.random.SeedSequence`.
    halved
        Whether to take every other time, driven by the same random numbers summed in pairs:
        the run that measures the bias.
    """
    grid = np.asarray(times, dtype=float)
    if grid.ndim != 1 or grid.size < 2 or grid[0] != 0.0:
        raise ValidationError("the times must start at 0 and have at least one step")
    if not np.all(np.diff(grid) > 0):
        raise ValidationError("the times must be increasing")
    last = model.surface.expiries[-1]
    if grid[-1] > last + _SAME_TIME:
        raise ValidationError(
            f"the time {grid[-1]:g} is beyond the surface's last expiry, {last:g}"
        )
    if particles < MIN_PARTICLES:
        raise ValidationError(f"particles must be at least {MIN_PARTICLES}, got {particles}")
    if particles % 2:
        raise ValidationError(f"particles must be even (antithetic pairs), got {particles}")
    if halved:
        steps = np.diff(grid)
        if steps.size % 2 or not np.allclose(steps[::2], steps[1::2], rtol=1e-6, atol=0):
            raise ValidationError("half the steps need times that come in pairs of equal steps")
        grid = grid[::2]
    rng, draws = _generator(seed), 2 if halved else 1
    p = parameters
    x, v = np.full(particles, math.log(model.spot)), np.full(particles, p.v0)
    found: tuple[list[Array], list[Array]] = ([], [])
    for n in range(grid.size - 1):
        start, end = float(grid[n]), float(grid[n + 1])
        dt = end - start
        expected = p.theta + (v - p.theta) * -math.expm1(-p.kappa * dt) / (p.kappa * dt)
        if n == 0 or p.sigma == 0:  # every path has the same variance
            nodes, means = x[:1], expected[:1]
        else:
            low, high = np.quantile(x, [TAIL, 1.0 - TAIL])
            nodes = np.linspace(low, high, NODES)
            width = BANDWIDTH * float(x.std()) * particles**-0.2
            means = conditional_mean(x, expected, nodes, bandwidth=width, least=LEAST)
        found[0].append(nodes.copy())
        found[1].append(means.copy())
        if n == grid.size - 2:
            break  # the last step's leverage is known; the particles need not take it
        local = model.variance(np.exp(x), 0.5 * (start + end))
        zv, zx = _normals(rng, particles, draws)
        out = heston_step(x, v, step=dt, drift=_drift(model, start, end), parameters=p,
                          scheme="qe_m", z_variance=zv, z_spot=zx,
                          leverage=np.sqrt(local / np.interp(x, nodes, means)))  # fmt: skip
        x, v = out.log_spot, out.variance
    return Leverage(model, p, grid, tuple(found[0]), tuple(found[1]), particles, draws)


# Values --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class LeverageOption:
    """A European option, or one with a single barrier watched continuously, without rebate.

    ``time`` is its expiry in years; ``barrier`` is ``(kind, level)``.
    """

    option_type: OptionType
    strike: float
    time: float
    barrier: tuple[BarrierKind, float] | None = None

    def __post_init__(self) -> None:
        """Refuse a strike, a time or a level that is not above zero."""
        level = self.barrier[1] if self.barrier else 1.0
        for name, value in (("strike", self.strike), ("time", self.time), ("barrier level", level)):
            if not (math.isfinite(value) and value > 0):
                raise ValidationError(f"the {name} must be above zero, got {value}")

    def check(self, model: LocalVolatility) -> None:
        """Refuse an expiry beyond ``model``'s surface, and a barrier the spot has reached."""
        last = model.surface.expiries[-1]
        if self.time > last + _SAME_TIME:
            raise ValidationError(
                f"the expiry {self.time:g} is beyond the surface's last, {last:g}"
            )
        if self.barrier is not None:
            kind, level = self.barrier
            if (model.spot <= level) if kind.down else (model.spot >= level):
                raise ValidationError(
                    f"the spot {model.spot} is at or beyond the barrier {level}: knocked out or "
                    "in already"
                )


@dataclass(frozen=True)
class LeverageValue:
    """An option's value on new paths, with the leverage frozen.

    ``price`` has the discounted price as its control, whose mean the scheme keeps exactly;
    ``bias`` is this run less the one with half the steps, path by path: an estimate of the
    latter's discretisation error, the leverage's included.
    """

    price: Estimate
    bias: Estimate


def _estimate(values: Array, control: Array | None = None, mean: float | None = None) -> Estimate:
    found, error, _ = sample_estimate(values, antithetic=True, control=control, control_mean=mean)
    plain = float(np.var(values, ddof=1)) / values.size
    return Estimate(found, error, "mean", None, plain / error**2 if error > 0 else math.nan)


def _walk(leverage: Leverage, options: Sequence[LeverageOption], paths: int,
          seed: int | np.random.SeedSequence) -> list[tuple[Array, Array]]:  # fmt: skip
    """Return each option's undiscounted payoff on every path, and the spot at its expiry."""
    grid, rng = leverage.times, _generator(seed)
    ends = []
    for option in options:
        node = int(np.argmin(np.abs(grid - option.time)))
        if abs(float(grid[node]) - option.time) > _SAME_TIME:
            raise ValidationError(f"the leverage's grid has no node at a time of {option.time:g}")
        ends.append(node)
    out = [(np.empty(paths), np.empty(paths)) for _ in options]
    half = paths // 2
    for first in range(0, half, _BLOCK // 2):
        size = min(_BLOCK // 2, half - first)
        found = _walk_block(leverage, options, ends, 2 * size, rng)
        for (pays, spots), (pay, spot) in zip(out, found, strict=True):
            for start, part in ((first, slice(0, size)), (half + first, slice(size, None))):
                pays[start : start + size] = pay[part]  # a path and its pair stay half apart
                spots[start : start + size] = spot[part]
    return out


def _walk_block(leverage: Leverage, options: Sequence[LeverageOption], ends: list[int],
                paths: int, rng: np.random.Generator) -> list[tuple[Array, Array]]:  # fmt: skip
    """Return :func:`_walk`'s arrays for one block of paths."""
    model, grid = leverage.model, leverage.times
    x = np.full(paths, math.log(model.spot))
    v = np.full(paths, leverage.parameters.v0)
    alive = {b: np.ones(paths) for o in options if (b := o.barrier) is not None}
    until = {b: max(e for o, e in zip(options, ends, strict=True) if o.barrier == b) for b in alive}
    out: dict[int, tuple[Array, Array]] = {}
    for n in range(max(ends)):
        start, end = float(grid[n]), float(grid[n + 1])
        zv, zx = _normals(rng, paths, leverage.draws)
        moved = heston_step(x, v, step=end - start, drift=_drift(model, start, end),
                            parameters=leverage.parameters, scheme="qe_m", z_variance=zv,
                            z_spot=zx, leverage=leverage.at(np.exp(x), n))  # fmt: skip
        for key, survival in alive.items():
            if n < until[key]:
                survival *= _survival(x, moved.log_spot, math.log(key[1]), moved.integrated,
                                      key[0].down)  # fmt: skip
        x, v = moved.log_spot, moved.variance
        if n + 1 in ends:
            spot = np.exp(x)
            for i, option in enumerate(options):
                if ends[i] != n + 1:
                    continue
                sign = 1.0 if option.option_type is OptionType.CALL else -1.0
                pay = np.maximum(sign * (spot - option.strike), 0.0)
                if option.barrier is not None:
                    kept = alive[option.barrier]
                    pay = pay * (kept if option.barrier[0].knock_out else 1.0 - kept)
                out[i] = (pay, spot)
    return [out[i] for i in range(len(options))]


def leverage_values(
    options: Sequence[LeverageOption],
    *,
    fine: Leverage,
    coarse: Leverage,
    paths: int,
    seed: int | np.random.SeedSequence,
) -> tuple[LeverageValue, ...]:
    """Return every option's value on the same new paths, with its bias (see the module).

    Parameters
    ----------
    options
        What to value; each expiry must be a time of ``coarse``'s grid.
    fine, coarse
        The leverage, and the one with half the steps (``halved=True``) on the same times.
    paths
        Even (antithetic pairs), at least 4.
    seed
        Not the calibration's: the paths must be independent of the particles.
    """
    if not options:
        raise ValidationError("give at least one option to value")
    if paths < 4 or paths % 2:
        raise ValidationError(f"paths must be even and at least 4, got {paths}")
    if (fine.draws, coarse.draws) != (1, 2) or not np.array_equal(fine.times[::2], coarse.times):
        raise ValidationError("coarse must be the same leverage with half the steps of fine")
    model = fine.model
    for option in options:
        option.check(model)
    out = []
    for option, (pay, spot), (half, _) in zip(options, _walk(fine, options, paths, seed),
                                              _walk(coarse, options, paths, seed),
                                              strict=True):  # fmt: skip
        d = model.discount(option.time)
        out.append(LeverageValue(_estimate(d * pay, d * spot, d * model.forward(option.time)),
                                 _estimate(d * pay - d * half)))  # fmt: skip
    return tuple(out)


# The guard -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class RepricingError:
    """One of the surface's own options, valued by the model.

    ``deviations`` is the strike's distance from the forward in at-the-money standard
    deviations. ``error`` is the model's implied volatility less the surface's, and
    ``standard_error`` the paths' noise in it; both are fractions, and the error is NaN where the
    model's price has no implied volatility.
    """

    time: float
    strike: float
    deviations: float
    surface_volatility: float
    model_volatility: float
    error: float
    standard_error: float


def _deviation(model: LocalVolatility, time: float) -> float:
    forward = model.forward(time)
    return float(model.implied_volatility(forward, time)) * math.sqrt(time)


def repricing_options(model: LocalVolatility, until: float) -> tuple[LeverageOption, ...]:
    """Return the guard's options: each of the surface's expiries before ``until``, and it.

    At each, the out-of-the-money option at every one of :data:`DEVIATIONS`.
    """
    times = [e for e in model.surface.expiries if e < until - _SAME_TIME]
    out = []
    for t in (*times, until):
        forward, width = model.forward(t), _deviation(model, t)
        for d in DEVIATIONS:
            kind = OptionType.PUT if d < 0 else OptionType.CALL
            out.append(LeverageOption(kind, forward * math.exp(d * width), t))
    return tuple(out)


def repricing_errors(model: LocalVolatility, options: Sequence[LeverageOption],
                     values: Sequence[LeverageValue]) -> tuple[RepricingError, ...]:  # fmt: skip
    """Return each option's error against the surface, in implied volatility."""
    out = []
    for option, value in zip(options, values, strict=True):
        if option.barrier is not None:
            raise ValidationError("the surface prices options without a barrier only")
        t, strike = option.time, option.strike
        forward, discount = model.forward(t), model.discount(t)
        surface = float(model.implied_volatility(strike, t))
        vega = black76_value(option.option_type, forward=forward, strike=strike, time=t,
                             rate=-math.log(discount) / t, volatility=surface).vega  # fmt: skip
        try:
            found = black76_implied_volatility(value.price.value, option.option_type,
                                               forward=forward, strike=strike, time=t,
                                               discount=discount)  # fmt: skip
        except ValidationError:
            found = math.nan
        deviations = round(math.log(strike / forward) / _deviation(model, t), 9)
        out.append(RepricingError(t, strike, deviations, surface, found, found - surface,
                                  value.price.standard_error / vega))  # fmt: skip
    return tuple(out)


def within_limit(errors: Sequence[RepricingError], limit: float) -> bool:
    """Return whether every error, plus two standard errors, is within ``limit``.

    An option without an implied volatility fails.
    """
    if not errors:
        raise ValidationError("the guard needs at least one repriced option")
    return all(abs(e.error) + 2.0 * e.standard_error <= limit for e in errors)
