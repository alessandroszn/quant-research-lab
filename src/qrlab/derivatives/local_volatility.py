r"""Local volatility from an implied surface (design note 17.5, step 17.5b).

**Dupire in total implied variance** (Gatheral 2006, ch. 1, local volatility in terms of
implied volatility): with :math:`k = \ln(K/F(T))` and :math:`w(k, T)` the surface's total
implied variance,

.. math::

    \sigma_{loc}^2(K, T) = \frac{\partial_T w}{g(k)}, \qquad
    g = \Big(1 - \frac{k w'}{2w}\Big)^2 - \frac{w'^2}{4}\Big(\frac1w + \frac14\Big)
    + \frac{w''}{2},

the derivatives in :math:`k` taken at fixed :math:`T` and :math:`\partial_T` at fixed
:math:`k`. The denominator is the density factor of the butterfly check, Gatheral's
:math:`1 - \tfrac{k}{w}w' + \tfrac14(-\tfrac14 - \tfrac1w + \tfrac{k^2}{w^2})w'^2 +
\tfrac12 w''` written out. It holds with deterministic rates and proportional dividends.
Calendar arbitrage makes the numerator negative, butterfly arbitrage the denominator; either
way local volatility is not defined there, and :meth:`LocalVolatility.variance` refuses the
point, naming it and the condition. It never clips.

**The carry** is piecewise between the surface's expiries: a discount factor and a forward
at each expiry give a constant rate :math:`r` and yield :math:`q` on each interval, so
:math:`D(t)` and :math:`F(t)` are exponential between them. As in the surface, an expiry
belongs to the interval after it, and the last expiry to the last interval.

**The grid** (:func:`local_vol_grid`) is 17.2's Crank-Nicolson on the log-spot with
coefficients by node and by step: :math:`\sigma_{loc}` at every node at the step's midpoint
in time, :math:`r` and :math:`q` by step. The time grid puts a node on every expiry before the
contract's, so no step straddles one, and starts with two implicit half steps (Rannacher).
It spans ``width`` times :math:`\sigma_{ATM}\sqrt T` either side of the spot, the
at-the-money implied volatility at the contract's expiry. Barriers (continuous, no rebate,
knock-ins by in-out parity) and digitals are as in 17.2 and 17.4b. On a flat surface it is
17.2's grid, to rounding.

**Vega** is labelled: a parallel shift :math:`h` of the implied surface's volatility,
:math:`w_h = (\sqrt w + h\sqrt T)^2`, with its derivatives in closed form, then Dupire again,
on the same nodes; a central difference.

**Monte Carlo** (:func:`local_vol_monte_carlo`), vanilla only, is log-Euler,

.. math::

    \ln S_{n+1} = \ln S_n + (r - q - \tfrac12\sigma_n^2)\Delta t + \sigma_n \Delta W_n,
    \qquad \sigma_n = \sigma_{loc}(S_n, t_n + \Delta t/2),

a weak scheme with a bias of order :math:`\Delta t`. Since :math:`\sigma_n` is known at
:math:`t_n`, the discounted spot is a martingale on the steps, so :math:`E[S_N] = F(T)`
exactly. The bias is measured by halving the step: the same Brownian increments, summed in
pairs, drive a path with half the steps, and the run reports both and their difference.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import solve_banded

from qrlab.core.errors import ValidationError
from qrlab.derivatives.contracts import (
    BarrierKind,
    Digital,
    ExerciseStyle,
    OptionType,
)
from qrlab.derivatives.market import finite
from qrlab.derivatives.monte_carlo import Estimate, sample_estimate
from qrlab.derivatives.pde import (
    MIN_SPOT_STEPS,
    MIN_TIME_STEPS,
    _digital_payoff,
    _grid,
    _payoff,
)
from qrlab.derivatives.surface import VolSurface, density_factor

__all__ = [
    "VEGA_SHIFT",
    "LocalVolGridValue",
    "LocalVolMonteCarlo",
    "LocalVolatility",
    "local_vol_grid",
    "local_vol_monte_carlo",
    "time_nodes",
]

Array = NDArray[np.float64]

VEGA_SHIFT = 1e-4
"""The parallel shift of implied volatility for vega, either side."""


def _positive(value: float, name: str) -> float:
    if not (math.isfinite(value) and value > 0):
        raise ValidationError(f"{name} must be above zero, got {value}")
    return float(value)


@dataclass(frozen=True)
class LocalVolatility:
    r"""Dupire's local volatility from a surface, a spot and the carry at each expiry.

    Parameters
    ----------
    surface
        The implied surface, on its expiries in years from its own valuation date.
    spot
        The spot on that date.
    discounts, forwards
        The discount factor and the forward at each of the surface's expiries, in order.
    shift
        A parallel shift of the surface's implied volatility (for vega); zero by default.
    """

    surface: VolSurface
    spot: float
    discounts: tuple[float, ...]
    forwards: tuple[float, ...]
    shift: float = 0.0

    def __post_init__(self) -> None:
        """Check the carry: one positive discount factor and forward per expiry."""
        _positive(self.spot, "spot")
        n = len(self.surface.slices)
        for name, values in (("discounts", self.discounts), ("forwards", self.forwards)):
            if len(values) != n:
                raise ValidationError(f"{name} needs one value per expiry ({n}), got {len(values)}")
            for value in values:
                _positive(value, name)
        object.__setattr__(self, "discounts", tuple(float(v) for v in self.discounts))
        object.__setattr__(self, "forwards", tuple(float(v) for v in self.forwards))
        object.__setattr__(self, "shift", finite(self.shift, "shift"))

    @classmethod
    def flat_carry(cls, surface: VolSurface, *, spot: float, rate: float,
                   dividend_yield: float, shift: float = 0.0) -> LocalVolatility:  # fmt: skip
        r"""Return the local volatility with one rate and one yield: :math:`F = S e^{(r-q)T}`."""
        r, q = finite(rate, "rate"), finite(dividend_yield, "dividend_yield")
        times = surface.expiries
        return cls(surface=surface, spot=spot,
                   discounts=tuple(math.exp(-r * t) for t in times),
                   forwards=tuple(spot * math.exp((r - q) * t) for t in times),
                   shift=shift)  # fmt: skip

    def shifted(self, shift: float) -> LocalVolatility:
        """Return the same model with the implied surface shifted by ``shift`` in volatility."""
        return replace(self, shift=shift)

    def _interval(self, time: float) -> int:
        t = finite(time, "time")
        last = self.surface.expiries[-1]
        if t < 0.0 or t > last:
            raise ValidationError(
                f"time {t:g} is outside the surface, from 0 to its last expiry, {last:g}"
            )
        index = int(np.searchsorted(np.array(self.surface.expiries), t, side="right"))
        return min(index, len(self.surface.slices) - 1)

    def _start(self, i: int) -> tuple[float, float, float]:
        """Return the interval's start: (time, discount factor, forward)."""
        if i == 0:
            return 0.0, 1.0, self.spot
        return self.surface.expiries[i - 1], self.discounts[i - 1], self.forwards[i - 1]

    def rates(self, time: float) -> tuple[float, float]:
        """Return the rate and the dividend yield on the interval that holds ``time``."""
        i = self._interval(time)
        t0, d0, f0 = self._start(i)
        span = self.surface.expiries[i] - t0
        rate = math.log(d0 / self.discounts[i]) / span
        carry = math.log(self.forwards[i] / f0) / span
        return rate, rate - carry

    def discount(self, time: float) -> float:
        """Return the discount factor from the surface's date to ``time``."""
        i = self._interval(time)
        t0, d0, _ = self._start(i)
        return d0 * math.exp(-self.rates(time)[0] * (time - t0))

    def forward(self, time: float) -> float:
        """Return the forward to ``time``."""
        i = self._interval(time)
        t0, _, f0 = self._start(i)
        rate, dividend_yield = self.rates(time)
        return f0 * math.exp((rate - dividend_yield) * (time - t0))

    def implied_volatility(self, strike: ArrayLike, time: float) -> Array:
        """Return the (shifted) surface's implied volatility at ``strike`` and ``time``."""
        k = np.log(_spots(strike, "strike") / self.forward(time))
        out: Array = self.surface.implied_volatility(k, time) + self.shift
        return out

    def variance(self, spot: ArrayLike, time: float) -> Array:
        r"""Return :math:`\sigma_{loc}^2` at each ``spot`` and at ``time`` (module note).

        Refused at a point with calendar arbitrage (the numerator below zero) or butterfly
        arbitrage (the density factor not above zero), and at a time not above zero or
        beyond the last expiry.
        """
        t = finite(time, "time")
        if t <= 0.0:
            raise ValidationError(
                f"local volatility is defined after the surface's date: time must be above "
                f"zero, got {time}"
            )
        self._interval(t)
        s = _spots(spot, "spot")
        k = np.log(s / self.forward(t))
        d = self.surface.variance_derivatives(k, t)
        w, slope, curvature, time_slope = (d.total_variance, d.slope, d.curvature,
                                           d.time_slope)  # fmt: skip
        if self.shift != 0.0:
            w, slope, curvature, time_slope = self._shift(k, t, w, slope, curvature, time_slope)
        factor = density_factor(k, w, slope, curvature)
        bad = (time_slope < 0.0) | ~(factor > 0.0)
        if np.any(bad):
            j = int(np.argmax(bad))
            where = (f"at spot {float(s.flat[j]):.6g} and time {t:g} (log-moneyness "
                     f"{float(k.flat[j]):.6f}, {self._between(t)})")  # fmt: skip
            slope_t = float(time_slope.flat[j])
            if slope_t < 0.0:
                raise ValidationError(
                    f"local volatility is not defined {where}: calendar arbitrage, total "
                    f"variance falls with the expiry there (dw/dT = {slope_t:.6g})"
                )
            raise ValidationError(
                f"local volatility is not defined {where}: butterfly arbitrage, the density "
                f"factor g = {float(factor.flat[j]):.6g} is not above zero"
            )
        out: Array = time_slope / factor
        return out

    def volatility(self, spot: ArrayLike, time: float) -> Array:
        r"""Return :math:`\sigma_{loc}` at each ``spot`` and at ``time``."""
        out: Array = np.sqrt(self.variance(spot, time))
        return out

    def _between(self, t: float) -> str:
        times = self.surface.expiries
        if len(times) == 1 or t < times[0]:
            return f"up to the first expiry, {times[0]:g}"
        i = min(int(np.searchsorted(np.array(times), t, side="right")) - 1, len(times) - 2)
        return f"between the expiries {times[i]:g} and {times[i + 1]:g}"

    def _shift(self, k: Array, t: float, w: Array, slope: Array, curvature: Array,
               time_slope: Array) -> tuple[Array, Array, Array, Array]:  # fmt: skip
        r"""Return :math:`w_h = (\sqrt w + h\sqrt T)^2` and its derivatives (module note)."""
        h = self.shift
        if np.any(w <= 0.0):
            raise ValidationError("a shift of implied volatility needs total variance above zero")
        root = np.sqrt(w)
        u = root + h * math.sqrt(t)
        if np.any(u <= 0.0):
            raise ValidationError(
                f"the shift {h:g} takes implied volatility to zero or below at time {t:g}"
            )
        shifted_slope = u * slope / root
        shifted_curvature = (slope**2 / (2 * w) + u * curvature / root
                             - u * slope**2 / (2 * w * root))  # fmt: skip
        shifted_time = u * (time_slope / root + h / math.sqrt(t))
        return u**2, shifted_slope, shifted_curvature, shifted_time


def _spots(values: ArrayLike, name: str) -> Array:
    out = np.asarray(values, dtype=float)
    if not np.all(np.isfinite(out)) or np.any(out <= 0.0):
        raise ValidationError(f"every {name} must be finite and above zero")
    return out


def time_nodes(time: float, steps: int, expiries: tuple[float, ...]) -> Array:
    """Return ``steps + 1`` times from 0 to ``time`` with a node on every expiry before it.

    The steps are shared among the intervals in proportion to their length, at least one
    each (largest remainders); within an interval they are equal.
    """
    t = _positive(time, "time")
    cuts = [e for e in expiries if 1e-12 < e < t - 1e-12]
    edges = np.array([0.0, *cuts, t])
    lengths = np.diff(edges)
    if steps < lengths.size:
        raise ValidationError(
            f"{steps} time steps cannot put a node on each of the {lengths.size - 1} expiries "
            f"before {t:g}: use at least {lengths.size}"
        )
    exact = steps * lengths / t
    counts = np.maximum(np.floor(exact).astype(int), 1)
    while counts.sum() > steps:  # when short intervals were raised to one step
        counts[int(np.argmax(np.where(counts > 1, counts - exact, -np.inf)))] -= 1
    order = np.argsort(-(exact - counts), kind="stable")
    for i in order[: steps - int(counts.sum())]:
        counts[i] += 1
    pieces = [np.linspace(a, b, n + 1)[:-1] for a, b, n in zip(edges[:-1], edges[1:], counts,
                                                                strict=True)]  # fmt: skip
    return np.concatenate([*pieces, [t]])


@dataclass(frozen=True)
class LocalVolGridValue:
    """A value on the local-volatility grid, with its Greeks (theta per year).

    Delta, gamma and theta come from the grid; ``vega`` is a parallel shift of the implied
    surface's volatility by :data:`VEGA_SHIFT` either side, on the same nodes (module note),
    or NaN when not asked for.
    """

    price: float
    delta: float
    gamma: float
    theta: float
    vega: float
    spot_steps: int
    time_steps: int


def local_vol_grid(
    option_type: OptionType,
    *,
    model: LocalVolatility,
    strike: float,
    time: float,
    spot_steps: int,
    time_steps: int,
    exercise: ExerciseStyle = ExerciseStyle.EUROPEAN,
    barrier: tuple[BarrierKind, float] | None = None,
    digital: Digital | None = None,
    width: float = 5.0,
    vega: bool = True,
) -> LocalVolGridValue:
    """Return an option's value under local volatility on a Crank-Nicolson grid.

    Parameters
    ----------
    option_type
        Call or put.
    model
        The local volatility, with its spot and carry.
    strike, time
        Above zero; ``time`` in years, at most the surface's last expiry.
    spot_steps, time_steps
        The grid's intervals in log-spot and in time; the time steps include a node on every
        expiry before ``time``.
    exercise
        European only: American exercise under local volatility is out of this phase.
    barrier
        Optional ``(kind, level)``, monitored continuously, no rebate.
    digital
        Optional: a digital payoff in place of the vanilla one; no barrier.
    width
        The grid's half-width in at-the-money standard deviations, when no barrier bounds it.
    vega
        Whether to value the two shifted surfaces for vega.
    """
    k = _positive(strike, "strike")
    t = _positive(time, "time")
    _positive(width, "width")
    last = model.surface.expiries[-1]
    if t > last:
        raise ValidationError(
            f"the contract's expiry {t:g} is beyond the surface's last, {last:g}: the surface "
            "does not extrapolate"
        )
    if exercise is ExerciseStyle.AMERICAN:
        raise ValidationError(
            "American exercise under local volatility is out of this phase (17.5): European only"
        )
    if spot_steps < MIN_SPOT_STEPS:
        raise ValidationError(f"a grid needs at least {MIN_SPOT_STEPS} spot steps")
    if time_steps < MIN_TIME_STEPS:
        raise ValidationError(f"a grid needs at least {MIN_TIME_STEPS} time steps")
    if digital is not None and barrier is not None:
        raise ValidationError("a barrier on a digital option is out of scope (17.4)")
    if barrier is not None:
        kind, level = barrier
        _positive(level, "the barrier level")
        if (kind.down and model.spot <= level) or (not kind.down and model.spot >= level):
            raise ValidationError(
                f"the spot {model.spot} is at or beyond its barrier {level}: the option is "
                "knocked out or in already"
            )
    nodes = time_nodes(t, time_steps, model.surface.expiries)
    atm = float(model.surface.implied_volatility(0.0, t))
    half = width * atm * math.sqrt(t)

    def value(m: LocalVolatility) -> tuple[float, float, float, float]:
        if barrier is not None and not barrier[0].knock_out:
            out = BarrierKind.DOWN_AND_OUT if barrier[0].down else BarrierKind.UP_AND_OUT
            plain = _solve(option_type, m, k, nodes, spot_steps, None, None, half)
            knocked = _solve(option_type, m, k, nodes, spot_steps, (out, barrier[1]), None, half)
            return (plain[0] - knocked[0], plain[1] - knocked[1], plain[2] - knocked[2],
                    plain[3] - knocked[3])  # fmt: skip
        return _solve(option_type, m, k, nodes, spot_steps, barrier, digital, half)

    price, delta, gamma, theta = value(model)
    sensitivity = math.nan
    if vega:
        up = value(model.shifted(model.shift + VEGA_SHIFT))[0]
        down = value(model.shifted(model.shift - VEGA_SHIFT))[0]
        sensitivity = (up - down) / (2 * VEGA_SHIFT)
    return LocalVolGridValue(price, delta, gamma, theta, sensitivity, spot_steps,
                             nodes.size - 1)  # fmt: skip


def _solve(option_type: OptionType, model: LocalVolatility, strike: float, nodes: Array,
           spot_steps: int, barrier: tuple[BarrierKind, float] | None,
           digital: Digital | None, half: float) -> tuple[float, float, float, float]:  # fmt: skip
    """Return (price, delta, gamma, theta) on the grid; ``nodes`` are the times, from 0."""
    x, i0 = _grid(math.log(model.spot), half, spot_steps, barrier)
    dx = float(x[1] - x[0])
    s = np.exp(x)
    inside_spots = s[1:-1]
    expiry = float(nodes[-1])
    d_end, f_end = model.discount(expiry), model.forward(expiry)
    low_out = barrier is not None and barrier[0].down
    high_out = barrier is not None and not barrier[0].down
    call = option_type is OptionType.CALL
    values = (_payoff(option_type, s, strike) if digital is None
              else _digital_payoff(option_type, digital, x, dx, strike))  # fmt: skip
    if low_out:
        values[0] = 0.0
    if high_out:
        values[-1] = 0.0

    def edges(at: float) -> tuple[float, float]:
        cash = d_end / model.discount(at)  # a unit paid at expiry, valued at ``at``
        asset = cash * f_end / model.forward(at)  # the asset's share at expiry, at ``at``
        lo, hi = float(s[0]), float(s[-1])
        if digital is not None:

            def edge(spot: float) -> float:
                if (spot > strike) != call:
                    return 0.0
                return digital.amount * cash if digital.amount is not None else spot * asset

            return edge(lo), edge(hi)
        low, high = (0.0, hi * asset - strike * cash) if call else (strike * cash - lo * asset, 0.0)
        return (0.0 if low_out else low), (0.0 if high_out else high)

    def step(old: Array, start: float, end: float, theta: float) -> Array:
        """Step back from time ``start`` to the earlier ``end``."""
        h = start - end
        middle = 0.5 * (start + end)
        variance = model.variance(inside_spots, middle)
        rate, dividend_yield = model.rates(middle)
        a, b = 0.5 * variance, rate - dividend_yield - 0.5 * variance
        alpha = a / dx**2 - b / (2 * dx)
        beta = -2 * a / dx**2 - rate
        gamma = a / dx**2 + b / (2 * dx)
        if np.any(alpha <= 0) or np.any(gamma <= 0):
            raise ValidationError(
                "the drift dominates the grid's diffusion at some node, so the scheme is not "
                "monotone: use more spot steps"
            )
        low_new, high_new = edges(end)
        explicit = (1 - theta) * h
        rhs = old[1:-1] + explicit * (alpha * old[:-2] + beta * old[1:-1] + gamma * old[2:])
        rhs[0] += theta * h * alpha[0] * low_new
        rhs[-1] += theta * h * gamma[-1] * high_new
        band = np.zeros((3, inside_spots.size))
        band[0, 1:] = -theta * h * gamma[:-1]
        band[1, :] = 1 - theta * h * beta
        band[2, :-1] = -theta * h * alpha[1:]
        inner = np.asarray(solve_banded((1, 1), band, rhs), dtype=float)
        return np.concatenate([[low_new], inner, [high_new]])

    last, before = float(nodes[-1]), float(nodes[-2])
    middle = 0.5 * (last + before)
    values = step(values, last, middle, 1.0)  # Rannacher: two implicit half steps
    values = step(values, middle, before, 1.0)
    previous = values  # replaced in the loop, which runs at least once
    for j in range(nodes.size - 2, 0, -1):
        previous = values
        values = step(values, float(nodes[j]), float(nodes[j - 1]), 0.5)
    v_x = (values[i0 + 1] - values[i0 - 1]) / (2 * dx)
    v_xx = (values[i0 + 1] - 2 * values[i0] + values[i0 - 1]) / dx**2
    s0 = float(s[i0])
    theta_value = -(values[i0] - previous[i0]) / float(nodes[1] - nodes[0])
    return (float(values[i0]), float(v_x / s0), float((v_xx - v_x) / s0**2),
            float(theta_value))  # fmt: skip


@dataclass(frozen=True)
class LocalVolMonteCarlo:
    """A vanilla option's value by log-Euler under local volatility (module note).

    ``price`` is at ``steps`` time steps, ``coarse`` at half as many on the same Brownian
    increments, and ``bias`` their difference path by path: an estimate of the coarse run's
    discretisation bias, about twice the fine run's for a weak scheme of order one.
    """

    price: Estimate
    coarse: Estimate
    bias: Estimate
    steps: int
    paths: int
    antithetic: bool


def _estimate(values: Array, antithetic: bool) -> Estimate:
    mean, error, _ = sample_estimate(values, antithetic=antithetic)
    plain = float(np.var(values, ddof=1)) / values.size
    ratio = plain / error**2 if error > 0 else math.nan
    return Estimate(mean, error, "mean", None, ratio)


def local_vol_monte_carlo(
    option_type: OptionType,
    *,
    model: LocalVolatility,
    strike: float,
    time: float,
    paths: int,
    steps: int,
    rng: np.random.Generator,
    antithetic: bool = True,
) -> LocalVolMonteCarlo:
    r"""Return a European vanilla's value under local volatility by log-Euler paths.

    ``steps`` is even: the coarse run's ``steps / 2`` steps put a node on every expiry before
    ``time``, and the fine run halves each of them. The normals are drawn step by step, the
    antithetic half after the first at each step.
    """
    k = _positive(strike, "strike")
    t = _positive(time, "time")
    last = model.surface.expiries[-1]
    if t > last:
        raise ValidationError(
            f"the contract's expiry {t:g} is beyond the surface's last, {last:g}: the surface "
            "does not extrapolate"
        )
    if steps < 2 or steps % 2:
        raise ValidationError(f"steps must be even and at least 2, got {steps}")
    if paths < 2 or (antithetic and paths % 2):
        raise ValidationError(
            f"paths must be at least 2, and even with antithetic pairs, got {paths}"
        )
    coarse_nodes = time_nodes(t, steps // 2, model.surface.expiries)
    fine_nodes = np.empty(steps + 1)
    fine_nodes[0::2] = coarse_nodes
    fine_nodes[1::2] = 0.5 * (coarse_nodes[:-1] + coarse_nodes[1:])
    log_spot = math.log(model.spot)
    fine = np.full(paths, log_spot)
    coarse = np.full(paths, log_spot)
    pending = np.zeros(paths)
    for n in range(steps):
        start, end = float(fine_nodes[n]), float(fine_nodes[n + 1])
        if antithetic:
            z = rng.standard_normal(paths // 2)
            z = np.concatenate([z, -z])
        else:
            z = rng.standard_normal(paths)
        increment = math.sqrt(end - start) * z
        fine = _euler(model, fine, start, end, increment)
        pending = pending + increment
        if n % 2:
            coarse = _euler(model, coarse, float(fine_nodes[n - 1]), end, pending)
            pending = np.zeros(paths)
    sign = 1.0 if option_type is OptionType.CALL else -1.0
    d = model.discount(t)
    fine_payoff = d * np.maximum(sign * (np.exp(fine) - k), 0.0)
    coarse_payoff = d * np.maximum(sign * (np.exp(coarse) - k), 0.0)
    return LocalVolMonteCarlo(price=_estimate(fine_payoff, antithetic),
                              coarse=_estimate(coarse_payoff, antithetic),
                              bias=_estimate(fine_payoff - coarse_payoff, antithetic),
                              steps=steps, paths=paths, antithetic=antithetic)  # fmt: skip


def _euler(model: LocalVolatility, log_spot: Array, start: float, end: float,
           increment: Array) -> Array:  # fmt: skip
    middle = 0.5 * (start + end)
    variance = model.variance(np.exp(log_spot), middle)
    rate, dividend_yield = model.rates(middle)
    out: Array = (log_spot + (rate - dividend_yield - 0.5 * variance) * (end - start)
                  + np.sqrt(variance) * increment)  # fmt: skip
    return out
