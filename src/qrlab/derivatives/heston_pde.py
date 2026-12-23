r"""Heston's equation on a grid in the spot and the variance, by ADI schemes (note 21.1).

In log-spot :math:`x = \ln S`, variance :math:`v` and time to expiry :math:`\tau`, the value
solves

.. math::

    V_\tau = \tfrac12 v V_{xx} + \rho\sigma v V_{xv} + \tfrac12\sigma^2 v V_{vv}
        + (r - q - \tfrac12 v)V_x + \kappa(\theta - v)V_v - rV,

from the payoff at :math:`\tau = 0`. European options have a characteristic function
(:mod:`qrlab.derivatives.heston`); the grid is for what that cannot value, barriers first.

**The edges:**

- in x, far from the strike, the European asymptotes; a barrier is the grid's edge exactly,
  and the value there is zero (no rebate, watched continuously);
- at :math:`v = 0` nothing is imposed: the equation itself holds, and only the drift
  :math:`\kappa\theta V_v` is left of the variance's terms, by three forward points;
- at the highest variance, the equation with :math:`V_{vv} = 0` and without the mixed
  derivative, the drift by three backward points. The usual :math:`V_v = 0` is wrong when the
  grid ends close to :math:`v_0`, which a small :math:`\sigma` makes it do.

**The nodes:**

- in x they reach :data:`SPOT_WIDTH` times :math:`\sqrt{c_2 + \sqrt{c_4}}` (the cumulants of
  :func:`~qrlab.derivatives.heston.heston_cumulants`) beyond the spot and the strike, at most
  :data:`MAX_LOG_WIDTH` in logs, on a sinh spacing dense at the strike, or at a barrier near
  the spot when the option is in the money there, since its payoff jumps at that barrier;
- in v they reach :math:`\max(v_0, \theta)` plus :data:`VARIANCE_DEVIATIONS` standard
  deviations of :math:`v_T` plus :data:`VARIANCE_TAILS` times
  :math:`\sigma^2(1 - e^{-\kappa T})/(2\kappa)`, the scale of its exponential tail, dense at
  zero. A range too short leaves an error that no refinement shows, so
  :func:`heston_pde_value` values every option again on a wider one;
- the spot and :math:`v_0` are nodes, unless they lie within half a cell of an edge; the value
  is then read off the parabola through the three nearest nodes.

**In the variance the differences are central,** except where the drift dominates: a central
weight on a neighbour would be negative, and the drift takes three points on the side it comes
from. Without it a small :math:`\sigma` makes the values explode. The payoff's kink is averaged
over the cell that holds the strike.

**The schemes** (In 't Hout and Foulon 2010, *ADI finite difference schemes for option pricing
in the Heston model with correlation*, eqs. (2.17), (2.18) and (2.20), from the 2007 preprint).
The operator is split in :math:`A_0`, the mixed derivative, always explicit; :math:`A_1`,
everything in x; :math:`A_2`, everything in v; :math:`rV` is shared equally by the last two.
With :math:`F = F_0 + F_1 + F_2` and a step :math:`h`,

.. math::

    Y_0 = U + hF(U), \qquad Y_j = Y_{j-1} + \theta h\,(F_j(Y_j) - F_j(U)), \quad j = 1, 2,

which is **Douglas** (:math:`\theta = \tfrac12`), of first order in time when
:math:`\rho \ne 0`. Two schemes add a second round, and are of second order:

- **Craig-Sneyd** (:math:`\theta = \tfrac12`) restarts from
  :math:`Y_0 + \tfrac12h(F_0(Y_2) - F_0(U))` with the same corrections;
- **Hundsdorfer-Verwer** (:math:`\theta = \tfrac12 + \tfrac{\sqrt3}6`) restarts from
  :math:`Y_0 + \tfrac12h(F(Y_2) - F(U))` and corrects against :math:`F_j(Y_2)`.

The first time step is two half steps of Douglas with :math:`\theta = 1`, which damp the
payoff's kink (the paper takes two implicit Euler steps, after Rannacher).

Delta, gamma and the derivative in :math:`v_0` come from the three nodes around the point, and
theta from the equation itself, per year.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.interpolate import CubicSpline
from scipy.linalg import lapack

from qrlab.core.errors import ValidationError
from qrlab.derivatives.contracts import (
    BarrierKind,
    ExerciseStyle,
    OptionContract,
    OptionType,
    require_vanilla,
)
from qrlab.derivatives.heston import HestonParameters, heston_cumulants
from qrlab.derivatives.market import CashDividends, DividendYield, Market, finite

__all__ = [
    "ADI_SCHEMES",
    "HESTON_RANGE_CHECK",
    "MIN_HESTON_SPACE_STEPS",
    "MIN_HESTON_TIME_STEPS",
    "AdiScheme",
    "HestonGridValue",
    "HestonPdeValue",
    "check_heston_pde",
    "heston_grid",
    "heston_pde_value",
]

Array = NDArray[np.float64]
AdiScheme = Literal["douglas", "craig_sneyd", "hundsdorfer_verwer"]

ADI_SCHEMES: dict[AdiScheme, float] = {
    "douglas": 0.5,
    "craig_sneyd": 0.5,
    "hundsdorfer_verwer": 0.5 + math.sqrt(3.0) / 6.0,
}
"""Each scheme's theta: how implicit its corrections are."""
MIN_HESTON_SPACE_STEPS = 10
"""The fewest steps in the spot and in the variance."""
MIN_HESTON_TIME_STEPS = 4
HESTON_RANGE_CHECK = 1.5
"""How much wider the ranges are when their error is measured."""
SPOT_WIDTH = 8.0
MAX_LOG_WIDTH = 8.0
VARIANCE_DEVIATIONS = 8.0
VARIANCE_TAILS = 4.0
_SPOT_DENSITY = 1 / 30  # the sinh spacing's scale, in units of the log-spot's width
_VARIANCE_DENSITY = 1 / 50  # and of the highest variance
_NEAR_BARRIER = 1 / 3  # a barrier nearer than this, in widths, may hold the dense nodes


# --- the nodes --------------------------------------------------------------------------------


def _sinh_nodes(low: float, high: float, centre: float, scale: float, steps: int,
                wanted: float) -> Array:  # fmt: skip
    """Return ``steps`` intervals dense at ``centre``, with ``wanted`` moved onto a node.

    The index is bent by a parabola that keeps both ends, so the spacing stays smooth. Within
    half a cell of an edge ``wanted`` is left between nodes.
    """
    a, b = math.asinh((low - centre) / scale), math.asinh((high - centre) / scale)
    t = np.arange(steps + 1) / steps
    place = (math.asinh((wanted - centre) / scale) - a) / (b - a)
    inside = 0.5 <= place * steps <= steps - 0.5
    node = min(max(round(place * steps), 1), steps - 1) if inside else 0
    if inside:
        g = node / steps
        t = t + (place - g) / (g * (1 - g)) * t * (1 - t)
    nodes = centre + scale * np.sinh(a + (b - a) * t)
    nodes[0], nodes[-1] = low, high
    if inside:
        nodes[node] = wanted
    return np.asarray(nodes, dtype=np.float64)


def _around(nodes: Array, at: float) -> tuple[int, Array]:
    """Return the first of the three nodes around ``at`` and the weights there.

    The rows are the value, the first and the second derivative of the parabola through them.
    """
    nearest = int(np.argmin(np.abs(nodes - at)))
    first = min(max(nearest - 1, 0), nodes.size - 3)
    a, b, c = (float(n) for n in nodes[first : first + 3])
    da, db, dc = (a - b) * (a - c), (b - a) * (b - c), (c - a) * (c - b)
    u = at
    return first, np.array([
        [(u - b) * (u - c) / da, (u - a) * (u - c) / db, (u - a) * (u - b) / dc],
        [(2 * u - b - c) / da, (2 * u - a - c) / db, (2 * u - a - b) / dc],
        [2 / da, 2 / db, 2 / dc],
    ])  # fmt: skip


# --- the split operator -----------------------------------------------------------------------


def _central(nodes: Array) -> tuple[Array, Array]:
    """Return the weights of the first and second derivative at the inner nodes, 3 by n - 2."""
    h = np.diff(nodes)
    left, right = h[:-1], h[1:]
    both = left + right
    first = np.array([-right / (left * both), (right - left) / (left * right),
                      left / (right * both)])  # fmt: skip
    second = np.array([2 / (left * both), -2 / (left * right), 2 / (right * both)])
    return first, second


def _one_sided(near: float, far: float) -> tuple[float, float, float]:
    """Return a first derivative's weights at a node and the next two, ``near`` and ``far`` apart.

    The steps are positive for the nodes above and negative for the ones below.
    """
    both = near + far
    return -(near + both) / (near * both), both / (near * far), -near / (far * both)


@dataclass(frozen=True)
class _Operators:
    """The equation's right-hand side on the nodes, split in three (the module note).

    ``spot`` holds the weights of :math:`A_1` on the lower, the same and the upper node in x,
    at each variance and inner x; ``variance`` those of :math:`A_2` at offsets -2 to 2 in v.
    The rows at the two edges in x are zero: the values there are given.
    """

    x: Array
    v: Array
    spot: tuple[Array, Array, Array]
    variance: Array
    cross_x: Array
    cross_v: Array
    one_sided_rows: int

    def mixed(self, u: Array) -> Array:
        """Return the mixed derivative's part, zero at both edges in v."""
        out = np.zeros_like(u)
        w, z = self.cross_x, self.cross_v
        slope = w[0] * u[:, :-2] + w[1] * u[:, 1:-1] + w[2] * u[:, 2:]
        out[1:-1, 1:-1] = z[0] * slope[:-2] + z[1] * slope[1:-1] + z[2] * slope[2:]
        return out

    def in_spot(self, u: Array) -> Array:
        """Return the part in x with half of the discounting."""
        out = np.zeros_like(u)
        low, same, high = self.spot
        out[:, 1:-1] = low * u[:, :-2] + same * u[:, 1:-1] + high * u[:, 2:]
        return out

    def in_variance(self, u: Array) -> Array:
        """Return the part in v with the other half of the discounting."""
        inner, n = u[:, 1:-1], u.shape[0]
        out = np.zeros_like(u)
        for k in range(5):
            shift = k - 2
            rows = slice(max(0, -shift), min(n, n - shift))
            from_rows = slice(max(0, shift), min(n, n + shift))
            out[rows, 1:-1] += self.variance[rows, k, None] * inner[from_rows]
        return out


def _operators(x: Array, v: Array, p: HestonParameters, rate: float,
               dividend_yield: float) -> _Operators:  # fmt: skip
    """Return the split operator on the nodes ``x`` and ``v``."""
    first_x, second_x = _central(x)
    first_v, second_v = _central(v)
    vi = v[:, None]
    half, drift = 0.5 * vi, rate - dividend_yield - 0.5 * vi
    low, same, high = (half * second_x[k] + drift * first_x[k] for k in range(3))
    n = v.size
    weights = np.zeros((n, 5))
    one_sided = 0
    for j in range(1, n - 1):
        pull = p.kappa * (p.theta - v[j])
        spread = 0.5 * p.sigma**2 * v[j]
        row = pull * first_v[:, j - 1] + spread * second_v[:, j - 1]
        if min(row[0], row[2]) < 0 and 2 <= j <= n - 3:
            one_sided += 1
            row = spread * second_v[:, j - 1]
            side = 1 if pull > 0 else -1
            near, far = v[j + side] - v[j], v[j + 2 * side] - v[j + side]
            for step, weight in enumerate(_one_sided(near, far)):
                weights[j, 2 + side * step] += pull * weight
        weights[j, 1:4] += row
    for step, weight in enumerate(_one_sided(v[1] - v[0], v[2] - v[1])):
        weights[0, 2 + step] = p.kappa * p.theta * weight
    for step, weight in enumerate(_one_sided(v[-2] - v[-1], v[-3] - v[-2])):
        weights[-1, 2 - step] = p.kappa * (p.theta - v[-1]) * weight
    weights[:, 2] -= 0.5 * rate
    return _Operators(x, v, (low, same - 0.5 * rate, high), weights, first_x,
                      p.rho * p.sigma * v[1:-1, None] * first_v[:, :, None],
                      one_sided)  # fmt: skip


@dataclass(frozen=True)
class _Solver:
    """The factors of I - w A_1 and I - w A_2, for one w."""

    weight: float
    spot: tuple[Array, NDArray[np.int32]]
    variance: tuple[Array, NDArray[np.int32]]


def _factor(band: Array, below: int, above: int) -> tuple[Array, NDArray[np.int32]]:
    factors, pivots, info = lapack.dgbtrf(band, below, above)
    if info != 0:
        raise ValidationError("the grid's implicit step is singular: use more time steps")
    return factors, pivots


def _solver(operators: _Operators, weight: float) -> _Solver:
    """Return the factorised implicit steps of size ``weight`` (theta times the time step)."""
    low, same, high = operators.spot
    below, above = low.copy(), high.copy()
    below[:, 0] = 0.0  # each variance's nodes are a block of their own
    above[:, -1] = 0.0
    spot = np.zeros((4, same.size))
    spot[2] = (1.0 - weight * same).ravel()
    spot[3, :-1] = -weight * below.ravel()[1:]
    spot[1, 1:] = -weight * above.ravel()[:-1]
    n = operators.v.size
    variance = np.zeros((7, n))
    for k in range(5):  # A[i, i + shift] is kept in column i + shift, row 4 - shift
        shift = k - 2
        rows = np.arange(max(0, -shift), min(n, n - shift))
        variance[4 - shift, rows + shift] = -weight * operators.variance[rows, k]
    variance[4] += 1.0
    return _Solver(weight, _factor(spot, 1, 1), _factor(variance, 2, 2))


Edges = tuple[float, float]


def _solve_spot(operators: _Operators, solver: _Solver, right: Array, edges: Edges) -> Array:
    """Return the solution of (I - w A_1) Y = ``right`` with Y given at the edges in x."""
    low, _, high = operators.spot
    inner = right[:, 1:-1].copy()
    inner[:, 0] += solver.weight * low[:, 0] * edges[0]
    inner[:, -1] += solver.weight * high[:, -1] * edges[1]
    solution, _ = lapack.dgbtrs(solver.spot[0], 1, 1, inner.ravel(), solver.spot[1])
    out = np.empty_like(right)
    out[:, 1:-1] = np.asarray(solution).reshape(inner.shape)
    out[:, 0], out[:, -1] = edges
    return out


def _solve_variance(solver: _Solver, right: Array, edges: Edges) -> Array:
    """Return the solution of (I - w A_2) Y = ``right`` with Y given at the edges in x."""
    solution, _ = lapack.dgbtrs(solver.variance[0], 2, 2, np.asfortranarray(right),
                                solver.variance[1])  # fmt: skip
    out = np.array(solution, dtype=np.float64, order="C")
    out[:, 0], out[:, -1] = edges
    return out


def _advance(operators: _Operators, solver: _Solver, u: Array, edges: Edges, step: float,
             scheme: AdiScheme, theta: float) -> Array:  # fmt: skip
    """Return the values one time step further from expiry (the module note's schemes).

    ``edges`` are the values at the lowest and highest x at the new time, and ``solver`` the
    factors for ``theta * step``.
    """
    w = theta * step

    def corrected(start: Array, spot: Array, variance: Array) -> Array:
        first = _solve_spot(operators, solver, start - w * spot, edges)
        return _solve_variance(solver, first - w * variance, edges)

    f0, f1, f2 = operators.mixed(u), operators.in_spot(u), operators.in_variance(u)
    predicted = u + step * (f0 + f1 + f2)
    y = corrected(predicted, f1, f2)
    if scheme == "douglas":
        return y
    if scheme == "craig_sneyd":
        return corrected(predicted + 0.5 * step * (operators.mixed(y) - f0), f1, f2)
    g0, g1, g2 = operators.mixed(y), operators.in_spot(y), operators.in_variance(y)
    return corrected(predicted + 0.5 * step * (g0 - f0 + g1 - f1 + g2 - f2), g1, g2)


# --- the solution -----------------------------------------------------------------------------


@dataclass(frozen=True)
class _Problem:
    """An option's payoff and its far edges."""

    option_type: OptionType
    strike: float
    time: float
    rate: float
    dividend_yield: float
    barrier: tuple[BarrierKind, float] | None

    def payoff(self, spots: Array) -> Array:
        gap = spots - self.strike if self.option_type is OptionType.CALL else self.strike - spots
        return np.maximum(gap, 0.0)

    def far(self, spots: ArrayLike, tau: float) -> tuple[Array, Array]:
        """Return the asymptote's value and delta: a forward in the money, nothing out of it."""
        s = np.asarray(spots, dtype=np.float64)
        sign = 1.0 if self.option_type is OptionType.CALL else -1.0
        carry = math.exp(-self.dividend_yield * tau)
        value = sign * (s * carry - self.strike * math.exp(-self.rate * tau))
        return np.maximum(value, 0.0), np.where(value > 0, sign * carry, 0.0)

    def edges(self, x: Array, tau: float) -> Edges:
        low, high = (float(e) for e in self.far(np.exp(x[[0, -1]]), tau)[0])
        if self.barrier is not None:
            low, high = (0.0, high) if self.barrier[0].down else (low, 0.0)
        return low, high


@dataclass(frozen=True)
class _Slice:
    """The values across the log-spot at today's variance, for one option on its grid."""

    x: Array
    values: Array
    problem: _Problem

    def at(self, spots: Array) -> tuple[Array, Array, Array]:
        spline = CubicSpline(self.x, self.values)
        x = np.log(spots)
        slope, bend = np.asarray(spline(x, 1)), np.asarray(spline(x, 2))
        price, delta, gamma = np.asarray(spline(x)), slope / spots, (bend - slope) / spots**2
        outside = (x < self.x[0]) | (x > self.x[-1])
        far, far_delta = self.problem.far(spots, self.problem.time)
        price = np.where(outside, far, price)
        delta = np.where(outside, far_delta, delta)
        gamma = np.where(outside, 0.0, gamma)
        if self.problem.barrier is not None:
            kind, level = self.problem.barrier
            knocked = spots <= level if kind.down else spots >= level
            price, delta, gamma = (np.where(knocked, 0.0, a) for a in (price, delta, gamma))
        return price, delta, gamma


@dataclass(frozen=True)
class HestonGridValue:
    r"""A value under Heston on a grid, with its Greeks from the grid.

    ``theta`` is per year and ``d_v0`` the derivative in today's variance. ``low_spot``,
    ``high_spot`` and ``highest_variance`` are the grid's range, and ``one_sided_rows`` the
    number of variances where the drift took one-sided differences. A knock-in's range is its
    vanilla's. :meth:`at` gives the values across the spot.
    """

    price: float
    delta: float
    gamma: float
    theta: float
    d_v0: float
    spot_steps: int
    variance_steps: int
    time_steps: int
    scheme: AdiScheme
    low_spot: float
    high_spot: float
    highest_variance: float
    one_sided_rows: int
    slices: tuple[tuple[float, _Slice], ...]

    def at(self, spots: ArrayLike) -> tuple[Array, Array, Array]:
        """Return the value, delta and gamma at each of ``spots``, today's variance unchanged.

        By a cubic spline in the log-spot. Beyond the grid the values are the asymptotes', and
        beyond a barrier those of an option already knocked.
        """
        s = np.atleast_1d(np.asarray(spots, dtype=np.float64))
        if s.ndim != 1 or not (np.all(np.isfinite(s)) and np.all(s > 0)):
            raise ValidationError("spots must be a flat list of numbers above zero")
        parts = [(sign, piece.at(s)) for sign, piece in self.slices]
        return tuple(sum(sign * found[k] for sign, found in parts)
                     for k in range(3))  # type: ignore[return-value]  # fmt: skip


def _variance_range(p: HestonParameters, time: float) -> float:
    left = math.exp(-p.kappa * time)
    gone = -math.expm1(-p.kappa * time)
    scale = p.sigma**2 * gone / (2 * p.kappa)
    deviation = math.sqrt(2 * p.v0 * scale * left + p.theta * scale * gone)
    top = max(p.v0, p.theta)
    return max(top + VARIANCE_DEVIATIONS * deviation + VARIANCE_TAILS * scale, 3 * top)


def _spot_nodes(problem: _Problem, spot: float, p: HestonParameters, steps: int,
                scale: float) -> Array:  # fmt: skip
    cumulants = heston_cumulants(problem.time, p)
    width = SPOT_WIDTH * math.sqrt(cumulants.c2 + math.sqrt(cumulants.c4))
    width = min(width, MAX_LOG_WIDTH) * scale
    x0, k = math.log(spot), math.log(problem.strike)
    low, high = min(x0, k) - width, max(x0, k) + width
    centre = k
    if problem.barrier is not None:
        kind, level = problem.barrier
        edge = math.log(level)
        low, high = (edge, high) if kind.down else (low, edge)
        jumps = kind.down != (problem.option_type is OptionType.CALL)  # in the money there
        if not low < k < high or (jumps and abs(edge - x0) < _NEAR_BARRIER * width):
            centre = edge
    return _sinh_nodes(low, high, centre, width * _SPOT_DENSITY, steps, x0)


def _initial(problem: _Problem, x: Array) -> Array:
    """Return the payoff at the nodes, averaged over the cell that holds the strike."""
    values = problem.payoff(np.exp(x))
    k = math.log(problem.strike)
    bounds = np.concatenate([[x[0]], (x[1:] + x[:-1]) / 2, [x[-1]]])
    if x[0] < k < x[-1]:
        cell = int(np.searchsorted(bounds, k)) - 1
        a, b = float(bounds[cell]), float(bounds[cell + 1])
        strike = problem.strike
        paid = (math.exp(b) - strike - strike * (b - k) if problem.option_type is OptionType.CALL
                else strike * (k - a) - (strike - math.exp(a)))  # fmt: skip
        values[cell] = paid / (b - a)
    return values


def _solve(problem: _Problem, spot: float, p: HestonParameters, spot_steps: int,
           variance_steps: int, time_steps: int, scheme: AdiScheme,
           range_scale: float) -> HestonGridValue:  # fmt: skip
    x = _spot_nodes(problem, spot, p, spot_steps, range_scale)
    top = _variance_range(p, problem.time) * range_scale
    v = _sinh_nodes(0.0, top, 0.0, top * _VARIANCE_DENSITY, variance_steps, p.v0)
    operators = _operators(x, v, p, problem.rate, problem.dividend_yield)
    u = np.tile(_initial(problem, x), (v.size, 1))
    u[:, 0], u[:, -1] = problem.edges(x, 0.0)
    step, theta = problem.time / time_steps, ADI_SCHEMES[scheme]
    damping = _solver(operators, step / 2)
    for half in (1, 2):
        u = _advance(operators, damping, u, problem.edges(x, half * step / 2), step / 2,
                     "douglas", 1.0)  # fmt: skip
    solver = _solver(operators, theta * step)
    for i in range(2, time_steps + 1):
        u = _advance(operators, solver, u, problem.edges(x, i * step), step, scheme, theta)
    if not np.all(np.isfinite(u)):
        raise ValidationError("the grid's values are not finite: use more steps")
    j, across = _around(v, p.v0)
    i, along = _around(x, math.log(spot))
    rows = u[j : j + 3]
    line = across[0] @ rows
    near = line[i : i + 3]
    price, slope, bend = (float(w @ near) for w in along)
    change = operators.mixed(u) + operators.in_spot(u) + operators.in_variance(u)
    return HestonGridValue(
        price=price, delta=slope / spot, gamma=(bend - slope) / spot**2,
        theta=-float(across[0] @ change[j : j + 3, i : i + 3] @ along[0]),
        d_v0=float(across[1] @ rows[:, i : i + 3] @ along[0]),
        spot_steps=spot_steps, variance_steps=variance_steps, time_steps=time_steps,
        scheme=scheme, low_spot=math.exp(x[0]), high_spot=math.exp(x[-1]),
        highest_variance=float(v[-1]), one_sided_rows=operators.one_sided_rows,
        slices=((1.0, _Slice(x, np.asarray(line), problem)),),
    )  # fmt: skip


def _check_barrier(barrier: tuple[BarrierKind, float], spot: float) -> None:
    kind, level = barrier
    if not (math.isfinite(level) and level > 0):
        raise ValidationError(f"the barrier level must be above zero, got {level}")
    if (spot <= level) if kind.down else (spot >= level):
        raise ValidationError(
            f"the spot {spot} is at or beyond its barrier {level}: the option is knocked out or "
            "in already"
        )


def heston_grid(
    option_type: OptionType,
    *,
    spot: float,
    strike: float,
    time: float,
    rate: float,
    dividend_yield: float,
    parameters: HestonParameters,
    spot_steps: int,
    variance_steps: int,
    time_steps: int,
    scheme: AdiScheme,
    barrier: tuple[BarrierKind, float] | None = None,
    range_scale: float = 1.0,
) -> HestonGridValue:
    """Return a European option's Heston value on a grid (see the module note).

    Parameters
    ----------
    option_type
        Call or put.
    spot, strike, time
        Above zero; time in years.
    rate, dividend_yield
        Continuously compounded, a year; held constant.
    parameters
        The model.
    spot_steps, variance_steps, time_steps
        The grid's intervals: at least :data:`MIN_HESTON_SPACE_STEPS` in the log-spot and in
        the variance, and :data:`MIN_HESTON_TIME_STEPS` in time.
    scheme
        One of :data:`ADI_SCHEMES`.
    barrier
        Optional ``(kind, level)``, watched continuously, no rebate. A knock-in is the vanilla
        minus the knock-out, each on its own grid with the same steps.
    range_scale
        The ranges in the log-spot and the variance, times this: 1 is the module's rule.
    """
    for name, value in (("spot", spot), ("strike", strike), ("time", time),
                        ("range_scale", range_scale)):  # fmt: skip
        if not (math.isfinite(value) and value > 0):
            raise ValidationError(f"{name} must be above zero, got {value}")
    r, q = finite(rate, "rate"), finite(dividend_yield, "dividend_yield")
    for name, steps, fewest in (("spot", spot_steps, MIN_HESTON_SPACE_STEPS),
                                ("variance", variance_steps, MIN_HESTON_SPACE_STEPS),
                                ("time", time_steps, MIN_HESTON_TIME_STEPS)):  # fmt: skip
        if steps < fewest:
            raise ValidationError(f"Heston's grid needs at least {fewest} {name} steps")
    if scheme not in ADI_SCHEMES:
        raise ValidationError(f"scheme must be one of {', '.join(ADI_SCHEMES)}, got {scheme!r}")

    def solved(at: tuple[BarrierKind, float] | None) -> HestonGridValue:
        problem = _Problem(option_type, strike, time, r, q, at)
        return _solve(problem, spot, parameters, spot_steps, variance_steps, time_steps, scheme,
                      range_scale)  # fmt: skip

    if barrier is None:
        return solved(None)
    _check_barrier(barrier, spot)
    kind, level = barrier
    if kind.knock_out:
        return solved((kind, level))
    whole = solved(None)
    out = solved((BarrierKind.DOWN_AND_OUT if kind.down else BarrierKind.UP_AND_OUT, level))
    return HestonGridValue(
        price=whole.price - out.price, delta=whole.delta - out.delta,
        gamma=whole.gamma - out.gamma, theta=whole.theta - out.theta, d_v0=whole.d_v0 - out.d_v0,
        spot_steps=spot_steps, variance_steps=variance_steps, time_steps=time_steps,
        scheme=scheme, low_spot=whole.low_spot, high_spot=whole.high_spot,
        highest_variance=whole.highest_variance, one_sided_rows=whole.one_sided_rows,
        slices=(*whole.slices, (-1.0, out.slices[0][1])),
    )  # fmt: skip


# --- dated contracts --------------------------------------------------------------------------


@dataclass(frozen=True)
class HestonPdeValue:
    """A dated contract's value on the grid.

    ``range_error`` is the change of the value on ranges :data:`HESTON_RANGE_CHECK` times wider
    with the same steps, which refining the grid would not show.
    """

    grid: HestonGridValue
    range_error: float
    time: float
    rate: float
    dividend_yield: float


def check_heston_pde(contract: OptionContract, market: Market) -> None:
    """Refuse, with its reason, a contract :func:`heston_pde_value` does not value."""
    require_vanilla(contract, "Heston's grid")
    if contract.style is ExerciseStyle.AMERICAN:
        raise ValidationError(
            "American exercise under Heston is not valued yet: it is step 21.2 of the roadmap"
        )
    if isinstance(market.dividends, CashDividends):
        raise ValidationError(
            "cash dividends are refused under Heston: give a dividend yield, so that the "
            "forward is S e^(-qT) / D(T)"
        )
    barrier = contract.barrier
    if barrier is not None:
        if barrier.rebate > 0:
            raise ValidationError("a rebate under Heston needs Monte Carlo: the grid has none")
        if barrier.monitoring != "continuous":
            raise ValidationError(
                "the grid watches a barrier continuously: under Heston a barrier watched on "
                "dates needs Monte Carlo"
            )
        _check_barrier((barrier.kind, barrier.level), market.spot)
    if market.time_to(contract.expiry) <= 0:
        raise ValidationError(
            f"the expiry {contract.expiry} must be after the valuation date {market.valuation_date}"
        )


def heston_pde_value(
    contract: OptionContract,
    market: Market,
    parameters: HestonParameters,
    *,
    spot_steps: int,
    variance_steps: int,
    time_steps: int,
    scheme: AdiScheme,
) -> HestonPdeValue:
    """Return a dated European contract's Heston value on the grid, and its range's error.

    The rate is the curve's zero rate at expiry, held constant: exact for a vanilla option, an
    assumption for a barrier under a curve that is not flat. The market's Black-Scholes
    volatility is not used.
    """
    check_heston_pde(contract, market)
    t = market.time_to(contract.expiry)
    rate = market.rates.zero_rate(t)
    q = market.dividends.rate if isinstance(market.dividends, DividendYield) else 0.0
    barrier = contract.barrier

    def value(scale: float) -> HestonGridValue:
        return heston_grid(
            contract.option_type, spot=market.spot, strike=contract.strike, time=t, rate=rate,
            dividend_yield=q, parameters=parameters, spot_steps=spot_steps,
            variance_steps=variance_steps, time_steps=time_steps, scheme=scheme,
            barrier=None if barrier is None else (barrier.kind, barrier.level),
            range_scale=scale,
        )  # fmt: skip

    grid = value(1.0)
    wider = value(HESTON_RANGE_CHECK)
    return HestonPdeValue(grid, abs(wider.price - grid.price), t, rate, q)
