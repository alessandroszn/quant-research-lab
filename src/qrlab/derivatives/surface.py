r"""Implied-volatility surfaces: SVI, SSVI and their static arbitrage (design note 17.5a).

A surface is written in **log-moneyness** :math:`k = \ln(K/F(T))`, on each expiry's own
forward, and **total implied variance** :math:`w(k, T) = \sigma_{BS}(k, T)^2\,T`.

- **Raw SVI** per expiry (Gatheral 2004; Gatheral and Jacquier 2014, eq. 3.1):
  :math:`w(k) = a + b\{\rho(k - m) + \sqrt{(k - m)^2 + \sigma^2}\}` with :math:`b \ge 0`,
  :math:`|\rho| < 1`, :math:`\sigma > 0` and :math:`a + b\sigma\sqrt{1 - \rho^2} \ge 0`. Its
  derivatives in :math:`k` are closed forms, so nothing downstream differentiates prices.
- **SSVI** (Gatheral and Jacquier 2014, eq. 4.1):
  :math:`w(k, \theta) = \tfrac{\theta}{2}\{1 + \rho\varphi k + \sqrt{(\varphi k + \rho)^2 + 1
  - \rho^2}\}` with the modified power law of their eq. 4.5,
  :math:`\varphi(\theta) = \eta / (\theta^\gamma (1 + \theta)^{1 - \gamma})`. Their Remark
  4.4 states the surface is free of static arbitrage when :math:`\eta(1 + |\rho|) \le 2`
  and :math:`\theta_t` rises with :math:`t`. With :math:`0 < \gamma \le 1/2` as well, all four
  conditions of their Corollary 4.1 hold: :math:`\partial_\theta(\theta\varphi)/\varphi =
  (1 - \gamma)/(1 + \theta) \in (0, 1)`, :math:`\theta\varphi(1 + |\rho|) = \eta(1 + |\rho|)
  (\theta/(1 + \theta))^{1 - \gamma} < 4`, and :math:`\theta\varphi^2(1 + |\rho|) \le
  \eta^2(1 + |\rho|)(\theta/(1 + \theta))^{1 - 2\gamma}/(1 + \theta) \le 4`. Those are the
  conditions :class:`SsviParameters` asks. An SSVI slice is a raw SVI slice
  (:func:`ssvi_slice`), so the checks below serve both.
- **Butterfly arbitrage** (their Lemma 2.2): a slice is free of it if and only if
  :math:`g(k) = (1 - kw'/(2w))^2 - (w'^2/4)(1/w + 1/4) + w''/2 \ge 0` everywhere and
  :math:`d_+ \to -\infty` on the right. For raw SVI the second is :math:`b(1 + \rho) < 2`,
  and on the left :math:`b(1 - \rho) < 2` (Martini and Mingone 2021, Lemma 2.1 and §2.3,
  Lee's 2004 bound of 2 on the wings' slope). :func:`butterfly_check` evaluates :math:`g` on
  a stated grid and refines its minimum; the wings are exact.
- **Calendar arbitrage** (their Lemma 2.1, for proportional dividends): total variance must
  not fall with :math:`T` at any :math:`k`. :func:`calendar_check` compares consecutive
  slices on the grid and their wings' asymptotes exactly.
- **Between expiries** (:class:`VolSurface`): :math:`w` is linear in :math:`T` at fixed
  :math:`k`; before the first expiry it is the first slice scaled by :math:`T/T_1`; after the
  last, refused.

The fits:

- :func:`fit_svi` is the quasi-explicit method (De Marco and Martini 2009). With
  :math:`y = (k - m)/\sigma`, :math:`w = a + d\,y + c\sqrt{y^2 + 1}` is linear in
  :math:`(a, c, d)`, where :math:`c = b\sigma`, :math:`d = \rho b\sigma`. For fixed
  :math:`(m, \sigma)` the least-squares problem under the linear constraints
  :math:`|d| \le (1 - 10^{-9})c` (so that :math:`|\rho| < 1`), :math:`c + |d| \le 2\sigma`
  (Lee's :math:`b(1 + |\rho|) \le 2`) and :math:`a + c - |d| \ge 0` (which implies
  :math:`w \ge 0`, since :math:`\sqrt{c^2 - d^2} \ge c - |d|`, and is slightly stricter) is
  solved exactly by enumerating its active constraints; :math:`(m, \sigma)` is found by
  Nelder-Mead from a fixed grid of starts. The fit is **not** constrained to be free of
  arbitrage: the checks measure it.
- :func:`fit_ssvi` takes each expiry's at-the-money total variance from its quotes and fits
  :math:`(\rho, \eta, \gamma)` jointly within :class:`SsviParameters`' conditions.

:func:`parity_forward` implies a discount factor and a forward from put-call parity, and
:func:`synthetic_quotes` makes labelled synthetic quotes from an SSVI surface.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq, minimize, minimize_scalar

from qrlab.core.errors import ValidationError
from qrlab.derivatives.black_scholes import black76_value
from qrlab.derivatives.contracts import OptionType
from qrlab.derivatives.market import finite

__all__ = [
    "ButterflyCheck",
    "CalendarCheck",
    "ParityForward",
    "SsviFit",
    "SsviParameters",
    "SurfaceCheck",
    "SviFit",
    "SviSlice",
    "SyntheticQuote",
    "VarianceDerivatives",
    "VolSurface",
    "butterfly_check",
    "calendar_check",
    "check_surface",
    "density_factor",
    "fit_ssvi",
    "fit_svi",
    "parity_forward",
    "ssvi_phi",
    "ssvi_slice",
    "synthetic_quotes",
]

Array = NDArray[np.float64]
_WING = 2.0
"""Lee's (2004) bound on the slope of total variance in the wings."""
_RHO_MARGIN = 1e-9
r"""The fit keeps :math:`|\rho| \le 1 - 10^{-9}`, so that its slice is SVI."""
_SAME_SLOPE = 1e-14


def _array(values: ArrayLike, name: str) -> Array:
    """Return ``values`` as a float array, refusing NaN and infinities."""
    out = np.asarray(values, dtype=float)
    if not np.all(np.isfinite(out)):
        raise ValidationError(f"{name} must be finite numbers")
    return out


def _positive(value: float, name: str) -> float:
    number = finite(value, name)
    if number <= 0.0:
        raise ValidationError(f"{name} must be positive, got {value}")
    return number


def density_factor(
    k: ArrayLike, total_variance: ArrayLike, slope: ArrayLike, curvature: ArrayLike
) -> Array:
    r"""Return Gatheral and Jacquier's :math:`g(k)` from :math:`w`, :math:`w'` and :math:`w''`.

    :math:`g = (1 - kw'/(2w))^2 - (w'^2/4)(1/w + 1/4) + w''/2`. The implied density is
    :math:`g/\sqrt{2\pi w}\,e^{-d_-^2/2}`, so a slice is free of butterfly arbitrage where
    :math:`g \ge 0`; it is also Dupire's denominator (17.5b).
    """
    x = np.asarray(k, dtype=float)
    w = np.asarray(total_variance, dtype=float)
    w1 = np.asarray(slope, dtype=float)
    w2 = np.asarray(curvature, dtype=float)
    out: Array = (1.0 - x * w1 / (2.0 * w)) ** 2 - w1 * w1 / 4.0 * (1.0 / w + 0.25) + w2 / 2.0
    return out


@dataclass(frozen=True)
class SviSlice:
    """One expiry's raw SVI total variance (see the module note).

    ``time`` is the expiry in years; ``a``, ``b``, ``m``, ``rho`` and ``sigma`` are Gatheral's
    parameters, refused outside their domain.
    """

    time: float
    a: float
    b: float
    m: float
    rho: float
    sigma: float

    def __post_init__(self) -> None:
        """Check the parameters' domain."""
        for name in ("time", "a", "b", "m", "rho", "sigma"):
            finite(getattr(self, name), name)
        _positive(self.time, "time")
        if self.b < 0.0:
            raise ValidationError(f"b must be non-negative, got {self.b}")
        if not -1.0 < self.rho < 1.0:
            raise ValidationError(f"rho must lie strictly between -1 and 1, got {self.rho}")
        _positive(self.sigma, "sigma")
        if self.minimum_variance < 0.0:
            raise ValidationError(
                "the slice has negative total variance: its minimum a + b sigma "
                f"sqrt(1 - rho^2) is {self.minimum_variance:.6g}"
            )

    @property
    def minimum_variance(self) -> float:
        r"""Return the smallest total variance, :math:`a + b\sigma\sqrt{1 - \rho^2}`."""
        return self.a + self.b * self.sigma * math.sqrt(1.0 - self.rho * self.rho)

    @property
    def left_wing(self) -> float:
        r"""Return the slope of total variance far to the left, :math:`b(1 - \rho)`."""
        return self.b * (1.0 - self.rho)

    @property
    def right_wing(self) -> float:
        r"""Return the slope of total variance far to the right, :math:`b(1 + \rho)`."""
        return self.b * (1.0 + self.rho)

    @property
    def left_intercept(self) -> float:
        r"""Return the left asymptote's value at :math:`k = 0`, :math:`a + b(1 - \rho)m`."""
        return self.a + self.left_wing * self.m

    @property
    def right_intercept(self) -> float:
        r"""Return the right asymptote's value at :math:`k = 0`, :math:`a - b(1 + \rho)m`."""
        return self.a - self.right_wing * self.m

    def _root(self, k: ArrayLike) -> tuple[Array, Array]:
        x = _array(k, "log-moneyness") - self.m
        return x, np.sqrt(x * x + self.sigma * self.sigma)

    def total_variance(self, k: ArrayLike) -> Array:
        """Return :math:`w(k)`."""
        x, root = self._root(k)
        out: Array = self.a + self.b * (self.rho * x + root)
        return out

    def slope(self, k: ArrayLike) -> Array:
        r"""Return :math:`w'(k) = b(\rho + (k - m)/\sqrt{(k - m)^2 + \sigma^2})`."""
        x, root = self._root(k)
        out: Array = self.b * (self.rho + x / root)
        return out

    def curvature(self, k: ArrayLike) -> Array:
        r"""Return :math:`w''(k) = b\sigma^2/((k - m)^2 + \sigma^2)^{3/2}`."""
        _, root = self._root(k)
        out: Array = self.b * self.sigma * self.sigma / root**3
        return out

    def implied_volatility(self, k: ArrayLike) -> Array:
        r"""Return :math:`\sqrt{w(k)/T}`."""
        out: Array = np.sqrt(self.total_variance(k) / self.time)
        return out

    def density_factor(self, k: ArrayLike) -> Array:
        """Return :math:`g(k)` (:func:`density_factor`)."""
        return density_factor(k, self.total_variance(k), self.slope(k), self.curvature(k))


@dataclass(frozen=True)
class SsviParameters:
    r"""SSVI's :math:`\rho` and the power law's :math:`\eta`, :math:`\gamma` (module note).

    Refused unless :math:`|\rho| < 1`, :math:`\eta > 0`, :math:`0 < \gamma \le 1/2` and
    :math:`\eta(1 + |\rho|) \le 2`: the conditions under which the surface is free of
    static arbitrage for any rising :math:`\theta_t`.
    """

    rho: float
    eta: float
    gamma: float

    def __post_init__(self) -> None:
        """Check the no-arbitrage conditions."""
        for name in ("rho", "eta", "gamma"):
            finite(getattr(self, name), name)
        if not -1.0 < self.rho < 1.0:
            raise ValidationError(f"rho must lie strictly between -1 and 1, got {self.rho}")
        _positive(self.eta, "eta")
        if not 0.0 < self.gamma <= 0.5:
            raise ValidationError(f"gamma must lie in (0, 1/2], got {self.gamma}")
        if self.eta * (1.0 + abs(self.rho)) > 2.0 + 1e-12:
            raise ValidationError(
                f"eta (1 + |rho|) must be at most 2 for a surface free of static arbitrage "
                f"(Gatheral and Jacquier 2014, Remark 4.4), got {self.eta * (1 + abs(self.rho)):g}"
            )


def ssvi_phi(theta: ArrayLike, *, eta: float, gamma: float) -> Array:
    r"""Return the modified power law :math:`\eta / (\theta^\gamma (1 + \theta)^{1 - \gamma})`."""
    t = np.asarray(theta, dtype=float)
    out: Array = eta / (t**gamma * (1.0 + t) ** (1.0 - gamma))
    return out


def ssvi_slice(time: float, theta: float, parameters: SsviParameters) -> SviSlice:
    r"""Return the SSVI slice with at-the-money total variance ``theta`` as raw SVI.

    :math:`a = \theta(1 - \rho^2)/2`, :math:`b = \theta\varphi/2`, :math:`m = -\rho/\varphi`,
    :math:`\sigma = \sqrt{1 - \rho^2}/\varphi`, with the same :math:`\rho`.
    """
    level = _positive(theta, "theta")
    rho = parameters.rho
    phi = float(ssvi_phi(level, eta=parameters.eta, gamma=parameters.gamma))
    return SviSlice(time=time, a=level * (1.0 - rho * rho) / 2.0, b=level * phi / 2.0,
                    m=-rho / phi, rho=rho, sigma=math.sqrt(1.0 - rho * rho) / phi)  # fmt: skip


# --- the checks ------------------------------------------------------------------------------


def _grid(grid: ArrayLike) -> Array:
    values = np.asarray(grid, dtype=float)
    if values.ndim != 1 or values.size < 3:
        raise ValidationError("the check's grid needs at least three points of log-moneyness")
    if not np.all(np.isfinite(values)) or not np.all(np.diff(values) > 0):
        raise ValidationError("the check's grid must be finite and strictly increasing")
    return values


def _lowest(function: Callable[[Array], Array], grid: Array) -> tuple[float, float]:
    """Return the smallest value of ``function`` on ``grid``, refined, and where it is."""
    values = function(grid)
    j = int(np.argmin(values))
    best, at = float(values[j]), float(grid[j])
    lo, hi = grid[max(j - 1, 0)], grid[min(j + 1, grid.size - 1)]
    found = minimize_scalar(lambda x: float(function(np.array(x))), bounds=(lo, hi),
                            method="bounded", options={"xatol": 1e-12})  # fmt: skip
    if float(found.fun) < best:
        best, at = float(found.fun), float(found.x)
    return best, at


@dataclass(frozen=True)
class ButterflyCheck:
    """One slice's butterfly check (:func:`butterfly_check`)."""

    time: float
    minimum: float
    at: float
    left_wing: float
    right_wing: float
    left_limit: float
    right_limit: float
    wings_passed: bool
    passed: bool


def butterfly_check(piece: SviSlice, grid: ArrayLike) -> ButterflyCheck:
    r"""Return the slice's smallest :math:`g` on ``grid`` (refined) and its wings' test.

    ``minimum`` and ``at`` are where :math:`g` is lowest on the grid, refined by Brent's
    method between the neighbouring points; a negative region narrower than the grid's step
    can be missed, which is why the grid is stated. The wings are exact: their slopes must be
    below 2, and :math:`g` tends to ``left_limit`` and ``right_limit``,
    :math:`1/4 - \text{slope}^2/16`, far out. ``passed`` asks both.
    """
    points = _grid(grid)
    minimum, at = _lowest(piece.density_factor, points)
    wings = piece.left_wing < _WING and piece.right_wing < _WING
    return ButterflyCheck(
        time=piece.time, minimum=minimum, at=at, left_wing=piece.left_wing,
        right_wing=piece.right_wing, left_limit=0.25 - piece.left_wing**2 / 16.0,
        right_limit=0.25 - piece.right_wing**2 / 16.0, wings_passed=wings,
        passed=wings and minimum >= 0.0,
    )  # fmt: skip


@dataclass(frozen=True)
class CalendarCheck:
    """A pair of consecutive slices' calendar check (:func:`calendar_check`)."""

    earlier: float
    later: float
    minimum: float
    at: float
    crossings: tuple[float, ...]
    left_wing_passed: bool
    right_wing_passed: bool
    passed: bool


def _wing_holds(
    later_slope: float, earlier_slope: float, later_level: float, earlier_level: float
) -> bool:
    if abs(later_slope - earlier_slope) <= _SAME_SLOPE:
        return later_level >= earlier_level
    return later_slope > earlier_slope


def calendar_check(earlier: SviSlice, later: SviSlice, grid: ArrayLike) -> CalendarCheck:
    r"""Return the smallest gap :math:`w_{later} - w_{earlier}` on ``grid`` and the wings' test.

    ``crossings`` are where the gap changes sign on the grid, each found by Brent's method.
    The wings are exact: far out each slice is a line in :math:`|k|`, so a later slice whose
    wing is less steep (or as steep, but lower) falls below the earlier one there, whatever the
    grid. ``passed`` asks a gap of at least zero and both wings.
    """
    if later.time <= earlier.time:
        raise ValidationError(
            f"the later slice must expire after the earlier one ({later.time:g} after "
            f"{earlier.time:g})"
        )
    points = _grid(grid)

    def gap(k: Array) -> Array:
        out: Array = later.total_variance(k) - earlier.total_variance(k)
        return out

    minimum, at = _lowest(gap, points)
    values = gap(points)
    crossings: list[float] = []
    for i in range(points.size - 1):
        if values[i] == 0.0:
            crossings.append(float(points[i]))
        elif values[i] * values[i + 1] < 0.0:
            crossings.append(float(brentq(lambda x: float(gap(np.array(x))), points[i],
                                          points[i + 1], xtol=1e-14)))  # fmt: skip
    left = _wing_holds(later.left_wing, earlier.left_wing, later.left_intercept,
                       earlier.left_intercept)  # fmt: skip
    right = _wing_holds(later.right_wing, earlier.right_wing, later.right_intercept,
                        earlier.right_intercept)  # fmt: skip
    return CalendarCheck(earlier=earlier.time, later=later.time, minimum=minimum, at=at,
                         crossings=tuple(crossings), left_wing_passed=left,
                         right_wing_passed=right,
                         passed=left and right and minimum >= 0.0)  # fmt: skip


# --- the surface ------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class VarianceDerivatives:
    """Total variance and its derivatives at a time (:meth:`VolSurface.variance_derivatives`)."""

    total_variance: Array
    slope: Array
    curvature: Array
    time_slope: Array
    density_factor: Array


@dataclass(frozen=True)
class VolSurface:
    """SVI slices on increasing expiries, linear in total variance between them (module note)."""

    slices: tuple[SviSlice, ...]

    def __post_init__(self) -> None:
        """Check that the slices are in order of expiry."""
        if not self.slices:
            raise ValidationError("a surface needs at least one slice")
        times = [piece.time for piece in self.slices]
        if any(b <= a for a, b in itertools.pairwise(times)):
            raise ValidationError(
                f"a surface's slices must be in order of expiry, none twice, got {times}"
            )

    @property
    def expiries(self) -> tuple[float, ...]:
        """Return the slices' expiries, in years."""
        return tuple(piece.time for piece in self.slices)

    def variance_derivatives(self, k: ArrayLike, time: float) -> VarianceDerivatives:
        r"""Return total variance, its derivatives and :math:`g` at ``time``.

        The derivatives are :math:`\partial_k w`, :math:`\partial_k^2 w` and
        :math:`\partial_T w`. On an expiry the time slope is the next interval's (the last
        interval's at the last expiry). Before the first expiry it is :math:`w_1(k)/T_1`. A
        time beyond the last expiry, or not positive, is refused.
        """
        t = finite(time, "time")
        last = self.slices[-1].time
        if t <= 0.0:
            raise ValidationError(f"time must be positive, got {time}")
        if t > last:
            raise ValidationError(
                f"time {t:g} is beyond the last expiry, {last:g}: the surface does not extrapolate"
            )
        x = _array(k, "log-moneyness")
        first = self.slices[0]
        if len(self.slices) == 1 or t < first.time:
            share = t / first.time
            w = share * first.total_variance(x)
            slope = share * first.slope(x)
            curvature = share * first.curvature(x)
            time_slope = first.total_variance(x) / first.time
        else:
            times = np.array(self.expiries)
            i = min(int(np.searchsorted(times, t, side="right")) - 1, len(self.slices) - 2)
            lower, upper = self.slices[i], self.slices[i + 1]
            share = (t - lower.time) / (upper.time - lower.time)
            w0, w1 = lower.total_variance(x), upper.total_variance(x)
            w = (1.0 - share) * w0 + share * w1
            slope = (1.0 - share) * lower.slope(x) + share * upper.slope(x)
            curvature = (1.0 - share) * lower.curvature(x) + share * upper.curvature(x)
            time_slope = (w1 - w0) / (upper.time - lower.time)
        factor = density_factor(x, w, slope, curvature)
        return VarianceDerivatives(total_variance=w, slope=slope, curvature=curvature,
                                   time_slope=time_slope, density_factor=factor)  # fmt: skip

    def total_variance(self, k: ArrayLike, time: float) -> Array:
        """Return :math:`w(k, T)`."""
        return self.variance_derivatives(k, time).total_variance

    def implied_volatility(self, k: ArrayLike, time: float) -> Array:
        r"""Return :math:`\sqrt{w(k, T)/T}`."""
        out: Array = np.sqrt(self.total_variance(k, time) / time)
        return out


@dataclass(frozen=True)
class SurfaceCheck:
    """Every slice's butterfly check and every consecutive pair's calendar check."""

    butterflies: tuple[ButterflyCheck, ...]
    calendars: tuple[CalendarCheck, ...]
    passed: bool


def check_surface(surface: VolSurface, grid: ArrayLike) -> SurfaceCheck:
    """Return the surface's checks on ``grid``: free of static arbitrage there if ``passed``."""
    butterflies = tuple(butterfly_check(piece, grid) for piece in surface.slices)
    calendars = tuple(calendar_check(a, b, grid) for a, b in itertools.pairwise(surface.slices))
    passed = all(c.passed for c in butterflies) and all(c.passed for c in calendars)
    return SurfaceCheck(butterflies=butterflies, calendars=calendars, passed=passed)


# --- the SVI fit ------------------------------------------------------------------------------

_SHRINK = 1.0 - _RHO_MARGIN
_CONSTRAINTS = np.array([
    [0.0, 1.0, -_SHRINK],    # d <= (1 - eps) c
    [0.0, -1.0, -_SHRINK],   # -d <= (1 - eps) c
    [0.0, 1.0, 1.0],         # c + d <= 2 sigma
    [0.0, -1.0, 1.0],        # c - d <= 2 sigma
    [-1.0, 1.0, -1.0],       # a + c - d >= 0
    [-1.0, -1.0, -1.0],      # a + c + d >= 0
])  # fmt: skip
r"""The inner problem's constraints on :math:`(a, d, c)`, as :math:`A\beta \le b`."""
_SUBSETS = tuple(
    np.array([s for s in itertools.combinations(range(6), size)
              if np.linalg.matrix_rank(_CONSTRAINTS[list(s)]) == size])
    for size in (1, 2, 3)
)  # fmt: skip
"""Every set of up to three linearly independent constraints, by size."""


def _bounds(sigma: float) -> Array:
    return np.array([0.0, 0.0, _WING * sigma, _WING * sigma, 0.0, 0.0])


def _solved(systems: Array, rhs: Array) -> Array:
    """Return the solutions of the non-singular systems among ``systems``, one row each.

    The systems are solved in one batch. If one of them is singular, which happens only at
    a degenerate ``sigma`` (the design's third column is then the constant one, to the last
    bit), the batch fails as a whole; each system is then solved on its own and a singular
    one is left out. A system that solves is solved by the same LAPACK call either way.
    """
    try:
        return np.asarray(np.linalg.solve(systems, rhs), dtype=np.float64)
    except np.linalg.LinAlgError:
        kept: list[Array] = []
        for system, right in zip(systems, rhs, strict=True):
            try:
                kept.append(np.linalg.solve(system, right))
            except np.linalg.LinAlgError:
                continue  # that active set has no unique point at this sigma
        return np.array(kept).reshape(-1, *rhs.shape[1:])


def _inner(k: Array, w: Array, m: float, sigma: float) -> tuple[Array, float]:
    """Return the best feasible :math:`(a, d, c)` for fixed ``m``, ``sigma``, and its SSE.

    The candidates are the unconstrained least-squares point and the KKT point of every set
    of active constraints; a singular system gives no candidate (:func:`_solved`). The
    constraints' vertex at zero is always solvable and feasible, so a candidate remains.
    """
    y = (k - m) / sigma
    design = np.column_stack([np.ones_like(y), y, np.sqrt(y * y + 1.0)])
    gram, moment = design.T @ design, design.T @ w
    bounds = _bounds(sigma)
    candidates = [_solved(gram[None, :, :], moment[None, :, None])[:, :, 0]]
    for subsets in _SUBSETS:
        count, size = subsets.shape
        rows = _CONSTRAINTS[subsets]
        system = np.zeros((count, 3 + size, 3 + size))
        system[:, :3, :3] = gram
        system[:, :3, 3:] = rows.transpose(0, 2, 1)
        system[:, 3:, :3] = rows
        rhs = np.zeros((count, 3 + size))
        rhs[:, :3] = moment
        rhs[:, 3:] = bounds[subsets]
        candidates.append(_solved(system, rhs[..., None])[:, :3, 0])
    every = np.vstack(candidates)
    feasible = np.all(every @ _CONSTRAINTS.T <= bounds + 1e-12 * (1.0 + _WING * sigma), axis=1)
    errors = np.sum((every @ design.T - w) ** 2, axis=1)
    errors[~feasible] = np.inf
    best = int(np.argmin(errors))
    return every[best], float(errors[best])


@dataclass(frozen=True)
class SviFit:
    """A slice fitted to quotes (:func:`fit_svi`): the slice and its errors.

    ``residuals`` are fitted minus quoted total variance, in the quotes' order;
    ``rmse_volatility`` is the root mean square of fitted minus quoted implied volatility.
    """

    slice: SviSlice
    residuals: tuple[float, ...]
    rmse_variance: float
    rmse_volatility: float


def _quotes(k: ArrayLike, w: ArrayLike) -> tuple[Array, Array]:
    x, v = np.asarray(k, dtype=float), np.asarray(w, dtype=float)
    if x.ndim != 1 or x.shape != v.shape:
        raise ValidationError(
            f"log-moneyness and total variance must have the same length, got {x.shape} and "
            f"{v.shape}"
        )
    _array(x, "log-moneyness")
    _array(v, "total variance")
    if np.any(v <= 0.0):
        raise ValidationError("total variance must be positive at every quote")
    return x, v


def _errors(w: Array, fitted: Array, time: float) -> tuple[tuple[float, ...], float, float]:
    residuals = fitted - w
    volatility = np.sqrt(fitted / time) - np.sqrt(w / time)
    return (tuple(float(r) for r in residuals), float(np.sqrt(np.mean(residuals**2))),
            float(np.sqrt(np.mean(volatility**2))))  # fmt: skip


def fit_svi(log_moneyness: ArrayLike, total_variance: ArrayLike, *, time: float) -> SviFit:
    """Return the raw SVI slice nearest the quotes by the quasi-explicit method (module note).

    The loss is the sum of squared errors in total variance, with equal weights. The outer
    search runs Nelder-Mead from nine fixed starts, so the fit is deterministic. At least five
    distinct strikes are needed, one per parameter.
    """
    k, w = _quotes(log_moneyness, total_variance)
    t = _positive(time, "time")
    if np.unique(k).size < 5:
        raise ValidationError("an SVI fit needs at least five distinct log-moneyness values")
    low, high = float(np.min(k)), float(np.max(k))
    span = high - low
    m_bounds = (low - span, high + span)
    sigma_bounds = (1e-4, 5.0 * max(span, 0.01))

    def loss(z: Array) -> float:
        return _inner(k, w, float(z[0]), float(z[1]))[1]

    best: tuple[float, Array] | None = None
    for m0, sigma0 in itertools.product((0.25, 0.5, 0.75), (0.05, 0.2, 0.5)):
        start = np.array([low + m0 * span, sigma0 * max(span, 0.1)])
        found = minimize(loss, start, method="Nelder-Mead", bounds=[m_bounds, sigma_bounds],
                         options={"xatol": 1e-10, "fatol": 1e-20, "maxiter": 5000,
                                  "maxfev": 10000})  # fmt: skip
        if best is None or float(found.fun) < best[0]:
            best = (float(found.fun), np.asarray(found.x, dtype=float))
    assert best is not None
    m, sigma = float(best[1][0]), float(best[1][1])
    (a, d, c), _ = _inner(k, w, m, sigma)
    # The feasibility test allows 1e-12 of rounding, which can take c just below zero on a flat
    # smile; c and |d| <= (1 - 1e-9) c are restored exactly before the slice is built.
    c = max(float(c), 0.0)
    d = float(np.clip(d, -_SHRINK * c, _SHRINK * c))
    b = c / sigma
    rho = d / c if c > 0.0 else 0.0
    # The constraints keep the minimum variance non-negative; this only absorbs rounding.
    a = max(float(a), -b * sigma * math.sqrt(1.0 - rho * rho))
    piece = SviSlice(time=t, a=float(a), b=float(b), m=m, rho=float(rho), sigma=sigma)
    residuals, rmse, rmse_vol = _errors(w, piece.total_variance(k), t)
    return SviFit(slice=piece, residuals=residuals, rmse_variance=rmse, rmse_volatility=rmse_vol)


# --- the SSVI fit -----------------------------------------------------------------------------


@dataclass(frozen=True)
class SsviFit:
    """An SSVI surface fitted to quotes (:func:`fit_ssvi`).

    ``thetas`` are each expiry's at-the-money total variance, from its quotes; ``residuals``
    are fitted minus quoted total variance, per expiry in the quotes' order.
    """

    parameters: SsviParameters
    times: tuple[float, ...]
    thetas: tuple[float, ...]
    slices: tuple[SviSlice, ...]
    residuals: tuple[tuple[float, ...], ...]
    rmse_variance: float
    rmse_volatility: float


def _at_the_money(k: Array, w: Array, time: float) -> float:
    order = np.argsort(k, kind="stable")
    k, w = k[order], w[order]
    exact = np.flatnonzero(k == 0.0)
    if exact.size:
        return float(w[exact[0]])
    below, above = np.flatnonzero(k < 0.0), np.flatnonzero(k > 0.0)
    if not below.size or not above.size:
        raise ValidationError(
            f"the expiry {time:g} needs quotes on both sides of the money for its "
            "at-the-money variance"
        )
    i, j = below[-1], above[0]
    return float(w[i] + (0.0 - k[i]) * (w[j] - w[i]) / (k[j] - k[i]))


def fit_ssvi(
    times: Sequence[float], log_moneyness: Sequence[ArrayLike], total_variance: Sequence[ArrayLike]
) -> SsviFit:
    r"""Return the SSVI surface nearest the quotes, one array of them per expiry.

    Each :math:`\theta_i` is the at-the-money total variance, interpolated linearly in
    :math:`k` between the quotes either side of the money; they must not fall. Then
    :math:`(\rho, \eta, \gamma)` are fitted jointly by Nelder-Mead from twelve fixed starts,
    in the variables :math:`\rho`, :math:`s = \eta(1 + |\rho|)/2 \in (0, 1]` and
    :math:`\gamma \in (0, 1/2]`, so every candidate meets :class:`SsviParameters`'
    conditions. The loss is the sum of squared errors in total variance over all quotes.
    """
    if not len(times) == len(log_moneyness) == len(total_variance):
        raise ValidationError(
            f"times, log-moneyness and total variance must have the same length, got "
            f"{len(times)}, {len(log_moneyness)} and {len(total_variance)}"
        )
    if not times:
        raise ValidationError("an SSVI fit needs at least one expiry")
    quotes = [_quotes(k, w) for k, w in zip(log_moneyness, total_variance, strict=True)]
    expiries = tuple(_positive(t, "time") for t in times)
    if any(b <= a for a, b in itertools.pairwise(expiries)):
        raise ValidationError(f"the expiries must be in increasing order, got {list(expiries)}")
    thetas = tuple(_at_the_money(k, w, t) for (k, w), t in zip(quotes, expiries, strict=True))
    for (t0, a), (t1, b) in itertools.pairwise(zip(expiries, thetas, strict=True)):
        if b < a:
            raise ValidationError(
                f"the at-the-money total variance falls from {a:.6g} at {t0:g} to {b:.6g} at "
                f"{t1:g}: the quotes have calendar arbitrage at the money"
            )

    def surface(z: Array) -> tuple[SsviParameters, list[Array]]:
        rho, share, gamma = float(z[0]), float(z[1]), float(z[2])
        parameters = SsviParameters(rho=rho, eta=2.0 * share / (1.0 + abs(rho)), gamma=gamma)
        fitted = [ssvi_slice(t, theta, parameters).total_variance(k)
                  for (k, _), t, theta in zip(quotes, expiries, thetas, strict=True)]  # fmt: skip
        return parameters, fitted

    def loss(z: Array) -> float:
        _, fitted = surface(z)
        return float(sum(np.sum((f - w) ** 2) for f, (_, w) in zip(fitted, quotes, strict=True)))

    bounds = [(-0.999, 0.999), (1e-6, 1.0), (1e-6, 0.5)]
    best: tuple[float, Array] | None = None
    for start in itertools.product((-0.5, 0.0, 0.5), (0.3, 0.8), (0.2, 0.45)):
        found = minimize(loss, np.array(start), method="Nelder-Mead", bounds=bounds,
                         options={"xatol": 1e-10, "fatol": 1e-20, "maxiter": 8000,
                                  "maxfev": 16000})  # fmt: skip
        if best is None or float(found.fun) < best[0]:
            best = (float(found.fun), np.asarray(found.x, dtype=float))
    assert best is not None
    parameters, fitted = surface(best[1])
    slices = tuple(ssvi_slice(t, theta, parameters)
                   for t, theta in zip(expiries, thetas, strict=True))  # fmt: skip
    residuals = tuple(tuple(float(r) for r in f - w)
                      for f, (_, w) in zip(fitted, quotes, strict=True))  # fmt: skip
    flat_fit = np.concatenate(fitted)
    flat_w = np.concatenate([w for _, w in quotes])
    flat_t = np.concatenate([np.full(w.size, t) for (_, w), t in zip(quotes, expiries,
                                                                      strict=True)])  # fmt: skip
    rmse = float(np.sqrt(np.mean((flat_fit - flat_w) ** 2)))
    rmse_vol = float(np.sqrt(np.mean((np.sqrt(flat_fit / flat_t) - np.sqrt(flat_w / flat_t)) ** 2)))
    return SsviFit(parameters=parameters, times=expiries, thetas=thetas, slices=slices,
                   residuals=residuals, rmse_variance=rmse, rmse_volatility=rmse_vol)  # fmt: skip


# --- forwards by parity -----------------------------------------------------------------------


@dataclass(frozen=True)
class ParityForward:
    r"""An expiry's discount factor and forward from put-call parity (:func:`parity_forward`).

    ``strikes`` are those used, ascending; ``residuals`` are :math:`C - P` minus the line, at
    them; ``rate`` is :math:`-\ln D / T`.
    """

    time: float
    discount: float
    forward: float
    rate: float
    strikes: tuple[float, ...]
    residuals: tuple[float, ...]


def parity_forward(
    strikes: ArrayLike, calls: ArrayLike, puts: ArrayLike, *, time: float, nearest: int
) -> ParityForward:
    r"""Return the discount factor and forward that put-call parity implies.

    :math:`C - P = D(F - K)` is a line in :math:`K` with slope :math:`-D` and intercept
    :math:`DF`, fitted by least squares on the ``nearest`` strikes closest to the one where
    :math:`|C - P|` is smallest: the strikes nearest the forward, the most liquid. Strikes far
    from the money, often stale, are left out. A discount factor or forward that is not
    positive is refused.
    """
    k, c, p = (np.asarray(v, dtype=float) for v in (strikes, calls, puts))
    if k.ndim != 1 or not k.shape == c.shape == p.shape:
        raise ValidationError(
            f"strikes, calls and puts must have the same length, got {k.shape}, {c.shape} and "
            f"{p.shape}"
        )
    if k.size < 2:
        raise ValidationError("parity needs at least two strikes with a call and a put")
    for values, name in ((k, "strikes"), (c, "calls"), (p, "puts")):
        _array(values, name)
    if np.unique(k).size != k.size:
        raise ValidationError("parity's strikes must be distinct")
    if not 2 <= nearest <= k.size:
        raise ValidationError(f"nearest must be from 2 to {k.size}, got {nearest}")
    t = _positive(time, "time")
    gap = c - p
    centre = k[int(np.argmin(np.abs(gap)))]
    chosen = np.array(sorted(range(k.size), key=lambda i: (abs(k[i] - centre), k[i]))[:nearest])
    chosen = chosen[np.argsort(k[chosen])]
    x, y = k[chosen], gap[chosen]
    slope, intercept = np.polyfit(x, y, 1)
    discount = -float(slope)
    if discount <= 0.0:
        raise ValidationError(
            f"the discount factor that parity implies, {discount:.6g}, is not positive: the "
            "quotes do not follow C - P = D (F - K)"
        )
    forward = float(intercept) / discount
    if forward <= 0.0:
        raise ValidationError(f"the forward that parity implies, {forward:.6g}, is not positive")
    residuals = y - (intercept + slope * x)
    return ParityForward(time=t, discount=discount, forward=forward,
                         rate=-math.log(discount) / t, strikes=tuple(float(v) for v in x),
                         residuals=tuple(float(r) for r in residuals))  # fmt: skip


# --- synthetic quotes -------------------------------------------------------------------------


@dataclass(frozen=True)
class SyntheticQuote:
    """A synthetic quote (:func:`synthetic_quotes`): labelled so wherever it is shown.

    ``volatility`` is the SSVI surface's; ``quoted_volatility`` adds the seeded noise and is
    the volatility halfway between the bid's and the ask's.
    """

    time: float
    strike: float
    option_type: OptionType
    bid: float
    ask: float
    volatility: float
    quoted_volatility: float


def synthetic_quotes(
    *,
    spot: float,
    rate: float,
    dividend_yield: float,
    times: Sequence[float],
    atm_volatility: Sequence[float],
    parameters: SsviParameters,
    moneyness: Sequence[float],
    noise: float,
    spread: float,
    rng: np.random.Generator,
) -> tuple[SyntheticQuote, ...]:
    r"""Return a call and a put at each expiry and strike, priced by Black-76 on SSVI.

    Each expiry's forward is :math:`S e^{(r - q)T}` and its discount factor :math:`e^{-rT}`;
    its :math:`\theta = \sigma_{ATM}^2 T` must not fall. A strike sits at :math:`k = x\sqrt T`
    for each ``moneyness`` :math:`x`. Its volatility is the surface's plus one draw of
    ``noise`` (a standard deviation, in volatility), the same for its call and its put so that
    parity holds; the bid and the ask are Black-76 at that volatility minus and plus half the
    ``spread``. The draws are in the order of the expiries, then the strikes.
    """
    s = _positive(spot, "spot")
    r = finite(rate, "rate")
    q = finite(dividend_yield, "dividend_yield")
    if len(times) != len(atm_volatility):
        raise ValidationError(
            f"times and atm_volatility must have the same length, got {len(times)} and "
            f"{len(atm_volatility)}"
        )
    if not moneyness:
        raise ValidationError("moneyness needs at least one point")
    points = _array(np.asarray(moneyness, dtype=float), "moneyness")
    expiries = tuple(_positive(t, "time") for t in times)
    if not expiries or any(b <= a for a, b in itertools.pairwise(expiries)):
        raise ValidationError(f"the expiries must be in increasing order, got {list(expiries)}")
    vols = tuple(_positive(v, "atm_volatility") for v in atm_volatility)
    thetas = tuple(v * v * t for v, t in zip(vols, expiries, strict=True))
    if any(b < a for a, b in itertools.pairwise(thetas)):
        raise ValidationError(
            f"the at-the-money total variance must not fall with the expiry, got {list(thetas)}"
        )
    if finite(noise, "noise") < 0.0:
        raise ValidationError(f"noise must be non-negative, got {noise}")
    if finite(spread, "spread") < 0.0:
        raise ValidationError(f"spread must be non-negative, got {spread}")
    out: list[SyntheticQuote] = []
    for t, theta in zip(expiries, thetas, strict=True):
        piece = ssvi_slice(t, theta, parameters)
        forward = s * math.exp((r - q) * t)
        for x in points:
            k = float(x) * math.sqrt(t)
            strike = forward * math.exp(k)
            truth = float(piece.implied_volatility(k))
            quoted = truth + noise * float(rng.standard_normal())
            low, high = quoted - spread / 2.0, quoted + spread / 2.0
            if low <= 0.0:
                raise ValidationError(
                    f"the bid's volatility at expiry {t:g} and strike {strike:.4g} is "
                    f"{low:.4g}, not positive: the spread or the noise is too wide"
                )
            for kind in (OptionType.CALL, OptionType.PUT):
                bid, ask = (black76_value(kind, forward=forward, strike=strike, time=t, rate=r,
                                          volatility=v).price for v in (low, high))  # fmt: skip
                out.append(SyntheticQuote(time=t, strike=strike, option_type=kind, bid=bid,
                                          ask=ask, volatility=truth,
                                          quoted_volatility=quoted))  # fmt: skip
    return tuple(out)
