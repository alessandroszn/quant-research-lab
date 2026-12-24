r"""Hedging in Heston's model: many deltas at once, two deltas, a second option (note 21.5).

**The surface.** A simulated hedge needs an option's value, its delta :math:`\partial V/\partial
S` and its slope in the variance :math:`\partial V/\partial v` at thousands of spots and
variances on every date. :func:`heston_surface` computes them once on a grid and reads them by a
bicubic spline. The grid runs over :math:`x = \ln(S/K)`, denser near the strike, and over
:math:`\sqrt v`; on it the COS series of :mod:`qrlab.derivatives.heston` is summed with one
matrix product, since the characteristic function is :math:`\exp(C(u) + D(u)\,v)` and only the
last factor depends on the variance. The series is differentiated term by term. Against the
direct formula, with a volatility of variance of 0.5, the delta's error stays below 0.0005 for
variances above 0.001, also on the last day, and reaches 0.0013 on that day for a variance near
zero. With an extreme one of 1 it is below 0.005 down to a month from expiry; on the last day it
is below 0.005 for variances above 0.001 and can reach 0.07 near zero, at the strike.

**Two deltas.** The model's delta :math:`\partial V/\partial S` holds the variance still while
the spot moves. With a correlation it does not stay still: the delta that leaves the least
variance in the P&L, hedging with the underlying alone, is the **minimum-variance** one,

.. math::

    \Delta_{mv} = \frac{\partial V}{\partial S}
        + \frac{\rho\sigma}{S}\,\frac{\partial V}{\partial v}.

**A second option** hedges the variance itself: its units are the ratio of the two slopes in the
variance, and the shares are what is left of the delta. When the second option hardly reacts to
the variance the ratio explodes, so the units have a limit, and the shares then cover the delta
of the units held.

A hedger who uses these knows the model's true parameters and today's variance. That is a best
case: a real one estimates both.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.interpolate import RectBivariateSpline

from qrlab.core.errors import ValidationError
from qrlab.derivatives.contracts import OptionType
from qrlab.derivatives.heston import (
    COS_WIDTH,
    HestonParameters,
    heston_cumulants,
    heston_exponents,
)
from qrlab.derivatives.market import finite

__all__ = [
    "HestonGreeks",
    "VegaNeutralHedge",
    "heston_surface",
    "minimum_variance_delta",
    "vega_neutral_hedge",
]

Array = NDArray[np.float64]

_SPOTS = 161  # the grid's nodes over ln(S/K)
_VARIANCES = 33  # and over the square root of the variance
_TERMS = (256, 8192)  # the fewest and the most terms of the series
_STILL = 1e-5  # a slope in the variance below this share of the strike is the grid's error
_NEGLIGIBLE = 1e-9  # the series stops where the characteristic function is below this


@dataclass(frozen=True)
class HestonGreeks:
    """An option's ``value``, ``delta`` (dV/dS) and ``variance_slope`` (dV/dv), point by point."""

    value: Array
    delta: Array
    variance_slope: Array


def _points(values: ArrayLike, name: str, *, zero: bool) -> Array:
    out = np.asarray(values, dtype=float)
    if out.ndim != 1 or out.size == 0:
        raise ValidationError(f"the {name}s must be a flat list with at least one value")
    low = np.any(out < 0) if zero else np.any(out <= 0)
    if not np.all(np.isfinite(out)) or low:
        raise ValidationError(f"every {name} must be {'at least' if zero else 'above'} zero")
    return out


def _put_on_grid(x: Array, v: Array, *, time: float, drift: float, discount: float,
                 parameters: HestonParameters) -> tuple[Array, Array, Array]:  # fmt: skip
    """Return a put of strike 1 over ln(S/K) by variance: value, dV/dx and dV/dv."""
    p = parameters
    cumulants = heston_cumulants(time, replace(p, v0=float(v[-1])))
    spread = math.sqrt(cumulants.c2 + math.sqrt(cumulants.c4))
    half = COS_WIDTH * spread + abs(drift) * time + abs(cumulants.c1)
    a, b = min(float(x[0]), 0.0) - half, max(float(x[-1]), 0.0) + half
    length = b - a
    terms = _TERMS[0]
    while terms < _TERMS[1]:  # the law from a variance of zero is the narrowest on the grid
        last, _ = heston_exponents(np.array([terms * math.pi / length]), time, p)
        if float(last[0].real) < math.log(_NEGLIGIBLE):
            break
        terms *= 2
    k = np.arange(terms)
    u = k * math.pi / length
    constant, slope = heston_exponents(u, time, p)
    cos_a, sin_a = np.cos(-u * a), np.sin(-u * a)  # the put pays on ln(S_T/K) < 0
    chi = (cos_a - math.exp(a) + u * sin_a) / (1.0 + u * u)
    psi = np.where(k == 0, -a, sin_a / np.where(k == 0, 1.0, u))
    weights = 2.0 / length * (psi - chi)
    weights[0] *= 0.5
    wave = np.exp(1j * np.outer(x + drift * time - a, u)) * (np.exp(constant) * weights)
    decay = np.exp(np.outer(slope, v))
    value = discount * (wave @ decay).real
    dx = discount * ((wave * (1j * u)) @ decay).real
    dv = discount * ((wave * slope) @ decay).real
    return value, dx, dv


def heston_surface(option_type: OptionType, spot: ArrayLike, variance: ArrayLike, *,
                   strike: float, time: float, rate: float, dividend_yield: float,
                   parameters: HestonParameters) -> HestonGreeks:  # fmt: skip
    """Return a European option's value, delta and slope in the variance at many points at once.

    ``spot`` and ``variance`` are flat arrays of the same length: today's spot and variance of
    each point; ``parameters.v0`` is not used. ``rate`` and ``dividend_yield`` are continuously
    compounded, a year, and ``time`` the years to expiry. A slope in the variance below 0.00001
    of the strike is returned as zero: beside it the grid's own error is no longer small, and a
    ratio of two such slopes would be noise.
    """
    s, v = _points(spot, "spot", zero=False), _points(variance, "variance", zero=True)
    if s.shape != v.shape:
        raise ValidationError(
            f"spot and variance must have the same shape, got {s.shape} and {v.shape}"
        )
    k, t = finite(strike, "strike"), finite(time, "time")
    if k <= 0 or t <= 0:
        raise ValidationError(f"strike and time must be above zero, got {strike} and {time}")
    r, q = finite(rate, "rate"), finite(dividend_yield, "dividend_yield")
    x = np.log(s / k)
    bend = 0.6 * math.sqrt(parameters.theta * t)
    low, high = (
        math.asinh((float(np.min(x)) - 1e-3) / bend),
        math.asinh((float(np.max(x)) + 1e-3) / bend),
    )
    grid_x = np.sinh(np.linspace(low, high, _SPOTS)) * bend
    top = 1.001 * math.sqrt(max(float(np.max(v)), parameters.theta / 4))
    root = np.linspace(0.0, top, _VARIANCES)
    discount = math.exp(-r * t)
    value, dx, dv = _put_on_grid(grid_x, root * root, time=t, drift=r - q, discount=discount,
                                 parameters=parameters)  # fmt: skip
    share = np.exp(grid_x)[:, None]
    delta = dx / share
    if option_type is OptionType.CALL:  # put-call parity
        value = value + share * math.exp(-q * t) - discount
        delta = delta + math.exp(-q * t)
    at = np.sqrt(v)
    read = [np.asarray(RectBivariateSpline(grid_x, root, z, s=0).ev(x, at), dtype=float)
            for z in (value, delta, dv)]  # fmt: skip
    slope = np.where(np.abs(read[2]) < _STILL, 0.0, read[2])
    return HestonGreeks(value=k * read[0], delta=read[1], variance_slope=k * slope)


def minimum_variance_delta(
    greeks: HestonGreeks, spot: ArrayLike, parameters: HestonParameters
) -> Array:
    r"""Return :math:`\partial V/\partial S + (\rho\sigma/S)\,\partial V/\partial v`."""
    s = _points(spot, "spot", zero=False)
    tilt = parameters.rho * parameters.sigma
    return np.asarray(greeks.delta + tilt / s * greeks.variance_slope, dtype=float)


@dataclass(frozen=True)
class VegaNeutralHedge:
    """Units of the second option and shares held against one option sold, point by point.

    ``limited`` marks the points where the units reached their limit.
    """

    units: Array
    shares: Array
    limited: NDArray[np.bool_]


def vega_neutral_hedge(
    first: HestonGreeks, second: HestonGreeks, *, max_units: float
) -> VegaNeutralHedge:
    """Return the hedge of ``first`` with ``second`` and the underlying.

    The units are the ratio of the two slopes in the variance, at most ``max_units`` either way;
    the shares are the first option's delta less that of the units held. Where the second
    option's slope is zero the units are the limit, or zero if the first's is zero too.
    """
    limit = finite(max_units, "max_units")
    if limit <= 0:
        raise ValidationError(f"max_units must be above zero, got {max_units}")
    a, b = first.variance_slope, second.variance_slope
    flat = b == 0
    ratio = np.where(flat & (a != 0), np.copysign(math.inf, a), 0.0)
    np.divide(a, b, out=ratio, where=~flat)
    units = np.clip(ratio, -limit, limit)
    return VegaNeutralHedge(units=units, shares=first.delta - units * second.delta,
                            limited=np.abs(ratio) > limit)  # fmt: skip
