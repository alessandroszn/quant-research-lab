r"""Barrier options in closed form: Reiner and Rubinstein (1991), as written by Haug (17.2b).

Continuous monitoring, a rebate paid at the hit for knock-outs and at expiry for knock-ins,
cost of carry :math:`b = r - q`. With :math:`\mu = (b - \sigma^2/2)/\sigma^2`,
:math:`\lambda = \sqrt{\mu^2 + 2r/\sigma^2}` and Haug's terms A to F
(:math:`\phi = 1` for a call and :math:`-1` for a put, :math:`\eta = 1` for a down barrier and
:math:`-1` for an up one), each of the eight options is a sum of those terms, by whether the
strike is above or below the barrier (Haug, *The Complete Guide to Option Pricing Formulas*,
"Standard barrier options").

In 17.2 the formula is the second route that checks the finite-difference grid; 17.4 prices
barrier options with it.

**Double barriers** (21.4), a lower level L and an upper one U watched continuously. With
:math:`D = \ln(U/L)`, :math:`x = \ln(S/L)` and :math:`\nu` the log price's drift, the chance to
end in an interval without a touch is a sum over the start's mirror images (Ikeda and Kunitomo
1992, with flat levels):

.. math::

    \sum_n e^{2\nu nD/\sigma^2} P(x + 2nD + \nu T + \sigma W_T \in I)
    - e^{2\nu(nD - x)/\sigma^2} P(-x + 2nD + \nu T + \sigma W_T \in I),

taken at :math:`\nu = b \pm \sigma^2/2` for the asset's and the strike's parts. Separating time
and price gives the same value as a series of sines, with decays
:math:`e^{-(\sigma n\pi/D)^2 T/2}`. The images converge fast when the levels are far apart for the
life, the sines when they are near.

**Partial-time barriers** (21.4; Heynen and Kat 1994), one level watched until a date
:math:`t_1` or from it: chances for the two dates :math:`t_1` and T from the bivariate normal,
the live one less its reflected image. :func:`partial_barrier_integral` is the second route: one
integral over the price at :math:`t_1`, without the bivariate normal.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.integrate import quad
from scipy.special import log_ndtr, ndtr

from qrlab.core.errors import ValidationError
from qrlab.derivatives.bivariate import bivariate_normal
from qrlab.derivatives.black_scholes import bsm_value
from qrlab.derivatives.contracts import BarrierKind, OptionType, Watched
from qrlab.derivatives.market import finite

__all__ = [
    "SeriesValue",
    "barrier_value",
    "double_barrier_images",
    "double_barrier_sines",
    "double_barrier_value",
    "partial_barrier_formula",
    "partial_barrier_integral",
    "partial_barrier_value",
]

_EPS = float(np.finfo(float).eps)
_MAX_EXPONENT = 700.0  # e to more than this overflows
_MAX_TERMS = 100_000
_ROUNDING = 1e-9  # relative to the spot: a sum that may lose more than this takes the other route


def barrier_value(
    option_type: OptionType,
    kind: BarrierKind,
    *,
    spot: float,
    strike: float,
    barrier: float,
    time: float,
    rate: float,
    dividend_yield: float,
    volatility: float,
    rebate: float,
) -> float:
    r"""Return the value of a European barrier option with continuous monitoring.

    Parameters
    ----------
    option_type, kind
        Call or put; down or up, in or out.
    spot, strike, barrier, time, volatility
        Above zero; the spot strictly on the live side of the barrier.
    rate, dividend_yield
        Continuously compounded, a year.
    rebate
        Paid when a knock-out is hit, or at expiry when a knock-in never is; zero or more. With
        one paid at the hit, a rate below :math:`-\mu^2\sigma^2/2` is refused: the rebate's
        formula has no real root there.
    """
    for name, value in (("spot", spot), ("strike", strike), ("barrier level", barrier),
                        ("time", time), ("volatility", volatility)):  # fmt: skip
        if not (math.isfinite(value) and value > 0):
            raise ValidationError(f"{name} must be above zero, got {value}")
    r, q = finite(rate, "rate"), finite(dividend_yield, "dividend_yield")
    if not (math.isfinite(rebate) and rebate >= 0):
        raise ValidationError(f"rebate must be zero or more, got {rebate}")
    down = kind in (BarrierKind.DOWN_AND_OUT, BarrierKind.DOWN_AND_IN)
    if (down and spot <= barrier) or (not down and spot >= barrier):
        raise ValidationError(
            f"the spot {spot} is at or beyond its barrier {barrier}: the option is knocked "
            "out or in already"
        )
    s, x, h, t, sigma = spot, strike, barrier, time, volatility
    b = r - q
    root = sigma * math.sqrt(t)
    mu = (b - 0.5 * sigma**2) / sigma**2
    phi = 1.0 if option_type is OptionType.CALL else -1.0
    eta = 1.0 if down else -1.0
    carry, discount = math.exp((b - r) * t), math.exp(-r * t)

    def n(value: float) -> float:
        return float(ndtr(value))

    x1 = math.log(s / x) / root + (1 + mu) * root
    x2 = math.log(s / h) / root + (1 + mu) * root
    y1 = math.log(h * h / (s * x)) / root + (1 + mu) * root
    y2 = math.log(h / s) / root + (1 + mu) * root
    a = phi * s * carry * n(phi * x1) - phi * x * discount * n(phi * x1 - phi * root)
    bb = phi * s * carry * n(phi * x2) - phi * x * discount * n(phi * x2 - phi * root)
    ratio = h / s
    c = (phi * s * carry * ratio ** (2 * (mu + 1)) * n(eta * y1)
         - phi * x * discount * ratio ** (2 * mu) * n(eta * y1 - eta * root))  # fmt: skip
    d = (phi * s * carry * ratio ** (2 * (mu + 1)) * n(eta * y2)
         - phi * x * discount * ratio ** (2 * mu) * n(eta * y2 - eta * root))  # fmt: skip
    e = rebate * discount * (n(eta * x2 - eta * root)
                             - ratio ** (2 * mu) * n(eta * y2 - eta * root))  # fmt: skip
    f = 0.0
    if rebate > 0 and kind.knock_out:  # paid at the hit: only this term needs lambda
        square = mu**2 + 2.0 * r / sigma**2
        if square < 0:
            raise ValidationError(
                f"the rate {r} is too negative for the formula of a rebate paid at the hit: "
                "value it by Monte Carlo on dates, or without the rebate"
            )
        lam = math.sqrt(square)
        z = math.log(h / s) / root + lam * root
        f = rebate * (ratio ** (mu + lam) * n(eta * z)
                      + ratio ** (mu - lam) * n(eta * z - 2 * eta * lam * root))  # fmt: skip
    above = x > h
    call = option_type is OptionType.CALL
    # Haug's sums, by (kind, call, strike above the barrier)
    sums = {
        (BarrierKind.DOWN_AND_IN, True, True): c + e,
        (BarrierKind.DOWN_AND_IN, True, False): a - bb + d + e,
        (BarrierKind.DOWN_AND_IN, False, True): bb - c + d + e,
        (BarrierKind.DOWN_AND_IN, False, False): a + e,
        (BarrierKind.UP_AND_IN, True, True): a + e,
        (BarrierKind.UP_AND_IN, True, False): bb - c + d + e,
        (BarrierKind.UP_AND_IN, False, True): a - bb + d + e,
        (BarrierKind.UP_AND_IN, False, False): c + e,
        (BarrierKind.DOWN_AND_OUT, True, True): a - c + f,
        (BarrierKind.DOWN_AND_OUT, True, False): bb - d + f,
        (BarrierKind.DOWN_AND_OUT, False, True): a - bb + c - d + f,
        (BarrierKind.DOWN_AND_OUT, False, False): f,
        (BarrierKind.UP_AND_OUT, True, True): f,
        (BarrierKind.UP_AND_OUT, True, False): a - bb + c - d + f,
        (BarrierKind.UP_AND_OUT, False, True): bb - d + f,
        (BarrierKind.UP_AND_OUT, False, False): a - c + f,
    }
    terms = sums[(kind, call, above)]
    return float(terms)


# Double barriers (21.4) ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SeriesValue:
    """A series' sum, the terms it took and an estimate of what rounding may have lost."""

    price: float
    terms: int
    rounding: float


def _positive(**values: float) -> None:
    for name, value in values.items():
        if not (math.isfinite(value) and value > 0):
            raise ValidationError(f"{name.replace('_', ' ')} must be above zero, got {value}")


def _double_inputs(option_type: OptionType, spot: float, strike: float, lower: float,
                   upper: float, time: float, rate: float, dividend_yield: float,
                   volatility: float) -> tuple[float, float, float, float]:  # fmt: skip
    """Check a double barrier's inputs; return ln(U/L), ln(S/L) and the interval that pays."""
    _positive(spot=spot, strike=strike, lower=lower, upper=upper, time=time, volatility=volatility)
    finite(rate, "rate")
    finite(dividend_yield, "dividend_yield")
    if not lower < spot < upper:
        raise ValidationError(
            f"the spot {spot} is not between the barriers {lower} and {upper}: the option is "
            "knocked out or in already"
        )
    width, k = math.log(upper / lower), math.log(strike / lower)
    if option_type is OptionType.CALL:
        return width, math.log(spot / lower), max(k, 0.0), width
    return width, math.log(spot / lower), 0.0, min(k, width)


def _log_between(lo: float, hi: float, centre: float, root: float) -> float:
    """Return the log of a normal's chance to fall in (lo, hi), from its smaller tails."""
    if centre <= 0.5 * (lo + hi):
        far, near = (centre - lo) / root, (centre - hi) / root
    else:
        far, near = (hi - centre) / root, (lo - centre) / root
    big, small = float(log_ndtr(far)), float(log_ndtr(near))
    return big + math.log(-math.expm1(small - big)) if big > small else -math.inf


def double_barrier_images(option_type: OptionType, *, spot: float, strike: float, lower: float,
                          upper: float, time: float, rate: float, dividend_yield: float,
                          volatility: float, terms: int | None = None) -> SeriesValue:  # fmt: skip
    """Return a double knock-out by the images (see the module note).

    ``terms`` sums exactly that many (n = 0, then each pair of -n and n) instead of stopping
    when they no longer count.
    """
    width, x, lo, hi = _double_inputs(option_type, spot, strike, lower, upper, time, rate,
                                      dividend_yield, volatility)  # fmt: skip
    if lo >= hi:
        return SeriesValue(0.0, 0, 0.0)
    root, variance = volatility * math.sqrt(time), volatility**2

    def chance(nu: float) -> tuple[float, int, float]:
        total = size = 0.0
        for n in range(_MAX_TERMS if terms is None else terms):
            added = 0.0
            for m in {n, -n}:
                for sign, weight, centre in (
                    (1.0, 2 * nu * m * width / variance, x + 2 * m * width + nu * time),
                    (-1.0, 2 * nu * (m * width - x) / variance, -x + 2 * m * width + nu * time),
                ):
                    log = weight + _log_between(lo, hi, centre, root)
                    part = math.exp(min(log, _MAX_EXPONENT))
                    added += sign * part
                    size += part * (2.0 + abs(weight))
            total += added
            if terms is None and n > 0 and abs(added) < 1e-17:
                return total, n + 1, _EPS * size
        return total, terms or _MAX_TERMS, _EPS * size

    drift = rate - dividend_yield
    asset, na, ea = chance(drift + 0.5 * variance)
    cash, nc, ec = chance(drift - 0.5 * variance)
    s, k = spot * math.exp(-dividend_yield * time), strike * math.exp(-rate * time)
    sign = 1.0 if option_type is OptionType.CALL else -1.0
    return SeriesValue(sign * (s * asset - k * cash), max(na, nc), s * ea + k * ec)


def double_barrier_sines(option_type: OptionType, *, spot: float, strike: float, lower: float,
                         upper: float, time: float, rate: float, dividend_yield: float,
                         volatility: float, terms: int | None = None) -> SeriesValue:  # fmt: skip
    """Return a double knock-out by the series of sines (see the module note).

    ``terms`` sums exactly that many instead of stopping when they no longer count. The price is
    NaN, with an infinite ``rounding``, where a term would overflow: a drift that dominates the
    volatility.
    """
    width, x, lo, hi = _double_inputs(option_type, spot, strike, lower, upper, time, rate,
                                      dividend_yield, volatility)  # fmt: skip
    if lo >= hi:
        return SeriesValue(0.0, 0, 0.0)
    variance = volatility**2
    tilt = -(rate - dividend_yield - 0.5 * variance) / variance
    shift = tilt * x - (0.5 * variance * tilt**2 + rate) * time
    sign = 1.0 if option_type is OptionType.CALL else -1.0
    total = size = 0.0
    limit = _MAX_TERMS if terms is None else terms
    for n in range(1, limit + 1):
        w = n * math.pi / width
        decay = shift - 0.5 * variance * w * w * time
        added = largest = 0.0
        for amount, c in ((lower, 1.0 - tilt), (-strike, -tilt)):
            for side, y in ((1.0, hi), (-1.0, lo)):  # the integral of e^(cy) sin(wy)
                exponent = decay + c * y
                if exponent > _MAX_EXPONENT:
                    return SeriesValue(math.nan, n, math.inf)
                scale = amount * math.exp(exponent) / (c * c + w * w)
                added += side * scale * (c * math.sin(w * y) - w * math.cos(w * y))
                largest += abs(scale) * (abs(c) + w) * (2.0 + abs(shift) + abs(c * y))
        total += added * math.sin(w * x)
        size += largest
        if terms is None and largest < 1e-17 * spot * width:
            limit = n
            break
    factor = 2.0 / width
    return SeriesValue(sign * factor * total, limit, factor * _EPS * size)


def double_barrier_value(option_type: OptionType, *, knock_out: bool, spot: float, strike: float,
                         lower: float, upper: float, time: float, rate: float,
                         dividend_yield: float, volatility: float) -> float:  # fmt: skip
    r"""Return a European double-barrier option's value, both levels watched continuously.

    A knock-out takes the images while :math:`\sigma\sqrt T` is at most half of
    :math:`\ln(U/L)` and the sines above it, unless rounding would cost the sines more than
    1e-9 of the spot. A knock-in is the vanilla option less the knock-out.

    Parameters
    ----------
    option_type, knock_out
        Call or put; ended (or started) by the first touch of either level.
    spot, strike, lower, upper, time, volatility
        Above zero; the spot strictly between the two levels.
    rate, dividend_yield
        Continuously compounded, a year.
    """
    inputs: dict[str, Any] = {"spot": spot, "strike": strike, "time": time, "rate": rate,
              "dividend_yield": dividend_yield, "volatility": volatility}  # fmt: skip
    width = _double_inputs(option_type, spot, strike, lower, upper, time, rate, dividend_yield,
                           volatility)[0]  # fmt: skip
    if volatility * math.sqrt(time) <= 0.5 * width:
        out = double_barrier_images(option_type, lower=lower, upper=upper, **inputs)
    else:
        out = double_barrier_sines(option_type, lower=lower, upper=upper, **inputs)
        if out.rounding > _ROUNDING * spot:
            out = double_barrier_images(option_type, lower=lower, upper=upper, **inputs)
    price = max(out.price, 0.0)
    return price if knock_out else bsm_value(option_type, **inputs).price - price


# Partial-time barriers (21.4) ---------------------------------------------------------------------


def _partial_out(option_type: OptionType, side: float, until: bool, spot: float, strike: float,
                 barrier: float, t1: float, time: float, rate: float, dividend_yield: float,
                 sigma: float) -> tuple[float, float]:  # fmt: skip
    """Return a knock-out live above (``side`` 1) or below (-1) the level, and its rounding."""
    h, k = math.log(barrier / spot), math.log(strike / spot)
    phi = 1.0 if option_type is OptionType.CALL else -1.0
    s1, s, rho = sigma * math.sqrt(t1), sigma * math.sqrt(time), math.sqrt(t1 / time)
    size = 0.0

    def pair(m1: float, m: float, edge: float, sign: float, correlation: float) -> float:
        """Return P(live at t1, sign (X_T - edge) > 0) for means m1 and m."""
        return bivariate_normal(side * (m1 - h) / s1, sign * (m - edge) / s,
                                correlation * side * sign)  # fmt: skip

    def chance(nu: float) -> float:
        """Return P(not knocked, phi (X_T - k) > 0) when the log price drifts at nu."""
        nonlocal size
        exponent = 2 * nu * h / sigma**2
        if exponent > _MAX_EXPONENT:
            size = math.inf
            return math.nan
        weight = math.exp(exponent)
        size += 1.0 + weight * (1.0 + abs(exponent))
        if until:
            return (pair(nu * t1, nu * time, k, phi, rho)
                    - weight * pair(2 * h + nu * t1, 2 * h + nu * time, k, phi, rho))  # fmt: skip

        def beyond(edge: float) -> float:  # ends on the live side of an edge there
            image = pair(-nu * t1, 2 * h + nu * time, edge, side, -rho)
            return pair(nu * t1, nu * time, edge, side, rho) - weight * image

        if phi == side:
            return beyond(max(k, h) if side > 0 else min(k, h))
        return 0.0 if side * (k - h) <= 0 else beyond(h) - beyond(k)

    drift = rate - dividend_yield
    asset, cash = chance(drift + 0.5 * sigma**2), chance(drift - 0.5 * sigma**2)
    s0, k0 = spot * math.exp(-dividend_yield * time), strike * math.exp(-rate * time)
    return phi * (s0 * asset - k0 * cash), 4 * _EPS * size * max(s0, k0)


def _sides(kind: BarrierKind, watched: Watched) -> tuple[float, ...]:
    if watched is Watched.FROM_CROSSING_ONLY:
        return (1.0, -1.0)
    return (1.0,) if kind.down else (-1.0,)


def _partial_inputs(kind: BarrierKind, watched: Watched, spot: float, strike: float,
                    barrier: float, window_time: float, time: float, rate: float,
                    dividend_yield: float, volatility: float) -> None:  # fmt: skip
    _positive(spot=spot, strike=strike, barrier_level=barrier, time=time, volatility=volatility)
    finite(rate, "rate")
    finite(dividend_yield, "dividend_yield")
    if not 0 <= window_time <= time:
        raise ValidationError(
            f"the window's time must be from zero to the expiry's {time}, got {window_time}"
        )
    live = spot > barrier if kind.down else spot < barrier
    if watched is Watched.UNTIL and not live:
        raise ValidationError(
            f"the spot {spot} is at or beyond its barrier {barrier}: the option is knocked "
            "out or in already"
        )


def partial_barrier_formula(option_type: OptionType, kind: BarrierKind, watched: Watched, *,
                            spot: float, strike: float, barrier: float, window_time: float,
                            time: float, rate: float, dividend_yield: float,
                            volatility: float) -> SeriesValue:  # fmt: skip
    """Return :func:`partial_barrier_value`'s knock-out by the bivariate normal alone.

    ``terms`` counts the sides it adds (two when only a crossing counts). ``window_time`` is
    above zero. The price is NaN, with an infinite ``rounding``, where an image's weight would
    overflow.
    """
    _partial_inputs(kind, watched, spot, strike, barrier, window_time, time, rate, dividend_yield,
                    volatility)  # fmt: skip
    if window_time == 0:
        raise ValidationError("the formula needs a window's date after today")
    parts = [_partial_out(option_type, side, watched is Watched.UNTIL, spot, strike, barrier,
                          window_time, time, rate, dividend_yield, volatility)
             for side in _sides(kind, watched)]  # fmt: skip
    return SeriesValue(sum(price for price, _ in parts), len(parts),
                       sum(rounding for _, rounding in parts))  # fmt: skip


def partial_barrier_value(option_type: OptionType, kind: BarrierKind, watched: Watched, *,
                          spot: float, strike: float, barrier: float, window_time: float,
                          time: float, rate: float, dividend_yield: float,
                          volatility: float) -> float:  # fmt: skip
    """Return a European option whose barrier is watched for part of its life (21.4).

    Parameters
    ----------
    option_type, kind, watched
        Call or put; the barrier; when it is watched and what happens as the watch starts. With
        ``FROM_CROSSING_ONLY`` a down and an up barrier are the same.
    spot, strike, barrier, time, volatility
        Above zero. The spot must be on the live side only when the watch has begun.
    window_time
        The window's date in years, from zero to ``time``.
    rate, dividend_yield
        Continuously compounded, a year.

    The bivariate normal's formula, or the integral where the drift so dominates the volatility
    that the formula could lose more than 1e-9 of the spot to rounding.
    """
    _partial_inputs(kind, watched, spot, strike, barrier, window_time, time, rate, dividend_yield,
                    volatility)  # fmt: skip
    inputs = {"spot": spot, "strike": strike, "time": time, "rate": rate,
              "dividend_yield": dividend_yield, "volatility": volatility}  # fmt: skip
    vanilla = bsm_value(option_type, **inputs).price
    if window_time == 0:
        out = _watched_from_today(option_type, kind, watched, vanilla, barrier, inputs)
    else:
        formula = partial_barrier_formula(option_type, kind, watched, spot=spot, strike=strike,
                                          barrier=barrier, window_time=window_time, time=time,
                                          rate=rate, dividend_yield=dividend_yield,
                                          volatility=volatility)  # fmt: skip
        out = formula.price
        if formula.rounding > _ROUNDING * spot and window_time < time:
            out = _integral_out(option_type, kind, watched, spot, strike, barrier, window_time,
                                time, rate, dividend_yield, volatility)  # fmt: skip
    out = max(out, 0.0)
    return out if kind.knock_out else vanilla - out


def _watched_from_today(
    option_type: OptionType,
    kind: BarrierKind,
    watched: Watched,
    vanilla: float,
    barrier: float,
    inputs: dict[str, float],
) -> float:
    """Return the knock-out at a window's date of today: a vanilla, or today's barrier."""
    if watched is Watched.UNTIL:
        return vanilla
    above = inputs["spot"] > barrier
    if inputs["spot"] == barrier or (watched is Watched.FROM_BEYOND_KNOCKS and above != kind.down):
        return 0.0
    out = BarrierKind.DOWN_AND_OUT if above else BarrierKind.UP_AND_OUT
    return barrier_value(option_type, out, barrier=barrier, rebate=0.0, **inputs)


def _integral_out(option_type: OptionType, kind: BarrierKind, watched: Watched, spot: float,
                  strike: float, barrier: float, t1: float, time: float, rate: float,
                  dividend_yield: float, sigma: float) -> float:  # fmt: skip
    h, nu = math.log(barrier / spot), rate - dividend_yield - 0.5 * sigma**2
    mean, s1, left = nu * t1, sigma * math.sqrt(t1), time - t1
    common = {"strike": strike, "time": left, "rate": rate, "dividend_yield": dividend_yield,
              "volatility": sigma}  # fmt: skip
    total = 0.0
    for side in _sides(kind, watched):
        out = BarrierKind.DOWN_AND_OUT if side > 0 else BarrierKind.UP_AND_OUT

        def integrand(x: float, side: float = side, out: BarrierKind = out) -> float:
            density = math.exp(-0.5 * ((x - mean) / s1) ** 2) / (s1 * math.sqrt(2 * math.pi))
            price = spot * math.exp(x)
            if watched is Watched.UNTIL:  # alive so far, then a vanilla option
                alive = -math.expm1(-2 * h * (h - x) / s1**2)
                return density * alive * bsm_value(option_type, spot=price, **common).price
            if side * (price - barrier) <= 0:
                return 0.0
            return density * barrier_value(option_type, out, spot=price, barrier=barrier,
                                           rebate=0.0, **common)  # fmt: skip

        ends = (max(h, mean - 12 * s1), max(h, mean) + 12 * s1)
        if side < 0:
            ends = (min(h, mean) - 12 * s1, min(h, mean + 12 * s1))
        inside = (mean, mean - 3 * s1, mean + 3 * s1, math.log(strike / spot), h + side * 3 * s1)
        points = sorted({x for x in inside if ends[0] < x < ends[1]})
        total += quad(integrand, *ends, points=points or None, epsabs=1e-12 * spot, epsrel=1e-12,
                      limit=400)[0]  # fmt: skip
    return float(math.exp(-rate * t1) * total)


def partial_barrier_integral(option_type: OptionType, kind: BarrierKind, watched: Watched, *,
                             spot: float, strike: float, barrier: float, window_time: float,
                             time: float, rate: float, dividend_yield: float,
                             volatility: float) -> float:  # fmt: skip
    """Return :func:`partial_barrier_value` by one integral over the price at the window's date.

    The second route: the vanilla formula or :func:`barrier_value` from that date on, without
    the bivariate normal. The date is strictly between today and expiry.
    """
    _partial_inputs(kind, watched, spot, strike, barrier, window_time, time, rate, dividend_yield,
                    volatility)  # fmt: skip
    if not 0 < window_time < time:
        raise ValidationError("the integral needs a window's date strictly inside the life")
    out = _integral_out(option_type, kind, watched, spot, strike, barrier, window_time, time, rate,
                        dividend_yield, volatility)  # fmt: skip
    if kind.knock_out:
        return out
    return bsm_value(option_type, spot=spot, strike=strike, time=time, rate=rate,
                     dividend_yield=dividend_yield, volatility=volatility).price - out  # fmt: skip
