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
"""

from __future__ import annotations

import math

from scipy.special import ndtr

from qrlab.core.errors import ValidationError
from qrlab.derivatives.contracts import BarrierKind, OptionType
from qrlab.derivatives.market import finite

__all__ = ["barrier_value"]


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
    """Return the value of a European barrier option with continuous monitoring.

    Parameters
    ----------
    option_type, kind
        Call or put; down or up, in or out.
    spot, strike, barrier, time, volatility
        Above zero; the spot strictly on the live side of the barrier.
    rate, dividend_yield
        Continuously compounded, a year.
    rebate
        Paid when a knock-out is hit, or at expiry when a knock-in never is; zero or more.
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
    lam = math.sqrt(mu**2 + 2.0 * r / sigma**2)
    phi = 1.0 if option_type is OptionType.CALL else -1.0
    eta = 1.0 if down else -1.0
    carry, discount = math.exp((b - r) * t), math.exp(-r * t)

    def n(value: float) -> float:
        return float(ndtr(value))

    x1 = math.log(s / x) / root + (1 + mu) * root
    x2 = math.log(s / h) / root + (1 + mu) * root
    y1 = math.log(h * h / (s * x)) / root + (1 + mu) * root
    y2 = math.log(h / s) / root + (1 + mu) * root
    z = math.log(h / s) / root + lam * root
    a = phi * s * carry * n(phi * x1) - phi * x * discount * n(phi * x1 - phi * root)
    bb = phi * s * carry * n(phi * x2) - phi * x * discount * n(phi * x2 - phi * root)
    ratio = h / s
    c = (phi * s * carry * ratio ** (2 * (mu + 1)) * n(eta * y1)
         - phi * x * discount * ratio ** (2 * mu) * n(eta * y1 - eta * root))  # fmt: skip
    d = (phi * s * carry * ratio ** (2 * (mu + 1)) * n(eta * y2)
         - phi * x * discount * ratio ** (2 * mu) * n(eta * y2 - eta * root))  # fmt: skip
    e = rebate * discount * (n(eta * x2 - eta * root)
                             - ratio ** (2 * mu) * n(eta * y2 - eta * root))  # fmt: skip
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
