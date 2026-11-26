r"""Exotic options in closed form (design note 17.4, step 17.4a).

Each formula is the one its source writes, with the cost of carry :math:`b = r - q` as in
Haug's *The Complete Guide to Option Pricing Formulas*:

- **digital options**: cash-or-nothing :math:`A e^{-rT} N(\phi d_2)` and asset-or-nothing
  :math:`S e^{(b-r)T} N(\phi d_1)` (Reiner and Rubinstein 1991);
- **geometric Asian options** on discrete fixings: the log of the geometric average is normal,
  with mean :math:`\ln S + \overline{\ln F(t_i)/S} - \tfrac12\sigma^2\bar t` from each fixing's
  forward on the curve, and variance :math:`\sigma^2 n^{-2} \sum_i\sum_j \min(t_i, t_j)`; the
  continuous limit is Kemna and Vorst (1990), :math:`\sigma_A = \sigma/\sqrt3`,
  :math:`b_A = \tfrac12(b - \sigma^2/6)`;
- **lookback options** with continuous monitoring: the floating strike (Goldman, Sosin and
  Gatto 1979) and the fixed strike (Conze and Viswanathan 1991). Their :math:`\sigma^2/(2b)`
  term is 0/0 at :math:`b = 0`, where the value is the mean of the formula at
  :math:`b = \pm 10^{-6}`, accurate to about 1e-9. The running extreme includes today's
  spot;
- **compound options** (Geske 1979), the four of them, with the critical spot found by Brent's
  method and the **bivariate normal** by Genz's (2004) algorithm, accurate to about 1e-15;
- **barriers watched on dates** by the continuous formula with the barrier moved away from the
  spot by :math:`e^{\beta\sigma\sqrt{\Delta t}}`, :math:`\beta = -\zeta(1/2)/\sqrt{2\pi}`
  (Broadie, Glasserman and Kou 1997): an approximation, and labelled so.

:func:`exotic_value` values a dated contract. A path's formulas (barriers, lookbacks,
compounds) hold the zero rate at expiry (at the underlying's expiry for a compound)
constant, as 17.2's trees and grids do; digitals and Asian options follow the curve exactly.
The Greeks are central differences of the closed form, labelled as bumps.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr

from qrlab.core.errors import ValidationError
from qrlab.derivatives.barriers import barrier_value
from qrlab.derivatives.contracts import (
    Asian,
    Average,
    Compound,
    Digital,
    DigitalKind,
    Lookback,
    LookbackStrike,
    OptionContract,
    OptionType,
)
from qrlab.derivatives.market import CashDividends, DividendYield, Market, finite

__all__ = [
    "BGK_BETA",
    "ExoticValue",
    "asset_or_nothing_value",
    "bgk_level",
    "bivariate_normal",
    "cash_or_nothing_value",
    "compound_critical_spot",
    "compound_value",
    "exotic_value",
    "geometric_asian_value",
    "kemna_vorst_value",
    "lookback_value",
]

BGK_BETA = 0.5825971579390107
r"""Broadie, Glasserman and Kou's :math:`\beta = -\zeta(1/2)/\sqrt{2\pi}`."""
_SMALL_CARRY = 1e-6  # |b| below this: a lookback's 0/0 by the mean at b = +-1e-6
_BUMP = {"spot": 1e-4, "gamma": 1e-3, "volatility": 1e-4, "rate": 1e-4}


def _phi(option_type: OptionType) -> float:
    return 1.0 if option_type is OptionType.CALL else -1.0


def _positive(**values: float) -> None:
    for name, value in values.items():
        if not (math.isfinite(value) and value > 0):
            raise ValidationError(f"{name.replace('_', ' ')} must be above zero, got {value}")


def _d1(spot: float, strike: float, time: float, carry: float, volatility: float) -> float:
    return (math.log(spot / strike) + (carry + 0.5 * volatility**2) * time) / (
        volatility * math.sqrt(time)
    )


def _bsm(option_type: OptionType, spot: float, strike: float, time: float, rate: float,
         carry: float, volatility: float) -> float:  # fmt: skip
    phi = _phi(option_type)
    d1 = _d1(spot, strike, time, carry, volatility)
    d2 = d1 - volatility * math.sqrt(time)
    return phi * (spot * math.exp((carry - rate) * time) * ndtr(phi * d1)
                  - strike * math.exp(-rate * time) * ndtr(phi * d2))  # fmt: skip


# The bivariate normal (Genz 2004) -------------------------------------------------------------

_GAUSS = {
    6: ((0.1713244923791705, 0.3607615730481384, 0.4679139345726904),
        (0.9324695142031522, 0.6612093864662647, 0.2386191860831970)),
    12: ((0.04717533638651177, 0.1069393259953183, 0.1600783285433464, 0.2031674267230659,
          0.2334925365383547, 0.2491470458134029),
         (0.9815606342467191, 0.9041172563704750, 0.7699026741943050, 0.5873179542866171,
          0.3678314989981802, 0.1252334085114692)),
    20: ((0.01761400713915212, 0.04060142980038694, 0.06267204833410906, 0.08327674157670475,
          0.1019301198172404, 0.1181945319615184, 0.1316886384491766, 0.1420961093183821,
          0.1491729864726037, 0.1527533871307259),
         (0.9931285991850949, 0.9639719272779138, 0.9122344282513259, 0.8391169718222188,
          0.7463319064601508, 0.6360536807265150, 0.5108670019508271, 0.3737060887154196,
          0.2277858511416451, 0.07652652113349733)),
}  # fmt: skip
"""Gauss-Legendre half-weights and half-points on [-1, 1], as Genz tabulates them."""


def _upper(h: float, k: float, rho: float) -> float:
    """Return P(X > h, Y > k) for standard normals with correlation ``rho`` (Genz's BVNU)."""
    if rho == 0.0:
        return float(ndtr(-h) * ndtr(-k))
    size = 6 if abs(rho) < 0.3 else 12 if abs(rho) < 0.75 else 20
    half_w, half_x = (np.array(v) for v in _GAUSS[size])
    w = np.concatenate([half_w, half_w])
    x = np.concatenate([1.0 - half_x, 1.0 + half_x])
    hk = h * k
    tp = 2.0 * math.pi
    if abs(rho) < 0.925:
        hs = (h * h + k * k) / 2.0
        asr = math.asin(rho) / 2.0
        sn = np.sin(asr * x)
        bvn = float(np.exp((sn * hk - hs) / (1.0 - sn * sn)) @ w)
        return bvn * asr / tp + float(ndtr(-h) * ndtr(-k))
    if rho < 0:
        k, hk = -k, -hk
    bvn = 0.0
    if abs(rho) < 1.0:
        a_s = 1.0 - rho * rho
        a = math.sqrt(a_s)
        bs = (h - k) ** 2
        asr = -(bs / a_s + hk) / 2.0
        c = (4.0 - hk) / 8.0
        d = (12.0 - hk) / 80.0
        if asr > -100.0:
            bvn = a * math.exp(asr) * (1 - c * (bs - a_s) * (1 - d * bs) / 3 + c * d * a_s * a_s)
        if hk > -100.0:
            b = math.sqrt(bs)
            sp = math.sqrt(tp) * float(ndtr(-b / a))
            bvn -= math.exp(-hk / 2.0) * sp * b * (1 - c * bs * (1 - d * bs) / 3)
        a /= 2.0
        xs = (a * x) ** 2
        asr_v = -(bs / xs + hk) / 2.0
        keep = asr_v > -100.0
        xs, asr_v, wk = xs[keep], asr_v[keep], w[keep]
        sp_v = 1.0 + c * xs * (1.0 + 5.0 * d * xs)
        rs = np.sqrt(1.0 - xs)
        ep = np.exp(-(hk / 2.0) * xs / (1.0 + rs) ** 2) / rs
        bvn = (a * float((np.exp(asr_v) * (sp_v - ep)) @ wk) - bvn) / tp
    if rho > 0:
        bvn += float(ndtr(-max(h, k)))
    elif h >= k:
        bvn = -bvn
    else:
        gap = float(ndtr(k) - ndtr(h)) if h < 0 else float(ndtr(-h) - ndtr(-k))
        bvn = gap - bvn
    return max(0.0, min(1.0, bvn))


def bivariate_normal(a: float, b: float, rho: float) -> float:
    """Return P(X <= a, Y <= b) for standard normals with correlation ``rho``.

    Genz's (2004) algorithm (Drezner and Wesolowsky's method with Gauss-Legendre points),
    accurate to about 1e-15; ``a`` and ``b`` may be infinite.
    """
    if not (math.isfinite(rho) and -1.0 <= rho <= 1.0):
        raise ValidationError(f"a correlation must be between -1 and 1, got {rho}")
    if a == -math.inf or b == -math.inf:
        return 0.0
    if a == math.inf:
        return float(ndtr(b))
    if b == math.inf:
        return float(ndtr(a))
    return _upper(-a, -b, rho)


# Digital options ------------------------------------------------------------------------------


def cash_or_nothing_value(option_type: OptionType, *, spot: float, strike: float, time: float,
                          rate: float, dividend_yield: float, volatility: float,
                          amount: float) -> float:  # fmt: skip
    """Return the value of ``amount`` paid at expiry if the option ends in the money."""
    _positive(spot=spot, strike=strike, time=time, volatility=volatility, amount=amount)
    r, q = finite(rate, "rate"), finite(dividend_yield, "dividend_yield")
    d2 = _d1(spot, strike, time, r - q, volatility) - volatility * math.sqrt(time)
    return amount * math.exp(-r * time) * float(ndtr(_phi(option_type) * d2))


def asset_or_nothing_value(
    option_type: OptionType,
    *,
    spot: float,
    strike: float,
    time: float,
    rate: float,
    dividend_yield: float,
    volatility: float,
) -> float:
    """Return the value of the asset delivered at expiry if the option ends in the money."""
    _positive(spot=spot, strike=strike, time=time, volatility=volatility)
    r, q = finite(rate, "rate"), finite(dividend_yield, "dividend_yield")
    d1 = _d1(spot, strike, time, r - q, volatility)
    return spot * math.exp(-q * time) * float(ndtr(_phi(option_type) * d1))


# Geometric Asian options ----------------------------------------------------------------------


def kemna_vorst_value(option_type: OptionType, *, spot: float, strike: float, time: float,
                      rate: float, dividend_yield: float, volatility: float) -> float:  # fmt: skip
    """Return the value of a continuous geometric-average-price option (Kemna and Vorst)."""
    _positive(spot=spot, strike=strike, time=time, volatility=volatility)
    r, q = finite(rate, "rate"), finite(dividend_yield, "dividend_yield")
    carry = 0.5 * (r - q - volatility**2 / 6.0)
    return _bsm(option_type, spot, strike, time, r, carry, volatility / math.sqrt(3.0))


def geometric_asian_value(option_type: OptionType, *, spot: float, strike: float,
                          times: Sequence[float] | np.ndarray, expiry: float,
                          discount: Callable[[float], float], dividend_yield: float,
                          volatility: float) -> float:  # fmt: skip
    """Return the value of a geometric-average-price option on the fixings at ``times``.

    ``times`` are years after the valuation, increasing, the last at most ``expiry``, when
    the average is paid; ``discount`` is the curve's discount factor, whose forwards set each
    fixing's mean.
    """
    _positive(spot=spot, strike=strike, expiry=expiry, volatility=volatility)
    q = finite(dividend_yield, "dividend_yield")
    t = np.asarray(times, dtype=float)
    if t.ndim != 1 or t.size == 0:
        raise ValidationError("an Asian option needs one fixing or more")
    if t[0] <= 0 or np.any(np.diff(t) <= 0) or t[-1] > expiry:
        raise ValidationError("fixings must be after the valuation, increasing, and by expiry")
    n = t.size
    forwards = np.array([-math.log(discount(float(ti))) for ti in t])
    mean = math.log(spot) + float(np.mean(forwards - (q + 0.5 * volatility**2) * t))
    weights = 2.0 * (n - np.arange(1, n + 1)) + 1.0  # sum_i sum_j min(t_i, t_j), sorted
    variance = volatility**2 * float(t @ weights) / n**2
    root = math.sqrt(variance)
    d1 = (mean - math.log(strike) + variance) / root
    phi = _phi(option_type)
    forward = math.exp(mean + variance / 2.0)
    return discount(expiry) * phi * (forward * float(ndtr(phi * d1))
                                     - strike * float(ndtr(phi * (d1 - root))))  # fmt: skip


# Lookback options -----------------------------------------------------------------------------


def _lookback(option_type: OptionType, kind: LookbackStrike, s: float, extreme: float,
              strike: float, t: float, r: float, b: float, v: float) -> float:  # fmt: skip
    """Haug's four formulas, b != 0; the running extreme already includes the spot."""
    root = math.sqrt(t)
    power = -2.0 * b / v**2
    scale = s * math.exp(-r * t) * v**2 / (2.0 * b)
    grow, disc = math.exp((b - r) * t), math.exp(-r * t)

    def on(level: float) -> tuple[float, float]:
        d1 = _d1(s, level, t, b, v)
        return d1, d1 - v * root

    if kind is LookbackStrike.FLOATING:
        a1, a2 = on(extreme)
        if option_type is OptionType.CALL:  # pays S_T - min
            return float(s * grow * ndtr(a1) - extreme * disc * ndtr(a2)
                    + scale * ((s / extreme) ** power * ndtr(-a1 + 2 * b * root / v)
                               - math.exp(b * t) * ndtr(-a1)))  # fmt: skip
        return float(extreme * disc * ndtr(-a2) - s * grow * ndtr(-a1)  # pays max - S_T
                + scale * (-((s / extreme) ** power) * ndtr(a1 - 2 * b * root / v)
                           + math.exp(b * t) * ndtr(a1)))  # fmt: skip
    if option_type is OptionType.CALL:  # pays (max - K)+
        level = max(strike, extreme)
        d1, d2 = on(level)
        return float(disc * max(extreme - strike, 0.0) + s * grow * ndtr(d1)
                     - level * disc * ndtr(d2)
                     + scale * (-((s / level) ** power) * ndtr(d1 - 2 * b * root / v)
                                + math.exp(b * t) * ndtr(d1)))  # fmt: skip
    level = min(strike, extreme)  # pays (K - min)+
    d1, d2 = on(level)
    return float(disc * max(strike - extreme, 0.0) + level * disc * ndtr(-d2) - s * grow * ndtr(-d1)
            + scale * ((s / level) ** power * ndtr(-d1 + 2 * b * root / v)
                       - math.exp(b * t) * ndtr(-d1)))  # fmt: skip


def lookback_value(option_type: OptionType, kind: LookbackStrike, *, spot: float,
                   extreme: float, strike: float | None, time: float, rate: float,
                   dividend_yield: float, volatility: float) -> float:  # fmt: skip
    """Return the value of a lookback option with continuous monitoring.

    ``extreme`` is the running minimum (a floating call, a fixed put) or maximum (a floating
    put, a fixed call) observed so far; today's spot is part of it. A fixed strike needs
    ``strike``, a floating one none.
    """
    _positive(spot=spot, extreme=extreme, time=time, volatility=volatility)
    r, q = finite(rate, "rate"), finite(dividend_yield, "dividend_yield")
    if (kind is LookbackStrike.FIXED) == (strike is None):
        raise ValidationError("a fixed-strike lookback needs a strike, a floating one none")
    k = 0.0 if strike is None else strike
    if strike is not None:
        _positive(strike=strike)
    on_max = (option_type is OptionType.CALL) == (kind is LookbackStrike.FIXED)
    level = max(extreme, spot) if on_max else min(extreme, spot)
    b = r - q
    if abs(b) >= _SMALL_CARRY:
        return float(_lookback(option_type, kind, spot, level, k, time, r, b, volatility))
    return float(sum(_lookback(option_type, kind, spot, level, k, time, r, c, volatility)
                     for c in (-_SMALL_CARRY, _SMALL_CARRY)) / 2.0)  # fmt: skip


# Compound options -----------------------------------------------------------------------------


def compound_critical_spot(
    underlying_type: OptionType,
    *,
    strike: float,
    underlying_strike: float,
    time: float,
    underlying_time: float,
    rate: float,
    dividend_yield: float,
    volatility: float,
) -> float | None:
    """Return the spot at ``time`` where the underlying option is worth ``strike``.

    ``None`` for a put that can never be worth the strike (its value is below
    ``underlying_strike`` discounted).
    """
    tau = underlying_time - time
    b = rate - dividend_yield

    def gap(spot: float) -> float:
        return _bsm(underlying_type, spot, underlying_strike, tau, rate, b, volatility) - strike

    if underlying_type is OptionType.PUT and gap(underlying_strike * 1e-12) <= 0:
        return None
    low, high = underlying_strike * 1e-12, underlying_strike
    while (gap(high) < 0) == (underlying_type is OptionType.CALL):
        high *= 2.0
    if underlying_type is OptionType.PUT:
        low, high = high / 2.0 if high > underlying_strike else low, high
    return float(brentq(gap, low, high, xtol=1e-14, rtol=1e-15, maxiter=500))


def compound_value(option_type: OptionType, underlying_type: OptionType, *, spot: float,
                   strike: float, underlying_strike: float, time: float, underlying_time: float,
                   rate: float, dividend_yield: float, volatility: float) -> float:  # fmt: skip
    """Return the value of an option expiring at ``time`` on a vanilla option expiring later.

    Geske (1979), as Haug writes the four cases; ``strike`` is paid at ``time`` for the
    underlying option struck at ``underlying_strike``.
    """
    _positive(spot=spot, strike=strike, underlying_strike=underlying_strike, time=time,
              volatility=volatility)  # fmt: skip
    r, q = finite(rate, "rate"), finite(dividend_yield, "dividend_yield")
    if not underlying_time > time:
        raise ValidationError("the underlying option must expire after the compound option")
    b = r - q
    t1, t2, v = time, underlying_time, volatility
    critical = compound_critical_spot(underlying_type, strike=strike,
                                      underlying_strike=underlying_strike, time=t1,
                                      underlying_time=t2, rate=r, dividend_yield=q,
                                      volatility=v)  # fmt: skip
    inner = _bsm(underlying_type, spot, underlying_strike, t2, r, b, v)
    if critical is None:  # the underlying put is never worth the strike: never exercised
        call = 0.0
        return call if option_type is OptionType.CALL else strike * math.exp(-r * t1) - inner
    y1 = _d1(spot, critical, t1, b, v)
    y2 = y1 - v * math.sqrt(t1)
    z1 = _d1(spot, underlying_strike, t2, b, v)
    z2 = z1 - v * math.sqrt(t2)
    rho = math.sqrt(t1 / t2)
    s_part = spot * math.exp((b - r) * t2)
    k_part = underlying_strike * math.exp(-r * t2)
    paid = strike * math.exp(-r * t1)
    m = bivariate_normal
    if underlying_type is OptionType.CALL:
        if option_type is OptionType.CALL:
            return s_part * m(z1, y1, rho) - k_part * m(z2, y2, rho) - paid * float(ndtr(y2))
        return k_part * m(z2, -y2, -rho) - s_part * m(z1, -y1, -rho) + paid * float(ndtr(-y2))
    if option_type is OptionType.CALL:
        return k_part * m(-z2, -y2, rho) - s_part * m(-z1, -y1, rho) - paid * float(ndtr(-y2))
    return s_part * m(-z1, y1, -rho) - k_part * m(-z2, y2, -rho) + paid * float(ndtr(y2))


# Barriers on dates ----------------------------------------------------------------------------


def bgk_level(level: float, *, down: bool, volatility: float, time: float, dates: int) -> float:
    r"""Return the continuous barrier that approximates ``level`` watched on ``dates`` dates.

    Broadie, Glasserman and Kou (1997): the barrier moves away from the spot by
    :math:`e^{\beta\sigma\sqrt{T/m}}`. An approximation, accurate when the barrier is not
    too close to the spot.
    """
    _positive(level=level, volatility=volatility, time=time)
    count: object = dates
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValidationError(f"a barrier watched on dates needs 1 date or more, got {dates!r}")
    shift = math.exp(BGK_BETA * volatility * math.sqrt(time / dates))
    return level / shift if down else level * shift


# The dated value ------------------------------------------------------------------------------


@dataclass(frozen=True)
class ExoticValue:
    """A dated exotic contract's closed-form value and its Greeks by bumps of the formula.

    ``approximation`` is true when the formula approximates the contract (a barrier watched
    on dates, by BGK). Theta is per year (NaN for Asian options, whose fixings move with the
    valuation date); ``days_per_year`` gives it per day.
    """

    price: float
    delta: float
    gamma: float
    vega: float
    theta: float
    rho: float
    time: float
    days_per_year: int
    approximation: bool

    @property
    def vega_per_point(self) -> float:
        """Return the vega per 1 point (0.01) of volatility."""
        return self.vega / 100.0

    @property
    def theta_per_day(self) -> float:
        """Return the theta per calendar day of the day count."""
        return self.theta / self.days_per_year


Formula = Callable[[float, float, float, float], float]
"""(spot, volatility, rate shift, years elapsed) -> value."""


def _formula(contract: OptionContract, market: Market, t: float) -> tuple[Formula, float, bool]:
    """Return the contract's formula, the spot it starts from and whether it approximates."""
    payoff, barrier = contract.payoff, contract.barrier
    q = market.dividends.rate if isinstance(market.dividends, DividendYield) else 0.0
    rates = market.rates
    kind = contract.option_type
    if isinstance(market.dividends, CashDividends) and not isinstance(payoff, Digital):
        raise ValidationError(
            "cash dividends: the escrowed model does not carry over to a path's formula; give "
            "a dividend yield"
        )
    if isinstance(payoff, Digital):
        flows = [(ti, a, rates.zero_rate(ti)) for ti, a in market.cash_flows(contract.expiry)]
        spot = market.spot - sum(a * math.exp(-z * ti) for ti, a, z in flows)
        if spot <= 0:
            raise ValidationError(
                f"the spot {market.spot} minus the dividends' present value must be above zero"
            )
        z = rates.zero_rate(t)

        def digital(s: float, v: float, shift: float, dt: float) -> float:
            args = {"spot": s, "strike": contract.strike, "time": t - dt, "rate": z + shift,
                    "dividend_yield": q, "volatility": v}  # fmt: skip
            if payoff.kind is DigitalKind.CASH:
                assert payoff.amount is not None
                return cash_or_nothing_value(kind, amount=payoff.amount, **args)
            return asset_or_nothing_value(kind, **args)

        return digital, spot, False
    if isinstance(payoff, Asian):
        if payoff.average is Average.ARITHMETIC:
            raise ValidationError(
                "an arithmetic Asian option has no closed form: it needs Monte Carlo (17.4b)"
            )
        times = np.arange(1, payoff.fixings + 1) * t / payoff.fixings

        def asian(s: float, v: float, shift: float, dt: float) -> float:
            return geometric_asian_value(
                kind, spot=s, strike=contract.strike, times=times, expiry=t,
                discount=lambda x: rates.discount(x) * math.exp(-shift * x),
                dividend_yield=q, volatility=v,
            )  # fmt: skip

        return asian, market.spot, False
    if isinstance(payoff, Lookback):
        return _lookback_formula(contract, payoff, market, t, q), market.spot, False
    if isinstance(payoff, Compound):
        t2 = market.time_to(payoff.underlying_expiry)
        z = rates.zero_rate(t2)

        def compound(s: float, v: float, shift: float, dt: float) -> float:
            return compound_value(
                kind, payoff.underlying_type, spot=s, strike=contract.strike,
                underlying_strike=payoff.underlying_strike, time=t - dt,
                underlying_time=t2 - dt, rate=z + shift, dividend_yield=q, volatility=v,
            )  # fmt: skip

        return compound, market.spot, False
    if barrier is None:
        raise ValidationError("a vanilla option is valued by black_scholes, not exotic_value")
    live = market.spot > barrier.level if barrier.kind.down else market.spot < barrier.level
    if not live:
        raise ValidationError(
            f"the spot {market.spot} is at or beyond the barrier {barrier.level}: knocked out or "
            "in already"
        )
    z = rates.zero_rate(t)
    dates = barrier.monitoring

    def barrier_formula(s: float, v: float, shift: float, dt: float) -> float:
        level = barrier.level
        if dates != "continuous":
            level = bgk_level(level, down=barrier.kind.down, volatility=v, time=t - dt,
                              dates=dates)  # fmt: skip
        return barrier_value(kind, barrier.kind, spot=s, strike=contract.strike, barrier=level,
                             time=t - dt, rate=z + shift, dividend_yield=q, volatility=v,
                             rebate=barrier.rebate)  # fmt: skip

    return barrier_formula, market.spot, dates != "continuous"


def _lookback_formula(contract: OptionContract, payoff: Lookback, market: Market, t: float,
                      q: float) -> Formula:  # fmt: skip
    if payoff.monitoring != "continuous":
        raise ValidationError(
            "a lookback watched on dates has no exact closed form here: it needs Monte Carlo"
        )
    fixed = payoff.strike is LookbackStrike.FIXED
    extreme = payoff.extreme if fixed else contract.strike
    assert extreme is not None
    on_max = (contract.option_type is OptionType.CALL) == fixed
    if on_max and extreme < market.spot:
        raise ValidationError(
            f"the running maximum {extreme} must be at least the spot {market.spot}"
        )
    if not on_max and extreme > market.spot:
        raise ValidationError(
            f"the running minimum {extreme} must be at most the spot {market.spot}"
        )
    z = market.rates.zero_rate(t)
    strike = contract.strike if fixed else None

    def lookback(s: float, v: float, shift: float, dt: float) -> float:
        return lookback_value(contract.option_type, payoff.strike, spot=s, extreme=extreme,
                              strike=strike, time=t - dt, rate=z + shift, dividend_yield=q,
                              volatility=v)  # fmt: skip

    return lookback


def exotic_value(contract: OptionContract, market: Market) -> ExoticValue:
    """Return a dated exotic contract's closed-form value and its Greeks by bumps.

    The contract has an exotic ``payoff`` or a barrier (with its rebate and monitoring). An
    arithmetic Asian option and a lookback watched on dates have no closed form here and are
    refused, naming Monte Carlo; a vanilla option is :func:`black_scholes`'s.
    """
    t = market.time_to(contract.expiry)
    if t <= 0:
        raise ValidationError(
            f"the expiry {contract.expiry} must be after the valuation date {market.valuation_date}"
        )
    f, spot, approximation = _formula(contract, market, t)
    sigma = market.volatility
    price = f(spot, sigma, 0.0, 0.0)
    h, g = spot * _BUMP["spot"], spot * _BUMP["gamma"]
    delta = (f(spot + h, sigma, 0.0, 0.0) - f(spot - h, sigma, 0.0, 0.0)) / (2 * h)
    gamma = (f(spot + g, sigma, 0.0, 0.0) - 2 * price + f(spot - g, sigma, 0.0, 0.0)) / g**2
    dv, dr = _BUMP["volatility"], _BUMP["rate"]
    vega = (f(spot, sigma + dv, 0.0, 0.0) - f(spot, sigma - dv, 0.0, 0.0)) / (2 * dv)
    rho = (f(spot, sigma, dr, 0.0) - f(spot, sigma, -dr, 0.0)) / (2 * dr)
    day = market.day_count.day
    if isinstance(contract.payoff, Asian):
        theta = math.nan
    else:
        theta = (f(spot, sigma, 0.0, day) - f(spot, sigma, 0.0, -day)) / (2 * day)
    if isinstance(market.dividends, CashDividends):  # the escrowed spot moves (17.1)
        flows = [(ti, a, market.rates.zero_rate(ti))
                 for ti, a in market.cash_flows(contract.expiry)]  # fmt: skip
        theta -= delta * sum(z * a * math.exp(-z * ti) for ti, a, z in flows)
        rho += delta * sum(ti * a * math.exp(-z * ti) for ti, a, z in flows)
    return ExoticValue(price, delta, gamma, vega, theta, rho, t, market.day_count.days_per_year,
                       approximation)  # fmt: skip
