r"""Black-Scholes-Merton, Black-76 and the implied volatility (design note 17.1).

Two layers:

- **the formulas**, on plain numbers (:func:`bsm_value`, :func:`black76_value`,
  :func:`bsm_implied_volatility`, :func:`black76_implied_volatility`): time in years,
  continuously compounded rates;
- **the contracts** (:func:`black_scholes`, :func:`black76`, :func:`implied_volatility`): an
  :class:`~qrlab.derivatives.OptionContract` valued in a :class:`~qrlab.derivatives.Market`,
  with dates, a day count, a rate curve and dividends.

Black-Scholes-Merton with a continuous dividend yield :math:`q`:

.. math::

    d_1 = \frac{\ln(S/K) + (r - q + \sigma^2/2)\,T}{\sigma\sqrt{T}}, \qquad
    d_2 = d_1 - \sigma\sqrt{T},

    c = S e^{-qT} N(d_1) - K e^{-rT} N(d_2), \qquad
    p = K e^{-rT} N(-d_2) - S e^{-qT} N(-d_1).

Cash dividends use the escrowed model: :math:`S` is replaced by :math:`S - \sum_i D_i
e^{-z_i t_i}`, each dividend discounted at its own zero rate.

**Units of the Greeks** (stated in every output): delta and gamma per unit of the underlying;
vega per 1.00 of volatility (``vega_per_point`` per 1 point); theta per year, the change in
value as the valuation date moves forward with the spot, the volatility and each cash flow's
zero rate held (``theta_per_day`` per calendar day of the day count); rho per 1.00 of a
parallel shift of the zero rates. Tail probabilities use :func:`scipy.special.ndtr` on both
sides, so deep in- and out-of-the-money values keep their digits.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from datetime import date

from scipy.optimize import brentq
from scipy.special import ndtr

from qrlab.core.errors import ValidationError
from qrlab.derivatives.contracts import (
    DayCount,
    ExerciseStyle,
    OptionContract,
    OptionType,
    require_vanilla,
)
from qrlab.derivatives.market import DividendYield, FlatRate, Market, ZeroCurve, finite

__all__ = [
    "MAX_VOLATILITY",
    "MIN_VOLATILITY",
    "OptionValue",
    "black76",
    "black76_implied_volatility",
    "black76_value",
    "black_scholes",
    "bsm_implied_volatility",
    "bsm_value",
    "implied_volatility",
]

MIN_VOLATILITY = 1e-4
"""The lowest volatility the implied-volatility search tries."""
MAX_VOLATILITY = 5.0
"""The highest volatility the implied-volatility search tries (500 % a year)."""
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)


@dataclass(frozen=True)
class OptionValue:
    """A model value and its Greeks, in the units of the module note.

    ``days_per_year`` is the day count's year (365 or 360) when the value came from a dated
    contract, ``None`` from the plain formulas.
    """

    price: float
    delta: float
    gamma: float
    vega: float
    theta: float
    rho: float
    d1: float
    d2: float
    time: float
    days_per_year: int | None = None

    @property
    def vega_per_point(self) -> float:
        """Return the vega per 1 point (0.01) of volatility."""
        return self.vega / 100.0

    @property
    def theta_per_day(self) -> float:
        """Return the theta per calendar day of the day count."""
        if self.days_per_year is None:
            raise ValidationError("theta per day needs a day count: value a dated contract")
        return self.theta / self.days_per_year


def _density(x: float) -> float:
    return _INV_SQRT_2PI * math.exp(-0.5 * x * x)


def _positive(value: float, name: str) -> float:
    number = finite(value, name)
    if number <= 0:
        raise ValidationError(f"{name} must be above zero, got {value}")
    return number


def bsm_value(
    option_type: OptionType,
    *,
    spot: float,
    strike: float,
    time: float,
    rate: float,
    dividend_yield: float,
    volatility: float,
) -> OptionValue:
    """Return the Black-Scholes-Merton value and Greeks of a European option.

    Parameters
    ----------
    option_type
        Call or put.
    spot, strike
        Above zero.
    time
        Years to expiry, above zero.
    rate, dividend_yield
        Continuously compounded, a year (negative allowed).
    volatility
        A year, above zero.
    """
    s = _positive(spot, "spot")
    k = _positive(strike, "strike")
    t = _positive(time, "time")
    sigma = _positive(volatility, "volatility")
    r = finite(rate, "rate")
    q = finite(dividend_yield, "dividend_yield")
    root = math.sqrt(t)
    spread = sigma * root
    d1 = (math.log(s / k) + (r - q + 0.5 * sigma * sigma) * t) / spread
    d2 = d1 - spread
    carry, discount = math.exp(-q * t), math.exp(-r * t)
    density = _density(d1)
    decay = -s * carry * density * sigma / (2.0 * root)
    if option_type is OptionType.CALL:
        n1, n2 = float(ndtr(d1)), float(ndtr(d2))
        price = s * carry * n1 - k * discount * n2
        delta = carry * n1
        theta = decay + q * s * carry * n1 - r * k * discount * n2
        rho = k * t * discount * n2
    else:
        m1, m2 = float(ndtr(-d1)), float(ndtr(-d2))
        price = k * discount * m2 - s * carry * m1
        delta = -carry * m1
        theta = decay - q * s * carry * m1 + r * k * discount * m2
        rho = -k * t * discount * m2
    return OptionValue(
        price=price,
        delta=delta,
        gamma=carry * density / (s * spread),
        vega=s * carry * density * root,
        theta=theta,
        rho=rho,
        d1=d1,
        d2=d2,
        time=t,
    )


def black76_value(
    option_type: OptionType,
    *,
    forward: float,
    strike: float,
    time: float,
    rate: float,
    volatility: float,
) -> OptionValue:
    r"""Return Black's (1976) value of a European option on a futures or forward price.

    :math:`c = e^{-rT}[F N(d_1) - K N(d_2)]`, :math:`d_1 = [\ln(F/K) + \sigma^2 T/2] /
    (\sigma\sqrt{T})`. The Greeks are with respect to the forward ``F``; theta holds ``F`` and
    the rate, and rho is :math:`-T` times the value.
    """
    f = _positive(forward, "forward")
    k = _positive(strike, "strike")
    t = _positive(time, "time")
    sigma = _positive(volatility, "volatility")
    r = finite(rate, "rate")
    root = math.sqrt(t)
    spread = sigma * root
    d1 = (math.log(f / k) + 0.5 * sigma * sigma * t) / spread
    d2 = d1 - spread
    discount = math.exp(-r * t)
    density = _density(d1)
    if option_type is OptionType.CALL:
        price = discount * (f * float(ndtr(d1)) - k * float(ndtr(d2)))
        delta = discount * float(ndtr(d1))
    else:
        price = discount * (k * float(ndtr(-d2)) - f * float(ndtr(-d1)))
        delta = -discount * float(ndtr(-d1))
    return OptionValue(
        price=price,
        delta=delta,
        gamma=discount * density / (f * spread),
        vega=f * discount * density * root,
        theta=r * price - discount * f * density * sigma / (2.0 * root),
        rho=-t * price,
        d1=d1,
        d2=d2,
        time=t,
    )


def bsm_implied_volatility(
    price: float,
    option_type: OptionType,
    *,
    spot: float,
    strike: float,
    time: float,
    rate: float,
    dividend_yield: float,
) -> float:
    r"""Return the volatility at which :func:`bsm_value` gives ``price``.

    Brent's method on [:data:`MIN_VOLATILITY`, :data:`MAX_VOLATILITY`]. A price outside the
    no-arbitrage bounds (for a call :math:`\max(S e^{-qT} - K e^{-rT}, 0) < c < S e^{-qT}`)
    is refused naming the bound, and so is a price the search range cannot reach.
    """
    target = finite(price, "price")
    s = _positive(spot, "spot")
    k = _positive(strike, "strike")
    t = _positive(time, "time")
    r = finite(rate, "rate")
    q = finite(dividend_yield, "dividend_yield")
    forward_spot, forward_strike = s * math.exp(-q * t), k * math.exp(-r * t)
    if option_type is OptionType.CALL:
        lower, upper = max(forward_spot - forward_strike, 0.0), forward_spot
    else:
        lower, upper = max(forward_strike - forward_spot, 0.0), forward_strike
    if target <= lower:
        raise ValidationError(
            f"a price of {target:g} is below the lower bound {lower:.4f} (or on it): no "
            "volatility gives it"
        )
    if target >= upper:
        raise ValidationError(
            f"a price of {target:g} is not below the upper bound {upper:.4f}: no volatility "
            "gives it"
        )

    def gap(sigma: float) -> float:
        value = bsm_value(option_type, spot=s, strike=k, time=t, rate=r, dividend_yield=q,
                          volatility=sigma)  # fmt: skip
        return value.price - target

    low, high = gap(MIN_VOLATILITY), gap(MAX_VOLATILITY)
    if low > 0 or high < 0:
        reach = "below" if low > 0 else "above"
        raise ValidationError(
            f"a price of {target:g} is {reach} what volatilities from {MIN_VOLATILITY:g} to "
            f"{MAX_VOLATILITY:g} give"
        )
    return float(brentq(gap, MIN_VOLATILITY, MAX_VOLATILITY, xtol=1e-15, rtol=1e-15, maxiter=500))


def black76_implied_volatility(
    price: float,
    option_type: OptionType,
    *,
    forward: float,
    strike: float,
    time: float,
    discount: float,
) -> float:
    r"""Return the volatility at which Black-76 on ``forward`` gives ``price`` (note 17.5a).

    The quote's own forward and discount factor :math:`D` (from put-call parity, say) replace
    the spot, the rate and the dividends: Black-76 is Black-Scholes-Merton on the forward with
    :math:`q = r = -\ln D / T`, so the search is :func:`bsm_implied_volatility`'s. A price
    outside :math:`D\max(F - K, 0) < c < DF` (a put: :math:`D\max(K - F, 0) < p < DK`) is
    refused naming the bounds.
    """
    target = finite(price, "price")
    f = _positive(forward, "forward")
    k = _positive(strike, "strike")
    t = _positive(time, "time")
    d = _positive(discount, "discount")
    if option_type is OptionType.CALL:
        lower, upper, side = d * max(f - k, 0.0), d * f, "D max(F - K, 0) and D F"
    else:
        lower, upper, side = d * max(k - f, 0.0), d * k, "D max(K - F, 0) and D K"
    if not lower < target < upper:
        raise ValidationError(
            f"a price of {target:g} is not strictly between {side} ({lower:.6g} and "
            f"{upper:.6g}, on a forward of {f:g}): no volatility gives it"
        )
    rate = -math.log(d) / t
    return bsm_implied_volatility(target, option_type, spot=f, strike=k, time=t, rate=rate,
                                  dividend_yield=rate)  # fmt: skip


@dataclass(frozen=True)
class _Inputs:
    spot: float  # the escrowed spot
    time: float
    rate: float
    dividend_yield: float
    flows: tuple[tuple[float, float, float], ...]  # (time, amount, zero rate)


def _no_barrier(contract: OptionContract) -> None:
    require_vanilla(contract, "black_scholes")
    if contract.barrier is not None:
        raise ValidationError(
            "a barrier option is valued by Crank-Nicolson (pde_value), not by the closed forms "
            "of a vanilla option"
        )


def _inputs(contract: OptionContract, market: Market) -> _Inputs:
    _no_barrier(contract)
    if contract.style is ExerciseStyle.AMERICAN:
        raise ValidationError(
            "American exercise needs the trees of 17.2: Black-Scholes values European options"
        )
    t = market.time_to(contract.expiry)
    if t <= 0:
        raise ValidationError(
            f"the expiry {contract.expiry} must be after the valuation date {market.valuation_date}"
        )
    rates = market.rates
    flows = tuple((ti, a, rates.zero_rate(ti)) for ti, a in market.cash_flows(contract.expiry))
    present = sum(a * math.exp(-z * ti) for ti, a, z in flows)
    spot = market.spot - present
    if spot <= 0:
        raise ValidationError(
            f"the spot {market.spot} minus the dividends' present value {present:.4f} must be "
            "above zero"
        )
    q = market.dividends.rate if isinstance(market.dividends, DividendYield) else 0.0
    return _Inputs(spot, t, rates.zero_rate(t), q, flows)


def black_scholes(contract: OptionContract, market: Market) -> OptionValue:
    """Return the Black-Scholes-Merton value and Greeks of a European ``contract``.

    The rate is the curve's zero rate at expiry; cash dividends follow the escrowed model, and
    their present value enters theta and rho too (see the module note for the units).
    """
    x = _inputs(contract, market)
    value = bsm_value(
        contract.option_type, spot=x.spot, strike=contract.strike, time=x.time, rate=x.rate,
        dividend_yield=x.dividend_yield, volatility=market.volatility,
    )  # fmt: skip
    # d(escrowed spot)/dt = -sum z D e^{-z t}; d(escrowed spot)/d(shift) = +sum t D e^{-z t}
    accrual = sum(z * a * math.exp(-z * ti) for ti, a, z in x.flows)
    duration = sum(ti * a * math.exp(-z * ti) for ti, a, z in x.flows)
    return replace(
        value,
        theta=value.theta - value.delta * accrual,
        rho=value.rho + value.delta * duration,
        days_per_year=market.day_count.days_per_year,
    )


def black76(
    contract: OptionContract,
    *,
    futures_price: float,
    volatility: float,
    rates: FlatRate | ZeroCurve,
    valuation_date: date,
    day_count: DayCount,
) -> OptionValue:
    """Return Black's value and Greeks of a European option on a futures price."""
    _no_barrier(contract)
    if contract.style is ExerciseStyle.AMERICAN:
        raise ValidationError("American exercise needs the trees of 17.2")
    t = (contract.expiry - valuation_date).days / day_count.days_per_year
    if t <= 0:
        raise ValidationError(
            f"the expiry {contract.expiry} must be after the valuation date {valuation_date}"
        )
    value = black76_value(
        contract.option_type, forward=futures_price, strike=contract.strike, time=t,
        rate=rates.zero_rate(t), volatility=volatility,
    )  # fmt: skip
    return replace(value, days_per_year=day_count.days_per_year)


def implied_volatility(price: float, contract: OptionContract, market: Market) -> float:
    """Return the volatility at which :func:`black_scholes` gives ``price``.

    The market's own volatility is not used; its rates and dividends are, as in
    :func:`black_scholes`.
    """
    x = _inputs(contract, market)
    return bsm_implied_volatility(
        price, contract.option_type, spot=x.spot, strike=contract.strike, time=x.time,
        rate=x.rate, dividend_yield=x.dividend_yield,
    )  # fmt: skip
