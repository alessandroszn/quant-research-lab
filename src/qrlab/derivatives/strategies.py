r"""Option strategies: several options, with any expiries, valued as one (design note 22.10c).

A strategy is a list of :class:`StrategyLeg`, each a contract with its quantity (above zero
bought, below sold) and its own volatility, and a quantity of the underlying. A
:class:`Pricing` says how a contract is valued; :class:`ClosedForm` (Black-Scholes or Black-76)
and :class:`HestonForm` are here, the numerical methods' is the caller's.

**The horizon** is the first expiry. Until then the strategy is worth the sum of its legs; on
it, the legs that expire are worth their payoff and the later ones what the model gives for the
time they have left, with the same volatility and the same zero curve. Profit is at face value:
that value less the cost today, not carried at the rate, without the underlying's dividends.

**Largest gain, largest loss and break-evens.** With one expiry they are exact, from
:func:`qrlab.derivatives.expiry_profile`. With several the profit is a curve, and
:func:`horizon_profile` searches it: on a grid from 0 to :data:`REACH` times the highest of the
spot and the strikes, refined between neighbours; beyond it the value tends to a straight line,

.. math:: S e^{-q\tau} - K e^{-r\tau} \text{ for a call, } 0 \text{ for a put,}

whose slope says whether a side is unbounded and whose level, when it is flat, is a bound the
profit approaches and may never touch.

**A spot at or below the present value of the dividends to come** (zero, without any) has no
lognormal left: an option takes its limit there, 0 for a call and the discounted strike for a
put (for an American one, the best of its exercise days).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import date
from typing import Protocol

import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.special import ndtri

from qrlab.core.errors import ValidationError
from qrlab.derivatives.black_scholes import black76, black_scholes
from qrlab.derivatives.contracts import ExerciseStyle, OptionContract, OptionType, require_vanilla
from qrlab.derivatives.heston import HestonParameters, heston_cos
from qrlab.derivatives.market import CashDividends, DividendYield, Market, finite
from qrlab.derivatives.monte_carlo import (
    Estimate,
    brownian_paths,
    check_settings,
    pseudo_normals,
    sample_estimate,
)
from qrlab.derivatives.positions import Leg, expiry_profile

__all__ = [
    "REACH",
    "ClosedForm",
    "HestonForm",
    "HorizonProfile",
    "Measures",
    "OptionStrategy",
    "Pricing",
    "StrategyLeg",
    "call_line",
    "horizon_profile",
    "leg_market",
    "strategy_measures",
    "strategy_simulation",
    "strategy_value",
    "strike_for_delta",
]

REACH = 4.0
"""The search for the extremes goes up to this many times the highest of spot and strikes."""
_POINTS = 241  # spots of the search, besides the strikes
_FLAT = 1e-12  # a slope smaller than this, per unit of option held, is none
_ROUNDING = 1e-12  # two profits closer than this, relative to the largest, are the same
_DOUBLINGS = 40  # how far beyond the grid a break-even is looked for


# ------------------------------------------------------------------------------ the strategy
@dataclass(frozen=True)
class StrategyLeg:
    """A contract of a strategy: how many (above zero bought, below sold) and its volatility."""

    contract: OptionContract
    quantity: float
    volatility: float

    def __post_init__(self) -> None:
        """Refuse a quantity that is zero or not finite, and a volatility that is not above 0."""
        if not math.isfinite(self.quantity) or self.quantity == 0.0:
            raise ValidationError(f"a leg's quantity must be non-zero, got {self.quantity}")
        if not (math.isfinite(self.volatility) and self.volatility > 0.0):
            raise ValidationError(
                f"a leg would have no volatility: it must be above zero, got {self.volatility:g}"
            )


@dataclass(frozen=True)
class OptionStrategy:
    """Options held together, and the quantity of the underlying held with them."""

    legs: tuple[StrategyLeg, ...]
    underlying: float

    def __post_init__(self) -> None:
        """Refuse a strategy without options and a quantity that is not finite."""
        if not self.legs:
            raise ValidationError("a strategy needs at least one option")
        finite(self.underlying, "the quantity of the underlying")

    @property
    def horizon(self) -> date:
        """Return the first expiry, the day the profit is read."""
        return min(leg.contract.expiry for leg in self.legs)

    def shifted(self, move: float) -> OptionStrategy:
        """Return the strategy with ``move`` added to every leg's volatility."""
        if move == 0.0:
            return self
        return OptionStrategy(
            tuple(replace(leg, volatility=leg.volatility + move) for leg in self.legs),
            self.underlying,
        )

    def scaled(self, factor: float) -> OptionStrategy:
        """Return the strategy with every quantity times ``factor`` (-1 reverses it)."""
        return OptionStrategy(
            tuple(replace(leg, quantity=leg.quantity * factor) for leg in self.legs),
            self.underlying * factor,
        )


@dataclass(frozen=True)
class Measures:
    """A value and its Greeks: vega per 1.00 of volatility, theta and rho per year and 1.00.

    A Greek the pricing does not give is NaN.
    """

    price: float
    delta: float
    gamma: float
    vega: float
    theta: float
    rho: float


# ------------------------------------------------------------------------------ how it is priced
class Pricing(Protocol):
    """How one contract is valued; its market carries the leg's own volatility."""

    def price(self, contract: OptionContract, market: Market) -> float:
        """Return the value alone."""

    def measures(self, contract: OptionContract, market: Market) -> Measures:
        """Return the value and every Greek the model gives."""

    def shifted(self, move: float) -> Pricing:
        """Return the pricing after the volatilities moved by ``move`` (the legs move apart)."""

    def far(self, contract: OptionContract, market: Market) -> tuple[float, float]:
        """Return the slope and the level of the value at very high spots."""


def _yield(market: Market) -> float:
    return market.dividends.rate if isinstance(market.dividends, DividendYield) else 0.0


def _present(contract: OptionContract, market: Market) -> float:
    """Return the present value of the cash dividends before the expiry."""
    return sum(a * market.rates.discount(t) for t, a in market.cash_flows(contract.expiry))


def _exercise_times(contract: OptionContract, market: Market) -> list[tuple[float, float, float]]:
    """Return, per day worth exercising on, the strike's discount and the dividends around it.

    Each entry is ``(discount, dividends paid before, dividends paid by then)``, both at present
    value: a call is exercised just before a dividend and a put just after. An American option
    is discounted at the zero rate of its expiry, as the trees and the grid do.
    """
    t = market.time_to(contract.expiry)
    flows = market.cash_flows(contract.expiry)
    present = [amount * market.rates.discount(when) for when, amount in flows]
    out = [(market.rates.discount(t), sum(present), sum(present))]
    if contract.style is ExerciseStyle.AMERICAN:
        rate = market.rates.zero_rate(t)
        out.append((1.0, 0.0, 0.0))
        for i, (when, _) in enumerate(flows):
            out.append((math.exp(-rate * when), sum(present[:i]), sum(present[: i + 1])))
    return out


def call_line(
    contract: OptionContract, market: Market, *, futures: bool = False
) -> tuple[float, float]:
    """Return the slope and the level of the line an option's value tends to at high spots.

    A put tends to nothing. A European call tends to ``S e^(-q t) - K e^(-r t)`` less the
    dividends' present value; an American one to the best of its exercise days.
    """
    require_vanilla(contract, "call_line")
    if contract.barrier is not None:
        raise ValidationError("a barrier option tends to no line of a vanilla call's: not valued")
    if contract.option_type is OptionType.PUT:
        return 0.0, 0.0
    t = market.time_to(contract.expiry)
    if futures:
        discount = market.rates.discount(t)
        return discount, -contract.strike * discount
    carry = math.exp(-_yield(market) * t)
    held, *early = _exercise_times(contract, market)
    lines = [(carry, -contract.strike * held[0] - held[1])]  # a yield and dividends exclude
    lines += [(1.0, -contract.strike * discount - before) for discount, before, _ in early]
    return max(lines)


def _without_risk(contract: OptionContract, market: Market, spot: float) -> float:
    """Return the value where the dividends to come are worth the whole spot: nothing moves."""
    left = max(spot - _present(contract, market), 0.0)
    times = _exercise_times(contract, market)
    if contract.option_type is OptionType.CALL:
        return max(0.0, *(spot - b - contract.strike * d for d, b, _ in times[1:]),
                   left - contract.strike * times[0][0])  # fmt: skip
    return max(0.0, *(contract.strike * d - max(spot - a, 0.0) for d, _, a in times))


@dataclass(frozen=True)
class ClosedForm:
    """Black-Scholes-Merton on a spot, or Black-76 on a futures price."""

    futures: bool

    def measures(self, contract: OptionContract, market: Market) -> Measures:
        """Return the formula's value and Greeks."""
        if self.futures:
            v = black76(
                contract, futures_price=market.spot, volatility=market.volatility,
                rates=market.rates, valuation_date=market.valuation_date,
                day_count=market.day_count,
            )  # fmt: skip
        else:
            v = black_scholes(contract, market)
        return Measures(v.price, v.delta, v.gamma, v.vega, v.theta, v.rho)

    def price(self, contract: OptionContract, market: Market) -> float:
        """Return the formula's value."""
        return self.measures(contract, market).price

    def shifted(self, move: float) -> ClosedForm:
        """Return the same formulas: the volatility is the legs'."""
        return self

    def far(self, contract: OptionContract, market: Market) -> tuple[float, float]:
        """Return the line a call tends to; a put tends to nothing."""
        return call_line(contract, market, futures=self.futures)


@dataclass(frozen=True)
class HestonForm:
    """Heston's stochastic volatility, by its characteristic function (COS).

    Vega is NaN: the volatility is a process. Theta is the change of the value over the next
    calendar day, a year's worth of it, and rho a central difference of the zero rates; the
    legs' volatilities are not used.
    """

    parameters: HestonParameters

    def _cos(self, contract: OptionContract, market: Market) -> tuple[float, float, float]:
        if contract.style is ExerciseStyle.AMERICAN:
            raise ValidationError("Heston's formula values European options only")
        if isinstance(market.dividends, CashDividends):
            raise ValidationError("cash dividends are refused under Heston: give a yield")
        t = market.time_to(contract.expiry)
        discount = market.rates.discount(t)
        ratio = math.exp(-_yield(market) * t) / discount  # dF/dS
        found = heston_cos(contract.option_type, forward=market.spot * ratio,
                           strikes=[contract.strike], time=t, discount=discount,
                           parameters=self.parameters)  # fmt: skip
        return (float(found.price[0]), float(found.delta[0]) * ratio,
                float(found.gamma[0]) * ratio**2)  # fmt: skip

    def price(self, contract: OptionContract, market: Market) -> float:
        """Return Heston's value."""
        return self._cos(contract, market)[0]

    def measures(self, contract: OptionContract, market: Market) -> Measures:
        """Return Heston's value, delta and gamma, and theta and rho by differences."""
        price, delta, gamma = self._cos(contract, market)
        day = date.fromordinal(market.valuation_date.toordinal() + 1)
        if day < contract.expiry:
            later = self.price(contract, replace(market, valuation_date=day))
        else:
            later = _payoff(contract, market.spot)
        step = 1e-4
        up, down = (self.price(contract, replace(market, rates=market.rates.shifted(h)))
                    for h in (step, -step))  # fmt: skip
        return Measures(price, delta, gamma, math.nan,
                        (later - price) * market.day_count.days_per_year,
                        (up - down) / (2 * step))  # fmt: skip

    def shifted(self, move: float) -> HestonForm:
        """Return the model with today's and the long-run volatility moved by ``move``."""
        if move == 0.0:
            return self
        p = self.parameters
        now, long = math.sqrt(p.v0) + move, math.sqrt(p.theta) + move
        if now <= 0.0 or long <= 0.0:
            raise ValidationError(f"a move of {move:g} leaves Heston with no volatility")
        return HestonForm(replace(p, v0=now**2, theta=long**2))

    def far(self, contract: OptionContract, market: Market) -> tuple[float, float]:
        """Return the line a call tends to, Black-Scholes's: no volatility enters it."""
        return ClosedForm(futures=False).far(contract, market)


# ------------------------------------------------------------------------------ the value
def _payoff(contract: OptionContract, spot: float) -> float:
    call = contract.option_type is OptionType.CALL
    return max(spot - contract.strike if call else contract.strike - spot, 0.0)


def leg_market(leg: StrategyLeg, market: Market, on: date, spot: float) -> Market:
    """Return the market a leg is valued in: its volatility, and the dividends it still meets."""
    dividends = market.dividends
    if isinstance(dividends, CashDividends):
        due = tuple((d, a) for d, a in dividends.payments if on < d <= leg.contract.expiry)
        dividends = CashDividends(due) if due else None
    return replace(market, valuation_date=on, spot=spot, volatility=leg.volatility,
                   dividends=dividends)  # fmt: skip


def _leg_value(leg: StrategyLeg, market: Market, pricing: Pricing, on: date, spot: float) -> float:
    if on >= leg.contract.expiry:
        return _payoff(leg.contract, spot)
    here = leg_market(leg, market, on, market.spot)  # a market needs a spot above zero
    if spot <= _present(leg.contract, here):
        return _without_risk(leg.contract, here, spot)
    return pricing.price(leg.contract, replace(here, spot=spot))


def _check(strategy: OptionStrategy, market: Market, pricing: Pricing, on: date) -> None:
    if not market.valuation_date <= on <= strategy.horizon:
        raise ValidationError(
            f"{on} is not between the valuation date {market.valuation_date} and the first "
            f"expiry {strategy.horizon}"
        )
    if strategy.horizon <= market.valuation_date:
        raise ValidationError(
            f"the expiry {strategy.horizon} must be after the valuation date "
            f"{market.valuation_date}"
        )
    if isinstance(pricing, ClosedForm) and pricing.futures and strategy.underlying != 0.0:
        raise ValidationError(
            "with black76 the underlying is a futures price, which a strategy cannot hold"
        )


def strategy_value(
    strategy: OptionStrategy, market: Market, pricing: Pricing, *, on: date | None = None,
    spot: float | None = None,
) -> float:  # fmt: skip
    """Return what the strategy is worth, today or ``on`` a later day, at ``spot``.

    Parameters
    ----------
    strategy, market, pricing
        What is held, today's market and the model.
    on
        A day from the valuation date to the strategy's horizon; today when ``None``.
    spot
        The underlying's price that day, zero or more; the market's when ``None``.
    """
    day = market.valuation_date if on is None else on
    price = market.spot if spot is None else finite(spot, "the spot")
    if price < 0.0:
        raise ValidationError(f"the spot must be zero or more, got {price}")
    _check(strategy, market, pricing, day)
    total = strategy.underlying * price
    for leg in strategy.legs:
        total += leg.quantity * _leg_value(leg, market, pricing, day, price)
    return total


def strategy_measures(
    strategy: OptionStrategy, market: Market, pricing: Pricing, *, spot: float | None = None
) -> Measures:
    """Return today's value and Greeks at ``spot`` (the market's when ``None``)."""
    price = market.spot if spot is None else spot
    _check(strategy, market, pricing, market.valuation_date)
    totals = [strategy.underlying * price, strategy.underlying, 0.0, 0.0, 0.0, 0.0]
    for leg in strategy.legs:
        here = leg_market(leg, market, market.valuation_date, price)
        m = pricing.measures(leg.contract, here)
        for place, each in enumerate((m.price, m.delta, m.gamma, m.vega, m.theta, m.rho)):
            totals[place] += leg.quantity * each
    return Measures(*totals)


# ------------------------------------------------------------------------------ the horizon
@dataclass(frozen=True)
class HorizonProfile:
    """A strategy's profit on its horizon, at face value.

    ``max_gain`` and ``max_loss`` are the highest and lowest profit (``None`` when unbounded),
    ``gain_at`` and ``loss_at`` a spot where they are reached (``None`` when unbounded, or only
    approached at ever higher spots). ``exact`` says whether they come from the payoff's
    linear pieces or were searched. ``zero_pieces`` are known only when exact.
    """

    max_gain: float | None
    max_loss: float | None
    gain_at: float | None
    loss_at: float | None
    break_evens: tuple[float, ...]
    zero_pieces: tuple[tuple[float, float], ...]
    exact: bool


def horizon_profile(
    strategy: OptionStrategy, market: Market, pricing: Pricing, cost: float, *,
    search: bool = False,
) -> HorizonProfile:  # fmt: skip
    """Return the largest gain and loss and the break-evens on the first expiry.

    Parameters
    ----------
    strategy, market, pricing
        What is held, today's market and the model.
    cost
        What the strategy cost, taken from its value at the horizon.
    search
        Search the curve even where the exact answer is known (the tests compare the two).
    """
    cost = finite(cost, "the cost")
    _check(strategy, market, pricing, strategy.horizon)
    if len({leg.contract.expiry for leg in strategy.legs}) == 1 and not search:
        return _exact(strategy, cost)

    def profit(spot: float) -> float:
        return strategy_value(strategy, market, pricing, on=strategy.horizon, spot=spot) - cost

    slope, level = _far(strategy, market, pricing)
    return _searched(strategy, market, profit, slope, level - cost)


def _exact(strategy: OptionStrategy, cost: float) -> HorizonProfile:
    legs = [Leg(x.contract.option_type, x.contract.strike, x.quantity) for x in strategy.legs]
    found = expiry_profile(legs, strategy.underlying, cost)
    spots = [0.0, *sorted({leg.strike for leg in legs})]

    def profit(spot: float) -> float:
        options = sum(x.quantity * _payoff(x.contract, spot) for x in strategy.legs)
        return strategy.underlying * spot + options - cost

    values = [profit(spot) for spot in spots]
    return HorizonProfile(
        found.max_gain, found.max_loss,
        None if found.max_gain is None else spots[int(np.argmax(values))],
        None if found.max_loss is None else spots[int(np.argmin(values))],
        _outside(found.break_evens, found.zero_pieces), found.zero_pieces, exact=True,
    )  # fmt: skip


def _outside(roots: Sequence[float], pieces: Sequence[tuple[float, float]]) -> tuple[float, ...]:
    """Return the break-evens that are not inside a stretch of zero profit, in order."""
    return tuple(sorted(r for r in set(roots) if not any(a < r < b for a, b in pieces)))


def _far(strategy: OptionStrategy, market: Market, pricing: Pricing) -> tuple[float, float]:
    """Return the slope and the level of the strategy's value at very high spots."""
    slope, level = strategy.underlying, 0.0
    for leg in strategy.legs:
        if leg.contract.expiry == strategy.horizon:
            call = leg.contract.option_type is OptionType.CALL
            a, b = (1.0, -leg.contract.strike) if call else (0.0, 0.0)
        else:
            here = leg_market(leg, market, strategy.horizon, market.spot)
            a, b = pricing.far(leg.contract, here)
        slope += leg.quantity * a
        level += leg.quantity * b
    size = abs(strategy.underlying) + sum(abs(leg.quantity) for leg in strategy.legs)
    return (0.0 if abs(slope) <= _FLAT * size else slope), level


def _searched(
    strategy: OptionStrategy, market: Market, profit: Callable[[float], float], slope: float,
    level: float,
) -> HorizonProfile:  # fmt: skip
    strikes = [leg.contract.strike for leg in strategy.legs]
    top = REACH * max(market.spot, *strikes)
    spots = np.unique(np.concatenate([np.linspace(0.0, top, _POINTS), strikes]))
    values = np.array([profit(float(s)) for s in spots])
    gain_at, gain = _extreme(profit, spots, values, 1.0)
    loss_at, loss = _extreme(profit, spots, values, -1.0)
    roots, pieces = _roots(profit, spots, values, flat_beyond=slope == 0.0)
    beyond = _beyond(profit, top, float(values[-1]), slope, level)
    if beyond is not None:
        roots.append(beyond)
    best: float | None = gain
    worst: float | None = loss
    best_at: float | None = gain_at
    worst_at: float | None = loss_at
    if slope > 0.0:
        best = best_at = None
    elif slope < 0.0:
        worst = worst_at = None
    else:  # flat far away: a bound the profit may only approach
        if level > gain:
            best, best_at = level, None
        if level < loss:
            worst, worst_at = level, None
    return HorizonProfile(
        best, worst, best_at, worst_at, _outside(roots, pieces), pieces, exact=False
    )


def _extreme(
    profit: Callable[[float], float], spots: np.ndarray, values: np.ndarray, sign: float
) -> tuple[float, float]:
    """Return where the profit is highest (``sign`` 1) or lowest (-1), and what it is."""
    signed = sign * values
    level = _ROUNDING * max(float(np.max(np.abs(values))), 1.0)
    at = float(spots[int(np.argmax(signed >= np.max(signed) - level))])  # the first of equals
    best = float(np.max(signed))
    for i in range(len(spots)):
        beside = [signed[k] for k in (i - 1, i + 1) if 0 <= k < len(spots)]
        if signed[i] < max(beside) or signed[i] <= min(beside) + level:
            continue  # only around a local best can a better one hide between the points
        for a, b in ((i - 1, i), (i, i + 1)):
            if a < 0 or b >= len(spots):
                continue
            low, high = float(spots[a]), float(spots[b])
            found = minimize_scalar(lambda s: -sign * profit(float(s)), bounds=(low, high),
                                    method="bounded", options={"xatol": 1e-9 * high})  # fmt: skip
            if -float(found.fun) > best + level:
                at, best = float(found.x), -float(found.fun)
    return at, sign * best


def _roots(
    profit: Callable[[float], float], spots: np.ndarray, values: np.ndarray, *, flat_beyond: bool
) -> tuple[list[float], tuple[tuple[float, float], ...]]:
    """Return the break-evens on the grid, and the stretches along which the profit is zero.

    A stretch is zero at two neighbouring points or more: the profit bends at a strike, and every
    strike is on the grid, so the stretch ends on it. One that reaches the last point goes on
    without end when the profit is flat there (``flat_beyond``).
    """
    level = _ROUNDING * max(float(np.max(np.abs(values))), 1.0)
    zero = np.abs(values) <= level
    roots: list[float] = []
    pieces: list[tuple[float, float]] = []
    last = len(spots) - 1
    start = 0
    while start <= last:
        if not zero[start]:
            if start < last and not zero[start + 1] and values[start] * values[start + 1] < 0.0:
                a, b = float(spots[start]), float(spots[start + 1])
                roots.append(float(brentq(profit, a, b, xtol=1e-12 * b + 1e-15)))
            start += 1
            continue
        end = start
        while end < last and zero[end + 1]:
            end += 1
        roots.append(float(spots[start]))
        if end > start:
            endless = end == last and flat_beyond
            pieces.append((float(spots[start]), math.inf if endless else float(spots[end])))
            if not endless:
                roots.append(float(spots[end]))
        start = end + 1
    return roots, tuple(pieces)


def _beyond(
    profit: Callable[[float], float], top: float, last: float, slope: float, level: float
) -> float | None:
    """Return the break-even beyond the grid, if the far line has the other sign."""
    far = math.copysign(1.0, slope) if slope != 0.0 else level
    if last * far >= 0.0:
        return None
    high = top
    for _ in range(_DOUBLINGS):
        high *= 2.0
        if profit(high) * last < 0.0:
            return float(brentq(profit, top, high, xtol=1e-12 * high))
    return None


# ------------------------------------------------------------------------------ strikes
def strike_for_delta(
    option_type: OptionType, delta: float, market: Market, expiry: date, volatility: float, *,
    futures: bool,
) -> float:  # fmt: skip
    r"""Return the strike whose European option has this Black-Scholes delta.

    ``delta`` is without its sign: 0.25 is a 25-delta call or a 25-delta put. From
    :math:`N(\pm d_1) = \delta e^{qT}` comes :math:`K = S e^{(r-q+\sigma^2/2)T - d_1\sigma\sqrt T}`,
    with the escrowed spot under cash dividends, and with the futures price and :math:`q = r`
    under Black-76.
    """
    if not 0.0 < delta < 1.0:
        raise ValidationError(
            f"a delta is given without its sign, between 0 and 1 (0.25 for a 25-delta option), "
            f"got {delta:g}"
        )
    t = market.time_to(expiry)
    if t <= 0.0:
        raise ValidationError(
            f"the expiry {expiry} must be after the valuation date {market.valuation_date}"
        )
    if not (math.isfinite(volatility) and volatility > 0.0):
        raise ValidationError(f"volatility must be above zero, got {volatility}")
    r = market.rates.zero_rate(t)
    if futures:
        spot, q = market.spot, r
    else:
        paid = market.dividends.payments if isinstance(market.dividends, CashDividends) else ()
        due = [(market.time_to(d), a) for d, a in paid if market.valuation_date < d <= expiry]
        spot = market.spot - sum(a * market.rates.discount(ti) for ti, a in due)
        q = _yield(market)
        if spot <= 0.0:
            raise ValidationError("the spot minus the dividends' present value must be above zero")
    share = delta * math.exp(q * t)
    if share >= 1.0:
        raise ValidationError(
            f"no strike gives a delta of {delta:g}: it stays below {math.exp(-q * t):.4f} here"
        )
    d1 = float(ndtri(share)) * (1.0 if option_type is OptionType.CALL else -1.0)
    root = volatility * math.sqrt(t)
    return spot * math.exp((r - q) * t + 0.5 * root * root - d1 * root)


# ------------------------------------------------------------------------------ simulation
def strategy_simulation(
    strategy: OptionStrategy, market: Market, *, futures: bool, paths: int, antithetic: bool,
    seed: int,
) -> Estimate:  # fmt: skip
    """Return the strategy's value today by Monte Carlo, with its standard error.

    Every leg is paid on the same Brownian paths, read at its own expiry, so the error is the
    strategy's and not the sum of its legs'. Each leg keeps its own volatility, as in the
    closed forms. The underlying held is worth its price.

    Parameters
    ----------
    strategy, market
        European legs, and today's market.
    futures
        Whether the market's spot is a futures price (Black-76).
    paths, antithetic, seed
        How many paths, whether in mirrored pairs, and the stream's seed.
    """
    _check(strategy, market, ClosedForm(futures=futures), market.valuation_date)
    if any(leg.contract.style is ExerciseStyle.AMERICAN for leg in strategy.legs):
        raise ValidationError("the simulation values European legs: an American one needs a tree")
    expiries = sorted({leg.contract.expiry for leg in strategy.legs})
    check_settings(paths, "pseudo", antithetic, None, len(expiries))
    times = np.array([market.time_to(day) for day in expiries])
    rng = np.random.default_rng(seed)
    if antithetic:
        half = pseudo_normals(rng, paths // 2, len(expiries))
        normals = np.concatenate([half, -half])
    else:
        normals = pseudo_normals(rng, paths, len(expiries))
    brownian = brownian_paths(times, normals, bridge=False)
    total = np.full(paths, strategy.underlying * market.spot)
    for leg in strategy.legs:
        place = expiries.index(leg.contract.expiry)
        t = float(times[place])
        here = leg_market(leg, market, market.valuation_date, market.spot)
        discount = here.rates.discount(t)
        present = 0.0 if futures else _present(leg.contract, here)
        growth = 1.0 if futures else math.exp(-_yield(here) * t) / discount
        s = leg.volatility
        end = (market.spot - present) * growth * np.exp(s * brownian[:, place] - 0.5 * s * s * t)
        call = leg.contract.option_type is OptionType.CALL
        paid = np.maximum(end - leg.contract.strike if call else leg.contract.strike - end, 0.0)
        total = total + leg.quantity * discount * paid
    value, error, _ = sample_estimate(total, antithetic=antithetic)
    plain = float(np.var(total, ddof=1)) / paths
    return Estimate(value, error, "mean", None, plain / error**2 if error > 0.0 else math.nan)
