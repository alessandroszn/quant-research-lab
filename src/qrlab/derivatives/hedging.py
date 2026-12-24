r"""Delta hedging simulated: discrete dates, costs, and a world the hedger does not know (17.7a).

Design note ``docs/design/17.7-hedging-and-protection.md``, Proposal A. A seller (or a buyer)
of one European vanilla option hedges it with the underlying at Black-Scholes deltas, at a
stated **hedge volatility**, on a grid of equal days:

- **at the start** the premium is received, Δ₀ shares are bought, and the cost is paid on
  their value;
- **each day** the cash earns the rate and the shares pay the dividend yield into cash
  (:math:`\Delta S_{i+1}(e^{q\Delta t} - 1)`);
- **every k days** the position moves to the new delta, the cost paid on the traded value.
  The last interval is shorter when k does not divide the days;
- **at expiry** the shares are sold, the cost is paid on their value, and the payoff is paid,
  cash settled.

The P&L is the cash left, discounted to today. Costs are proportional to the traded value,
each way; each path's costs, discounted, are reported beside its P&L. A buyer's trades
mirror the seller's and pay the same costs.

**Worlds.** The spot moves by geometric Brownian motion (:class:`GbmWorld`) or by Heston's
model (:class:`HestonWorld`, QE-M by default), at a stated real-world drift. Both generators
take the drift from their discount function's forwards, so it is exact. The paths are plain
pseudo-random, without antithetic pairs: the point is the distribution, and a pair's two
P&Ls are correlated through gamma.

**The identity.** With the drift equal to the rate and no costs, the discounted gains of any
self-financing hedge have mean zero, so the mean P&L is the premium less the world's value of
the option, whatever the frequency and the hedge volatility.

**The leading order** in the step Δt (shown beside a simulation, never a check), with the
hedge volatility equal to the world's:

.. math::

    \operatorname{Var}(\mathrm{P\&L}) \approx \tfrac12\sigma^4\Delta t\int_0^T
    \mathbb E\big[(e^{-rt}\Gamma S^2)^2\big]\,dt,
    \qquad
    \mathbb E[\text{cost}] \approx c\,\sigma\sqrt{2/\pi}\,\frac{1}{\sqrt{\Delta t}}
    \int_0^T \mathbb E[e^{-rt}\Gamma S^2]\,dt + c\,|\Delta_0| S_0
    + c\,e^{-rT}\,\mathbb E[S_T\,\mathbb 1_{\text{in the money}}],

the expectations under the world's drift, by quadrature. For an option at the money the
first is close to Derman and Kamal's :math:`\sqrt{\pi/4}\,\nu\,\sigma/\sqrt N`.

**Other hedges** (design note 21.5) share the same bookkeeping, :func:`hedge_paths`, which takes
the shares wanted on each date:

- **Leland's volatility** (:func:`leland_volatility`) puts the costs into the delta, with
  :math:`c` the cost of one trade each way and :math:`\Delta t` the time between dates, plus for
  a seller and minus for a buyer:

  .. math::

      \sigma_L^2 = \sigma^2\Big(1 \pm \frac{2c\sqrt{2/\pi}}{\sigma\sqrt{\Delta t}}\Big);

- **a band around the delta**: inside it the hedge is left alone, outside it moves to the nearest
  edge. Whalley and Wilmott's half-width (:func:`whalley_wilmott_band`), at a risk aversion
  :math:`\gamma` and with :math:`\tau` the time left, is

  .. math::

      h = \Big(\tfrac32\,\frac{e^{-r\tau}\,c\,S\,\Gamma^2}{\gamma}\Big)^{1/3};

- **a second option** (:class:`SecondOption`) held beside the shares, at its own cost.

The identity above holds for all of them. The formulas were read in later papers (Nguyen and
Pergamenshchikov; Arzel and Lehdili), not in the original ones.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy import integrate
from scipy.special import ndtr

from qrlab.core.errors import ValidationError
from qrlab.derivatives.contracts import OptionType
from qrlab.derivatives.heston import HestonParameters
from qrlab.derivatives.heston_monte_carlo import SCHEMES, Scheme, heston_paths
from qrlab.derivatives.market import finite
from qrlab.derivatives.monte_carlo import gbm_paths, pseudo_normals

__all__ = [
    "POSITIONS",
    "GbmWorld",
    "Hedge",
    "HedgeOutcome",
    "HestonWorld",
    "Position",
    "SecondOption",
    "World",
    "WorldPaths",
    "bs_delta",
    "bs_gamma",
    "delta_hedge",
    "hedge_paths",
    "hedge_times",
    "leading_cost",
    "leading_width",
    "leland_volatility",
    "simulate_world",
    "whalley_wilmott_band",
    "world_paths",
]

Array = NDArray[np.float64]
Position = Literal["short", "long"]
POSITIONS: tuple[Position, ...] = ("short", "long")
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
_Z = 12.0  # the inner quadrature's range in standard deviations
_QUAD = {"limit": 400, "epsabs": 0.0, "epsrel": 1e-11}


def _positive(value: float, name: str) -> float:
    number = finite(value, name)
    if number <= 0:
        raise ValidationError(f"{name} must be above zero, got {value}")
    return number


def _cost(value: float) -> float:
    number = finite(value, "cost")
    if not 0.0 <= number < 1.0:
        raise ValidationError(f"the cost must be at least 0 and below 1, got {value}")
    return number


def _sign(position: Position) -> float:
    if position not in POSITIONS:
        raise ValidationError(f'position must be "short" or "long", got {position!r}')
    return 1.0 if position == "short" else -1.0


@dataclass(frozen=True)
class GbmWorld:
    """The spot by geometric Brownian motion, at a real-world ``drift`` (total return)."""

    drift: float
    volatility: float

    def __post_init__(self) -> None:
        """Check the drift and the volatility."""
        finite(self.drift, "drift")
        _positive(self.volatility, "the world's volatility")


@dataclass(frozen=True)
class HestonWorld:
    """The spot by Heston's model at a real-world ``drift``, on paths by ``scheme`` (17.6b)."""

    drift: float
    parameters: HestonParameters
    scheme: Scheme = "qe_m"

    def __post_init__(self) -> None:
        """Check the drift and the scheme."""
        finite(self.drift, "drift")
        if self.scheme not in SCHEMES:
            raise ValidationError(
                f"the scheme must be one of {', '.join(SCHEMES)}, got {self.scheme!r}"
            )


World = GbmWorld | HestonWorld


def hedge_times(time: float, days_per_year: int) -> Array:
    """Return the grid 0, Δt, ..., ``time`` of round(``time`` * ``days_per_year``) equal days.

    There is at least one day.
    """
    if type(days_per_year) is not int or days_per_year < 1:
        raise ValidationError(f"days_per_year must be a whole number from 1, got {days_per_year!r}")
    t = _positive(time, "time")
    days = max(1, round(t * days_per_year))
    return np.linspace(0.0, t, days + 1)


@dataclass(frozen=True)
class WorldPaths:
    """Spots, one row per path and one column per time, and Heston's variances beside them.

    ``variance`` is ``None`` in a GBM world, whose variance is constant. Euler's scheme can take
    the variance below zero; it is floored at zero here, as the scheme itself uses it.
    """

    spot: Array
    variance: Array | None


def world_paths(world: World, *, spot: float, times: Array, dividend_yield: float, paths: int,
                rng: np.random.Generator) -> Array:  # fmt: skip
    """Return ``paths`` spots at ``times`` (which start at 0), one row per path.

    The first column is today's spot. The numbers are drawn from ``rng``: one normal per path
    and day for GBM, two for Heston (the variance's first).
    """
    return simulate_world(world, spot=spot, times=times, dividend_yield=dividend_yield,
                          paths=paths, rng=rng).spot  # fmt: skip


def simulate_world(world: World, *, spot: float, times: Array, dividend_yield: float, paths: int,
                   rng: np.random.Generator) -> WorldPaths:  # fmt: skip
    """Return :func:`world_paths`'s spots with the variance of each, for a hedger who knows it."""
    grid = np.asarray(times, dtype=float)
    if grid.ndim != 1 or grid.size < 2 or grid[0] != 0.0:
        raise ValidationError("a world's times must start at 0 and hold at least one more time")
    later = grid[1:]
    drift = world.drift

    def discount(t: float) -> float:
        return math.exp(-drift * t)

    q = finite(dividend_yield, "dividend_yield")
    if isinstance(world, GbmWorld):
        z = pseudo_normals(rng, paths, later.size)
        moved = gbm_paths(spot=spot, times=later, discount=discount, dividend_yield=q,
                          volatility=world.volatility, normals=z, bridge=False)  # fmt: skip
        return WorldPaths(np.concatenate([np.full((paths, 1), float(spot)), moved], axis=1), None)
    zv = pseudo_normals(rng, paths, later.size)
    zx = pseudo_normals(rng, paths, later.size)
    out = heston_paths(spot=spot, times=later, discount=discount, dividend_yield=q,
                       parameters=world.parameters, scheme=world.scheme, z_variance=zv,
                       z_spot=zx)  # fmt: skip
    return WorldPaths(np.asarray(out.spot, dtype=float),
                      np.maximum(np.asarray(out.variance, dtype=float), 0.0))  # fmt: skip


def bs_delta(option_type: OptionType, spot: Array, *, strike: float, time: float, rate: float,
             dividend_yield: float, volatility: float) -> Array:  # fmt: skip
    """Return Black-Scholes-Merton's delta at each ``spot``, vectorised."""
    s = np.asarray(spot, dtype=float)
    spread = volatility * math.sqrt(time)
    d1 = (np.log(s / strike) + (rate - dividend_yield + 0.5 * volatility**2) * time) / spread
    carry = math.exp(-dividend_yield * time)
    if option_type is OptionType.CALL:
        return np.asarray(carry * ndtr(d1), dtype=float)
    return np.asarray(-carry * ndtr(-d1), dtype=float)


def bs_gamma(spot: Array, *, strike: float, time: float, rate: float, dividend_yield: float,
             volatility: float) -> Array:  # fmt: skip
    """Return Black-Scholes-Merton's gamma at each ``spot``, the same for a call and a put."""
    s = np.asarray(spot, dtype=float)
    spread = volatility * math.sqrt(time)
    d1 = (np.log(s / strike) + (rate - dividend_yield + 0.5 * volatility**2) * time) / spread
    density = _INV_SQRT_2PI * np.exp(-0.5 * d1 * d1)
    return np.asarray(math.exp(-dividend_yield * time) * density / (s * spread), dtype=float)


def leland_volatility(volatility: float, *, cost: float, interval: float,
                      position: Position) -> float:  # fmt: skip
    """Return Leland's volatility: the hedge volatility that takes the costs into account.

    ``cost`` is one trade's, each way, as a share of its value, and ``interval`` the years
    between rebalancing dates. It is above ``volatility`` for a seller and below it for a buyer;
    a buyer whose costs are too high for the interval has none, and is refused.
    """
    sigma, c = _positive(volatility, "volatility"), _cost(cost)
    step = _positive(interval, "interval")
    ratio = 1.0 + _sign(position) * 2.0 * c * math.sqrt(2.0 / math.pi) / (sigma * math.sqrt(step))
    if ratio <= 0:
        raise ValidationError(
            f"Leland's variance is zero or below zero for a buyer with a cost of {cost:g} and a "
            f"trade every {interval:.4g} years: trade less often, or use a band"
        )
    return sigma * math.sqrt(ratio)


def whalley_wilmott_band(spot: Array, gamma: Array, *, cost: float, risk_aversion: float,
                         time: float, rate: float) -> Array:  # fmt: skip
    """Return Whalley and Wilmott's half-width of the band around the delta, in shares.

    ``risk_aversion`` is per unit of currency, so it depends on the position's size; ``time`` is
    the years left. The band is zero with no cost, and widens as the risk aversion falls.
    """
    c, risk = _cost(cost), _positive(risk_aversion, "risk_aversion")
    left, r = _positive(time, "time"), finite(rate, "rate")
    s, g = np.asarray(spot, dtype=float), np.asarray(gamma, dtype=float)
    return np.asarray(np.cbrt(1.5 * math.exp(-r * left) * c * s * g * g / risk), dtype=float)


@dataclass(frozen=True)
class Hedge:
    """One option and how it is hedged.

    Parameters
    ----------
    option_type, strike
        The European vanilla option.
    rate, dividend_yield
        Continuously compounded, a year; the cash earns the rate, the shares the yield.
    premium
        What the option is sold (or bought) for, today.
    volatility
        The hedge volatility: the deltas are Black-Scholes at it.
    every
        Days between rebalancing dates, from 1.
    cost
        Proportional to the traded value, each way, at least 0 and below 1.
    position
        ``"short"`` (the seller) or ``"long"`` (the buyer).
    """

    option_type: OptionType
    strike: float
    rate: float
    dividend_yield: float
    premium: float
    volatility: float
    every: int
    cost: float
    position: Position = "short"

    def __post_init__(self) -> None:
        """Check every field."""
        _positive(self.strike, "strike")
        finite(self.rate, "rate")
        finite(self.dividend_yield, "dividend_yield")
        finite(self.premium, "premium")
        _positive(self.volatility, "the hedge volatility")
        if type(self.every) is not int or self.every < 1:
            raise ValidationError(f"every must be a whole number of days from 1, got {self.every}")
        _cost(self.cost)
        _sign(self.position)


@dataclass(frozen=True)
class HedgeOutcome:
    """Each path's P&L and costs (both discounted to today) and turnover (traded value).

    ``rebalances`` counts the dates the hedge is looked at, the start included; ``trades`` the
    trades each path makes before expiry, the start included: fewer than the dates with a band,
    up to twice as many with a second option, whose trades count on their own.
    """

    pnl: Array
    costs: Array
    turnover: Array
    rebalances: int
    trades: Array = field(default_factory=lambda: np.empty(0))


@dataclass(frozen=True)
class SecondOption:
    """Another option held beside the shares, sold at the first one's expiry.

    Parameters
    ----------
    value
        Its value on each path at a date's index, the last (the first option's expiry) included.
    units
        The units wanted at a date's index against one option sold; a buyer holds the opposite.
    cost
        Proportional to its traded value, each way, at least 0 and below 1.
    """

    value: Callable[[int], Array]
    units: Callable[[int], Array]
    cost: float

    def __post_init__(self) -> None:
        """Check the cost."""
        _cost(self.cost)


def _check_paths(spots: Array, times: Array) -> tuple[Array, Array]:
    s = np.asarray(spots, dtype=float)
    t = np.asarray(times, dtype=float)
    if t.ndim != 1 or t.size < 2 or t[0] != 0.0:
        raise ValidationError("the hedge's times must start at 0 and hold at least one more time")
    if np.any(np.diff(t) <= 0):
        raise ValidationError("the hedge's times must be strictly increasing")
    if s.ndim != 2 or s.shape[1] != t.size:
        raise ValidationError(
            f"a path needs one spot per time: {t.size} times, spots of shape {s.shape}"
        )
    if not np.all(np.isfinite(s)) or np.any(s <= 0):
        raise ValidationError("every spot must be above zero")
    return s, t


def delta_hedge(spots: Array, times: Array, hedge: Hedge) -> HedgeOutcome:
    """Return each path's outcome of hedging ``hedge`` along ``spots`` at ``times``.

    ``times`` are years from today, starting at 0 and ending at expiry; ``spots`` has one row
    per path and one column per time. The hedge is rebalanced at the times 0, k, 2k, ... before
    expiry, k = ``hedge.every``, which may not exceed the days.
    """
    s, t = _check_paths(spots, times)
    expiry = float(t[-1])

    def target(day: int) -> Array:
        return bs_delta(hedge.option_type, s[:, day], strike=hedge.strike,
                        time=expiry - float(t[day]), rate=hedge.rate,
                        dividend_yield=hedge.dividend_yield,
                        volatility=hedge.volatility)  # fmt: skip

    return hedge_paths(s, t, hedge, target)


def hedge_paths(spots: Array, times: Array, hedge: Hedge, target: Callable[[int], Array], *,
                band: Callable[[int], Array] | None = None,
                second: SecondOption | None = None) -> HedgeOutcome:  # fmt: skip
    """Return each path's outcome of any hedge with shares, a band and a second option (21.5).

    Parameters
    ----------
    spots, times
        As in :func:`delta_hedge`.
    hedge
        The option, its premium, the costs, the position and the days between dates. Its
        ``volatility`` is not used: ``target`` holds the deltas.
    target
        The shares wanted at a date's index against one option sold; a buyer holds the opposite.
    band
        The half-width around the target at a date's index, in shares. Inside it nothing is
        traded; outside, the hedge moves to the nearest edge. The first date sets the target.
    second
        Another option held beside the shares.
    """
    s, t = _check_paths(spots, times)
    days = t.size - 1
    if hedge.every > days:
        raise ValidationError(f"every is {hedge.every} days, above the {days} days to expiry")
    sign = _sign(hedge.position)
    r, q, c, expiry = hedge.rate, hedge.dividend_yield, hedge.cost, float(t[-1])
    count = s.shape[0]
    cash = np.full(count, sign * hedge.premium)
    held, units = np.zeros(count), np.zeros(count)
    costs, turnover, trades = np.zeros(count), np.zeros(count), np.zeros(count)
    rebalances = 0
    for day in range(days):
        if day % hedge.every == 0:
            factor = math.exp(-r * float(t[day]))
            wanted = sign * target(day)
            if band is not None and day > 0:
                half = band(day)
                if np.any(half < 0):
                    raise ValidationError("the band's half-width must be at least zero")
                wanted = np.clip(held, wanted - half, wanted + half)
            traded = np.abs(wanted - held) * s[:, day]
            cash -= (wanted - held) * s[:, day] + c * traded
            costs += c * traded * factor
            turnover += traded
            trades += traded > 0
            held = wanted
            if second is not None:
                price, new = second.value(day), sign * second.units(day)
                traded = np.abs(new - units) * price
                cash -= (new - units) * price + second.cost * traded
                costs += second.cost * traded * factor
                turnover += traded
                trades += new != units
                units = new
            rebalances += 1
        step = float(t[day + 1] - t[day])
        cash = cash * math.exp(r * step) + held * s[:, day + 1] * math.expm1(q * step)
    end = s[:, days]
    traded = np.abs(held) * end
    cash += held * end - c * traded
    costs += c * traded * math.exp(-r * expiry)
    turnover += traded
    if second is not None:
        price = second.value(days)
        traded = np.abs(units) * price
        cash += units * price - second.cost * traded
        costs += second.cost * traded * math.exp(-r * expiry)
        turnover += traded
    if hedge.option_type is OptionType.CALL:
        payoff = np.maximum(end - hedge.strike, 0.0)
    else:
        payoff = np.maximum(hedge.strike - end, 0.0)
    cash -= sign * payoff
    return HedgeOutcome(pnl=cash * math.exp(-r * expiry), costs=costs, turnover=turnover,
                        rebalances=rebalances, trades=trades)  # fmt: skip


# The leading order -------------------------------------------------------------------------


def _gamma_s2(spot: float, *, strike: float, tau: float, rate: float, dividend_yield: float,
              volatility: float) -> float:  # fmt: skip
    """Return Γ S², Black-Scholes's gamma times the spot squared."""
    spread = volatility * math.sqrt(tau)
    d1 = (math.log(spot / strike) + (rate - dividend_yield + 0.5 * volatility**2) * tau) / spread
    return (
        math.exp(-dividend_yield * tau) * spot * _INV_SQRT_2PI * math.exp(-0.5 * d1 * d1) / spread
    )


def _expect(f: Callable[[float], float], t: float, spot: float, drift: float, q: float,
            volatility: float, breaks: Sequence[float] = ()) -> float:  # fmt: skip
    """Return E[f(S_t)] under the world's drift, by quadrature over the normal.

    ``breaks`` are spots where ``f`` jumps or peaks, given to the quadrature as break points
    where they fall inside its range: a gamma near expiry is a spike narrower than the
    quadrature's first nodes, which it would otherwise miss.
    """
    root = volatility * math.sqrt(t)
    mean = (drift - q - 0.5 * volatility**2) * t

    def integrand(z: float) -> float:
        return f(spot * math.exp(mean + root * z)) * _INV_SQRT_2PI * math.exp(-0.5 * z * z)

    inside = ((math.log(b / spot) - mean) / root for b in breaks)
    points = sorted({0.0, *(z for z in inside if -_Z < z < _Z)})
    value, _ = integrate.quad(integrand, -_Z, _Z, points=points, **_QUAD)  # type: ignore[call-overload]
    return float(value)


def _peak(strike: float, tau: float, volatility: float) -> tuple[float, ...]:
    """Return break points around a gamma's peak: the strike, ± 1 to 8 of its widths sigma √τ."""
    width = volatility * math.sqrt(tau)
    return tuple(strike * math.exp(k * width) for k in (-8, -4, -2, -1, 0, 1, 2, 4, 8))


def _over_time(h: Callable[[float, float], float], time: float) -> float:
    """Return the integral over t from 0 to ``time`` of ``h(t, time - t)``.

    The substitution t = time - u² tames the expiry; the time left, u², is passed exactly, so
    it is above zero wherever the quadrature evaluates.
    """
    value, _ = integrate.quad(lambda u: h(time - u * u, u * u) * 2.0 * u, 0.0, math.sqrt(time),
                              **_QUAD)  # type: ignore[call-overload]  # fmt: skip
    return float(value)


@dataclass(frozen=True)
class _Theory:
    spot: float
    strike: float
    time: float
    rate: float
    q: float
    volatility: float
    drift: float
    step: float


def _theory(spot: float, strike: float, time: float, rate: float, dividend_yield: float,
            volatility: float, drift: float, step: float) -> _Theory:  # fmt: skip
    return _Theory(
        _positive(spot, "spot"), _positive(strike, "strike"), _positive(time, "time"),
        finite(rate, "rate"), finite(dividend_yield, "dividend_yield"),
        _positive(volatility, "volatility"), finite(drift, "drift"), _positive(step, "step"),
    )  # fmt: skip


def _gamma_integral(p: _Theory, power: int) -> float:
    def h(t: float, tau: float) -> float:
        factor = math.exp(-p.rate * t)

        def f(s: float) -> float:
            g = factor * _gamma_s2(s, strike=p.strike, tau=tau, rate=p.rate,
                                   dividend_yield=p.q, volatility=p.volatility)  # fmt: skip
            return g**power

        return _expect(f, t, p.spot, p.drift, p.q, p.volatility,
                       breaks=_peak(p.strike, tau, p.volatility))  # fmt: skip

    return _over_time(h, p.time)


def leading_width(option_type: OptionType, *, spot: float, strike: float, time: float,
                  rate: float, dividend_yield: float, volatility: float, drift: float,
                  step: float) -> float:  # fmt: skip
    """Return the P&L's standard deviation to leading order in ``step``, with no costs.

    The hedge volatility is the world's ``volatility`` (GBM at ``drift``); ``step`` is the
    years between rebalancing dates. The same for a call and a put, whose gammas agree.
    """
    del option_type  # the gammas of a call and a put are equal
    p = _theory(spot, strike, time, rate, dividend_yield, volatility, drift, step)
    variance = 0.5 * p.volatility**4 * p.step * _gamma_integral(p, 2)
    return math.sqrt(variance)


def leading_cost(option_type: OptionType, *, spot: float, strike: float, time: float, rate: float,
                 dividend_yield: float, volatility: float, drift: float, step: float,
                 cost: float) -> float:  # fmt: skip
    """Return the expected costs, discounted, to leading order in ``step``.

    The rebalancing, c sigma √(2/π) / √Δt ∫ E[e^{-rt} Γ S²] dt, plus the set-up, c abs(Δ₀) S₀, plus
    the unwinding, c e^{-rT} E[S_T] over the paths that end in the money.
    """
    p = _theory(spot, strike, time, rate, dividend_yield, volatility, drift, step)
    c = finite(cost, "cost")
    rebalancing = (
        c * p.volatility * math.sqrt(2.0 / math.pi) / math.sqrt(p.step) * _gamma_integral(p, 1)
    )
    start = abs(float(bs_delta(option_type, np.array([p.spot]), strike=p.strike, time=p.time,
                               rate=p.rate, dividend_yield=p.q,
                               volatility=p.volatility)[0]))  # fmt: skip
    call = option_type is OptionType.CALL

    def in_the_money(s: float) -> float:
        return s if (s > p.strike if call else s < p.strike) else 0.0

    unwind = math.exp(-p.rate * p.time) * _expect(in_the_money, p.time, p.spot, p.drift, p.q,
                                                  p.volatility, breaks=(p.strike,))  # fmt: skip
    return rebalancing + c * start * p.spot + c * unwind
