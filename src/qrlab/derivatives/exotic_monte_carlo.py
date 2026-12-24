r"""Monte Carlo for exotic payoffs (design note 17.4, step 17.4b).

On 17.3's numbers, paths and estimators, each exotic payoff is valued without bias:

- **continuous monitoring by the Brownian bridge** between the path's dates. Given the log
  prices :math:`x_0` and :math:`x_1` at the ends of an interval of variance
  :math:`v = \sigma^2\Delta t`, the bridge misses a barrier at :math:`h` with probability
  :math:`1 - \exp(-2(x_0 - h)(x_1 - h)/v)` (both ends on the live side), so a barrier
  option's path is weighted by its survival, a smooth function of the inputs, not knocked by
  an indicator. A lookback's interval extreme is drawn exactly from the bridge,
  :math:`\exp\big((x_0 + x_1 \pm \sqrt{(x_1 - x_0)^2 - 2v\ln U})/2\big)`, with one more
  uniform :math:`U` per interval (from one more normal, so antithetic pairs take
  :math:`1 - U`);
- **discrete monitoring** on the path's dates themselves, exactly; a knock-out's rebate is
  paid on the date of the hit;
- **double barriers** (21.4): watched continuously, one interval weighted by the bridge's chance
  to stay between the two levels, a sum over mirror images; on dates, by looking at them;
- **partial-time barriers** (21.4): two intervals, to the window's date and to expiry, with the
  bridge on the watched one only;
- **Asian options** on their fixings; an arithmetic average takes the geometric average's
  payoff as its control variate, whose mean is 17.4a's closed form;
- **compound options** in two stages: the price at the compound's expiry is simulated and the
  underlying option valued there in closed form, with no nested simulation.

Every other payoff's control is 17.3's discounted terminal price.

**Rates, as in 17.4a's closed forms:** digitals and Asian options follow the curve;
barriers, lookbacks and compounds hold the zero rate at expiry (at the underlying's expiry for
a compound) constant. With a constant rate the bridge is exact on one interval, so continuous
monitoring needs no time steps. Only digitals take cash dividends (the escrowed model).

**Greeks:** delta and vega, each with its standard error (gamma, theta and rho are not
estimated for exotics). A payoff continuous in the inputs takes central bumps on common random
numbers (``bump``); a payoff that jumps (a digital, a barrier watched on dates) takes the
likelihood ratio (``likelihood_ratio``), since the pathwise derivative of an indicator is zero
almost everywhere. For a path of increments :math:`Z_i\sqrt{\Delta t_i}` the scores are
:math:`W(t_1)/(\sigma t_1 S_0)` for the spot and
:math:`\sum_i\big((Z_i^2 - 1)/\sigma - Z_i\sqrt{\Delta t_i}\big)` for the volatility.
Brownian motion is built by the bridge with Sobol points, in time order otherwise.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import cast

import numpy as np
from scipy.special import ndtr

from qrlab.core.errors import ValidationError
from qrlab.derivatives.contracts import (
    Asian,
    Average,
    Barrier,
    BarrierWindow,
    Compound,
    Digital,
    DigitalKind,
    DoubleBarrier,
    ExerciseStyle,
    Lookback,
    LookbackStrike,
    OptionContract,
    OptionType,
    Watched,
)
from qrlab.derivatives.exotics import geometric_asian_value
from qrlab.derivatives.market import CashDividends, DividendYield, Market
from qrlab.derivatives.monte_carlo import (
    Estimate,
    Generator,
    _streams,
    brownian_paths,
    check_settings,
    pseudo_normals,
    sample_estimate,
    sobol_normals,
)

__all__ = [
    "ExoticMonteCarloValue",
    "bridge_extreme",
    "bridge_survival",
    "bridge_survival_between",
    "exotic_monte_carlo_value",
    "path_dimensions",
]

_SPOT_BUMP = 1e-4  # relative
_VOLATILITY_BUMP = 1e-4


def bridge_survival(
    start: np.ndarray, end: np.ndarray, level: float, variance: float, *, down: bool
) -> np.ndarray:
    r"""Return the probability that a Brownian bridge does not touch ``level``.

    ``start`` and ``end`` are log prices at an interval's ends, ``level`` the log barrier and
    ``variance`` the interval's :math:`\sigma^2\Delta t`. An end at or beyond the barrier
    has touched it: survival 0.
    """
    sign = 1.0 if down else -1.0
    a = np.maximum(sign * (np.asarray(start, dtype=float) - level), 0.0)
    b = np.maximum(sign * (np.asarray(end, dtype=float) - level), 0.0)
    return np.asarray(-np.expm1(-2.0 * a * b / variance), dtype=float)


def bridge_survival_between(
    start: np.ndarray, end: np.ndarray, lower: float, upper: float, variance: float
) -> np.ndarray:
    r"""Return the probability that a Brownian bridge touches neither ``lower`` nor ``upper``.

    As :func:`bridge_survival`, between two log levels: the sum over n of
    :math:`e^{-2nD(nD + b - a)/v} - e^{-2(nD + a)(nD + b)/v}`, with a and b the ends' distances
    from ``lower``, D the levels' and v the variance. An end at or beyond a level: survival 0.
    """
    width = upper - lower
    a, b = np.broadcast_arrays(np.asarray(start, dtype=float) - lower,
                               np.asarray(end, dtype=float) - lower)  # fmt: skip
    inside = (a > 0) & (a < width) & (b > 0) & (b < width)
    a, b = a[inside], b[inside]
    total = np.zeros(a.size)
    last = math.ceil(1 + math.sqrt(20.0 * variance) / width)  # beyond, terms are under e^-40
    for n in range(-last, last + 1):
        shift = n * width
        total += np.exp(-2.0 * shift * (shift + b - a) / variance)
        total -= np.exp(-2.0 * (shift + a) * (shift + b) / variance)
    out = np.zeros(inside.shape)
    out[inside] = np.clip(total, 0.0, 1.0)
    return out


def bridge_extreme(
    start: np.ndarray, end: np.ndarray, variance: float, uniforms: np.ndarray, *, maximum: bool
) -> np.ndarray:
    r"""Return a Brownian bridge's maximum (or minimum) over an interval, as a price.

    ``start`` and ``end`` are log prices at the interval's ends, ``variance`` its
    :math:`\sigma^2\Delta t`, and ``uniforms`` one draw in (0, 1] per path: the extreme is
    the inverse of its exact distribution at that draw.
    """
    x0, x1 = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
    spread = np.sqrt((x1 - x0) ** 2 - 2.0 * variance * np.log(np.asarray(uniforms, dtype=float)))
    sign = 1.0 if maximum else -1.0
    return np.asarray(np.exp((x0 + x1 + sign * spread) / 2.0), dtype=float)


@dataclass(frozen=True)
class ExoticMonteCarloValue:
    """A dated exotic contract's Monte Carlo value, delta and vega, each with its error.

    ``control`` names the control variate on these paths (``terminal``: the discounted
    terminal price; ``geometric``: the geometric average's payoff), applied when
    ``control_variate``; ``control_mean`` is its known mean. ``diagnostics`` holds, on the
    same paths and without the control, the control's simulated mean (``control``) and, for
    an Asian option, the arithmetic average's (``average``, not discounted): 17.4c's checks.
    """

    price: Estimate
    delta: Estimate
    vega: Estimate
    time: float
    paths: int
    generator: Generator
    antithetic: bool
    control_variate: bool
    replications: int | None
    days_per_year: int
    control: str
    control_mean: float
    control_correlation: float | None = None
    diagnostics: Mapping[str, Estimate] = field(default_factory=dict)


# A path payoff ------------------------------------------------------------------------------

_PathPayoff = Callable[[np.ndarray, float, float, np.ndarray | None], dict[str, np.ndarray]]
"""(log paths, log spot, volatility, uniforms) -> per path: ``price``, ``control`` and any
diagnostics."""


@dataclass(frozen=True)
class _Plan:
    times: np.ndarray
    discount: Callable[[float], float]
    dividend_yield: float
    spot: float  # escrowed
    payoff: _PathPayoff
    jumps: bool
    uniforms: bool
    control: str
    control_mean: float
    control_key: str = "control"  # the per-path array the control is


def _sign(option_type: OptionType) -> float:
    return 1.0 if option_type is OptionType.CALL else -1.0


def _bsm(option_type: OptionType, spot: np.ndarray, strike: float, time: float, rate: float,
         dividend_yield: float, volatility: float) -> np.ndarray:  # fmt: skip
    root = volatility * math.sqrt(time)
    d1 = (np.log(spot / strike) + (rate - dividend_yield + 0.5 * volatility**2) * time) / root
    phi = _sign(option_type)
    return np.asarray(
        phi * spot * math.exp(-dividend_yield * time) * ndtr(phi * d1)
        - phi * strike * math.exp(-rate * time) * ndtr(phi * (d1 - root)),
        dtype=float,
    )


def _digital(contract: OptionContract, payoff: Digital, market: Market, t: float, q: float,
             spot: float) -> _Plan:  # fmt: skip
    d = market.rates.discount(t)
    phi = _sign(contract.option_type)

    def pay(x: np.ndarray, x0: float, sigma: float, u: np.ndarray | None) -> dict[str, np.ndarray]:
        terminal = np.exp(x[:, -1])
        itm = phi * (terminal - contract.strike) > 0
        # a cash digital's amount is checked when the contract is made
        paid = cast(float, payoff.amount) if payoff.kind is DigitalKind.CASH else terminal
        return {"price": d * np.where(itm, paid, 0.0), "control": d * terminal}

    return _Plan(np.array([t]), market.rates.discount, q, spot, pay, True, False, "terminal",
                 spot * math.exp(-q * t))  # fmt: skip


def _asian(contract: OptionContract, payoff: Asian, market: Market, t: float,
           q: float) -> _Plan:  # fmt: skip
    rates, kind, strike = market.rates, contract.option_type, contract.strike
    times = np.arange(1, payoff.fixings + 1) * t / payoff.fixings
    d = rates.discount(t)
    phi = _sign(kind)
    arithmetic = payoff.average is Average.ARITHMETIC

    def pay(x: np.ndarray, x0: float, sigma: float, u: np.ndarray | None) -> dict[str, np.ndarray]:
        average = np.exp(x).mean(axis=1)
        geometric = np.exp(x.mean(axis=1))
        paid = average if arithmetic else geometric
        out = {"price": d * np.maximum(phi * (paid - strike), 0.0), "average": average}
        out["terminal"] = d * np.exp(x[:, -1])
        out["control"] = (d * np.maximum(phi * (geometric - strike), 0.0) if arithmetic
                          else out["terminal"])  # fmt: skip
        return out

    if arithmetic:
        mean = geometric_asian_value(kind, spot=market.spot, strike=strike, times=times,
                                     expiry=t, discount=rates.discount, dividend_yield=q,
                                     volatility=market.volatility)  # fmt: skip
        return _Plan(times, rates.discount, q, market.spot, pay, False, False, "geometric", mean)
    return _Plan(times, rates.discount, q, market.spot, pay, False, False, "terminal",
                 market.spot * math.exp(-q * t))  # fmt: skip


def _barrier(contract: OptionContract, market: Market, t: float, q: float) -> _Plan:
    barrier = contract.barrier
    assert barrier is not None
    if isinstance(barrier, DoubleBarrier):
        return _double(contract, barrier, market, t, q)
    if barrier.window is not None:
        return _window(contract, barrier, barrier.window, market, t, q)
    down, out = barrier.kind.down, barrier.kind.knock_out
    if (down and market.spot <= barrier.level) or (not down and market.spot >= barrier.level):
        raise ValidationError(
            f"the spot {market.spot} is at or beyond the barrier {barrier.level}: knocked out or "
            "in already"
        )
    continuous = barrier.monitoring == "continuous"
    if continuous and out and barrier.rebate > 0:
        raise ValidationError(
            "a rebate paid at the hit of a barrier watched continuously needs the closed form; "
            "Monte Carlo pays it watched on dates"
        )
    z = market.rates.zero_rate(t)
    dates = 1 if barrier.monitoring == "continuous" else barrier.monitoring
    times = np.arange(1, dates + 1) * t / dates
    d = math.exp(-z * t)
    phi, strike, rebate = _sign(contract.option_type), contract.strike, barrier.rebate
    level = math.log(barrier.level)

    def pay(x: np.ndarray, x0: float, sigma: float, u: np.ndarray | None) -> dict[str, np.ndarray]:
        terminal = np.exp(x[:, -1])
        vanilla = d * np.maximum(phi * (terminal - strike), 0.0)
        if continuous:
            alive = bridge_survival(np.full(x.shape[0], x0), x[:, -1], level, sigma**2 * t,
                                    down=down)  # fmt: skip
            price = vanilla * alive if out else vanilla * (1 - alive) + rebate * d * alive
            return {"price": price, "control": d * terminal}
        touched = x <= level if down else x >= level
        hit = touched.any(axis=1)
        if out:
            first = np.argmax(touched, axis=1)
            paid = np.where(hit, rebate * np.exp(-z * times[first]), 0.0)
            price = np.where(hit, paid, vanilla)
        else:
            price = np.where(hit, vanilla, rebate * d)
        return {"price": price, "control": d * terminal}

    return _Plan(times, lambda s: math.exp(-z * s), q, market.spot, pay, not continuous, False,
                 "terminal", market.spot * math.exp(-q * t))  # fmt: skip


def _double(contract: OptionContract, barrier: DoubleBarrier, market: Market, t: float,
            q: float) -> _Plan:  # fmt: skip
    if not barrier.lower < market.spot < barrier.upper:
        raise ValidationError(
            f"the spot {market.spot} is not between the barriers {barrier.lower} and "
            f"{barrier.upper}: the option is knocked out or in already"
        )
    continuous = barrier.monitoring == "continuous"
    dates = 1 if barrier.monitoring == "continuous" else barrier.monitoring
    times = np.arange(1, dates + 1) * t / dates
    z = market.rates.zero_rate(t)
    d = math.exp(-z * t)
    phi, strike = _sign(contract.option_type), contract.strike
    low, high = math.log(barrier.lower), math.log(barrier.upper)

    def pay(x: np.ndarray, x0: float, sigma: float, u: np.ndarray | None) -> dict[str, np.ndarray]:
        terminal = np.exp(x[:, -1])
        vanilla = d * np.maximum(phi * (terminal - strike), 0.0)
        if continuous:
            alive = bridge_survival_between(np.full(x.shape[0], x0), x[:, -1], low, high,
                                            sigma**2 * t)  # fmt: skip
        else:
            alive = np.where(((x > low) & (x < high)).all(axis=1), 1.0, 0.0)
        return {"price": vanilla * (alive if barrier.knock_out else 1.0 - alive),
                "control": d * terminal}  # fmt: skip

    return _Plan(times, lambda s: math.exp(-z * s), q, market.spot, pay, not continuous, False,
                 "terminal", market.spot * math.exp(-q * t))  # fmt: skip


def _window(contract: OptionContract, barrier: Barrier, window: BarrierWindow, market: Market,
            t: float, q: float) -> _Plan:  # fmt: skip
    kind, watched = barrier.kind, window.watched
    t1 = market.time_to_window(window)
    live = market.spot > barrier.level if kind.down else market.spot < barrier.level
    if watched is Watched.UNTIL and not live:
        raise ValidationError(
            f"the spot {market.spot} is at or beyond the barrier {barrier.level}: knocked out or "
            "in already"
        )
    z = market.rates.zero_rate(t)
    d = math.exp(-z * t)
    phi, strike, level = _sign(contract.option_type), contract.strike, math.log(barrier.level)
    sides = (True, False) if watched is Watched.FROM_CROSSING_ONLY else (kind.down,)

    def pay(x: np.ndarray, x0: float, sigma: float, u: np.ndarray | None) -> dict[str, np.ndarray]:
        terminal = np.exp(x[:, 1])
        if watched is Watched.UNTIL:
            start, end, length = np.full(x.shape[0], x0), x[:, 0], t1
        else:
            start, end, length = x[:, 0], x[:, 1], t - t1
        alive = np.zeros(x.shape[0])
        for down in sides:  # a path lives on one side only
            alive = alive + bridge_survival(start, end, level, sigma**2 * length, down=down)
        vanilla = d * np.maximum(phi * (terminal - strike), 0.0)
        return {"price": vanilla * (alive if kind.knock_out else 1.0 - alive),
                "control": d * terminal}  # fmt: skip

    return _Plan(np.array([t1, t]), lambda s: math.exp(-z * s), q, market.spot, pay, False, False,
                 "terminal", market.spot * math.exp(-q * t))  # fmt: skip


def _lookback(contract: OptionContract, payoff: Lookback, market: Market, t: float,
              q: float) -> _Plan:  # fmt: skip
    fixed = payoff.strike is LookbackStrike.FIXED
    running = payoff.extreme if fixed else contract.strike
    assert running is not None
    call = contract.option_type is OptionType.CALL
    on_max = call == fixed
    if on_max and running < market.spot:
        raise ValidationError(
            f"the running maximum {running} must be at least the spot {market.spot}"
        )
    if not on_max and running > market.spot:
        raise ValidationError(
            f"the running minimum {running} must be at most the spot {market.spot}"
        )
    continuous = payoff.monitoring == "continuous"
    dates = 1 if payoff.monitoring == "continuous" else payoff.monitoring
    times = np.arange(1, dates + 1) * t / dates
    z = market.rates.zero_rate(t)
    d = math.exp(-z * t)
    strike = contract.strike
    pick = np.maximum if on_max else np.minimum

    def pay(x: np.ndarray, x0: float, sigma: float, u: np.ndarray | None) -> dict[str, np.ndarray]:
        terminal = np.exp(x[:, -1])
        if continuous:
            assert u is not None
            seen = bridge_extreme(np.full(x.shape[0], x0), x[:, -1], sigma**2 * t, u[:, 0],
                                  maximum=on_max)  # fmt: skip
        else:
            seen = np.exp(x.max(axis=1) if on_max else x.min(axis=1))
        extreme = pick(pick(seen, running), math.exp(x0))  # today's spot is seen too
        if fixed:
            paid = np.maximum(extreme - strike, 0.0) if call else np.maximum(strike - extreme, 0.0)
        else:
            paid = terminal - extreme if call else extreme - terminal
        return {"price": d * paid, "control": d * terminal}

    return _Plan(times, lambda s: math.exp(-z * s), q, market.spot, pay, False, continuous,
                 "terminal", market.spot * math.exp(-q * t))  # fmt: skip


def _compound(contract: OptionContract, payoff: Compound, market: Market, t: float,
              q: float) -> _Plan:  # fmt: skip
    t2 = market.time_to(payoff.underlying_expiry)
    z = market.rates.zero_rate(t2)
    d = math.exp(-z * t)
    phi, strike = _sign(contract.option_type), contract.strike

    def pay(x: np.ndarray, x0: float, sigma: float, u: np.ndarray | None) -> dict[str, np.ndarray]:
        first = np.exp(x[:, -1])
        underlying = _bsm(payoff.underlying_type, first, payoff.underlying_strike, t2 - t, z, q,
                          sigma)  # fmt: skip
        return {"price": d * np.maximum(phi * (underlying - strike), 0.0), "control": d * first}

    return _Plan(np.array([t]), lambda s: math.exp(-z * s), q, market.spot, pay, False, False,
                 "terminal", market.spot * math.exp(-q * t))  # fmt: skip


def _plan(contract: OptionContract, market: Market, t: float) -> _Plan:
    payoff = contract.payoff
    q = market.dividends.rate if isinstance(market.dividends, DividendYield) else 0.0
    if payoff is None and contract.barrier is None:
        raise ValidationError("a vanilla option is valued by monte_carlo_value")
    if isinstance(payoff, Digital):
        flows = market.cash_flows(contract.expiry)
        spot = market.spot - sum(a * market.rates.discount(ti) for ti, a in flows)
        if spot <= 0:
            raise ValidationError(
                f"the spot {market.spot} minus the dividends' present value must be above zero"
            )
        return _digital(contract, payoff, market, t, q, spot)
    if isinstance(market.dividends, CashDividends):
        raise ValidationError(
            "cash dividends: the escrowed model does not carry over to a path payoff; give a "
            "dividend yield"
        )
    if isinstance(payoff, Asian):
        return _asian(contract, payoff, market, t, q)
    if isinstance(payoff, Lookback):
        return _lookback(contract, payoff, market, t, q)
    if isinstance(payoff, Compound):
        return _compound(contract, payoff, market, t, q)
    return _barrier(contract, market, t, q)


def _checked_plan(contract: OptionContract, market: Market) -> tuple[_Plan, float, int]:
    """Return the contract's plan, its years to expiry and the normals a path draws."""
    if contract.style is ExerciseStyle.AMERICAN:
        raise ValidationError("American exercise needs a tree or a grid, not Monte Carlo")
    t = market.time_to(contract.expiry)
    if t <= 0:
        raise ValidationError(
            f"the expiry {contract.expiry} must be after the valuation date {market.valuation_date}"
        )
    plan = _plan(contract, market, t)
    steps = plan.times.size
    return plan, t, 2 * steps if plan.uniforms else steps


def path_dimensions(contract: OptionContract, market: Market) -> int:
    """Return the normals one path of ``contract`` draws, refusing what Monte Carlo cannot value.

    A path draws one normal per date (one for continuous monitoring, the bridge being exact
    on one interval) and, for a lookback watched continuously, one more per interval.
    """
    return _checked_plan(contract, market)[2]


# The dated value ----------------------------------------------------------------------------


def _per_path(plan: _Plan, w: np.ndarray, u: np.ndarray | None,
              sigma: float) -> dict[str, np.ndarray]:  # fmt: skip
    factors = np.array([plan.discount(float(s)) for s in plan.times])
    drift = -np.log(factors) - plan.dividend_yield * plan.times

    def at(spot: float, vol: float) -> dict[str, np.ndarray]:
        x0 = math.log(spot)
        x = x0 + drift - 0.5 * vol**2 * plan.times + vol * w
        return plan.payoff(x, x0, vol, u)

    base = at(plan.spot, sigma)
    out = dict(base)
    if plan.jumps:
        steps = np.diff(plan.times, prepend=0.0)
        z = np.diff(w, axis=1, prepend=0.0) / np.sqrt(steps)
        out["delta"] = base["price"] * w[:, 0] / (sigma * plan.times[0] * plan.spot)
        score = ((z * z - 1.0) / sigma - z * np.sqrt(steps)).sum(axis=1)
        out["vega"] = base["price"] * score
        return out
    h, v = plan.spot * _SPOT_BUMP, _VOLATILITY_BUMP
    out["delta"] = (at(plan.spot + h, sigma)["price"] - at(plan.spot - h, sigma)["price"]) / (2 * h)
    out["vega"] = (at(plan.spot, sigma + v)["price"] - at(plan.spot, sigma - v)["price"]) / (2 * v)
    return out


def exotic_monte_carlo_value(
    contract: OptionContract,
    market: Market,
    *,
    paths: int,
    generator: Generator,
    antithetic: bool,
    control_variate: bool,
    replications: int | None,
    seed: int | np.random.SeedSequence,
    terminal_control: bool = False,
) -> ExoticMonteCarloValue:
    """Return a dated exotic contract's Monte Carlo value, delta and vega (see the module).

    Parameters
    ----------
    contract, market
        A European contract with an exotic ``payoff`` or a barrier, and its market.
    paths, generator, antithetic, replications, seed
        As in :func:`qrlab.derivatives.monte_carlo_value`; the limit on the numbers drawn
        counts every date of the path (and a lookback's uniforms).
    control_variate
        Apply the payoff's control (see :class:`ExoticMonteCarloValue`) to the price and to
        both Greeks, each with its own coefficient.
    terminal_control
        Take the discounted terminal price as the control even where the payoff has its own
        (the arithmetic Asian's geometric average): the comparison of 17.4c's
        ``variance_reduction`` table. Off, each payoff takes its own.
    """
    plan, t, dimensions = _checked_plan(contract, market)
    if terminal_control and plan.control != "terminal":
        q = market.dividends.rate if isinstance(market.dividends, DividendYield) else 0.0
        plan = replace(plan, control="terminal", control_mean=plan.spot * math.exp(-q * t),
                       control_key="terminal")  # fmt: skip
    steps = plan.times.size
    count = check_settings(paths, generator, antithetic, replications, dimensions)
    sigma = market.volatility
    drawn = paths // 2 if antithetic else paths
    keys = ("price", "delta", "vega")
    extra = ("control", "average") if isinstance(contract.payoff, Asian) else ("control",)
    raw: dict[str, list[np.ndarray]] = {key: [] for key in (*keys, *extra)}
    means: dict[str, list[float]] = {key: [] for key in (*keys, *extra)}
    errors: dict[str, list[float]] = {key: [] for key in (*keys, *extra)}
    correlations: list[float] = []
    for rng in _streams(seed, count):
        normals = (pseudo_normals(rng, drawn, dimensions) if generator == "pseudo"
                   else sobol_normals(rng, drawn, dimensions))  # fmt: skip
        if antithetic:
            normals = np.concatenate([normals, -normals])
        w = brownian_paths(plan.times, normals[:, :steps], bridge=generator == "sobol")
        u = np.asarray(ndtr(normals[:, steps:]), dtype=float) if plan.uniforms else None
        per_path = _per_path(plan, w, u, sigma)
        per_path["control"] = per_path[plan.control_key]
        control = per_path["control"] if control_variate else None
        for key in keys:
            mean, error, correlation = sample_estimate(
                per_path[key], antithetic=antithetic, control=control,
                control_mean=plan.control_mean if control_variate else None,
            )  # fmt: skip
            raw[key].append(per_path[key])
            means[key].append(mean)
            errors[key].append(error)
            if key == "price" and correlation is not None:
                correlations.append(correlation)
        for key in extra:
            mean, error, _ = sample_estimate(per_path[key], antithetic=antithetic)
            raw[key].append(per_path[key])
            means[key].append(mean)
            errors[key].append(error)

    def estimate(key: str, estimator: str) -> Estimate:
        if generator == "pseudo":
            value, error, dof = means[key][0], errors[key][0], None
        else:
            spread = np.asarray(means[key])
            value = float(spread.mean())
            error = float(spread.std(ddof=1) / math.sqrt(count))
            dof = count - 1
        plain = float(np.var(np.concatenate(raw[key]), ddof=1))
        ratio = math.nan if error == 0 else plain / (paths * count * error**2)
        return Estimate(value, error, estimator, dof, ratio)

    greek = "likelihood_ratio" if plan.jumps else "bump"
    return ExoticMonteCarloValue(
        price=estimate("price", "mean"),
        delta=estimate("delta", greek),
        vega=estimate("vega", greek),
        time=t,
        paths=paths,
        generator=generator,
        antithetic=antithetic,
        control_variate=control_variate,
        replications=replications,
        days_per_year=market.day_count.days_per_year,
        control=plan.control,
        control_mean=plan.control_mean,
        control_correlation=float(np.mean(correlations)) if correlations else None,
        diagnostics={key: estimate(key, "mean") for key in extra},
    )
