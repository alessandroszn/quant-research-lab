r"""Binomial and trinomial trees, European and American (design note 17.2, step 17.2a).

Backward induction on a recombining tree. Three trees:

- :func:`binomial_lattice`, a general binomial tree with stated up and down factors (Hull's
  two-step example uses u = 1.2, d = 0.8), with :math:`p = (e^{(r-q)\Delta t} - d)/(u - d)`;
- :func:`crr_value`, Cox-Ross-Rubinstein: :math:`u = e^{\sigma\sqrt{\Delta t}}`, d = 1/u;
- :func:`trinomial_value`, Hull's trinomial tree: :math:`u = e^{\sigma\sqrt{3\Delta t}}`,
  :math:`p_m = 2/3`, :math:`p_{u,d} = 1/6 \pm \sqrt{\Delta t / (12\sigma^2)}\,(r - q - \sigma^2/2)`.

American exercise takes, at every node, the larger of continuing and exercising. The Greeks
come from the tree (Hull, chapter 21): delta from the first step's nodes, gamma from the
second step's (the first step's for the trinomial tree), theta from the node with the same
index two steps on (one step for the trinomial tree), per year. Cash dividends follow Hull's
known-dividend method, the escrowed model of 17.1: the tree is built on the spot minus the
dividends' present value, and every node adds back the present value of the dividends still
to come, so exercise sees the full price. A dividend paid at a node's time has gone ex there.
The rate is one constant rate.

:func:`tree_value` values a dated contract in a market, with vega and rho by central bumps of
the volatility and of the rates, at the same steps.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from qrlab.core.errors import ValidationError
from qrlab.derivatives.contracts import (
    ExerciseStyle,
    OptionContract,
    OptionType,
    require_vanilla,
)
from qrlab.derivatives.market import DividendYield, Market, finite

__all__ = [
    "MIN_STEPS",
    "NumericalValue",
    "TreeValue",
    "binomial_lattice",
    "crr_value",
    "tree_value",
    "trinomial_value",
]

MIN_STEPS = 2
"""A tree needs two steps for its gamma and theta."""
_BUMP = 1e-4  # the volatility's and the rates' central bump for vega and rho

Cash = Sequence[tuple[float, float]]
"""Cash dividends as (time in years, amount)."""


@dataclass(frozen=True)
class TreeValue:
    """A tree's value and its Greeks from the tree (theta per year).

    ``boundary`` is, for American exercise, the early-exercise boundary as (time in years, the
    critical spot) at every step where some node exercises: the highest exercised spot for a
    put, the lowest for a call. It is empty when no node exercises.
    """

    price: float
    delta: float
    gamma: float
    theta: float
    steps: int
    boundary: tuple[tuple[float, float], ...] = ()


@dataclass(frozen=True)
class NumericalValue:
    """A dated contract's value by a numerical method, with its Greeks and their sources.

    Delta, gamma and theta come from the method itself; vega and rho from central bumps at the
    same steps. Theta is per year; ``days_per_year`` gives it per day.
    """

    price: float
    delta: float
    gamma: float
    theta: float
    vega: float
    rho: float
    time: float
    method: str
    steps: int
    days_per_year: int
    boundary: tuple[tuple[float, float], ...] = ()
    time_steps: int | None = None  # a grid's time steps (``steps`` is then its spot steps)

    @property
    def vega_per_point(self) -> float:
        """Return the vega per 1 point (0.01) of volatility."""
        return self.vega / 100.0

    @property
    def theta_per_day(self) -> float:
        """Return the theta per calendar day of the day count."""
        return self.theta / self.days_per_year


def _checked(spot: float, strike: float, time: float, rate: float, q: float, steps: int) -> None:
    for name, value in (("spot", spot), ("strike", strike), ("time", time)):
        if not (math.isfinite(value) and value > 0):
            raise ValidationError(f"{name} must be above zero, got {value}")
    finite(rate, "rate")
    finite(q, "dividend_yield")
    if steps < MIN_STEPS:
        raise ValidationError(f"a tree needs at least {MIN_STEPS} steps, got {steps}")


def _remaining(cash: Cash, rate: float, t: float) -> float:
    """Return the present value at ``t`` of the dividends paid after ``t``."""
    return sum(a * math.exp(-rate * (td - t)) for td, a in cash if td > t + 1e-12)


def _payoff(option_type: OptionType, spots: np.ndarray, strike: float) -> np.ndarray:
    if option_type is OptionType.CALL:
        return np.maximum(spots - strike, 0.0)
    return np.maximum(strike - spots, 0.0)


def _induct(
    option_type: OptionType,
    exercise: ExerciseStyle,
    *,
    spot: float,
    strike: float,
    time: float,
    rate: float,
    steps: int,
    factors: tuple[float, ...],
    probabilities: tuple[float, ...],
    cash: Cash,
) -> tuple[list[np.ndarray], list[np.ndarray], tuple[tuple[float, float], ...]]:
    """Run the backward induction; return the values and spots of the first three levels.

    ``factors`` are the moves of one step from the highest branch down (u, d or u, 1, d) and
    ``probabilities`` theirs. A node's spot at level i, index j (j counted from the top) is
    S* times the product of its moves, plus the dividends still to come.
    """
    dt = time / steps
    discount = math.exp(-rate * dt)
    branches = len(factors)
    escrowed = spot - _remaining(cash, rate, 0.0)
    if escrowed <= 0:
        raise ValidationError("the spot minus the dividends' present value must be above zero")
    logs = [math.log(f) for f in factors]

    def spots(level: int) -> np.ndarray:
        width = (branches - 1) * level + 1
        # index j from the top: j moves of the step below the top branch, binomial or trinomial
        if branches == 2:
            ups = np.arange(level, -1, -1)
            log_moves = ups * logs[0] + (level - ups) * logs[1]
        else:
            k = np.arange(width)
            log_moves = (level - k) * logs[0]  # u = 1/d: level moves up, then down
        return escrowed * np.exp(log_moves) + _remaining(cash, rate, level * dt)

    values = _payoff(option_type, spots(steps), strike)
    american = exercise is ExerciseStyle.AMERICAN
    kept: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    if steps <= 2:  # the payoff's level is one the Greeks read
        kept[steps] = (values.copy(), spots(steps))
    boundary: list[tuple[float, float]] = []
    for level in range(steps - 1, -1, -1):
        width = (branches - 1) * level + 1
        cont = discount * np.asarray(
            sum(probabilities[b] * values[b : b + width] for b in range(branches)), dtype=float
        )
        here = spots(level)
        if american:
            intrinsic = _payoff(option_type, here, strike)
            exercised = (intrinsic > cont) & (intrinsic > 0)
            values = np.where(exercised, intrinsic, cont)
            if exercised.any():
                chosen = here[exercised]
                critical = chosen.max() if option_type is OptionType.PUT else chosen.min()
                boundary.append((level * dt, float(critical)))
        else:
            values = cont
        if level <= 2:
            kept[level] = (values.copy(), here)
    return ([kept[i][0] for i in range(3)], [kept[i][1] for i in range(3)],
            tuple(sorted(boundary)))  # fmt: skip


def _greeks(
    values: list[np.ndarray], spots: list[np.ndarray], dt: float, *, trinomial: bool
) -> tuple[float, float, float]:
    """Delta, gamma and theta from the tree's first levels (Hull, chapter 21)."""
    if trinomial:
        f, s = values[1], spots[1]  # up, middle, down
        delta = (f[0] - f[2]) / (s[0] - s[2])
        gamma = ((f[0] - f[1]) / (s[0] - s[1]) - (f[1] - f[2]) / (s[1] - s[2])) / (
            0.5 * (s[0] - s[2])
        )
        theta = (f[1] - values[0][0]) / dt
        return float(delta), float(gamma), float(theta)
    f1, s1 = values[1], spots[1]  # up, down
    f2, s2 = values[2], spots[2]  # up-up, up-down, down-down
    delta = (f1[0] - f1[1]) / (s1[0] - s1[1])
    gamma = ((f2[0] - f2[1]) / (s2[0] - s2[1]) - (f2[1] - f2[2]) / (s2[1] - s2[2])) / (
        0.5 * (s2[0] - s2[2])
    )
    theta = (f2[1] - values[0][0]) / (2.0 * dt)
    return float(delta), float(gamma), float(theta)


def binomial_lattice(
    option_type: OptionType,
    exercise: ExerciseStyle,
    *,
    spot: float,
    strike: float,
    time: float,
    rate: float,
    dividend_yield: float,
    up: float,
    down: float,
    steps: int,
    cash: Cash = (),
) -> TreeValue:
    """Return a binomial tree's value with stated up and down factors.

    Parameters
    ----------
    option_type, exercise
        Call or put; European or American.
    spot, strike, time
        Above zero; time in years.
    rate, dividend_yield
        Continuously compounded, a year.
    up, down
        One step's factors, ``up > down > 0``; the risk-neutral probability must be in (0, 1).
    steps
        At least :data:`MIN_STEPS`.
    cash
        Cash dividends as (time, amount), the escrowed model.
    """
    _checked(spot, strike, time, rate, dividend_yield, steps)
    if not (math.isfinite(up) and math.isfinite(down) and up > down > 0):
        raise ValidationError(f"up must be above down, both above zero: got {up} and {down}")
    dt = time / steps
    p = (math.exp((rate - dividend_yield) * dt) - down) / (up - down)
    if not 0.0 < p < 1.0:
        raise ValidationError(f"the up probability is {p:.4f}, outside (0, 1): the tree has "
                              "an arbitrage")  # fmt: skip
    values, spots, boundary = _induct(
        option_type, exercise, spot=spot, strike=strike, time=time, rate=rate, steps=steps,
        factors=(up, down), probabilities=(p, 1.0 - p), cash=cash,
    )  # fmt: skip
    delta, gamma, theta = _greeks(values, spots, dt, trinomial=False)
    return TreeValue(float(values[0][0]), delta, gamma, theta, steps, boundary)


def crr_value(
    option_type: OptionType,
    exercise: ExerciseStyle,
    *,
    spot: float,
    strike: float,
    time: float,
    rate: float,
    dividend_yield: float,
    volatility: float,
    steps: int,
    cash: Cash = (),
) -> TreeValue:
    """Return the Cox-Ross-Rubinstein tree's value (see :func:`binomial_lattice`)."""
    sigma = finite(volatility, "volatility")
    if sigma <= 0:
        raise ValidationError(f"volatility must be above zero, got {volatility}")
    _checked(spot, strike, time, rate, dividend_yield, steps)
    dt = time / steps
    up = math.exp(sigma * math.sqrt(dt))
    p = (math.exp((rate - dividend_yield) * dt) - 1.0 / up) / (up - 1.0 / up)
    if not 0.0 < p < 1.0:
        needed = math.ceil(time * (rate - dividend_yield) ** 2 / sigma**2)
        raise ValidationError(
            f"the up probability is {p:.4f}, outside (0, 1): with these inputs CRR needs more "
            f"than {needed} steps"
        )
    return binomial_lattice(option_type, exercise, spot=spot, strike=strike, time=time,
                            rate=rate, dividend_yield=dividend_yield, up=up, down=1.0 / up,
                            steps=steps, cash=cash)  # fmt: skip


def trinomial_value(
    option_type: OptionType,
    exercise: ExerciseStyle,
    *,
    spot: float,
    strike: float,
    time: float,
    rate: float,
    dividend_yield: float,
    volatility: float,
    steps: int,
    cash: Cash = (),
) -> TreeValue:
    """Return Hull's trinomial tree's value (see the module note)."""
    sigma = finite(volatility, "volatility")
    if sigma <= 0:
        raise ValidationError(f"volatility must be above zero, got {volatility}")
    _checked(spot, strike, time, rate, dividend_yield, steps)
    dt = time / steps
    up = math.exp(sigma * math.sqrt(3.0 * dt))
    tilt = math.sqrt(dt / (12.0 * sigma**2)) * (rate - dividend_yield - 0.5 * sigma**2)
    p_up, p_mid, p_down = 1.0 / 6.0 + tilt, 2.0 / 3.0, 1.0 / 6.0 - tilt
    if not (0.0 < p_up < 1.0 and 0.0 < p_down < 1.0):
        needed = math.ceil(time * 3.0 * (rate - dividend_yield - 0.5 * sigma**2) ** 2 / sigma**2)
        raise ValidationError(
            f"the trinomial probabilities leave (0, 1): with these inputs the tree needs more "
            f"than {needed} steps"
        )
    values, spots, boundary = _induct(
        option_type, exercise, spot=spot, strike=strike, time=time, rate=rate, steps=steps,
        factors=(up, 1.0, 1.0 / up), probabilities=(p_up, p_mid, p_down), cash=cash,
    )  # fmt: skip
    delta, gamma, theta = _greeks(values, spots, dt, trinomial=True)
    return TreeValue(float(values[0][0]), delta, gamma, theta, steps, boundary)


Method = Literal["binomial", "trinomial"]
_METHODS = {"binomial": crr_value, "trinomial": trinomial_value}


def tree_value(contract: OptionContract, market: Market, *, method: Method,
               steps: int) -> NumericalValue:  # fmt: skip
    """Return a dated contract's value on a CRR (``binomial``) or trinomial tree.

    The rate is the curve's zero rate at expiry, held constant in the tree, and cash
    dividends are discounted at it; vega and rho are central bumps at the same steps.
    """
    if method not in _METHODS:
        raise ValidationError(f'method must be "binomial" or "trinomial", got {method!r}')
    require_vanilla(contract, "a tree")
    if contract.barrier is not None:
        raise ValidationError(
            "a barrier on a tree is biased by nodes off the barrier: use Crank-Nicolson"
        )
    engine = _METHODS[method]
    t = market.time_to(contract.expiry)
    if t <= 0:
        raise ValidationError(
            f"the expiry {contract.expiry} must be after the valuation date {market.valuation_date}"
        )
    cash = tuple(market.cash_flows(contract.expiry))
    q = market.dividends.rate if isinstance(market.dividends, DividendYield) else 0.0

    def value(sigma: float, shift: float) -> TreeValue:
        return engine(contract.option_type, contract.style, spot=market.spot,
                      strike=contract.strike, time=t, rate=market.rates.zero_rate(t) + shift,
                      dividend_yield=q, volatility=sigma, steps=steps, cash=cash)  # fmt: skip

    base = value(market.volatility, 0.0)
    vega = (value(market.volatility + _BUMP, 0.0).price
            - value(market.volatility - _BUMP, 0.0).price) / (2 * _BUMP)  # fmt: skip
    rho = (value(market.volatility, _BUMP).price
           - value(market.volatility, -_BUMP).price) / (2 * _BUMP)  # fmt: skip
    return NumericalValue(base.price, base.delta, base.gamma, base.theta, vega, rho, t, method,
                          steps, market.day_count.days_per_year, base.boundary)  # fmt: skip
