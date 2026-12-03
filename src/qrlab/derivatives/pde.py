r"""Crank-Nicolson on the Black-Scholes equation (design note 17.2, step 17.2b).

In log-spot :math:`x = \ln S` and time to expiry :math:`\tau`, the value solves

.. math::

    V_\tau = \tfrac{1}{2}\sigma^2 V_{xx} + (r - q - \tfrac{1}{2}\sigma^2) V_x - r V,

on a uniform grid of ``spot_steps`` intervals in x and ``time_steps`` in :math:`\tau`:

- **the grid** spans ``width`` standard deviations (:math:`\sigma\sqrt{T}`) either side of the
  spot, and the spot is a grid node, so no interpolation is needed. A barrier is the grid's
  edge exactly, with the spot still on a node;
- **the scheme** is Crank-Nicolson, started by two implicit half steps (Rannacher) so the
  payoff's kink does not make it oscillate;
- **the edges** are Dirichlet: the barrier's zero (no rebate), or far from the spot the
  European asymptotes (and the exercise value for American options);
- **American exercise** solves, at every step, the linear complementarity problem
  :math:`\min(A V - b, V - g) = 0` exactly by policy iteration (Howard), each iteration one
  banded solve; it stops when the exercised nodes no longer change, and refuses to go on
  past :data:`MAX_POLICY_ITERATIONS`;
- **knock-in options** are the vanilla option minus the knock-out (in-out parity), each on
  its own grid with the same steps; for European options only;
- **cash dividends** follow the escrowed model of 17.1: the grid is on the spot minus their
  present value, and exercise sees the full price;
- **digital options** (17.4b), European: the payoff jumps at the strike, so the node whose
  cell holds the strike takes the payoff's average over its cell (Pooley, Vetzal and Forsyth
  2003), and with the Rannacher start the error falls at second order.

Delta and gamma come from the grid around the spot (:math:`V_S = V_x/S`,
:math:`V_{SS} = (V_{xx} - V_x)/S^2`), theta from the last time step, per year.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast

import numpy as np
from scipy.linalg import solve_banded

from qrlab.core.errors import ValidationError
from qrlab.derivatives.contracts import (
    BarrierKind,
    Digital,
    DigitalKind,
    ExerciseStyle,
    OptionContract,
    OptionType,
    require_vanilla,
)
from qrlab.derivatives.lattice import NumericalValue
from qrlab.derivatives.market import DividendYield, Market, finite

__all__ = [
    "MAX_POLICY_ITERATIONS",
    "MIN_SPOT_STEPS",
    "MIN_TIME_STEPS",
    "GridValue",
    "crank_nicolson",
    "pde_value",
]

MIN_SPOT_STEPS = 4
MIN_TIME_STEPS = 2
MAX_POLICY_ITERATIONS = 100
"""Policy iteration ends in a few steps; past this many it is refused, not returned."""
_BUMP = 1e-4

Cash = Sequence[tuple[float, float]]


@dataclass(frozen=True)
class GridValue:
    """A grid's value and its Greeks from the grid (theta per year).

    ``boundary`` is, for American exercise, (time in years, the critical spot) at every time
    step where some node exercises: the highest exercised spot for a put, the lowest for a
    call. It is empty when no node exercises.
    """

    price: float
    delta: float
    gamma: float
    theta: float
    spot_steps: int
    time_steps: int
    boundary: tuple[tuple[float, float], ...] = ()


def _remaining(cash: Cash, rate: float, t: float) -> float:
    return sum(a * math.exp(-rate * (td - t)) for td, a in cash if td > t + 1e-12)


def _payoff(option_type: OptionType, spots: np.ndarray, strike: float) -> np.ndarray:
    if option_type is OptionType.CALL:
        return np.maximum(spots - strike, 0.0)
    return np.maximum(strike - spots, 0.0)


def _digital_payoff(option_type: OptionType, digital: Digital, x: np.ndarray, dx: float,
                    strike: float) -> np.ndarray:  # fmt: skip
    """Return a digital's payoff at the nodes, the cell that holds the strike averaged."""
    k = math.log(strike)
    call = option_type is OptionType.CALL
    # a cash digital's amount is checked when the contract is made
    paid = cast(float, digital.amount) if digital.kind is DigitalKind.CASH else np.exp(x)
    values = np.asarray(np.where((x > k) if call else (x < k), paid, 0.0), dtype=np.float64)
    lo, hi = x - dx / 2, x + dx / 2
    cell = int(np.argmax((lo <= k) & (k < hi))) if np.any((lo <= k) & (k < hi)) else -1
    if cell >= 0:
        a, b = (k, hi[cell]) if call else (lo[cell], k)
        if digital.kind is DigitalKind.CASH:
            assert digital.amount is not None
            values[cell] = digital.amount * (b - a) / dx
        else:
            values[cell] = (math.exp(b) - math.exp(a)) / dx
    return values


def crank_nicolson(
    option_type: OptionType,
    exercise: ExerciseStyle,
    *,
    spot: float,
    strike: float,
    time: float,
    rate: float,
    dividend_yield: float,
    volatility: float,
    spot_steps: int,
    time_steps: int,
    barrier: tuple[BarrierKind, float] | None = None,
    cash: Cash = (),
    width: float = 5.0,
    digital: Digital | None = None,
) -> GridValue:
    """Return an option's value on a Crank-Nicolson grid (see the module note).

    Parameters
    ----------
    option_type, exercise
        Call or put; European or American.
    spot, strike, time, volatility
        Above zero; time in years.
    rate, dividend_yield
        Continuously compounded, a year; held constant.
    spot_steps, time_steps
        The grid's intervals in log-spot (at least :data:`MIN_SPOT_STEPS`) and in time (at
        least :data:`MIN_TIME_STEPS`).
    barrier
        Optional ``(kind, level)``, monitored continuously, no rebate; not with cash dividends.
    cash
        Cash dividends as (time, amount), the escrowed model.
    width
        The grid's half-width in standard deviations, when no barrier bounds it.
    digital
        Optional (17.4b): a digital payoff in place of the vanilla one; European, no barrier.
    """
    for name, value in (("spot", spot), ("strike", strike), ("time", time),
                        ("volatility", volatility), ("width", width)):  # fmt: skip
        if not (math.isfinite(value) and value > 0):
            raise ValidationError(f"{name} must be above zero, got {value}")
    r, q = finite(rate, "rate"), finite(dividend_yield, "dividend_yield")
    if spot_steps < MIN_SPOT_STEPS:
        raise ValidationError(f"a grid needs at least {MIN_SPOT_STEPS} spot steps")
    if time_steps < MIN_TIME_STEPS:
        raise ValidationError(f"a grid needs at least {MIN_TIME_STEPS} time steps")
    if digital is not None:
        if exercise is ExerciseStyle.AMERICAN:
            raise ValidationError("a digital option on the grid is European: American is out")
        if barrier is not None:
            raise ValidationError("a barrier on a digital option is out of scope (17.4)")
    if barrier is not None:
        kind, level = barrier
        if not (math.isfinite(level) and level > 0):
            raise ValidationError(f"the barrier level must be above zero, got {level}")
        if cash:
            raise ValidationError(
                "a barrier with cash dividends is not valued: the escrowed spot would move the "
                "barrier"
            )
        if (kind.down and spot <= level) or (not kind.down and spot >= level):
            raise ValidationError(
                f"the spot {spot} is at or beyond its barrier {level}: the option is knocked "
                "out or in already"
            )
        if not kind.knock_out:
            if exercise is ExerciseStyle.AMERICAN:
                raise ValidationError(
                    "a knock-in is the vanilla minus the knock-out: in-out parity holds for "
                    "European options only"
                )
            out = BarrierKind.DOWN_AND_OUT if kind.down else BarrierKind.UP_AND_OUT
            common = {"spot": spot, "strike": strike, "time": time, "rate": r,
                      "dividend_yield": q, "volatility": volatility, "width": width,
                      "spot_steps": spot_steps, "time_steps": time_steps}  # fmt: skip
            vanilla = crank_nicolson(option_type, exercise, **common)  # type: ignore[arg-type]
            knocked = crank_nicolson(option_type, exercise, barrier=(out, level),
                                     **common)  # type: ignore[arg-type]  # fmt: skip
            return GridValue(vanilla.price - knocked.price, vanilla.delta - knocked.delta,
                             vanilla.gamma - knocked.gamma, vanilla.theta - knocked.theta,
                             spot_steps, time_steps)  # fmt: skip
    escrowed = spot - _remaining(cash, r, 0.0)
    if escrowed <= 0:
        raise ValidationError("the spot minus the dividends' present value must be above zero")
    return _solve(option_type, exercise, escrowed, strike, time, r, q, volatility, spot_steps,
                  time_steps, barrier, cash, width, digital)  # fmt: skip


def _grid(x0: float, half: float, steps: int,
          barrier: tuple[BarrierKind, float] | None) -> tuple[np.ndarray, int]:  # fmt: skip
    """Return the log-spot nodes and the spot's index; a barrier is an edge."""
    if barrier is None:
        j = steps // 2
        dx = half / j
        low = x0 - j * dx
        return low + dx * np.arange(steps + 1), j
    kind, level = barrier
    edge = math.log(level)
    distance = abs(x0 - edge)
    nominal = (distance + half) / steps
    j = min(max(round(distance / nominal), 1), steps - 1)
    dx = distance / j
    if kind.down:
        return edge + dx * np.arange(steps + 1), j
    return edge - dx * np.arange(steps, -1, -1), steps - j


def _solve(option_type: OptionType, exercise: ExerciseStyle, escrowed: float, strike: float,
           time: float, r: float, q: float, sigma: float, spot_steps: int, time_steps: int,
           barrier: tuple[BarrierKind, float] | None, cash: Cash, width: float,
           digital: Digital | None = None) -> GridValue:  # fmt: skip
    x, i0 = _grid(math.log(escrowed), width * sigma * math.sqrt(time), spot_steps, barrier)
    dx = float(x[1] - x[0])
    s = np.exp(x)
    a, b = 0.5 * sigma**2, r - q - 0.5 * sigma**2
    alpha, beta, gamma = a / dx**2 - b / (2 * dx), -2 * a / dx**2 - r, a / dx**2 + b / (2 * dx)
    if alpha <= 0 or gamma <= 0:
        raise ValidationError(
            "the drift dominates the grid's diffusion, so the scheme is not monotone: use more "
            "spot steps"
        )
    american = exercise is ExerciseStyle.AMERICAN
    low_out = barrier is not None and barrier[0].down
    high_out = barrier is not None and not barrier[0].down
    call = option_type is OptionType.CALL
    values = (_payoff(option_type, s, strike) if digital is None
              else _digital_payoff(option_type, digital, x, dx, strike))  # fmt: skip
    if low_out:
        values[0] = 0.0
    if high_out:
        values[-1] = 0.0
    dtau = time / time_steps
    inner = spot_steps - 1
    boundary: list[tuple[float, float]] = []
    previous = values.copy()

    def edges(tau: float) -> tuple[float, float]:
        t = time - tau
        extra = _remaining(cash, r, t)
        lo, hi = float(s[0]), float(s[-1])
        if digital is not None:  # an edge in the money pays the cash or the asset, discounted

            def edge(spot: float) -> float:
                if (spot > strike) != call:
                    return 0.0
                if digital.amount is not None:
                    return digital.amount * math.exp(-r * tau)
                return spot * math.exp(-q * tau)

            return edge(lo), edge(hi)
        if call:
            low = 0.0
            high = hi * math.exp(-q * tau) - strike * math.exp(-r * tau)
            if american:
                high = max(high, hi + extra - strike)
        else:
            high = 0.0
            low = strike * math.exp(-r * tau) - lo * math.exp(-q * tau)
            if american:
                low = max(low, strike - lo - extra)
        return (0.0 if low_out else low), (0.0 if high_out else high)

    def step(old: np.ndarray, tau_old: float, h: float, theta: float) -> np.ndarray:
        tau_new = tau_old + h
        low_new, high_new = edges(tau_new)
        explicit = (1 - theta) * h
        rhs = old[1:-1] + explicit * (alpha * old[:-2] + beta * old[1:-1] + gamma * old[2:])
        rhs[0] += theta * h * alpha * low_new
        rhs[-1] += theta * h * gamma * high_new
        band = np.zeros((3, inner))
        band[0, 1:] = -theta * h * gamma
        band[1, :] = 1 - theta * h * beta
        band[2, :-1] = -theta * h * alpha
        if american:
            extra = _remaining(cash, r, time - tau_new)
            obstacle = _payoff(option_type, s[1:-1] + extra, strike)
            inside = _policy_iteration(band, rhs, obstacle)
            exercised = (inside <= obstacle + 1e-14) & (obstacle > 0)
            if exercised.any():
                spots = s[1:-1][exercised] + extra
                critical = np.max(spots) if not call else np.min(spots)
                when = max(round(time - tau_new, 12), 0.0)  # no -1e-15 from the sum
                boundary.append((when, float(critical)))
        else:
            inside = np.asarray(solve_banded((1, 1), band, rhs), dtype=float)
        return np.concatenate([[low_new], inside, [high_new]])

    tau = 0.0
    for _ in range(2):  # Rannacher: the first step as two implicit half steps
        values = step(values, tau, dtau / 2, 1.0)
        tau += dtau / 2
    for _ in range(time_steps - 1):
        previous = values
        values = step(values, tau, dtau, 0.5)
        tau += dtau
    v_x = (values[i0 + 1] - values[i0 - 1]) / (2 * dx)
    v_xx = (values[i0 + 1] - 2 * values[i0] + values[i0 - 1]) / dx**2
    s0 = float(s[i0])
    theta_value = -(values[i0] - previous[i0]) / dtau
    return GridValue(float(values[i0]), float(v_x / s0), float((v_xx - v_x) / s0**2),
                     float(theta_value), spot_steps, time_steps,
                     tuple(sorted(boundary)))  # fmt: skip


def _policy_iteration(band: np.ndarray, rhs: np.ndarray, obstacle: np.ndarray) -> np.ndarray:
    """Solve min(A u - b, u - g) = 0 exactly; A is the banded matrix of one time step."""

    def apply(u: np.ndarray) -> np.ndarray:
        out = np.asarray(band[1] * u, dtype=float)
        out[:-1] += band[0, 1:] * u[1:]
        out[1:] += band[2, :-1] * u[:-1]
        return out

    u = np.asarray(solve_banded((1, 1), band, rhs), dtype=float)
    active = u < obstacle
    for _ in range(MAX_POLICY_ITERATIONS):
        modified = band.copy()
        modified[1, active] = 1.0
        modified[0, 1:][active[:-1]] = 0.0  # A[i, i + 1] for an exercised row i
        modified[2, :-1][active[1:]] = 0.0  # A[i, i - 1] for an exercised row i
        target = np.where(active, obstacle, rhs)
        u = np.asarray(solve_banded((1, 1), modified, target), dtype=float)
        chosen = (u - obstacle) < (apply(u) - rhs)
        if np.array_equal(chosen, active):
            return np.asarray(np.maximum(u, obstacle), dtype=float)
        active = chosen
    raise ValidationError(
        f"American exercise did not settle within {MAX_POLICY_ITERATIONS} policy iterations"
    )


def pde_value(contract: OptionContract, market: Market, *, spot_steps: int,
              time_steps: int) -> NumericalValue:  # fmt: skip
    """Return a dated contract's value on a Crank-Nicolson grid.

    The rate is the curve's zero rate at expiry, held constant, and cash dividends are
    discounted at it; vega and rho are central bumps on the same grid. For a digital option
    the vega bump keeps the grid's nodes where they are (its width scaled by the volatility's
    ratio): moving them would move the strike within its cell, and the bump would measure
    that.
    """
    digital = contract.payoff if isinstance(contract.payoff, Digital) else None
    if digital is None:
        require_vanilla(contract, "the grid")
    if contract.barrier is not None and contract.barrier.rebate > 0:
        raise ValidationError("a rebate needs the closed form or Monte Carlo: the grid has none")
    if contract.barrier is not None and contract.barrier.monitoring != "continuous":
        raise ValidationError(
            "the grid monitors a barrier continuously: a barrier watched on dates needs the "
            "closed form (BGK) or Monte Carlo"
        )
    t = market.time_to(contract.expiry)
    if t <= 0:
        raise ValidationError(
            f"the expiry {contract.expiry} must be after the valuation date {market.valuation_date}"
        )
    cash = tuple(market.cash_flows(contract.expiry))
    q = market.dividends.rate if isinstance(market.dividends, DividendYield) else 0.0
    barrier = None if contract.barrier is None else (contract.barrier.kind,
                                                     contract.barrier.level)  # fmt: skip

    def value(sigma: float, shift: float) -> GridValue:
        width = 5.0 if digital is None else 5.0 * market.volatility / sigma
        return crank_nicolson(contract.option_type, contract.style, spot=market.spot,
                              strike=contract.strike, time=t,
                              rate=market.rates.zero_rate(t) + shift, dividend_yield=q,
                              volatility=sigma, spot_steps=spot_steps, time_steps=time_steps,
                              barrier=barrier, cash=cash, digital=digital,
                              width=width)  # fmt: skip

    base = value(market.volatility, 0.0)
    vega = (value(market.volatility + _BUMP, 0.0).price
            - value(market.volatility - _BUMP, 0.0).price) / (2 * _BUMP)  # fmt: skip
    rho = (value(market.volatility, _BUMP).price
           - value(market.volatility, -_BUMP).price) / (2 * _BUMP)  # fmt: skip
    return NumericalValue(base.price, base.delta, base.gamma, base.theta, vega, rho, t,
                          "crank_nicolson", spot_steps, market.day_count.days_per_year,
                          base.boundary, time_steps)  # fmt: skip
