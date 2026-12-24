"""The numerical methods of ``option_pricing``: trees and Crank-Nicolson (design note 17.2c).

The closed forms of 17.1 stay in :mod:`qrlab.experiments.kinds.option_pricing`; with
``method`` set to ``binomial``, ``trinomial`` or ``crank_nicolson`` the run comes here:

- **values** by :func:`qrlab.derivatives.tree_value` or :func:`qrlab.derivatives.pde_value`,
  with vega and rho by bumps;
- **profiles** across the spot by the same method, without bumps: value, payoff, delta,
  gamma. A spot beyond a barrier is knocked already: a knock-out is worth 0 there, a
  knock-in the vanilla option;
- **convergence**: each contract's value at 25 to 800 steps (trees) or at a quarter to twice
  the grid (Crank-Nicolson), beside the closed form where there is one;
- **the exercise boundary** of American contracts, over the method's time grid;
- **checks**, each against a tolerance measured, not hoped: three times the largest change of
  the value between consecutive rungs from a quarter of the chosen steps to twice them, plus a
  floor. A single doubling is not enough: with the strike between a tree's or a grid's nodes,
  the error does not fall smoothly (the saw-tooth), and on 312 European cases one doubling
  under-estimated it while the band of four rungs covered it everywhere (at most 73 % of the
  tolerance on the trees, 24 % on the grid). A European value is checked
  against the closed form (Black-Scholes, or the barrier formula); an American one against
  the other method (a tree against the grid, the grid against a CRR tree) and against its
  European value, which it must not be below.

**Exotics on the grid** (17.4c): Crank-Nicolson values continuous barriers without a rebate
and digital options (:func:`qrlab.derivatives.crank_nicolson`'s ``digital``), and double barriers
and barriers watched for part of the life (21.4); a digital is
checked against its closed form, :func:`qrlab.derivatives.exotic_value`. Trees value neither.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd

from qrlab.core.errors import ValidationError
from qrlab.derivatives import (
    Barrier,
    Digital,
    DigitalKind,
    DividendYield,
    DoubleBarrier,
    ExerciseStyle,
    GridValue,
    Market,
    NumericalValue,
    OptionContract,
    OptionType,
    barrier_value,
    black_scholes,
    bsm_value,
    crank_nicolson,
    crr_value,
    double_barrier_grid,
    exotic_value,
    partial_barrier_grid,
    pde_value,
    tree_value,
    trinomial_value,
)

__all__ = [
    "TREE_STEPS",
    "Method",
    "boundary_table",
    "checks",
    "convergence_table",
    "notice",
    "profiles_table",
    "value",
]

TREE_STEPS = (25, 50, 100, 200, 400, 800)
"""The steps of a tree's convergence table."""
_GRID_SCALES = (0.25, 0.5, 1.0, 2.0)
"""A grid's convergence table: the chosen grid scaled by these."""
_OTHER_TREE = 800  # an American grid value is checked against a CRR tree of this many steps
_OTHER_GRID = 200  # an American tree value against a grid of this many steps each way
_FLOOR = 1e-8  # absolute tolerance, times the larger of spot and strike
_NAMES = {
    "binomial": "a Cox-Ross-Rubinstein binomial tree",
    "trinomial": "Hull's trinomial tree",
    "crank_nicolson": "Crank-Nicolson finite differences",
}


@dataclass(frozen=True)
class Method:
    """A numerical method and its steps (``time_steps`` for Crank-Nicolson only)."""

    name: str
    steps: int
    time_steps: int | None = None

    def scaled(self, factor: float) -> Method:
        """Return the method with its steps scaled (at least the methods' minimums)."""
        time = None if self.time_steps is None else max(round(self.time_steps * factor), 2)
        spot = max(round(self.steps * factor), 4 if self.time_steps is not None else 2)
        return Method(self.name, spot, time)


def value(method: Method, contract: OptionContract, market: Market) -> NumericalValue:
    """Return a contract's dated value by ``method``, with bumped vega and rho."""
    if method.name == "crank_nicolson":
        assert method.time_steps is not None
        return pde_value(contract, market, spot_steps=method.steps, time_steps=method.time_steps)
    return tree_value(contract, market, method=method.name, steps=method.steps)  # type: ignore[arg-type]


def _inputs(
    contract: OptionContract, market: Market
) -> tuple[float, float, float, tuple[tuple[float, float], ...]]:
    t = market.time_to(contract.expiry)
    q = market.dividends.rate if isinstance(market.dividends, DividendYield) else 0.0
    return t, market.rates.zero_rate(t), q, tuple(market.cash_flows(contract.expiry))


def plain(method: Method, contract: OptionContract, market: Market,
          spot: float) -> tuple[float, float, float]:  # fmt: skip
    """Return value, delta and gamma at ``spot`` by ``method``, with no bumps."""
    t, r, q, cash = _inputs(contract, market)
    barrier = contract.barrier
    if barrier is not None and barrier.touched(spot):
        if barrier.knock_out:
            return 0.0, 0.0, 0.0
        vanilla = bsm_value(contract.option_type, spot=spot, strike=contract.strike, time=t,
                            rate=r, dividend_yield=q, volatility=market.volatility)  # fmt: skip
        return vanilla.price, vanilla.delta, vanilla.gamma
    args: dict[str, Any] = {
        "spot": spot, "strike": contract.strike, "time": t, "rate": r, "dividend_yield": q,
        "volatility": market.volatility, "cash": cash,
    }  # fmt: skip
    if method.name == "crank_nicolson":
        assert method.time_steps is not None
        digital = contract.payoff if isinstance(contract.payoff, Digital) else None
        if isinstance(barrier, DoubleBarrier) or (barrier is not None and barrier.window):
            grid = _path_grid(method, contract, barrier, market, args)
            return grid.price, grid.delta, grid.gamma
        grid = crank_nicolson(
            contract.option_type, contract.style, spot_steps=method.steps,
            time_steps=method.time_steps,
            barrier=None if barrier is None else (barrier.kind, barrier.level), digital=digital,
            **args,
        )  # fmt: skip
        return grid.price, grid.delta, grid.gamma
    engine = crr_value if method.name == "binomial" else trinomial_value
    tree = engine(contract.option_type, contract.style, steps=method.steps, **args)
    return tree.price, tree.delta, tree.gamma


def _path_grid(method: Method, contract: OptionContract, barrier: Barrier | DoubleBarrier,
               market: Market, args: dict[str, Any]) -> GridValue:  # fmt: skip
    """Return a double or a partial-time barrier on the grid (21.4)."""
    inputs = {k: v for k, v in args.items() if k != "cash"}
    inputs |= {"spot_steps": method.steps, "time_steps": method.time_steps}
    if isinstance(barrier, DoubleBarrier):
        return double_barrier_grid(contract.option_type, knock_out=barrier.knock_out,
                                   lower=barrier.lower, upper=barrier.upper,
                                   **inputs)  # fmt: skip
    assert barrier.window is not None
    return partial_barrier_grid(contract.option_type, barrier.kind, barrier.window.watched,
                                barrier=barrier.level,
                                window_time=market.time_to_window(barrier.window),
                                **inputs)  # fmt: skip


def reference(contract: OptionContract, market: Market) -> float | None:
    """Return the closed form of a European contract (Black-Scholes or the barrier formula)."""
    if contract.style is ExerciseStyle.AMERICAN:
        return None
    if contract.payoff is not None:
        return exotic_value(contract, market).price
    if contract.barrier is None:
        return black_scholes(contract, market).price
    if isinstance(contract.barrier, DoubleBarrier) or contract.barrier.window is not None:
        return exotic_value(contract, market).price
    t, r, q, _ = _inputs(contract, market)
    return barrier_value(contract.option_type, contract.barrier.kind, spot=market.spot,
                         strike=contract.strike, barrier=contract.barrier.level, time=t,
                         rate=r, dividend_yield=q, volatility=market.volatility,
                         rebate=0.0)  # fmt: skip


def _european(contract: OptionContract, market: Market) -> float:
    """Return the European value of an American contract, in closed form."""
    return reference(replace(contract, style=ExerciseStyle.EUROPEAN), market)  # type: ignore[return-value]


def _at_expiry(contract: OptionContract, spot: float) -> float:
    """Return the payoff at a terminal price: the vanilla one, or a digital's."""
    call = contract.option_type is OptionType.CALL
    if isinstance(contract.payoff, Digital):
        itm = spot > contract.strike if call else spot < contract.strike
        paid = contract.payoff.amount if contract.payoff.kind is DigitalKind.CASH else spot
        return float(paid) if itm and paid is not None else 0.0
    return max(spot - contract.strike if call else contract.strike - spot, 0.0)


def profiles_table(method: Method, contracts: Sequence[tuple[str, OptionContract]],
                   market: Market, grid: int) -> pd.DataFrame:  # fmt: skip
    """Return value, payoff, delta and gamma across the spot, one row per spot and contract."""
    spots = np.linspace(0.5 * market.spot, 1.5 * market.spot, grid)
    rows = []
    for name, contract in contracts:
        for spot in spots:
            price, delta, gamma = plain(method, contract, market, float(spot))
            rows.append({"spot": float(spot), "contract": name, "value": price,
                         "payoff_at_expiry": _at_expiry(contract, float(spot)), "delta": delta,
                         "gamma": gamma})  # fmt: skip
    return pd.DataFrame(rows).set_index("spot")


def _ladder(method: Method) -> list[Method]:
    if method.time_steps is None:
        return [Method(method.name, n) for n in TREE_STEPS]
    return [method.scaled(f) for f in _GRID_SCALES]


def convergence_table(method: Method, contracts: Sequence[tuple[str, OptionContract]],
                      market: Market) -> pd.DataFrame:  # fmt: skip
    """Return each contract's value at more and more steps, beside its closed form."""
    rows = []
    for name, contract in contracts:
        exact = reference(contract, market)
        for rung in _ladder(method):
            price = plain(rung, contract, market, market.spot)[0]
            row: dict[str, object] = {"steps": rung.steps, "contract": name}
            if rung.time_steps is not None:
                row["time_steps"] = rung.time_steps
            row |= {"value": price, "reference": math.nan if exact is None else exact,
                    "difference": math.nan if exact is None else price - exact}  # fmt: skip
            rows.append(row)
    return pd.DataFrame(rows).set_index("steps")


def boundary_table(values: dict[str, NumericalValue]) -> pd.DataFrame | None:
    """Return the American contracts' critical spots over the method's time grid."""
    exercised = {name: dict(v.boundary) for name, v in values.items() if v.boundary}
    if not exercised:
        return None
    times = sorted({t for points in exercised.values() for t in points})
    rows = [{"years": t, "contract": name, "critical_spot": points.get(t, math.nan)}
            for name, points in exercised.items() for t in times]  # fmt: skip
    return pd.DataFrame(rows).set_index("years")


_MARGIN = 3.0
"""The tolerance's multiple of the largest change between rungs (see the module note)."""
_BAND = (0.25, 0.5, 2.0)  # the rungs beside the chosen steps


def _measured(method: Method, contract: OptionContract, market: Market, price: float) -> float:
    """Return the method's tolerance: :data:`_MARGIN` times its largest change between rungs."""
    values = {f: plain(method.scaled(f), contract, market, market.spot)[0] for f in _BAND}
    ladder = [values[0.25], values[0.5], price, values[2.0]]
    return _MARGIN * max(abs(b - a) for a, b in itertools.pairwise(ladder))


def _row(check: str, contract: str, ours: float, other: float, tolerance: float,
         note: str = "") -> dict[str, object]:  # fmt: skip
    difference = ours - other
    return {"check": check, "contract": contract, "value": ours, "second_route": other,
            "difference": difference, "tolerance": tolerance,
            "passed": bool(abs(difference) <= tolerance), "note": note}  # fmt: skip


def checks(method: Method, contracts: Sequence[tuple[str, OptionContract]], market: Market,
           values: dict[str, NumericalValue]) -> pd.DataFrame:  # fmt: skip
    """Return each value against its second route, with a measured tolerance."""
    rows = []
    for name, contract in contracts:
        price = values[name].price
        floor = _FLOOR * max(market.spot, contract.strike)
        error = _measured(method, contract, market, price)
        exact = reference(contract, market)
        if exact is not None:
            note = ("the digital formula (Reiner-Rubinstein)" if contract.payoff is not None
                    else "Black-Scholes" if contract.barrier is None
                    else "the double barrier's series" if isinstance(contract.barrier,
                                                                      DoubleBarrier)
                    else "the partial-time barrier's formula" if contract.barrier.window
                    else "the barrier formula (Reiner-Rubinstein)")  # fmt: skip
            rows.append(_row("closed form", name, price, exact, error + floor, note))
            continue
        european = _european(contract, market)
        rows.append({**_row("early exercise", name, price, european, error + floor),
                     "passed": bool(price - european >= -(error + floor)),
                     "note": "the American value must not be below the European one"})  # fmt: skip
        if contract.barrier is not None:
            rows.append({"check": "other method", "contract": name, "value": price,
                         "second_route": math.nan, "difference": math.nan,
                         "tolerance": math.nan, "passed": None,
                         "note": "not checked: no second method values an American barrier "
                         "option (trees refuse barriers)"})  # fmt: skip
            continue
        other = (Method("crank_nicolson", _OTHER_GRID, _OTHER_GRID)
                 if method.time_steps is None else Method("binomial", _OTHER_TREE))  # fmt: skip
        other_price = plain(other, contract, market, market.spot)[0]
        other_error = _measured(other, contract, market, other_price)
        rows.append(_row("other method", name, price, other_price, error + other_error + floor,
                         _NAMES[other.name]))  # fmt: skip
    frame = pd.DataFrame(rows)
    frame.index = pd.Index([f"{r['check']}: {r['contract']}" for r in rows], name="id")
    return frame


def notice(method: Method, contracts: Sequence[tuple[str, OptionContract]]) -> str:
    """Return the run's notice on its method (the caller adds the general ones)."""
    if method.time_steps is None:
        detail = f"{method.steps} steps"
    else:
        detail = f"{method.steps} spot steps and {method.time_steps} time steps"
    parts = [
        f"Values by {_NAMES[method.name]} ({detail}): the underlying follows a lognormal "
        "process with a constant volatility, and the rate is the zero rate at expiry, held "
        "constant.",
        "Each value is checked against the closed form, or for American exercise against a "
        "second method and its European value, within three times the largest change of the "
        "value from a quarter to twice the steps; the convergence table shows how it moves.",
    ]
    if any(c.barrier is not None for _, c in contracts):
        parts.append("Barriers are monitored continuously, with no rebate.")
    if any(c.payoff is not None for _, c in contracts):
        parts.append("A digital's payoff is averaged over the cell that holds its strike.")
    return " ".join(parts)


def check_method(method: Method, contract: OptionContract) -> None:
    """Refuse a contract the method cannot value (17.4's matrix)."""
    if contract.barrier is not None and method.name != "crank_nicolson":
        raise ValidationError(
            'a barrier needs method = "crank_nicolson", the closed form or Monte Carlo'
        )
    if contract.payoff is None:
        return
    if method.name != "crank_nicolson":
        raise ValidationError(
            f"a {describe_payoff(contract)} payoff is not valued by a tree: use the closed "
            "form, crank_nicolson (digitals) or monte_carlo"
        )
    if not isinstance(contract.payoff, Digital):
        raise ValidationError(
            f"a {describe_payoff(contract)} payoff is not valued on the grid (digitals only): "
            "use the closed form or monte_carlo"
        )


def describe_payoff(contract: OptionContract) -> str:
    """Return the payoff's family: digital, asian, lookback or compound."""
    return type(contract.payoff).__name__.lower()
