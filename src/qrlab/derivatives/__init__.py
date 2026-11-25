"""Derivatives pricing, every value checked three ways (Level 17, design note 17.1).

:mod:`qrlab.derivatives.contracts` holds option contracts as data and day counts;
:mod:`qrlab.derivatives.market` the market they are valued in (rates, dividends);
:mod:`qrlab.derivatives.black_scholes` the closed forms of Black-Scholes-Merton and Black-76,
their Greeks and the implied volatility; :mod:`qrlab.derivatives.lattice` binomial and
trinomial trees for European and American exercise, :mod:`qrlab.derivatives.pde`
Crank-Nicolson with barriers, and :mod:`qrlab.derivatives.barriers` the barrier formulas
(17.2). The tests check every value
against published ones (Hull; Haug), against QuantLib (a test-only dependency, never imported
here) and against the model's identities (put-call parity, finite-difference Greeks).

Research and learning, not trading: no quotes, no orders. A model value is not a price.
"""

from qrlab.derivatives.barriers import barrier_value
from qrlab.derivatives.black_scholes import (
    MAX_VOLATILITY,
    MIN_VOLATILITY,
    OptionValue,
    black76,
    black76_value,
    black_scholes,
    bsm_implied_volatility,
    bsm_value,
    implied_volatility,
)
from qrlab.derivatives.contracts import (
    Barrier,
    BarrierKind,
    DayCount,
    ExerciseStyle,
    OptionContract,
    OptionType,
    year_fraction,
)
from qrlab.derivatives.lattice import (
    MIN_STEPS,
    NumericalValue,
    TreeValue,
    binomial_lattice,
    crr_value,
    tree_value,
    trinomial_value,
)
from qrlab.derivatives.market import (
    CashDividends,
    DividendYield,
    FlatRate,
    Market,
    ZeroCurve,
)
from qrlab.derivatives.pde import (
    MAX_POLICY_ITERATIONS,
    MIN_SPOT_STEPS,
    MIN_TIME_STEPS,
    GridValue,
    crank_nicolson,
    pde_value,
)

__all__ = [
    "MAX_POLICY_ITERATIONS",
    "MAX_VOLATILITY",
    "MIN_SPOT_STEPS",
    "MIN_STEPS",
    "MIN_TIME_STEPS",
    "MIN_VOLATILITY",
    "Barrier",
    "BarrierKind",
    "CashDividends",
    "DayCount",
    "DividendYield",
    "ExerciseStyle",
    "FlatRate",
    "GridValue",
    "Market",
    "NumericalValue",
    "OptionContract",
    "OptionType",
    "OptionValue",
    "TreeValue",
    "ZeroCurve",
    "barrier_value",
    "binomial_lattice",
    "black76",
    "black76_value",
    "black_scholes",
    "bsm_implied_volatility",
    "bsm_value",
    "crank_nicolson",
    "crr_value",
    "implied_volatility",
    "pde_value",
    "tree_value",
    "trinomial_value",
    "year_fraction",
]
