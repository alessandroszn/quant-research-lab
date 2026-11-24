"""Derivatives pricing, every value checked three ways (Level 17, design note 17.1).

:mod:`qrlab.derivatives.contracts` holds option contracts as data and day counts;
:mod:`qrlab.derivatives.market` the market they are valued in (rates, dividends);
:mod:`qrlab.derivatives.black_scholes` the closed forms of Black-Scholes-Merton and Black-76,
their Greeks and the implied volatility. The tests check every value against published ones
(Hull; Haug), against QuantLib (a test-only dependency, never imported here) and against the
model's identities (put-call parity, finite-difference Greeks).

Research and learning, not trading: no quotes, no orders. A model value is not a price.
"""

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
    DayCount,
    ExerciseStyle,
    OptionContract,
    OptionType,
    year_fraction,
)
from qrlab.derivatives.market import (
    CashDividends,
    DividendYield,
    FlatRate,
    Market,
    ZeroCurve,
)

__all__ = [
    "MAX_VOLATILITY",
    "MIN_VOLATILITY",
    "CashDividends",
    "DayCount",
    "DividendYield",
    "ExerciseStyle",
    "FlatRate",
    "Market",
    "OptionContract",
    "OptionType",
    "OptionValue",
    "ZeroCurve",
    "black76",
    "black76_value",
    "black_scholes",
    "bsm_implied_volatility",
    "bsm_value",
    "implied_volatility",
    "year_fraction",
]
