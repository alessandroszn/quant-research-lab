"""Derivatives pricing, every value checked three ways (Level 17, design note 17.1).

:mod:`qrlab.derivatives.contracts` holds option contracts as data and day counts;
:mod:`qrlab.derivatives.market` the market they are valued in (rates, dividends);
:mod:`qrlab.derivatives.black_scholes` the closed forms of Black-Scholes-Merton and Black-76,
their Greeks and the implied volatility; :mod:`qrlab.derivatives.lattice` binomial and
trinomial trees for European and American exercise, :mod:`qrlab.derivatives.pde`
Crank-Nicolson with barriers, and :mod:`qrlab.derivatives.barriers` the barrier formulas
(17.2); :mod:`qrlab.derivatives.monte_carlo` Monte Carlo with its standard errors, variance
reduction, Sobol points and pathwise and likelihood-ratio Greeks (17.3);
:mod:`qrlab.derivatives.exotics` digital, Asian, lookback and compound options and barriers
watched on dates, in closed form, and :mod:`qrlab.derivatives.exotic_monte_carlo` the same
payoffs by Monte Carlo, with the Brownian bridge (17.4). The tests check every value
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
    Asian,
    Average,
    Barrier,
    BarrierKind,
    Compound,
    DayCount,
    Digital,
    DigitalKind,
    ExerciseStyle,
    Lookback,
    LookbackStrike,
    Monitoring,
    OptionContract,
    OptionType,
    Payoff,
    require_vanilla,
    year_fraction,
)
from qrlab.derivatives.exotic_monte_carlo import (
    ExoticMonteCarloValue,
    bridge_extreme,
    bridge_survival,
    exotic_monte_carlo_value,
    path_dimensions,
)
from qrlab.derivatives.exotics import (
    BGK_BETA,
    ExoticValue,
    asset_or_nothing_value,
    bgk_level,
    bivariate_normal,
    cash_or_nothing_value,
    compound_critical_spot,
    compound_value,
    exotic_value,
    geometric_asian_value,
    kemna_vorst_value,
    lookback_value,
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
from qrlab.derivatives.monte_carlo import (
    MAX_CELLS,
    MIN_PATHS,
    MIN_REPLICATIONS,
    Estimate,
    MonteCarloValue,
    brownian_paths,
    check_settings,
    contract_seed,
    control_variate,
    european_estimators,
    gbm_paths,
    monte_carlo_value,
    pseudo_normals,
    sample_estimate,
    sobol_normals,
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
    "BGK_BETA",
    "MAX_CELLS",
    "MAX_POLICY_ITERATIONS",
    "MAX_VOLATILITY",
    "MIN_PATHS",
    "MIN_REPLICATIONS",
    "MIN_SPOT_STEPS",
    "MIN_STEPS",
    "MIN_TIME_STEPS",
    "MIN_VOLATILITY",
    "Asian",
    "Average",
    "Barrier",
    "BarrierKind",
    "CashDividends",
    "Compound",
    "DayCount",
    "Digital",
    "DigitalKind",
    "DividendYield",
    "Estimate",
    "ExerciseStyle",
    "ExoticMonteCarloValue",
    "ExoticValue",
    "FlatRate",
    "GridValue",
    "Lookback",
    "LookbackStrike",
    "Market",
    "Monitoring",
    "MonteCarloValue",
    "NumericalValue",
    "OptionContract",
    "OptionType",
    "OptionValue",
    "Payoff",
    "TreeValue",
    "ZeroCurve",
    "asset_or_nothing_value",
    "barrier_value",
    "bgk_level",
    "binomial_lattice",
    "bivariate_normal",
    "black76",
    "black76_value",
    "black_scholes",
    "bridge_extreme",
    "bridge_survival",
    "brownian_paths",
    "bsm_implied_volatility",
    "bsm_value",
    "cash_or_nothing_value",
    "check_settings",
    "compound_critical_spot",
    "compound_value",
    "contract_seed",
    "control_variate",
    "crank_nicolson",
    "crr_value",
    "european_estimators",
    "exotic_monte_carlo_value",
    "exotic_value",
    "gbm_paths",
    "geometric_asian_value",
    "implied_volatility",
    "kemna_vorst_value",
    "lookback_value",
    "monte_carlo_value",
    "path_dimensions",
    "pde_value",
    "pseudo_normals",
    "require_vanilla",
    "sample_estimate",
    "sobol_normals",
    "tree_value",
    "trinomial_value",
    "year_fraction",
]
