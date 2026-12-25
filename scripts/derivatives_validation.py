"""Write the derivatives validation page from the published cases (design note 17.1).

Usage, from the repository root: ``uv run python scripts/derivatives_validation.py``

Each case is a worked example from a textbook with its printed value. The page shows, side by
side, the printed value, ours (:mod:`qrlab.derivatives`) and QuantLib's (a test-only
dependency, its Black formula and Black calculator), with the two differences. QuantLib is
imported here, in a script, never in the library. A test checks that the committed page is
the generated one and that every case agrees.

The Monte Carlo cases (17.3) have no printed value: each is the textbook option against its
closed form, with our standard error beside QuantLib's ``MCEuropeanEngine``. The barriers
watched on dates (17.4b) set Broadie, Glasserman and Kou's approximation beside the exact
Monte Carlo value. The SVI slices (17.5a) are set beside QuantLib's ``SviSmileSection``,
with each slice's butterfly check. Local volatility (17.5b) is set beside QuantLib's
``LocalVolSurface``, and values under it beside QuantLib's grids, the exact round trip and
log-Euler Monte Carlo. Heston's values (17.6a), by COS and by Lewis's integral, are set beside
the printed benchmark and QuantLib's ``AnalyticHestonEngine`` and ``COSHestonEngine``.
Heston's paths (17.6b) reproduce Andersen's Table 2, and are set beside QuantLib's
``MCEuropeanHestonEngine`` and its ``FdHestonBarrierEngine``. Heston's grid (21.1) is set beside
Lewis's integral, the barriers' reflection formula and QuantLib's grid, and its measured error is
tried on 300 random options. Jumps on Heston (21.3) are set beside published prices, QuantLib's
``BatesEngine`` and an exact simulation of barriers. Double and partial-time barriers (21.4) are
set beside Haug's table, a second formula, the grid, the paths and QuantLib. Delta hedging (17.7a)
has no QuantLib counterpart: its simulated width is set beside the leading order and Derman and
Kamal's formula, and its means beside the identity they must meet. So have the other hedgers
(21.5): their means are set beside the same identity, Heston's deltas beside the direct formula,
and the widths beside the first row of a published table. Stochastic local volatility (21.6) has
its own error on the surface it must reprice, and its values are set beside QuantLib's
``HestonSLVMCModel``, which finds the leverage by bins and values on a grid.
"""

from __future__ import annotations

import functools
import itertools
import math
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from qrlab.derivatives import (
    ADI_SCHEMES,
    AdiScheme,
    Barrier,
    BarrierKind,
    BarrierWindow,
    DayCount,
    DividendYield,
    DoubleBarrier,
    ExerciseStyle,
    FlatRate,
    HestonParameters,
    HestonQuotes,
    LeverageOption,
    LocalVolatility,
    LookbackStrike,
    Market,
    OptionContract,
    OptionType,
    OptionValue,
    PriceJumps,
    SeriesValue,
    SsviParameters,
    SviSlice,
    Watched,
    asset_or_nothing_value,
    barrier_value,
    binomial_lattice,
    black76_value,
    bsm_implied_volatility,
    bsm_value,
    butterfly_check,
    calibrate_heston,
    calibrate_leverage,
    cash_or_nothing_value,
    compound_value,
    crank_nicolson,
    crr_value,
    double_barrier_images,
    double_barrier_sines,
    double_barrier_value,
    exotic_monte_carlo_value,
    exotic_value,
    geometric_asian_value,
    heston_cos,
    heston_grid,
    heston_least_squares,
    heston_lewis,
    heston_model_volatility,
    heston_monte_carlo,
    heston_starts,
    kemna_vorst_value,
    leverage_times,
    leverage_values,
    local_vol_grid,
    local_vol_monte_carlo,
    lookback_value,
    mixed_parameters,
    monte_carlo_value,
    partial_barrier_formula,
    partial_barrier_integral,
    pde_value,
    repricing_errors,
    repricing_options,
    ssvi_slice,
    within_limit,
)
from qrlab.derivatives.hedging import (
    GbmWorld,
    Hedge,
    HedgeOutcome,
    HestonWorld,
    SecondOption,
    bs_delta,
    bs_gamma,
    delta_hedge,
    hedge_paths,
    hedge_times,
    leading_cost,
    leading_width,
    leland_volatility,
    simulate_world,
    whalley_wilmott_band,
    world_paths,
)
from qrlab.derivatives.heston_hedge import (
    HestonGreeks,
    heston_surface,
    minimum_variance_delta,
    vega_neutral_hedge,
)
from qrlab.derivatives.monte_carlo import Generator
from qrlab.derivatives.surface import VolSurface

__all__ = [
    "AMERICAN_PUTS",
    "ANDERSEN_TABLE_2",
    "BATES_CALLS",
    "BATES_TRIALS",
    "CASES",
    "HAUG_DOUBLE",
    "HESTON_AMERICAN_TRIALS",
    "HESTON_CASES",
    "HESTON_GRID_CASES",
    "HESTON_GRID_TRIALS",
    "LOCAL_CONTRACTS",
    "LOCAL_POINTS",
    "MONTE_CARLO_CASES",
    "OUTPUT",
    "SVI_SLICES",
    "Case",
    "MonteCarloCase",
    "andersen_rows",
    "discrete_barrier_rows",
    "double_barrier_rows",
    "heston_american_limits",
    "heston_american_paths",
    "heston_american_printed",
    "heston_american_puts",
    "heston_american_trials",
    "heston_grid_barrier_rows",
    "heston_grid_rows",
    "heston_grid_time_rows",
    "heston_grid_trials",
    "heston_path_rows",
    "heston_rows",
    "local_model",
    "local_vol_rows",
    "monte_carlo_rows",
    "new_barrier_rows",
    "new_barrier_trials",
    "page",
    "rows",
    "svi_rows",
]

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs/guides/derivatives-validation.md"
CALL, PUT = OptionType.CALL, OptionType.PUT


@dataclass(frozen=True)
class Case:
    """One printed value and how to compute it, ours and QuantLib's."""

    name: str
    quantity: str
    source: str
    printed: float | None  # None: no printed value confirmed against the book
    decimals: int  # the printed value's decimals
    ours: Callable[[], float]
    quantlib: Callable[[Any], float] | None  # None: QuantLib has no such method
    compare: int | None = None  # decimals ours must round to, when not the printed ones
    tolerance: float = 1e-12  # our difference from QuantLib, relative, at most


def _bsm(kind: OptionType, s: float, k: float, t: float, r: float, sigma: float,
         q: float = 0.0) -> OptionValue:  # fmt: skip
    return bsm_value(kind, spot=s, strike=k, time=t, rate=r, dividend_yield=q, volatility=sigma)


def _calculator(ql: Any, kind: OptionType, s: float, k: float, t: float, r: float,
                sigma: float, q: float = 0.0) -> Any:  # fmt: skip
    option = ql.Option.Call if kind is CALL else ql.Option.Put
    forward = s * math.exp((r - q) * t)
    return ql.BlackCalculator(ql.PlainVanillaPayoff(option, k), forward, sigma * math.sqrt(t),
                              math.exp(-r * t))  # fmt: skip


_ESCROWED = 40 - 0.5 * math.exp(-0.09 * 2 / 12) - 0.5 * math.exp(-0.09 * 5 / 12)
_HULL_PUT = {"spot": 50.0, "strike": 50.0, "time": 5 / 12, "rate": 0.10, "dividend_yield": 0.0,
             "volatility": 0.40}  # fmt: skip


def _two_step(exercise: ExerciseStyle) -> float:
    return binomial_lattice(PUT, exercise, spot=50, strike=52, time=2.0, rate=0.05,
                            dividend_yield=0.0, up=1.2, down=0.8, steps=2).price  # fmt: skip


def _crr(steps: int, **changes: float) -> float:
    args = {**_HULL_PUT, **changes}
    cash = ((3.5 / 12, 2.06),) if "spot" in changes else ()
    return crr_value(PUT, ExerciseStyle.AMERICAN, steps=steps, cash=cash,
                     **args).price  # fmt: skip


def _ql_crr(ql: Any, steps: int) -> float:
    """QuantLib's CRR tree (its additive probability) on Hull's American put, 150/360 years."""
    today = ql.Date(1, 1, 2026)
    ql.Settings.instance().evaluationDate = today
    counter = ql.Actual360()
    option = ql.VanillaOption(ql.PlainVanillaPayoff(ql.Option.Put, 50.0),
                              ql.AmericanExercise(today, today + 150))  # fmt: skip
    process = ql.BlackScholesMertonProcess(
        ql.QuoteHandle(ql.SimpleQuote(50.0)),
        ql.YieldTermStructureHandle(ql.FlatForward(today, 0.0, counter)),
        ql.YieldTermStructureHandle(ql.FlatForward(today, 0.10, counter)),
        ql.BlackVolTermStructureHandle(ql.BlackConstantVol(today, ql.TARGET(), 0.40, counter)),
    )
    option.setPricingEngine(ql.BinomialVanillaEngine(process, "crr", steps))
    return float(option.NPV())


_HAUG = {"spot": 100.0, "strike": 100.0, "time": 0.5, "rate": 0.08, "dividend_yield": 0.04,
         "volatility": 0.25, "rebate": 3.0}  # fmt: skip


def _haug(kind: BarrierKind, option: OptionType) -> float:
    level = 95.0 if kind.down else 105.0
    return barrier_value(option, kind, barrier=level, **_HAUG)


def _ql_haug(ql: Any, kind: BarrierKind, option: OptionType) -> float:
    """QuantLib's analytic barrier engine on Haug's table, 180/360 years."""
    today = ql.Date(2, 1, 2026)
    ql.Settings.instance().evaluationDate = today
    counter = ql.Actual360()
    names = {BarrierKind.DOWN_AND_OUT: "DownOut", BarrierKind.UP_AND_OUT: "UpOut",
             BarrierKind.DOWN_AND_IN: "DownIn", BarrierKind.UP_AND_IN: "UpIn"}  # fmt: skip
    ql_kind = ql.Option.Call if option is CALL else ql.Option.Put
    level = 95.0 if kind.down else 105.0
    deal = ql.BarrierOption(getattr(ql.Barrier, names[kind]), level, 3.0,
                            ql.PlainVanillaPayoff(ql_kind, 100.0),
                            ql.EuropeanExercise(today + 180))  # fmt: skip
    process = ql.BlackScholesMertonProcess(
        ql.QuoteHandle(ql.SimpleQuote(100.0)),
        ql.YieldTermStructureHandle(ql.FlatForward(today, 0.04, counter)),
        ql.YieldTermStructureHandle(ql.FlatForward(today, 0.08, counter)),
        ql.BlackVolTermStructureHandle(ql.BlackConstantVol(today, ql.TARGET(), 0.25, counter)),
    )
    deal.setPricingEngine(ql.AnalyticBarrierEngine(process))
    return float(deal.NPV())


_DIGITAL_CASH = {"spot": 100.0, "strike": 80.0, "time": 0.75, "rate": 0.06,
                 "dividend_yield": 0.06, "volatility": 0.35}  # fmt: skip
_DIGITAL_ASSET = {"spot": 70.0, "strike": 65.0, "time": 0.5, "rate": 0.07,
                  "dividend_yield": 0.05, "volatility": 0.27}  # fmt: skip
_KV = {"spot": 80.0, "strike": 85.0, "time": 0.25, "rate": 0.05, "dividend_yield": -0.03,
       "volatility": 0.20}  # fmt: skip
_LOOKBACK_FLOATING = {"spot": 120.0, "time": 0.5, "rate": 0.10, "dividend_yield": 0.04,
                      "volatility": 0.30}  # fmt: skip
_LOOKBACK_FIXED = {"spot": 100.0, "time": 0.5, "rate": 0.10, "dividend_yield": 0.0,
                   "volatility": 0.30}  # fmt: skip
_GESKE = {"spot": 500.0, "strike": 50.0, "underlying_strike": 520.0, "time": 0.25,
          "underlying_time": 0.5, "rate": 0.08, "dividend_yield": 0.03,
          "volatility": 0.35}  # fmt: skip
_MONTHS = [30 * i for i in range(1, 13)]  # Actual/360: twelve fixings of 30 days


def _ql360(ql: Any, spot: float, rate: float, q: float, vol: float) -> tuple[Any, Any]:
    """QuantLib's process on Actual/360 (whole days for 0.25, 0.5, 0.75 and 1 year)."""
    today = ql.Date(2, 1, 2026)
    ql.Settings.instance().evaluationDate = today
    counter = ql.Actual360()
    process = ql.BlackScholesMertonProcess(
        ql.QuoteHandle(ql.SimpleQuote(spot)),
        ql.YieldTermStructureHandle(ql.FlatForward(today, q, counter)),
        ql.YieldTermStructureHandle(ql.FlatForward(today, rate, counter)),
        ql.BlackVolTermStructureHandle(ql.BlackConstantVol(today, ql.TARGET(), vol, counter)),
    )
    return today, process


def _ql_digital(ql: Any, kind: str) -> float:
    args = _DIGITAL_CASH if kind == "cash" else _DIGITAL_ASSET
    today, process = _ql360(ql, args["spot"], args["rate"], args["dividend_yield"],
                            args["volatility"])  # fmt: skip
    payoff = (ql.CashOrNothingPayoff(ql.Option.Put, args["strike"], 10.0) if kind == "cash"
              else ql.AssetOrNothingPayoff(ql.Option.Put, args["strike"]))  # fmt: skip
    option = ql.VanillaOption(payoff, ql.EuropeanExercise(today + round(args["time"] * 360)))
    option.setPricingEngine(ql.AnalyticEuropeanEngine(process))
    return float(option.NPV())


def _ql_kemna_vorst(ql: Any) -> float:
    today, process = _ql360(ql, 80.0, 0.05, -0.03, 0.20)
    option = ql.ContinuousAveragingAsianOption(ql.Average.Geometric,
                                               ql.PlainVanillaPayoff(ql.Option.Put, 85.0),
                                               ql.EuropeanExercise(today + 90))  # fmt: skip
    option.setPricingEngine(ql.AnalyticContinuousGeometricAveragePriceAsianEngine(process))
    return float(option.NPV())


def _discrete_asian() -> float:
    return geometric_asian_value(CALL, spot=100.0, strike=100.0,
                                 times=[d / 360 for d in _MONTHS], expiry=1.0,
                                 discount=lambda t: math.exp(-0.05 * t), dividend_yield=0.0,
                                 volatility=0.20)  # fmt: skip


def _ql_discrete_asian(ql: Any) -> float:
    today, process = _ql360(ql, 100.0, 0.05, 0.0, 0.20)
    dates = [today + d for d in _MONTHS]
    option = ql.DiscreteAveragingAsianOption(ql.Average.Geometric, 1.0, 0, dates,
                                             ql.PlainVanillaPayoff(ql.Option.Call, 100.0),
                                             ql.EuropeanExercise(dates[-1]))  # fmt: skip
    option.setPricingEngine(ql.AnalyticDiscreteGeometricAveragePriceAsianEngine(process))
    return float(option.NPV())


def _ql_lookback(ql: Any, kind: str) -> float:
    args = _LOOKBACK_FLOATING if kind == "floating" else _LOOKBACK_FIXED
    today, process = _ql360(ql, args["spot"], args["rate"], args["dividend_yield"],
                            args["volatility"])  # fmt: skip
    exercise = ql.EuropeanExercise(today + 180)
    if kind == "floating":
        option = ql.ContinuousFloatingLookbackOption(100.0, ql.FloatingTypePayoff(ql.Option.Call),
                                                     exercise)  # fmt: skip
        option.setPricingEngine(ql.AnalyticContinuousFloatingLookbackEngine(process))
    else:
        payoff = ql.PlainVanillaPayoff(ql.Option.Call, 105.0)
        option = ql.ContinuousFixedLookbackOption(100.0, payoff, exercise)
        option.setPricingEngine(ql.AnalyticContinuousFixedLookbackEngine(process))
    return float(option.NPV())


def _ql_geske(ql: Any) -> float:
    today, process = _ql360(ql, 500.0, 0.08, 0.03, 0.35)
    option = ql.CompoundOption(ql.PlainVanillaPayoff(ql.Option.Put, 50.0),
                               ql.EuropeanExercise(today + 90),
                               ql.PlainVanillaPayoff(ql.Option.Call, 520.0),
                               ql.EuropeanExercise(today + 180))  # fmt: skip
    option.setPricingEngine(ql.AnalyticCompoundOptionEngine(process))
    return float(option.NPV())


def _haug_case(kind: BarrierKind, option: OptionType, printed: float) -> Case:
    words = kind.value.replace("_", "-")
    article = "An" if words.startswith("up") else "A"
    name = f"{article} {words} {'call' if option is CALL else 'put'}, barrier "
    name += "95" if kind.down else "105"
    return Case(name, "price", "Haug, standard barrier options (rebate 3)", printed, 4,
                lambda: _haug(kind, option), lambda ql: _ql_haug(ql, kind, option),
                tolerance=1e-10)  # fmt: skip


_GREEKS = (49.0, 50.0, 20 / 52, 0.05, 0.20)

CASES: tuple[Case, ...] = (
    Case("A European call", "price", "Hull, Example 15.6", 4.76, 2,
         lambda: _bsm(CALL, 42, 40, 0.5, 0.10, 0.20).price,
         lambda ql: _calculator(ql, CALL, 42, 40, 0.5, 0.10, 0.20).value()),
    Case("A European put", "price", "Hull, Example 15.6", 0.81, 2,
         lambda: _bsm(PUT, 42, 40, 0.5, 0.10, 0.20).price,
         lambda ql: _calculator(ql, PUT, 42, 40, 0.5, 0.10, 0.20).value()),
    Case("The Greeks of a call", "delta", "Hull, chapter 19", 0.522, 3,
         lambda: _bsm(CALL, *_GREEKS).delta,
         lambda ql: _calculator(ql, CALL, *_GREEKS).delta(49.0)),
    Case("The Greeks of a call", "gamma", "Hull, chapter 19", 0.066, 3,
         lambda: _bsm(CALL, *_GREEKS).gamma,
         lambda ql: _calculator(ql, CALL, *_GREEKS).gamma(49.0)),
    Case("The Greeks of a call", "vega (per 1.00)", "Hull, chapter 19", 12.1, 1,
         lambda: _bsm(CALL, *_GREEKS).vega,
         lambda ql: _calculator(ql, CALL, *_GREEKS).vega(20 / 52)),
    Case("The Greeks of a call", "theta (a year)", "Hull, chapter 19", -4.31, 2,
         lambda: _bsm(CALL, *_GREEKS).theta,
         lambda ql: _calculator(ql, CALL, *_GREEKS).theta(49.0, 20 / 52)),
    Case("The Greeks of a call", "rho (per 1.00)", "Hull, chapter 19", 8.91, 2,
         lambda: _bsm(CALL, *_GREEKS).rho,
         lambda ql: _calculator(ql, CALL, *_GREEKS).rho(20 / 52)),
    Case("A put on oil futures (Black-76)", "price", "Hull, chapter 18", 1.12, 2,
         lambda: black76_value(PUT, forward=20, strike=20, time=4 / 12, rate=0.09,
                               volatility=0.25).price,
         lambda ql: ql.blackFormula(ql.Option.Put, 20.0, 20.0, 0.25 * math.sqrt(4 / 12),
                                    math.exp(-0.09 * 4 / 12))),
    Case("An implied volatility", "volatility", "Hull, chapter 15", 0.235, 3,
         lambda: bsm_implied_volatility(1.875, CALL, spot=21, strike=20, time=0.25, rate=0.10,
                                        dividend_yield=0.0),
         lambda ql: ql.blackFormulaImpliedStdDev(ql.Option.Call, 20.0, 21 * math.exp(0.025),
                                                 1.875, math.exp(-0.025), 0.0, 0.2, 1e-14,
                                                 200) / math.sqrt(0.25)),
    Case("An index option with a dividend yield", "price", "Hull, chapter 17", 51.83, 2,
         lambda: _bsm(CALL, 930, 900, 2 / 12, 0.08, 0.20, 0.03).price,
         lambda ql: _calculator(ql, CALL, 930, 900, 2 / 12, 0.08, 0.20, 0.03).value()),
    Case("A call with two cash dividends (escrowed)", "price", "Hull, chapter 15", 3.67, 2,
         lambda: _bsm(CALL, _ESCROWED, 40, 0.5, 0.09, 0.30).price,
         lambda ql: _calculator(ql, CALL, _ESCROWED, 40, 0.5, 0.09, 0.30).value()),
    Case("A two-step tree, European put", "price", "Hull, chapter 13 (p rounded to 0.6282)",
         4.1923, 4, lambda: _two_step(ExerciseStyle.EUROPEAN), None, compare=2),
    Case("A two-step tree, American put", "price", "Hull, chapter 13 (p rounded to 0.6282)",
         5.0894, 4, lambda: _two_step(ExerciseStyle.AMERICAN), None, compare=2),
    Case("An American put, CRR, 5 steps", "price", "Hull, Example 21.1", 4.49, 2,
         lambda: _crr(5), lambda ql: _ql_crr(ql, 5), tolerance=1e-3),
    Case("An American put, CRR, 30 steps", "price", "Hull, chapter 21", 4.263, 3,
         lambda: _crr(30), lambda ql: _ql_crr(ql, 30), tolerance=1e-3),
    Case("An American put, CRR, 50 steps", "price", "Hull, chapter 21", 4.272, 3,
         lambda: _crr(50), lambda ql: _ql_crr(ql, 50), tolerance=1e-3),
    Case("An American put, CRR, 100 steps", "price", "Hull, chapter 21", 4.278, 3,
         lambda: _crr(100), lambda ql: _ql_crr(ql, 100), tolerance=1e-3),
    Case("An American put with a known dividend, 5 steps", "price", "Hull, chapter 21", 4.44,
         2, lambda: _crr(5, spot=52.0), None),
    _haug_case(BarrierKind.DOWN_AND_OUT, CALL, 6.7924),
    _haug_case(BarrierKind.UP_AND_OUT, CALL, 2.3580),
    _haug_case(BarrierKind.DOWN_AND_IN, CALL, 4.0109),
    _haug_case(BarrierKind.UP_AND_IN, CALL, 8.4482),
    _haug_case(BarrierKind.DOWN_AND_OUT, PUT, 2.2947),
    _haug_case(BarrierKind.UP_AND_OUT, PUT, 5.4932),
    _haug_case(BarrierKind.DOWN_AND_IN, PUT, 6.5677),
    _haug_case(BarrierKind.UP_AND_IN, PUT, 3.3721),
    Case("A cash-or-nothing put (cash 10)", "price", "Haug, digital options", 2.6710, 4,
         lambda: cash_or_nothing_value(PUT, amount=10.0, **_DIGITAL_CASH),
         lambda ql: _ql_digital(ql, "cash")),
    Case("An asset-or-nothing put", "price", "Haug, digital options", 20.2069, 4,
         lambda: asset_or_nothing_value(PUT, **_DIGITAL_ASSET),
         lambda ql: _ql_digital(ql, "asset")),
    Case("A continuous geometric Asian put", "price", "Haug, Kemna and Vorst", 4.6922, 4,
         lambda: kemna_vorst_value(PUT, **_KV), lambda ql: _ql_kemna_vorst(ql)),
    Case("A discrete geometric Asian call, 12 fixings", "price", "QuantLib only", None, 6,
         _discrete_asian, lambda ql: _ql_discrete_asian(ql), tolerance=1e-12),
    Case("A floating-strike lookback call", "price", "QuantLib only (see below)", None, 6,
         lambda: lookback_value(CALL, LookbackStrike.FLOATING, extreme=100.0, strike=None,
                                **_LOOKBACK_FLOATING),
         lambda ql: _ql_lookback(ql, "floating"), tolerance=1e-10),
    Case("A fixed-strike lookback call", "price", "QuantLib only (see below)", None, 6,
         lambda: lookback_value(CALL, LookbackStrike.FIXED, extreme=100.0, strike=105.0,
                                **_LOOKBACK_FIXED),
         lambda ql: _ql_lookback(ql, "fixed"), tolerance=1e-10),
    Case("A put on a call (Geske)", "price", "Haug, compound options (see below)", 21.1965, 4,
         lambda: compound_value(PUT, CALL, **_GESKE), lambda ql: _ql_geske(ql), compare=2,
         tolerance=1e-5),
)  # fmt: skip
"""The published cases; ``decimals`` is how many the book prints."""


@dataclass(frozen=True)
class MonteCarloCase:
    """One Monte Carlo value of the textbook option, and QuantLib's engine for it."""

    name: str
    option_type: OptionType
    generator: Generator
    paths: int
    antithetic: bool
    control_variate: bool
    replications: int | None
    quantlib: bool  # False: QuantLib's engine gives no error estimate


MONTE_CARLO_SEED = 17
_TEXTBOOK = {"spot": 100.0, "strike": 100.0, "time": 1.0, "rate": 0.05, "dividend_yield": 0.0,
             "volatility": 0.20}  # fmt: skip
_MC_TODAY, _MC_EXPIRY = date(2026, 1, 2), date(2027, 1, 2)  # 365 days: one year, ACT/365F

MONTE_CARLO_CASES: tuple[MonteCarloCase, ...] = tuple(
    case
    for option, word in ((CALL, "call"), (PUT, "put"))
    for case in (
        MonteCarloCase(f"A {word}, pseudo-random, 65,536 paths", option, "pseudo", 65_536,
                       False, False, None, True),
        MonteCarloCase(f"A {word}, pseudo-random, antithetic, 65,536 paths", option, "pseudo",
                       65_536, True, False, None, True),
        MonteCarloCase(f"A {word}, Sobol, 16 x 65,536, control variate", option, "sobol",
                       65_536, False, True, 16, False),
    )
)  # fmt: skip
"""The Monte Carlo cases: S = K = 100, one year, r = 5 %, sigma = 20 %."""


def _ql_monte_carlo(ql: Any, case: MonteCarloCase) -> tuple[float, float]:
    """QuantLib's MCEuropeanEngine on the textbook option: its value and error estimate."""
    today = ql.Date(2, 1, 2026)
    ql.Settings.instance().evaluationDate = today
    counter = ql.Actual365Fixed()
    kind = ql.Option.Call if case.option_type is CALL else ql.Option.Put
    option = ql.VanillaOption(ql.PlainVanillaPayoff(kind, 100.0),
                              ql.EuropeanExercise(today + 365))  # fmt: skip
    process = ql.BlackScholesMertonProcess(
        ql.QuoteHandle(ql.SimpleQuote(100.0)),
        ql.YieldTermStructureHandle(ql.FlatForward(today, 0.0, counter)),
        ql.YieldTermStructureHandle(ql.FlatForward(today, 0.05, counter)),
        ql.BlackVolTermStructureHandle(ql.BlackConstantVol(today, ql.TARGET(), 0.20, counter)),
    )
    samples = case.paths // 2 if case.antithetic else case.paths  # QuantLib counts pairs
    option.setPricingEngine(ql.MCEuropeanEngine(process, "pseudorandom", timeSteps=1,
                                                requiredSamples=samples, seed=42,
                                                antitheticVariate=case.antithetic))  # fmt: skip
    return float(option.NPV()), float(option.errorEstimate())


def monte_carlo_rows(ql: Any) -> list[dict[str, object]]:
    """Return one row per Monte Carlo case: the closed form, ours with its error, QuantLib's."""
    market = Market(_MC_TODAY, 100.0, 0.20, FlatRate(0.05), None, DayCount.ACT_365F)
    out = []
    for case in MONTE_CARLO_CASES:
        contract = OptionContract(case.option_type, ExerciseStyle.EUROPEAN, 100.0, _MC_EXPIRY,
                                  "Textbook stock", "USD")  # fmt: skip
        ours = monte_carlo_value(contract, market, paths=case.paths, generator=case.generator,
                                 antithetic=case.antithetic,
                                 control_variate=case.control_variate,
                                 replications=case.replications,
                                 seed=MONTE_CARLO_SEED).price  # fmt: skip
        exact = bsm_value(case.option_type, **_TEXTBOOK).price
        theirs, error = _ql_monte_carlo(ql, case) if case.quantlib else (None, None)
        out.append({
            "case": case.name, "closed_form": exact, "ours": ours.value,
            "standard_error": ours.standard_error, "covered": ours.covers(exact, 0.9999),
            "quantlib": theirs, "quantlib_error": error,
            "error_ratio": None if error is None else ours.standard_error / error,
        })  # fmt: skip
    return out


DISCRETE_BARRIERS: tuple[tuple[str, OptionType, float, BarrierKind, float, int, int], ...] = (
    ("Down-and-out call", CALL, 100.0, BarrierKind.DOWN_AND_OUT, 85.0, 12, 524_288),
    ("Down-and-out call", CALL, 100.0, BarrierKind.DOWN_AND_OUT, 85.0, 50, 131_072),
    ("Down-and-out call", CALL, 100.0, BarrierKind.DOWN_AND_OUT, 85.0, 252, 32_768),
    ("Up-and-out call, struck below", CALL, 100.0, BarrierKind.UP_AND_OUT, 115.0, 12, 524_288),
    ("Up-and-out call, struck below", CALL, 100.0, BarrierKind.UP_AND_OUT, 115.0, 50, 131_072),
    ("Up-and-out call, struck below", CALL, 100.0, BarrierKind.UP_AND_OUT, 115.0, 252, 32_768),
)  # fmt: skip
"""Hand example 9's market (S = 100, sigma = 30 %, r = 10 %, 73 days: 0.2 years): name, type,
strike, barrier, level, dates and paths (as many as the limit on numbers allows)."""
_DISCRETE_EXPIRY = date(2026, 3, 16)


def discrete_barrier_rows() -> list[dict[str, object]]:
    """Return one row per barrier watched on dates: continuous, BGK, exact Monte Carlo."""
    market = Market(_MC_TODAY, 100.0, 0.30, FlatRate(0.10), None, DayCount.ACT_365F)
    out = []
    for name, option, strike, kind, level, dates, paths in DISCRETE_BARRIERS:
        watched, continuous = (
            OptionContract(option, ExerciseStyle.EUROPEAN, strike, _DISCRETE_EXPIRY,
                           "Textbook stock", "USD", barrier=barrier)
            for barrier in (Barrier(kind, level, monitoring=dates), Barrier(kind, level))
        )  # fmt: skip
        exact = exotic_monte_carlo_value(watched, market, paths=paths, generator="pseudo",
                                         antithetic=True, control_variate=True,
                                         replications=None,
                                         seed=MONTE_CARLO_SEED).price  # fmt: skip
        bgk = exotic_value(watched, market).price
        out.append({
            "case": f"{name} at {level:g}", "dates": dates,
            "continuous": exotic_value(continuous, market).price, "bgk": bgk,
            "monte_carlo": exact.value, "standard_error": exact.standard_error,
            "paths": paths, "gap": (bgk - exact.value) / exact.standard_error,
        })  # fmt: skip
    return out


SVI_SLICES = (
    ("Vogt's slice", "Gatheral and Jacquier 2014, Example 3.1",
     SviSlice(time=1.0, a=-0.0410, b=0.1331, m=0.3586, rho=0.3060, sigma=0.4153)),
    ("SSVI slice", "note 17.5, hand example 2",
     ssvi_slice(1.0, 0.04, SsviParameters(rho=-0.6, eta=1.0, gamma=0.4))),
    ("SSVI slice, short and skewed up", "ours",
     ssvi_slice(0.25, 0.0121, SsviParameters(rho=0.3, eta=1.2, gamma=0.5))),
)  # fmt: skip
"""Name, source and slice of each SVI case."""
_SVI_FORWARD = 103.0
_SVI_STRIKES = np.linspace(40.0, 260.0, 45)
_SVI_GRID = np.linspace(-3.0, 3.0, 6001)


def svi_rows(ql: Any) -> list[dict[str, object]]:
    """Return one row per SVI slice: its gap to QuantLib's and its butterfly check."""
    out = []
    for name, source, piece in SVI_SLICES:
        order = [piece.a, piece.b, piece.sigma, piece.rho, piece.m]  # QuantLib's order
        section = ql.SviSmileSection(piece.time, _SVI_FORWARD, order)
        ours = piece.implied_volatility(np.log(_SVI_STRIKES / _SVI_FORWARD))
        theirs = np.array([section.volatility(float(k)) for k in _SVI_STRIKES])
        check = butterfly_check(piece, _SVI_GRID)
        out.append({
            "case": name, "source": source, "time": piece.time,
            "parameters": (piece.a, piece.b, piece.m, piece.rho, piece.sigma),
            "largest_gap": float(np.max(np.abs(ours - theirs))), "minimum": check.minimum,
            "at": check.at, "left_wing": check.left_wing, "right_wing": check.right_wing,
            "passed": check.passed,
        })  # fmt: skip
    return out


_LOCAL_TIMES = (73 / 365, 146 / 365, 1.0, 2.0)
_LOCAL_VOLS = (0.22, 0.21, 0.2, 0.2)
_LOCAL_GRID = 800
_QL_GRID = 200
_LOCAL_PATHS = 100_000
_LOCAL_STEPS = 200
LOCAL_POINTS = tuple((t, k) for t in (0.1, 0.75, 1.5) for k in (80.0, 100.0, 120.0))
"""(Time, strike) of each point where local volatility is compared."""
LOCAL_CONTRACTS = (
    ("Call", OptionType.CALL, 100.0, None),
    ("Put", OptionType.PUT, 90.0, None),
    ("Call", OptionType.CALL, 120.0, None),
    ("Down-and-out call", OptionType.CALL, 100.0, (BarrierKind.DOWN_AND_OUT, 85.0)),
    ("Up-and-out call", OptionType.CALL, 100.0, (BarrierKind.UP_AND_OUT, 130.0)),
    ("Down-and-in call", OptionType.CALL, 100.0, (BarrierKind.DOWN_AND_IN, 85.0)),
)
"""Name, type, strike and barrier of each one-year contract valued under local volatility."""


def local_model() -> LocalVolatility:
    """Return the local volatility of the example: SSVI on four expiries, r 3 %, q 1 %."""
    parameters = SsviParameters(rho=-0.6, eta=1.0, gamma=0.4)
    surface = VolSurface(
        tuple(
            ssvi_slice(t, v * v * t, parameters)
            for t, v in zip(_LOCAL_TIMES, _LOCAL_VOLS, strict=True)
        )
    )
    return LocalVolatility.flat_carry(surface, spot=100.0, rate=0.03, dividend_yield=0.01)


def _ql_local(ql: Any, model: LocalVolatility) -> tuple[Any, Any, Any]:
    """Return QuantLib's process, its ``LocalVolSurface`` and today, from our volatilities."""
    today = ql.Date(5, 1, 2026)
    ql.Settings.instance().evaluationDate = today
    days = range(1, 731)
    strikes = np.exp(np.linspace(math.log(10.0), math.log(1000.0), 601))
    matrix = ql.Matrix(strikes.size, len(days))
    for j, day in enumerate(days):
        for i, vol in enumerate(model.implied_volatility(strikes, day / 365)):
            matrix[i][j] = float(vol)
    counter = ql.Actual365Fixed()
    black = ql.BlackVarianceSurface(today, ql.NullCalendar(), [today + d for d in days],
                                    [float(k) for k in strikes], matrix, counter)  # fmt: skip
    black.setInterpolation("bicubic")
    black.enableExtrapolation()
    rates = ql.YieldTermStructureHandle(ql.FlatForward(today, 0.03, counter))
    dividends = ql.YieldTermStructureHandle(ql.FlatForward(today, 0.01, counter))
    handle = ql.BlackVolTermStructureHandle(black)
    process = ql.BlackScholesMertonProcess(ql.QuoteHandle(ql.SimpleQuote(100.0)), dividends,
                                           rates, handle)  # fmt: skip
    return process, ql.LocalVolSurface(handle, rates, dividends, 100.0), today


def _ql_local_value(ql: Any, process: Any, today: Any, kind: OptionType, strike: float,
                    barrier: tuple[BarrierKind, float] | None) -> float:  # fmt: skip
    payoff = ql.PlainVanillaPayoff(ql.Option.Call if kind is OptionType.CALL else ql.Option.Put,
                                   strike)  # fmt: skip
    exercise = ql.EuropeanExercise(today + 365)
    scheme = ql.FdmSchemeDesc.CrankNicolson()
    if barrier is None:
        option = ql.VanillaOption(payoff, exercise)
        option.setPricingEngine(ql.FdBlackScholesVanillaEngine(process, _QL_GRID, _QL_GRID, 0,
                                                               scheme, True))  # fmt: skip
    else:
        types = {BarrierKind.DOWN_AND_OUT: ql.Barrier.DownOut,
                 BarrierKind.UP_AND_OUT: ql.Barrier.UpOut,
                 BarrierKind.DOWN_AND_IN: ql.Barrier.DownIn}  # fmt: skip
        option = ql.BarrierOption(types[barrier[0]], barrier[1], 0.0, payoff, exercise)
        option.setPricingEngine(ql.FdBlackScholesBarrierEngine(process, _QL_GRID, _QL_GRID, 0,
                                                               scheme, True))  # fmt: skip
    return float(option.NPV())


@functools.cache
def local_vol_rows(ql: Any) -> tuple[tuple[dict[str, object], ...], tuple[dict[str, object], ...]]:
    """Return the local-volatility points and the contracts valued under it (computed once)."""
    model = local_model()
    process, local, today = _ql_local(ql, model)
    points: tuple[dict[str, object], ...] = tuple(
        {"time": t, "strike": k, "ours": float(model.volatility(k, t)),
         "quantlib": float(local.localVol(t, k, True))}
        for t, k in LOCAL_POINTS
    )  # fmt: skip
    contracts = []
    for i, (name, kind, strike, barrier) in enumerate(LOCAL_CONTRACTS):
        grid = local_vol_grid(
            kind,
            model=model,
            strike=strike,
            time=1.0,
            spot_steps=_LOCAL_GRID,
            time_steps=_LOCAL_GRID,
            barrier=barrier,
            vega=False,
        ).price
        row: dict[str, object] = {"case": name, "kind": kind, "strike": strike,
                                  "barrier": barrier, "ours": grid,
                                  "quantlib": _ql_local_value(ql, process, today, kind, strike,
                                                              barrier)}  # fmt: skip
        if barrier is None:
            implied = float(model.implied_volatility(strike, 1.0))
            row["exact"] = bsm_value(kind, spot=100.0, strike=strike, time=1.0, rate=0.03,
                                     dividend_yield=0.01, volatility=implied).price  # fmt: skip
            row["implied"] = implied
            row["recovered"] = bsm_implied_volatility(
                grid, kind, spot=100.0, strike=strike, time=1.0, rate=0.03, dividend_yield=0.01
            )
            run = local_vol_monte_carlo(
                kind,
                model=model,
                strike=strike,
                time=1.0,
                paths=_LOCAL_PATHS,
                steps=_LOCAL_STEPS,
                rng=np.random.default_rng([MONTE_CARLO_SEED, i]),
            )
            row["monte_carlo"] = run.price.value
            row["standard_error"] = run.price.standard_error
            row["bias"] = run.bias.value
            row["bias_error"] = run.bias.standard_error
        contracts.append(row)
    return points, tuple(contracts)


_FO = HestonParameters(v0=0.0175, kappa=1.5768, theta=0.0398, sigma=0.5751, rho=-0.5711)
_SMILE = HestonParameters(v0=0.04, kappa=1.5, theta=0.04, sigma=0.5, rho=-0.7)
HESTON_CASES = (
    ("Fang and Oosterlee", "2008, §5.2", _FO, 1.0, 100.0, 5.785155435),
    ("Fang and Oosterlee", "2008, §5.2", _FO, 10.0, 100.0, 22.318945791474590),
    ("Andersen's case I", "note 17.6, example 3",
     HestonParameters(v0=0.04, kappa=0.5, theta=0.04, sigma=1.0, rho=-0.9), 10.0, 100.0, None),
    ("Andersen's case II", "note 17.6, example 3",
     HestonParameters(v0=0.04, kappa=0.3, theta=0.04, sigma=0.9, rho=-0.5), 15.0, 100.0, None),
    ("Andersen's case III", "note 17.6, example 3",
     HestonParameters(v0=0.09, kappa=1.0, theta=0.09, sigma=1.0, rho=-0.3), 5.0, 100.0, None),
    ("A skewed smile", "note 17.6, example 4", _SMILE, 1.0, 80.0, None),
    ("A skewed smile", "note 17.6, example 4", _SMILE, 1.0, 120.0, None),
)  # fmt: skip
"""Name, source, parameters, years, strike and printed value (None: none confirmed yet).

Each is a call on a spot of 100 with no rate and no dividends. The printed values are Carr and
Madan's with 2^18 points, given to the digits shown.
"""


def _ql_heston(ql: Any, parameters: HestonParameters, years: float, strike: float,
               engine: str) -> float:  # fmt: skip
    today = ql.Date(2, 1, 2026)
    ql.Settings.instance().evaluationDate = today
    counter = ql.Actual365Fixed()
    flat = ql.YieldTermStructureHandle(ql.FlatForward(today, 0.0, counter))
    process = ql.HestonProcess(flat, flat, ql.QuoteHandle(ql.SimpleQuote(100.0)), parameters.v0,
                               parameters.kappa, parameters.theta, parameters.sigma,
                               parameters.rho)  # fmt: skip
    model = ql.HestonModel(process)
    option = ql.VanillaOption(ql.PlainVanillaPayoff(ql.Option.Call, strike),
                              ql.EuropeanExercise(today + round(years * 365)))  # fmt: skip
    if engine == "analytic":
        option.setPricingEngine(ql.AnalyticHestonEngine(model, 1e-14, 100000))
    else:
        option.setPricingEngine(ql.COSHestonEngine(model))  # its defaults: L = 16, N = 200
    return float(option.NPV())


def heston_rows(ql: Any) -> list[dict[str, object]]:
    """Return one row per Heston case: ours by COS and by Lewis, QuantLib's two engines."""
    out = []
    for name, source, parameters, years, strike, printed in HESTON_CASES:
        cos = heston_cos(CALL, forward=100.0, strikes=[strike], time=years, discount=1.0,
                         parameters=parameters)  # fmt: skip
        lewis = heston_lewis(CALL, forward=100.0, strike=strike, time=years, discount=1.0,
                             parameters=parameters)  # fmt: skip
        out.append({
            "case": name, "source": source, "time": years, "strike": strike, "printed": printed,
            "parameters": (parameters.v0, parameters.kappa, parameters.theta, parameters.sigma,
                           parameters.rho),
            "feller_gap": parameters.feller_gap, "cos": float(cos.price[0]),
            "terms": cos.terms, "lewis": lewis.price,
            "analytic": _ql_heston(ql, parameters, years, strike, "analytic"),
            "quantlib_cos": _ql_heston(ql, parameters, years, strike, "cos"),
        })  # fmt: skip
    return out


_CASE_I = HestonParameters(v0=0.04, kappa=0.5, theta=0.04, sigma=1.0, rho=-0.9)
_CASE_III = HestonParameters(v0=0.09, kappa=1.0, theta=0.09, sigma=1.0, rho=-0.3)
_LEWIS_I = 13.084670  # note 17.6, example 3: case I, K = 100
HESTON_PATHS = 2**16
HESTON_SEED = 17
ANDERSEN_TABLE_2 = {
    "euler": ((1.0, -6.394, 0.029), (0.5, -3.685, 0.021), (0.25, -2.048, 0.017)),
    "qe": ((1.0, -1.022, 0.013), (0.5, -0.311, 0.013), (0.25, -0.049, 0.013)),
    "qe_m": ((1.0, -0.233, 0.013), (0.5, -0.133, 0.013), (0.25, -0.002, 0.013)),
}
"""Andersen (2006), Table 2, case I at K = 100: (step, e = C - C_hat, its standard error),
from 10^6 paths. Euler is full truncation; QE and QE-M use central weights."""


def _heston_contract(years: int, kind: OptionType = CALL, strike: float = 100.0,
                     barrier: Barrier | None = None) -> OptionContract:  # fmt: skip
    return OptionContract(option_type=kind, style=ExerciseStyle.EUROPEAN, strike=strike,
                          expiry=date(2026, 1, 2) + timedelta(days=365 * years),
                          underlying="Test", currency="EUR", barrier=barrier)  # fmt: skip


def _heston_market(rate: float, dividend: float) -> Market:
    return Market(valuation_date=date(2026, 1, 2), spot=100.0, volatility=0.2,
                  rates=FlatRate(rate), dividends=DividendYield(dividend),
                  day_count=DayCount.ACT_365F)  # fmt: skip


def andersen_rows() -> list[dict[str, object]]:
    """Return Andersen's Table 2 (case I, K = 100) beside ours, by scheme and step.

    Each run of ``steps`` steps gives two steps of the table: its own and, from its coarse
    run on the same numbers, twice it.
    """
    out = []
    for scheme, printed in ANDERSEN_TABLE_2.items():
        runs = {}
        for steps in (20, 40):
            value = heston_monte_carlo(
                _heston_contract(10), _heston_market(0.0, 0.0), _CASE_I,
                scheme=scheme,  # type: ignore[arg-type]
                steps=steps, paths=HESTON_PATHS, antithetic=True, control_variate=False,
                seed=HESTON_SEED,
            )  # fmt: skip
            runs[10.0 / steps] = value.plain
            runs.setdefault(20.0 / steps, value.coarse)
        for step, bias, error in printed:
            ours = runs[step]
            out.append({"scheme": scheme, "step": step, "printed": bias, "printed_error": error,
                        "ours": _LEWIS_I - ours.value,
                        "ours_error": ours.standard_error})  # fmt: skip
    return out


def _ql_heston_process(ql: Any, parameters: HestonParameters, rate: float,
                       dividend: float) -> tuple[Any, Any]:  # fmt: skip
    today = ql.Date(2, 1, 2026)
    ql.Settings.instance().evaluationDate = today
    counter = ql.Actual365Fixed()
    process = ql.HestonProcess(
        ql.YieldTermStructureHandle(ql.FlatForward(today, rate, counter)),
        ql.YieldTermStructureHandle(ql.FlatForward(today, dividend, counter)),
        ql.QuoteHandle(ql.SimpleQuote(100.0)), parameters.v0, parameters.kappa,
        parameters.theta, parameters.sigma, parameters.rho,
    )  # fmt: skip
    return process, today


def heston_path_rows(ql: Any) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Return QE-M beside QuantLib's Monte Carlo, and a barrier beside QuantLib's grid.

    The vanillas are Andersen's case III at five years (rate 2 %, yield 1 %), 20 steps, ours
    with 2^15 paths and QuantLib's with as many. The barrier is a down-and-out call at 80 on
    the smile of note 17.6, example 4, watched continuously, ours by QE-M with the bridge.
    """
    process, today = _ql_heston_process(ql, _CASE_III, 0.02, 0.01)
    vanillas = []
    for kind, strike in ((CALL, 100.0), (PUT, 80.0)):
        ours = heston_monte_carlo(_heston_contract(5, kind, strike), _heston_market(0.02, 0.01),
                                  _CASE_III, scheme="qe_m", steps=20, paths=2**15,
                                  antithetic=False, control_variate=False,
                                  seed=HESTON_SEED)  # fmt: skip
        ql_kind = ql.Option.Call if kind is CALL else ql.Option.Put
        option = ql.VanillaOption(ql.PlainVanillaPayoff(ql_kind, strike),
                                  ql.EuropeanExercise(today + 365 * 5))  # fmt: skip
        engine = ql.MCEuropeanHestonEngine(process, "pseudorandom", timeSteps=20,
                                           requiredSamples=2**15, seed=42)  # fmt: skip
        option.setPricingEngine(engine)
        vanillas.append({"kind": kind.value, "strike": strike, "cos": ours.vanilla,
                         "ours": ours.price.value, "ours_error": ours.price.standard_error,
                         "quantlib": option.NPV(),
                         "quantlib_error": option.errorEstimate()})  # fmt: skip
    process, today = _ql_heston_process(ql, _SMILE, 0.02, 0.01)
    option = ql.BarrierOption(ql.Barrier.DownOut, 80.0, 0.0,
                              ql.PlainVanillaPayoff(ql.Option.Call, 100.0),
                              ql.EuropeanExercise(today + 365))  # fmt: skip
    option.setPricingEngine(ql.FdHestonBarrierEngine(ql.HestonModel(process), 200, 200, 100))
    grid = option.NPV()
    barriers = []
    for steps in (4, 16, 64):
        value = heston_monte_carlo(
            _heston_contract(1, barrier=Barrier(BarrierKind.DOWN_AND_OUT, 80.0)),
            _heston_market(0.02, 0.01), _SMILE, scheme="qe_m", steps=steps, paths=HESTON_PATHS,
            antithetic=True, control_variate=True, seed=HESTON_SEED,
        )  # fmt: skip
        barriers.append({"steps": steps, "plain": value.plain.value,
                         "plain_error": value.plain.standard_error, "price": value.price.value,
                         "price_error": value.price.standard_error, "bias": value.bias.value,
                         "bias_error": value.bias.standard_error, "grid": grid})  # fmt: skip
    return vanillas, barriers


_CASE_II = HestonParameters(v0=0.04, kappa=0.3, theta=0.04, sigma=0.9, rho=-0.5)
HESTON_GRID_CASES = (
    ("Fang and Oosterlee", _FO, 1.0),
    ("Andersen, case I", _CASE_I, 10.0),
    ("Andersen, case II", _CASE_II, 15.0),
    ("Andersen, case III", _CASE_III, 5.0),
    ("Feller holds", HestonParameters(v0=0.04, kappa=3.0, theta=0.06, sigma=0.3, rho=-0.5), 1.0),
)
HESTON_GRID_TRIALS = 300
_KNOCK_OUTS = (
    ("Down-and-out call", CALL, BarrierKind.DOWN_AND_OUT, 100.0, 90.0),
    ("Up-and-out put", PUT, BarrierKind.UP_AND_OUT, 100.0, 120.0),
    ("Up-and-out call", CALL, BarrierKind.UP_AND_OUT, 100.0, 120.0),
    ("Down-and-out put", PUT, BarrierKind.DOWN_AND_OUT, 105.0, 85.0),
)


def _on_grid(parameters: HestonParameters, n: int, kind: OptionType = CALL,
             strike: float = 100.0, time: float = 1.0, rate: float = 0.0, dividend: float = 0.0,
             barrier: tuple[BarrierKind, float] | None = None, time_steps: int | None = None,
             scheme: AdiScheme = "hundsdorfer_verwer") -> float:  # fmt: skip
    """Return Heston's value on n steps in the spot, half as many in the variance and in time."""
    return heston_grid(kind, spot=100.0, strike=strike, time=time, rate=rate,
                       dividend_yield=dividend, parameters=parameters, spot_steps=n,
                       variance_steps=n // 2, time_steps=time_steps or n // 2, scheme=scheme,
                       barrier=barrier).price  # fmt: skip


def _lewis(parameters: HestonParameters, kind: OptionType, strike: float, time: float = 1.0,
           rate: float = 0.0, dividend: float = 0.0) -> float:  # fmt: skip
    return heston_lewis(kind, forward=100.0 * math.exp((rate - dividend) * time), strike=strike,
                        time=time, discount=math.exp(-rate * time),
                        parameters=parameters).price  # fmt: skip


def _reflected(parameters: HestonParameters, kind: OptionType, down: bool, strike: float,
               level: float) -> float:  # fmt: skip
    """Return a knock-out's exact value at rho = 0 and r = q = 0, one year, spot 100.

    Given the variance's path the spot is symmetric, so V = E[f(S)] - E[(S/H) f(H^2/S)].
    """
    k, h, image = strike, level, level**2 / strike

    def value(option: OptionType, at: float) -> float:
        return _lewis(parameters, option, at)

    if (kind is CALL) == down:  # out of the money at the barrier: no jump in the payoff
        return value(kind, k) - k / h * value(PUT if kind is CALL else CALL, image)
    step = 1e-3
    above = -(value(CALL, h + step) - value(CALL, h - step)) / (2 * step)  # P(S_T > H)
    beyond, sign = (above, 1.0) if kind is CALL else (1 - above, -1.0)
    return (value(kind, k) - (1 - k / h) * value(kind, h) - 2 * sign * (h - k) * beyond
            - k / h * value(kind, image))  # fmt: skip


def heston_grid_rows() -> list[dict[str, object]]:
    """Return an at-the-money call's error on three grids, for five sets of parameters."""
    out = []
    for name, parameters, time in HESTON_GRID_CASES:
        exact = _lewis(parameters, CALL, 100.0, time)
        errors = [_on_grid(parameters, n, time=time) - exact for n in (50, 100, 200)]
        out.append({"case": name, "time": time, "exact": exact, "errors": errors})
    return out


def heston_grid_time_rows() -> list[dict[str, object]]:
    """Return each scheme's error in time alone: 200 x 100 in space, against 800 time steps."""
    out: list[dict[str, object]] = []
    for scheme in ADI_SCHEMES:
        finest = _on_grid(_FO, 200, time_steps=800, scheme=scheme)
        errors = [abs(_on_grid(_FO, 200, time_steps=steps, scheme=scheme) - finest)
                  for steps in (25, 50, 100)]  # fmt: skip
        out.append({"scheme": scheme, "errors": errors})
    return out


def heston_grid_barrier_rows(ql: Any) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Return knock-outs beside their exact values, and two beside QuantLib's grid.

    The exact values need rho = 0 and r = q; the two others have Fang and Oosterlee's
    correlation, a rate of 3 % and a yield of 1 %, and no exact value.
    """
    flat = replace(_FO, rho=0.0)
    exact_rows = []
    for name, kind, barrier, strike, level in _KNOCK_OUTS:
        exact = _reflected(flat, kind, barrier is BarrierKind.DOWN_AND_OUT, strike, level)
        errors = [_on_grid(flat, n, kind, strike, barrier=(barrier, level)) - exact
                  for n in (50, 100, 200)]  # fmt: skip
        exact_rows.append({"contract": name, "strike": strike, "level": level, "exact": exact,
                           "errors": errors})  # fmt: skip
    process, today = _ql_heston_process(ql, _FO, 0.03, 0.01)
    engine_kinds = {BarrierKind.DOWN_AND_OUT: ql.Barrier.DownOut,
                    BarrierKind.UP_AND_OUT: ql.Barrier.UpOut}  # fmt: skip
    others = []
    for name, kind, barrier, strike, level in (_KNOCK_OUTS[0], _KNOCK_OUTS[2]):
        option = ql.BarrierOption(engine_kinds[barrier], level, 0.0,
                                  ql.PlainVanillaPayoff(ql.Option.Call, strike),
                                  ql.EuropeanExercise(today + 365))  # fmt: skip
        theirs = []
        for n in (100, 200):
            option.setPricingEngine(
                ql.FdHestonBarrierEngine(ql.HestonModel(process), n // 2, n, n // 2)
            )
            theirs.append(option.NPV())
        ours = [_on_grid(_FO, n, kind, strike, 1.0, 0.03, 0.01, (barrier, level))
                for n in (100, 200)]  # fmt: skip
        others.append({"contract": name, "level": level, "ours": ours, "quantlib": theirs})
    return exact_rows, others


@functools.cache
def heston_grid_trials() -> dict[str, float]:
    """Return how often the measured error covers the true one, on random European options.

    Each is valued on 100 x 50 x 50 steps. The tolerance is the one of 17.2, three times the
    largest change of the value from a quarter to twice the steps, without the change on a wider
    grid, which can only enlarge it.
    """
    rng = np.random.default_rng(211)
    shares, errors = [], []
    for _ in range(HESTON_GRID_TRIALS):
        parameters = HestonParameters(
            v0=rng.uniform(0.005, 0.25),
            kappa=math.exp(rng.uniform(math.log(0.2), math.log(8))),
            theta=rng.uniform(0.01, 0.16),
            sigma=math.exp(rng.uniform(math.log(0.02), math.log(1.5))),
            rho=rng.uniform(-0.95, 0.5),
        )
        time = math.exp(rng.uniform(math.log(0.05), math.log(10)))
        rate, dividend = rng.uniform(-0.01, 0.06), rng.uniform(0, 0.04)
        width = 1.5 * math.sqrt(parameters.theta * time)
        strike = 100.0 * math.exp(rng.uniform(-1, 1) * width)
        kind = CALL if rng.integers(2) else PUT
        exact = _lewis(parameters, kind, strike, time, rate, dividend)
        values = [_on_grid(parameters, n, kind, strike, time, rate, dividend)
                  for n in (25, 50, 100, 200)]  # fmt: skip
        tolerance = 3 * max(abs(b - a) for a, b in itertools.pairwise(values)) + 1e-6
        errors.append(abs(values[2] - exact))
        shares.append(errors[-1] / tolerance)
    return {"trials": float(len(shares)), "covered": float(sum(share <= 1 for share in shares)),
            "largest_share": max(shares), "median_error": float(np.median(errors)),
            "largest_error": max(errors)}  # fmt: skip


AMERICAN_PUTS = {  # v0: the values at spots 8 to 12, Ikonen-Toivanen's and Zvan-Forsyth-Vetzal's
    0.0625: ((2.0000, 1.1076, 0.5199, 0.2135, 0.0820), (2.0000, 1.1076, 0.5202, 0.2138, 0.0821)),
    0.25: ((2.0785, 1.3336, 0.7959, 0.4482, 0.2427), (2.0784, 1.3337, 0.7961, 0.4483, 0.2428)),
}
_TABLE_5 = (  # Haentjens and in 't Hout: parameters, rate, days, the put printed at S = K = 100
    ("A: 1 year", HestonParameters(v0=0.05, kappa=3.0, theta=0.12, sigma=0.04, rho=0.6),
     0.01, 365, 11.9442),
    ("B: 3 years", HestonParameters(v0=0.05, kappa=0.6067, theta=0.0707, sigma=0.2928,
                                    rho=-0.7571), 0.03, 1095, 12.4326),
    ("C: a quarter", HestonParameters(v0=0.05, kappa=2.5, theta=0.06, sigma=0.5, rho=-0.1),
     0.0507, 91, 3.9235),
    ("F: 5 years", HestonParameters(v0=0.05, kappa=1.0, theta=0.09, sigma=1.0, rho=-0.3),
     0.03, 1825, 15.6696),
)  # fmt: skip
HESTON_AMERICAN_TRIALS = 100


def _american(parameters: HestonParameters, n: int, kind: OptionType, spot: float, strike: float,
              time: float, rate: float, dividend: float,
              dates: int | None = None) -> float:  # fmt: skip
    """Return an American value on n steps in the spot, half as many in the variance and time.

    The variance takes at least 10 steps, as in the lab.
    """
    return heston_grid(kind, spot=spot, strike=strike, time=time, rate=rate,
                       dividend_yield=dividend, parameters=parameters, spot_steps=n,
                       variance_steps=max(n // 2, 10),
                       time_steps=n // 2 if dates is None else 8 * dates,
                       scheme="hundsdorfer_verwer", exercise=ExerciseStyle.AMERICAN,
                       exercise_dates=dates).price  # fmt: skip


def heston_american_puts() -> dict[float, tuple[float, ...]]:
    """Return our values of the ten standard puts."""
    return {v0: tuple(_american(HestonParameters(v0=v0, kappa=5.0, theta=0.16, sigma=0.9, rho=0.1),
                                200, PUT, spot, 10.0, 0.25, 0.10, 0.0)
                      for spot in (8.0, 9.0, 10.0, 11.0, 12.0))
            for v0 in AMERICAN_PUTS}  # fmt: skip


def _mirrored(p: HestonParameters) -> HestonParameters:
    kappa = p.kappa - p.rho * p.sigma
    return HestonParameters(v0=p.v0, kappa=kappa, theta=p.kappa * p.theta / kappa, sigma=p.sigma,
                            rho=-p.rho)  # fmt: skip


def heston_american_limits() -> list[dict[str, object]]:
    """Return the cases whose value another method gives."""
    still = HestonParameters(v0=0.16, kappa=2.0, theta=0.16, sigma=0.0, rho=0.0)
    hull = crank_nicolson(PUT, ExerciseStyle.AMERICAN, spot=50.0, strike=50.0, time=5 / 12,
                          rate=0.1, dividend_yield=0.0, volatility=0.4, spot_steps=800,
                          time_steps=800).price  # fmt: skip
    swapped = _mirrored(_FO)
    ladder = (50, 100, 200)
    return [
        {"contract": "Put, sigma = 0, S = K = 50",
         "ours": [_american(still, n, PUT, 50.0, 50.0, 5 / 12, 0.1, 0.0) for n in ladder],
         "other": hull, "source": "17.2's grid in one dimension"},
        {"contract": "Call, r = 5 %, q = 0",
         "ours": [_american(_FO, n, CALL, 100.0, 100.0, 1.0, 0.05, 0.0) for n in ladder],
         "other": _lewis(_FO, CALL, 100.0, 1.0, 0.05), "source": "Lewis: never exercised early"},
        {"contract": "Put, K = 105, r = 5 %, q = 2 %",
         "ours": [_american(_FO, n, PUT, 100.0, 105.0, 1.0, 0.05, 0.02) for n in ladder],
         "other": _american(swapped, 200, CALL, 105.0, 100.0, 1.0, 0.02, 0.05),
         "source": "the mirrored call"},
        {"contract": "Call, K = 100, r = 2 %, q = 6 %",
         "ours": [_american(_FO, n, CALL, 100.0, 100.0, 1.0, 0.02, 0.06) for n in ladder],
         "other": _american(swapped, 200, PUT, 100.0, 100.0, 1.0, 0.06, 0.02),
         "source": "the mirrored put"},
    ]  # fmt: skip


def heston_american_printed(ql: Any) -> list[dict[str, object]]:
    """Return four printed puts beside ours and the limit in time of QuantLib's grid."""
    out: list[dict[str, object]] = []
    for name, parameters, rate, days, printed in _TABLE_5:
        process, today = _ql_heston_process(ql, parameters, rate, 0.0)
        option = ql.VanillaOption(ql.PlainVanillaPayoff(ql.Option.Put, 100.0),
                                  ql.AmericanExercise(today, today + days))  # fmt: skip
        theirs = []
        for steps in (200, 400):
            option.setPricingEngine(ql.FdHestonVanillaEngine(
                ql.HestonModel(process), steps, 200, 100, 0,
                ql.FdmSchemeDesc.Hundsdorfer()))  # fmt: skip
            theirs.append(option.NPV())
        ours = _american(parameters, 200, PUT, 100.0, 100.0, days / 365, rate, 0.0)
        out.append({"case": name, "printed": printed, "ours": ours,
                    "quantlib": 2 * theirs[1] - theirs[0]})  # fmt: skip
    return out


def heston_american_paths() -> list[dict[str, object]]:
    """Return the low and the high estimate on paths beside the grid with the same dates."""
    standard = HestonParameters(v0=0.0625, kappa=5.0, theta=0.16, sigma=0.9, rho=0.1)
    cases = (("Put, r = 5 %, q = 0", _FO, PUT, 0.05, 0.0),
             ("Call, r = 2 %, q = 6 %", _FO, CALL, 0.02, 0.06),
             ("Put, the standard parameters, r = 10 %", standard, PUT, 0.10, 0.0))  # fmt: skip
    out: list[dict[str, object]] = []
    for name, parameters, kind, rate, dividend in cases:
        contract = replace(_heston_contract(1, kind), style=ExerciseStyle.AMERICAN)
        found = heston_least_squares(
            contract, _heston_market(rate, dividend), parameters, exercise_dates=25,
            steps_per_date=2, paths=HESTON_PATHS, outer_paths=500, inner_paths=200, scheme="qe_m",
            antithetic=True, control_variate=True, seed=HESTON_SEED,
        )  # fmt: skip
        out.append({"contract": name, "european": found.vanilla, "low": found.low.value,
                    "low_error": found.low.standard_error, "high": found.high.value,
                    "high_error": found.high.standard_error,
                    "grid": _american(parameters, 200, kind, 100.0, 100.0, found.time, rate,
                                      dividend, 25)})  # fmt: skip
    return out


@functools.cache
def heston_american_trials() -> dict[str, float]:
    """Return how often the measured error covers the true one, on random American options.

    Each is valued on 50 x 25 x 25 steps, and the true value is the one on 200 x 100 x 100.
    """
    rng = np.random.default_rng(212)
    shares, errors = [], []
    for _ in range(HESTON_AMERICAN_TRIALS):
        parameters = HestonParameters(
            v0=rng.uniform(0.01, 0.2), kappa=math.exp(rng.uniform(math.log(0.3), math.log(6))),
            theta=rng.uniform(0.01, 0.16), sigma=math.exp(rng.uniform(math.log(0.05),
                                                                      math.log(1.2))),
            rho=rng.uniform(-0.9, 0.4),
        )  # fmt: skip
        time = math.exp(rng.uniform(math.log(0.05), math.log(5)))
        rate, dividend = rng.uniform(0, 0.08), rng.uniform(0, 0.08)
        strike = 100.0 * math.exp(rng.uniform(-1, 1) * math.sqrt(parameters.theta * time))
        kind = CALL if rng.integers(2) else PUT
        values = [_american(parameters, n, kind, 100.0, strike, time, rate, dividend)
                  for n in (12, 25, 50, 100)]  # fmt: skip
        exact = _american(parameters, 200, kind, 100.0, strike, time, rate, dividend)
        tolerance = 3 * max(abs(b - a) for a, b in itertools.pairwise(values)) + 1e-6
        errors.append(abs(values[2] - exact))
        shares.append(errors[-1] / tolerance)
    return {"trials": float(len(shares)), "covered": float(sum(share <= 1 for share in shares)),
            "largest_share": max(shares), "median_error": float(np.median(errors)),
            "largest_error": max(errors)}  # fmt: skip


BATES_SPOTS = (80.0, 90.0, 100.0, 110.0, 120.0)
BATES_CALLS = (  # Briani and others: years, sigma, rho, their values at BATES_SPOTS
    (0.5, 0.4, -0.5, (1.1293, 3.3284, 7.5210, 13.6923, 21.3174)),
    (0.5, 0.4, 0.5, (1.4760, 3.6862, 7.6223, 13.4791, 20.9616)),
    (5.0, 0.7, -0.5, (8.9262, 12.6257, 16.8855, 21.6364, 26.8121)),
)
_SVJ = HestonParameters(v0=0.094**2, kappa=3.99, theta=0.014, sigma=0.27, rho=-0.79)
_SVJ_JUMPS = PriceJumps(intensity=0.11, average=-0.12, volatility=0.15)
_STILL = HestonParameters(v0=0.04, kappa=1.0, theta=0.04, sigma=0.0, rho=0.0)
_BATES_BARRIERS = (  # kind, barrier, level, jumps a year, their logarithm's mean and deviation
    (PUT, BarrierKind.DOWN_AND_OUT, 80.0, 1.0, -0.1, 0.15),
    (CALL, BarrierKind.UP_AND_OUT, 125.0, 5.0, -0.02, 0.1),
    (CALL, BarrierKind.DOWN_AND_OUT, 95.0, 20.0, -0.01, 0.05),
)
BATES_TRIALS = 200
BATES_SEED = 213


def bates_rows() -> list[dict[str, object]]:
    """Return our values of the published European calls with jumps."""
    out: list[dict[str, object]] = []
    jumps = PriceJumps(intensity=5.0, average=0.0, volatility=0.1)
    for years, sigma, rho, printed in BATES_CALLS:
        parameters = HestonParameters(v0=0.04, kappa=2.0, theta=0.04, sigma=sigma, rho=rho)
        ours = [float(heston_cos(CALL, forward=spot * math.exp(-0.02 * years), strikes=[100.0],
                                 time=years, discount=math.exp(-0.03 * years),
                                 parameters=parameters, jumps=jumps).price[0])
                for spot in BATES_SPOTS]  # fmt: skip
        out.append({"years": years, "sigma": sigma, "rho": rho, "printed": printed, "ours": ours})
    return out


def bates_published() -> dict[str, float]:
    """Return Broadie and Kaya's call and their knock-out on four dates, by our two methods."""
    call = heston_cos(CALL, forward=100.0 * math.exp(0.0319), strikes=[100.0], time=1.0,
                      discount=math.exp(-0.0319), parameters=_SVJ, jumps=_SVJ_JUMPS)  # fmt: skip
    barrier = Barrier(BarrierKind.UP_AND_OUT, 120.0, monitoring=4)
    paths = heston_monte_carlo(_heston_contract(1, barrier=barrier), _heston_market(0.0319, 0.0),
                               _SVJ, scheme="qe_m", steps=32, paths=HESTON_PATHS, antithetic=True,
                               control_variate=True, seed=BATES_SEED, jumps=_SVJ_JUMPS)  # fmt: skip
    return {"call": float(call.price[0]), "knock_out": paths.price.value,
            "knock_out_error": paths.price.standard_error}  # fmt: skip


def exact_jump_barrier(kind: OptionType, down: bool, level: float, jumps: PriceJumps,
                       paths: int) -> tuple[float, float]:  # fmt: skip
    """Return a knock-out's exact value under Merton's model, by simulation, and its error.

    A volatility of 20 %, a rate of 3 %, 182 days, spot and strike 100. The path moves from
    jump to jump, whose times are exponential, and a Brownian bridge watches each piece.
    """
    rng = np.random.default_rng(BATES_SEED)
    time, variance, barrier = 182 / 365, 0.04, math.log(level)
    drift = 0.03 - jumps.intensity * jumps.average - variance / 2
    side = 1.0 if down else -1.0
    x, now, alive = np.full(paths, math.log(100.0)), np.zeros(paths), np.ones(paths)
    live = np.arange(paths)
    while live.size:
        wait = rng.exponential(1 / jumps.intensity, live.size)
        last = now[live] + wait >= time
        dt = np.where(last, time - now[live], wait)
        y = x[live] + drift * dt + np.sqrt(variance * dt) * rng.standard_normal(live.size)
        a, b = side * (x[live] - barrier), side * (y - barrier)
        alive[live] *= np.where((a > 0) & (b > 0), -np.expm1(-2 * a * b / (variance * dt)), 0.0)
        size = jumps.log_mean + jumps.volatility * rng.standard_normal(live.size)
        y += np.where(last, 0.0, size)
        alive[live] *= side * (y - barrier) > 0
        x[live], now[live] = y, now[live] + dt
        live = live[~last & (alive[live] > 0)]
    gain = np.maximum((1.0 if kind is CALL else -1.0) * (np.exp(x) - 100.0), 0.0)
    paid = math.exp(-0.03 * time) * gain * alive
    return float(paid.mean()), float(paid.std(ddof=1)) / math.sqrt(paths)


def bates_barrier_rows() -> list[dict[str, object]]:
    """Return three continuous knock-outs on paths of 2 and 8 steps beside the exact ones."""
    out: list[dict[str, object]] = []
    today = date(2026, 1, 2)
    market = Market(today, 100.0, 0.2, FlatRate(0.03), None, DayCount.ACT_365F)
    expiry = today + timedelta(days=182)
    for kind, barrier, level, intensity, mean, deviation in _BATES_BARRIERS:
        jumps = PriceJumps(intensity, math.expm1(mean + deviation**2 / 2), deviation)
        contract = OptionContract(kind, ExerciseStyle.EUROPEAN, 100.0, expiry, "Index", "USD",
                                  Barrier(barrier, level))  # fmt: skip
        found = [heston_monte_carlo(contract, market, _STILL, scheme="qe_m", steps=steps,
                                    paths=2**17, antithetic=True, control_variate=False,
                                    seed=BATES_SEED, jumps=jumps).price
                 for steps in (2, 8)]  # fmt: skip
        exact, error = exact_jump_barrier(kind, barrier.down, level, jumps, 2**18)
        out.append({"contract": f"{kind.value.capitalize()}, out "
                                f"{'below' if barrier.down else 'above'} {level:g}",
                    "intensity": intensity, "exact": exact, "exact_error": error,
                    "ours": [(value.value, value.standard_error) for value in found]})  # fmt: skip
    return out


def bates_trials(ql: Any) -> dict[str, float]:
    """Return the largest gaps of random options from QuantLib and from Lewis's integral.

    QuantLib's integration is adaptive: its fixed number of points is not always enough.
    """
    rng = np.random.default_rng(BATES_SEED)
    counter, today = ql.Actual365Fixed(), ql.Date(2, 1, 2026)
    ql.Settings.instance().evaluationDate = today
    flat = ql.YieldTermStructureHandle(ql.FlatForward(today, 0.0, counter))
    gaps = []
    for _ in range(BATES_TRIALS):
        p = HestonParameters(v0=rng.uniform(0.005, 0.2), kappa=rng.uniform(0.3, 6.0),
                             theta=rng.uniform(0.01, 0.2), sigma=rng.uniform(0.05, 1.2),
                             rho=rng.uniform(-0.95, 0.5))  # fmt: skip
        jumps = PriceJumps(10 ** rng.uniform(-2, 1), rng.uniform(-0.35, 0.25), rng.uniform(0, 0.4))
        days = int(10 ** rng.uniform(0.85, 3.55))
        strike = 100 * math.exp(rng.uniform(-1, 1) * min(1.0, 0.5 * math.sqrt(days / 365) + 0.1))
        ours = float(heston_cos(CALL, forward=100.0, strikes=[strike], time=days / 365,
                                discount=1.0, parameters=p, jumps=jumps).price[0])  # fmt: skip
        lewis = heston_lewis(CALL, forward=100.0, strike=strike, time=days / 365, discount=1.0,
                             parameters=p, jumps=jumps).price  # fmt: skip
        process = ql.BatesProcess(flat, flat, ql.QuoteHandle(ql.SimpleQuote(100.0)), p.v0, p.kappa,
                                  p.theta, p.sigma, p.rho, jumps.intensity, jumps.log_mean,
                                  jumps.volatility)  # fmt: skip
        option = ql.VanillaOption(ql.PlainVanillaPayoff(ql.Option.Call, strike),
                                  ql.EuropeanExercise(today + days))  # fmt: skip
        option.setPricingEngine(ql.BatesEngine(ql.BatesModel(process), 1e-10, 100000))
        gaps.append((abs(ours - option.NPV()), abs(ours - lewis)))
    return {"trials": float(len(gaps)), "quantlib": max(gap for gap, _ in gaps),
            "lewis": max(gap for _, gap in gaps)}  # fmt: skip


def rows(ql: Any) -> list[dict[str, object]]:
    """Return one row per case: printed, ours, QuantLib's and the agreements."""
    out: list[dict[str, object]] = []
    for case in CASES:
        ours = case.ours()
        theirs = None if case.quantlib is None else float(case.quantlib(ql))
        digits = case.decimals if case.compare is None else case.compare
        out.append({
            "case": case.name, "quantity": case.quantity, "source": case.source,
            "printed": case.printed, "decimals": case.decimals, "ours": ours,
            "quantlib": theirs, "tolerance": case.tolerance,
            "rounds_to_printed": None if case.printed is None
            else round(ours, digits) == round(case.printed, digits),
            "relative_to_quantlib": None if theirs is None else abs(ours - theirs) / abs(theirs),
        })  # fmt: skip
    return out


def page(ql: Any) -> str:
    """Return the validation page as Markdown."""
    lines = [
        "# Derivatives: validation",
        "",
        "<!-- Generated by scripts/derivatives_validation.py: do not edit by hand. -->",
        "",
        "Every price and Greek of `qrlab.derivatives` is checked three ways (design note 17.1):",
        "",
        "- against a **published value**: the worked examples of Hull's *Options, Futures, and",
        "  Other Derivatives*, which prints them to two or three decimals;",
        "- against an **independent implementation**: QuantLib "
        f"{ql.__version__}, a test-only dependency that the library never imports;",
        "- against the **model's identities**: put-call parity and finite-difference Greeks, in",
        "  the tests and in the `checks` table of every `option_pricing` run.",
        "",
        "The table below is the first two. *Rounds to printed* is whether our value, rounded to",
        "the book's decimals, is the book's value; the last column is our difference from",
        "QuantLib, relative to its value. Here and below, a gap under 1e-12 is printed as",
        "`< 1e-12`: at that size it is rounding in the last bits, which differ between",
        "platforms.",
        "",
        "| Case | Quantity | Source | Printed | Ours | QuantLib | Rounds to printed |"
        " Relative to QuantLib |",
        "|---|---|---|---:|---:|---:|:---:|---:|",
    ]
    for row in rows(ql):
        decimals = int(row["decimals"])  # type: ignore[call-overload]
        lines.append(
            f"| {row['case']} | {row['quantity']} | {row['source']} | "
            f"{_cell(row['printed'], f'.{decimals}f')} | {float(row['ours']):.6f} | "  # type: ignore[arg-type]
            f"{_cell(row['quantlib'], '.6f')} | "
            f"{_YES_NO.get(row['rounds_to_printed'], _DASH)} | "
            f"{_tiny(row['relative_to_quantlib'], '.1e')} |"
        )
    lines += [
        "",
        "**The barriers.** Haug's table: spot and strike 100, rebate 3, half a year, rate 8 %,",
        "cost of carry 4 % (a dividend yield of 4 %), volatility 25 %; the formula is Reiner and",
        "Rubinstein's, as Haug writes it, and QuantLib's is its analytic barrier engine. The",
        "finite-difference grid is checked against both in the tests.",
        "",
        "**The trees.** Hull rounds the two-step tree's probability to 0.6282 before",
        "multiplying, so his fourth decimal differs from ours, which uses it unrounded; those two",
        "rows are compared to two decimals. QuantLib's CRR tree uses an additive probability,",
        "(1 + drift Δt / Δx) / 2, where Hull and we use (e^((r-q)Δt) - d)/(u - d): the two trees",
        "differ by a term of order Δt, so its column agrees to about 1e-3 at 5 steps and closer",
        "with more. QuantLib has no tree with given u and d, nor Hull's known-dividend method:",
        "\u2014 marks it. The American trees also converge to QuantLib's finite differences on a",
        "fine grid in `tests/unit/derivatives/test_against_quantlib.py`.",
        "",
        "**The exotic options (17.4a).** The digitals and the continuous geometric Asian are",
        "Haug's examples, matched to every printed digit. The discrete geometric Asian has no",
        "printed value: QuantLib's engine is its check. Two cases need a word:",
        "",
        "- **Geske's put on a call** is 21.196350 by our formula and by an independent",
        "  quadrature (to 1e-14, in the tests). Haug prints 21.1965 and QuantLib gives",
        "  21.196483, because both use a less precise bivariate normal: QuantLib's compound",
        "  engine uses Drezner's (1978), off by about 1e-7, times a spot of 500. The row is",
        "  compared to two decimals and to QuantLib within 1e-5.",
        "- **The lookbacks** show no printed value. The inputs recalled from Haug's examples",
        "  give values that QuantLib matches to 1e-10, but not the values recalled as printed:",
        "  inputs or values were misremembered, so no printed value is claimed until it is",
        "  checked against the book. \u2014 marks it.",
        "",
        "Every value on this page comes from plain numbers (time in years, continuously",
        "compounded rates), so the book's cases are reproduced exactly; dated contracts, day",
        "counts, rate curves and cash dividends are checked against QuantLib's dated engines in",
        "`tests/unit/derivatives/test_against_quantlib.py`.",
        "",
        "## Monte Carlo",
        "",
        "A Monte Carlo value is an estimate (design note 17.3), so it is checked differently.",
        "The option is the textbook one: spot and strike 100, one year, rate 5 %, volatility",
        f"20 %, and our seed is {MONTE_CARLO_SEED}. Two things must hold:",
        "",
        "- the closed form lies in our estimate's **99.99 % interval**: normal for",
        "  pseudo-random numbers, Student-t with 15 degrees of freedom for 16 scramblings of",
        "  Sobol points;",
        "- our **standard error** is within 5 % of the error estimate of QuantLib's",
        "  `MCEuropeanEngine` at the same paths (with antithetic pairs, QuantLib counts the",
        "  pairs).",
        "",
        "QuantLib draws other numbers, so its estimate differs from ours by about their combined",
        "error. Its low-discrepancy engine gives no error estimate: \u2014 marks it.",
        "",
        "| Case | Closed form | Ours | Standard error | Within 99.99 % | QuantLib |"
        " Its error | Errors' ratio |",
        "|---|---:|---:|---:|:---:|---:|---:|---:|",
    ]
    for row in monte_carlo_rows(ql):
        lines.append(
            f"| {row['case']} | {float(row['closed_form']):.6f} | "  # type: ignore[arg-type]
            f"{float(row['ours']):.6f} | {float(row['standard_error']):.2e} | "  # type: ignore[arg-type]
            f"{'yes' if row['covered'] else 'no'} | {_cell(row['quantlib'], '.6f')} | "
            f"{_cell(row['quantlib_error'], '.2e')} | {_cell(row['error_ratio'], '.3f')} |"
        )
    lines += [
        "",
        "## Barriers watched on dates",
        "",
        "A barrier watched on dates has no closed form. Broadie, Glasserman and Kou's (1997)",
        "approximation moves the barrier away from the spot by e^(0.5826 sigma sqrt(dt)) and",
        "uses the continuous formula; Monte Carlo watches the path on the dates themselves and",
        "is exact, within its error (17.4b). The market is the note's hand example 9: spot and",
        "strike 100, volatility 30 %, rate 10 %, 0.2 years; antithetic pairs with the terminal",
        f"price as control, seed {MONTE_CARLO_SEED}, as many paths as the limit on numbers",
        "allows. The approximation is shown, not passed or failed: the last column is its",
        "distance from the exact value, in standard errors.",
        "",
        "| Case | Dates | Continuous | BGK | Monte Carlo | Standard error | Paths |"
        " BGK's gap (s.e.) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in discrete_barrier_rows():
        lines.append(
            f"| {row['case']} | {row['dates']} | {float(row['continuous']):.6f} | "  # type: ignore[arg-type]
            f"{float(row['bgk']):.6f} | {float(row['monte_carlo']):.6f} | "  # type: ignore[arg-type]
            f"{float(row['standard_error']):.2e} | {int(row['paths']):,} | "  # type: ignore[call-overload, arg-type]
            f"{float(row['gap']):+.1f} |"  # type: ignore[arg-type]
        )
    lines += [
        "",
        "A knock-out watched on dates is worth more than the continuous one, since fewer dates",
        "can see the barrier. For the down-and-out call BGK closes the gap to within the",
        "estimate's error at every count of dates. The up-and-out call struck below its barrier",
        "is BGK's hard case: it pays most just under the barrier, where the shift moves the",
        "value most, and at 12 dates BGK is far outside the error; the gap falls as the dates",
        "grow. So BGK is labelled an approximation wherever it is used, and the exact value",
        "watched on dates is Monte Carlo's.",
        "",
        *_new_barriers_section(ql),
        "## Volatility surfaces",
        "",
        "An SVI slice (17.5a) is a formula, so its check is QuantLib's `SviSmileSection` at 45",
        f"strikes from {_SVI_STRIKES[0]:g} to {_SVI_STRIKES[-1]:g} on a forward of "
        f"{_SVI_FORWARD:g}: the largest gap in",
        "implied volatility. Beside it is each slice's butterfly check (Gatheral and Jacquier",
        "2014, Lemma 2.2): the smallest g on 6,001 points of log-moneyness from -3 to 3,",
        "refined between its neighbours, and the wings' slopes, which must be below 2.",
        "Parameters are (a, b, m, rho, sigma).",
        "",
        "| Slice | Source | Expiry | Parameters | Largest gap | Smallest g | At k | Wings |"
        " Free of butterfly arbitrage |",
        "|---|---|---:|---|---:|---:|---:|---|:---:|",
    ]
    for row in svi_rows(ql):
        parameters = ", ".join(f"{v:.6g}" for v in row["parameters"])  # type: ignore[attr-defined]
        lines.append(
            f"| {row['case']} | {row['source']} | {float(row['time']):g} | "  # type: ignore[arg-type]
            f"({parameters}) | {_tiny(row['largest_gap'], '.1e')} | "
            f"{float(row['minimum']):.6f} | {float(row['at']):.4f} | "  # type: ignore[arg-type]
            f"{float(row['left_wing']):.4f}, {float(row['right_wing']):.4f} | "  # type: ignore[arg-type]
            f"{'yes' if row['passed'] else 'no'} |"
        )
    lines += [
        "",
        "Vogt's slice is the published example of butterfly arbitrage: its g is negative",
        "between k = 0.64 and 1.26, so its implied density is negative there, although its",
        "wings are gentle. The SSVI slices meet Gatheral and Jacquier's conditions and stay",
        "positive; their smallest g on the grid is at its edge, falling towards the wing's",
        "limit, 1/4 - slope^2/16.",
        "",
        "## Local volatility",
        "",
        "Dupire's local volatility (17.5b) on an SSVI surface (rho -0.6, eta 1, gamma 0.4;",
        "at-the-money volatilities of 22, 21, 20 and 20 % at 73, 146, 365 and 730 days), with",
        "a spot of 100, a rate of 3 % and a yield of 1 %. QuantLib is given our implied",
        "volatilities on every day to two years and on 601 strikes from 10 to 1,000, and its",
        "`LocalVolSurface` differentiates that interpolated surface by finite differences;",
        "ours differentiates SVI exactly.",
        "",
        "| Time | Strike | Ours | QuantLib | Gap |",
        "|---:|---:|---:|---:|---:|",
    ]
    points, contracts = local_vol_rows(ql)
    for row in points:
        lines.append(
            f"| {float(row['time']):g} | {float(row['strike']):g} | "  # type: ignore[arg-type]
            f"{float(row['ours']):.6f} | {float(row['quantlib']):.6f} | "  # type: ignore[arg-type]
            f"{_tiny(float(row['ours']) - float(row['quantlib']), '+.1e')} |"  # type: ignore[arg-type]
        )
    lines += [
        "",
        "One-year contracts under that local volatility. Ours is the grid at "
        f"{_LOCAL_GRID:,} steps in spot and in",
        f"time; QuantLib's is its finite-difference engine at {_QL_GRID} by {_QL_GRID}, "
        "Crank-Nicolson with",
        "`localVol=True`. A vanilla has an exact value, Black-Scholes at the surface's own",
        "implied volatility, since local volatility reprices the surface; beside it is the",
        f"volatility that our price implies. Monte Carlo is log-Euler at {_LOCAL_STEPS} steps "
        f"and {_LOCAL_PATHS:,}",
        "paths (antithetic, seeded). The last column is the same paths at that many steps less",
        "the same increments summed to half as many: for a scheme of weak order one, the fine",
        "run's own bias is about minus that difference.",
        "",
        "| Contract | Strike | Barrier | Ours | QuantLib | Exact | Implied volatility, surface"
        " / ours | Monte Carlo (s.e.) | Fine less half the steps (s.e.) |",
        "|---|---:|---:|---:|---:|---:|---|---:|---:|",
    ]
    for row in contracts:
        barrier = row["barrier"]
        level = _DASH if barrier is None else f"{barrier[1]:g}"  # type: ignore[index]
        if barrier is None:
            exact = f"{float(row['exact']):.6f}"  # type: ignore[arg-type]
            implied = f"{float(row['implied']):.6f} / {float(row['recovered']):.6f}"  # type: ignore[arg-type]
            monte = f"{float(row['monte_carlo']):.4f} ({float(row['standard_error']):.4f})"  # type: ignore[arg-type]
            bias = f"{float(row['bias']):+.4f} ({float(row['bias_error']):.4f})"  # type: ignore[arg-type]
        else:
            exact = implied = monte = bias = _DASH
        lines.append(
            f"| {row['case']} | {float(row['strike']):g} | {level} | "  # type: ignore[arg-type]
            f"{float(row['ours']):.6f} | {float(row['quantlib']):.6f} | {exact} | {implied} | "  # type: ignore[arg-type]
            f"{monte} | {bias} |"
        )
    lines += [
        "",
        "Our grid converges to the exact values at second order. QuantLib's engine, measured",
        "at 100, 200 and 400 steps, converges more slowly here, at first order for the",
        "barriers, and for the 90 put it stays about 3.4e-3 above the exact value as its grid",
        "grows, so that gap is QuantLib's, not ours. Monte Carlo agrees with the exact values",
        "within two standard errors.",
        "",
        "## Heston",
        "",
        "Heston's model priced by its characteristic function (17.6a): calls on a spot of 100,",
        "with no rate and no dividends. Ours is COS, its range 12 times the root of c2 + root",
        "c4 and its terms doubled until two values differ by less than 1e-10 times the",
        "forward, and Lewis's integral by adaptive quadrature. QuantLib's are its",
        "`AnalyticHestonEngine` (an integral of the characteristic function, at 1e-14) and its",
        "`COSHestonEngine` at its defaults (a range of 16 times the root of c2 alone, 200",
        "terms). Parameters are (v0, kappa, theta, sigma, rho); the Feller condition fails",
        "where its gap, 2 kappa theta - sigma^2, is below zero.",
        "",
        "| Case | Source | Parameters | Feller gap | Years | Strike | Printed | COS (terms) |"
        " Lewis | QuantLib, analytic | QuantLib, COS | COS - Lewis | QuantLib COS - Lewis |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in heston_rows(ql):
        parameters = ", ".join(f"{v:g}" for v in row["parameters"])  # type: ignore[attr-defined]
        printed = _DASH if row["printed"] is None else f"{row['printed']}"
        cos, lewis = float(row["cos"]), float(row["lewis"])  # type: ignore[arg-type]
        lines.append(
            f"| {row['case']} | {row['source']} | ({parameters}) | "
            f"{float(row['feller_gap']):.4f} | {float(row['time']):g} | "  # type: ignore[arg-type]
            f"{float(row['strike']):g} | {printed} | {cos:.10f} ({row['terms']}) | "  # type: ignore[arg-type]
            f"{lewis:.10f} | {float(row['analytic']):.10f} | "  # type: ignore[arg-type]
            f"{float(row['quantlib_cos']):.10f} | {_tiny(cos - lewis, '+.1e')} | "  # type: ignore[arg-type]
            f"{_tiny(float(row['quantlib_cos']) - lewis, '+.1e')} |"  # type: ignore[arg-type]
        )
    lines += [
        "",
        "Lewis's integral and QuantLib's analytic engine agree to 1e-10. COS agrees with them",
        "within its tolerance of 1e-8; where it is further than 1e-9, in Andersen's cases I and",
        "II, its own range error says so, at 2.9e-9 and 7.5e-9, the gap itself. The printed",
        "benchmark is Carr and Madan's with 2^18 points: ours sit 6e-10 and 3e-10 below its",
        "digits. QuantLib's COS engine at its defaults is 7.4e-7 below at one year, of which",
        "6.6e-7 is its range, and 3.8e-2 below in Andersen's case I: a range from c2 alone cuts",
        "off the left tail, which a negative correlation makes fat, and more terms do not",
        "remove that. Andersen's working paper prints the biases of its schemes, not these",
        "values: his cases test the paths below.",
        "",
        "## Heston on paths",
        "",
        "Andersen's Table 2 (Efficient simulation of the Heston stochastic volatility model,",
        "working paper, 2006): case I, a call at 100 over ten years, the bias e = C - C_hat",
        "against Lewis's value 13.084670, with its standard error. His runs have 10^6 paths;",
        "ours 2^16 in antithetic pairs, the step and twice it on the same numbers.",
        "",
        "| Scheme | Step (years) | Andersen's e | Ours |",
        "|---|---:|---:|---:|",
    ]
    for row in andersen_rows():
        lines.append(
            f"| {row['scheme']} | {float(row['step']):g} | "  # type: ignore[arg-type]
            f"{float(row['printed']):+.3f} ({float(row['printed_error']):.3f}) | "  # type: ignore[arg-type]
            f"{float(row['ours']):+.3f} ({float(row['ours_error']):.3f}) |"  # type: ignore[arg-type]
        )
    vanillas, barriers = heston_path_rows(ql)
    lines += [
        "",
        "QE-M against QuantLib's `MCEuropeanHestonEngine`, whose default scheme is QE with the",
        "martingale correction: Andersen's case III over five years, a rate of 2 % and a yield",
        "of 1 %, 20 steps and 2^15 paths each. The two runs are independent.",
        "",
        "| Option | Strike | COS | Ours (error) | QuantLib (error) |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in vanillas:
        lines.append(
            f"| {row['kind']} | {float(row['strike']):g} | {float(row['cos']):.4f} | "  # type: ignore[arg-type]
            f"{float(row['ours']):.4f} ({float(row['ours_error']):.4f}) | "  # type: ignore[arg-type]
            f"{float(row['quantlib']):.4f} ({float(row['quantlib_error']):.4f}) |"  # type: ignore[arg-type]
        )
    lines += [
        "",
        "A down-and-out call at 80, strike 100, one year, watched continuously, on the smile",
        "of note 17.6 (0.04, 1.5, 0.04, 0.5, -0.7), a rate of 2 % and a yield of 1 %. Ours is",
        "QE-M with the Brownian bridge on each step, its variance the step's integrated",
        "variance; the control is the vanilla on the same paths. QuantLib's is",
        "`FdHestonBarrierEngine` on a grid of 200 x 200 x 100. The bias is the run less its",
        "coarse run at half the steps, path by path.",
        "",
        "| Steps | Plain (error) | With the control (error) | Bias by halving (error) |"
        " QuantLib's grid |",
        "|---:|---:|---:|---:|---:|",
    ]
    for row in barriers:
        lines.append(
            f"| {row['steps']} | {float(row['plain']):.4f} ({float(row['plain_error']):.4f}) | "  # type: ignore[arg-type]
            f"{float(row['price']):.4f} ({float(row['price_error']):.4f}) | "  # type: ignore[arg-type]
            f"{float(row['bias']):+.4f} ({float(row['bias_error']):.4f}) | "  # type: ignore[arg-type]
            f"{float(row['grid']):.4f} |"  # type: ignore[arg-type]
        )
    lines += [
        "",
        "Every row of Andersen's table is reproduced within two combined standard errors:",
        "full-truncation Euler's bias is large and about halves with the step, QE's is small,",
        "and the martingale correction lowers it at the longest step. QE-M and QuantLib's",
        "Monte Carlo agree within their errors. With the control, the barrier is 0.071 above",
        "QuantLib's grid at 4 steps, 0.022 at 16 and 0.011 at 64, within 1.5 standard errors:",
        "a bias of the scheme and of its bridge, which takes the variance as constant within",
        "each step, and which falls as the step does. The plain values, three times noisier,",
        "cannot see it beyond 4 steps. The bias by halving at 4 steps, -0.033 (0.013), is the",
        "change from 2 steps; at 16 and 64 it is within its noise.",
        "",
    ]
    lines += _heston_grid_section(ql)
    lines += _heston_american_section(ql)
    lines += _bates_section(ql)
    lines += _stochastic_local_section(ql)
    recovered, compared = calibration_rows(ql)
    lines += [
        "## Heston calibrated",
        "",
        "The identity: quotes made by Heston itself, (0.045, 2.0, 0.05, 0.7, -0.65), at the",
        "SSVI example's 40 strikes and expiries, with a rate of 3 % and a yield of 1 %, no noise",
        "and no spread. `calibrate_heston` fits them back from the grid's first two starts.",
        "",
        "| Start | kappa, sigma at the start | Largest parameter gap | Error (points) |",
        "|---:|---:|---:|---:|",
    ]
    for row in recovered:
        lines.append(
            f"| {row['start']} | {float(row['kappa_start']):g}, "  # type: ignore[arg-type]
            f"{float(row['sigma_start']):g} | {_below(row['largest_gap'])} | "  # type: ignore[arg-type]
            f"{_below(row['rmse_points'])} |"
        )
    lines += [
        "",
        "Against QuantLib's own calibration: the same quotes from the SSVI surface itself, no",
        "noise, and the same loss, the implied-volatility errors (`HestonModelHelper` with",
        "`ImpliedVolError`, `AnalyticHestonEngine`, Levenberg-Marquardt). QuantLib starts 10 to",
        "20 % away from our fit.",
        "",
        "| Quantity | Ours | QuantLib |",
        "|---|---:|---:|",
    ]
    for row in compared:
        lines.append(f"| {row['quantity']} | {float(row['ours']):.4f} | "  # type: ignore[arg-type]
                     f"{float(row['quantlib']):.4f} |")  # type: ignore[arg-type]  # fmt: skip
    lines += [
        "",
        "Both starts recover the parameters to the optimiser's tolerance; the last digits",
        "depend on the SciPy version, so the page gives a bound. On the surface, the",
        "two calibrations reach the same fit, 0.43 volatility points from the quotes: the",
        "parameters agree to the four decimals shown. Kappa agrees least, within some 1e-6,",
        "and its fifth decimal moves with the SciPy version: it is the direction the quotes",
        "pin down least (the condition number of J'J is 3.9e5).",
        "",
    ]
    widths, identity = hedging_rows()
    lines += [
        "## Delta hedging",
        "",
        "A call sold at 20 %, S = K = 100, one year, r = q = 0, hedged at 20 % on 12, 52 or 252",
        f"equal dates in a GBM world at 20 % with no drift, on {HEDGING_PATHS:,} paths of plain",
        "pseudo-random numbers. No published value and no QuantLib engine exist for a",
        "simulated hedge: the width is set beside its leading order (a quadrature) and Derman",
        "and Kamal's formula, and the mean beside the identity it must meet (zero here).",
        "",
        "| Dates | Mean P&L (s.e.) | Width | Leading order | Derman-Kamal | Mean within 4 s.e. |",
        "|---:|---:|---:|---:|---:|---|",
    ]
    for row in widths:
        lines.append(
            f"| {row['steps']} | {float(row['mean']):+.4f} "  # type: ignore[arg-type]
            f"({float(row['standard_error']):.4f}) | {float(row['simulated']):.4f} | "  # type: ignore[arg-type]
            f"{float(row['leading']):.4f} | {float(row['derman_kamal']):.4f} | "  # type: ignore[arg-type]
            f"{_YES_NO[row['within']]} |"
        )
    lines += [
        "",
        "The leading order is above the simulation and meets it as the dates grow. Derman and",
        "Kamal's formula is that order for an option at the money.",
        "",
        "The identity, with the drift equal to the rate and no costs: the mean P&L of any",
        "self-financing hedge is the premium less the world's value. Sold at 20 % in a world at",
        "25 %, hedged daily at either volatility; and the leading order's cost against its",
        "closed form (at zero rates the integral of E[Gamma S^2] over time is vega / sigma):",
        "",
        "| Hedge | Mean P&L or quadrature | Identity or closed form | Width | Within |",
        "|---|---:|---:|---:|---|",
    ]
    for row in identity:
        if row["hedge_volatility"] is None:
            lines.append(
                f"| cost to leading order, weekly, 20 bp | {float(row['mean']):.6f} | "  # type: ignore[arg-type]
                f"{float(row['gap']):.6f} | {_DASH} | {_YES_NO[row['within']]} |"  # type: ignore[arg-type]
            )
            continue
        lines.append(
            f"| daily at {100 * float(row['hedge_volatility']):g} % | "  # type: ignore[arg-type]
            f"{float(row['mean']):+.4f} ({float(row['standard_error']):.4f}) | "  # type: ignore[arg-type]
            f"{float(row['gap']):+.4f} | {float(row['sd']):.4f} | {_YES_NO[row['within']]} |"  # type: ignore[arg-type]
        )
    lines += [
        "",
        "Hedged at the world's volatility the width falls with the step; hedged at the",
        "implied one it stays: the P&L then depends on each path's gamma.",
        "",
        *_hedger_lines(),
    ]
    return "\n".join(lines)


def _hedger_lines() -> list[str]:
    """Return the page's section on the other hedgers (21.5)."""
    lines = [
        "### With a band, with Heston's deltas and with a second option",
        "",
        "A call sold at the world's own value, S = K = 100, one year, a rate and a drift of 2 %,",
        f"on {HEDGING_PATHS:,} paths of 252 days. The identity holds for each of these hedges:",
        "without costs the mean P&L is zero.",
        "",
        "In a GBM world at 20 %, with costs of 0.05 % each way (the mean P&L is the same hedge's",
        "without them). The last column is the width of fixed dates at the same cost, read between",
        "a trade every 63, 21, 5 and 1 days:",
        "",
        "| Hedge | Mean P&L (s.e.) | Within 4 s.e. | Mean cost | Width | Dates at that cost |",
        "|---|---:|---|---:|---:|---:|",
    ]
    lines += [
        f"| {row['hedge']} | {row['mean']:+.4f} ({row['standard_error']:.4f}) | "
        f"{_YES_NO[row['within']]} | {row['cost']:.4f} | {row['width']:.4f} | "
        f"{row['same']:.4f} |"
        for row in band_rows()
    ]
    worlds = heston_hedge_rows()
    lines += [
        "",
        "In a Heston world (today's and long-run variance 0.04, kappa 2, sigma 0.5, rho -0.7), a",
        "trade every 5 days and no costs. The second option is a call at 110 for 1.25 years, at",
        "most 3 units:",
        "",
        "| Hedge | Mean P&L (s.e.) | Within 4 s.e. | Width |",
        "|---|---:|---|---:|",
    ]
    lines += [
        f"| {row['hedge']} | {row['mean']:+.4f} ({row['standard_error']:.4f}) | "
        f"{_YES_NO[row['within']]} | {row['width']:.4f} |"
        for row in worlds
    ]
    lines += [
        "",
        "Heston's own delta is wider than Black-Scholes's: it assumes that the variance stays",
        "still when the price moves, and here it does not. The minimum-variance delta takes that",
        "in.",
        "",
        "**The deltas on the grid** against the direct formula, the largest gaps over 60 random",
        "spots (50 to 180, half of them within 3 of the strike) and variances (0.005 to 0.4):",
        "",
        "| Days left | Value | Delta | Slope in the variance |",
        "|---:|---:|---:|---:|",
    ]
    lines += [
        f"| {row['days']:.0f} | {row['value']:.1e} | {row['delta']:.1e} | {row['slope']:.1e} |"
        for row in surface_gaps()
    ]
    lines += [
        "",
        "**A published table, only partly reproduced.** Daglish and Neely (*Optimal discrete",
        "hedging in the Heston Stochastic Volatility Model*, Table 2) print the widths of a hedge",
        "on a one-year call at 49 with a spot of 50, and a second call at 47.5:",
        "",
        "| Years between trades | Hedge | Ours (s.e.) | Printed |",
        "|---:|---|---:|---:|",
    ]
    lines += [
        f"| {row['years']:g} | {row['hedge']} | {row['width']:.3f} ({row['error']:.3f}) | "
        f"{row['printed']:.3f} |"
        for row in published_hedge_rows()
    ]
    lines += [
        "",
        "The shortest interval agrees within 5 %. At longer ones their widths grow much faster",
        "than ours, and at 0.1 years a delta hedge is wider than no hedge at all, which they print",
        "as 6.83. The paper does not explain it. So only the first interval is tested, as a",
        "comparison and not as a proof.",
        "",
    ]
    return lines


HEDGING_SEED = 1707
HEDGING_PATHS = 20_000
HEDGING_STEPS = (12, 52, 252)


HAUG_DOUBLE = {
    (CALL, 50.0, 150.0): (4.3515, 6.1644, 7.0373, 6.9853, 7.9336, 6.5088),
    (CALL, 60.0, 140.0): (4.3505, 5.8500, 5.7726, 6.8082, 6.3383, 4.3841),
    (CALL, 70.0, 130.0): (4.3139, 4.8293, 3.7765, 5.9697, 4.0004, 2.2563),
    (CALL, 80.0, 120.0): (3.7516, 2.6387, 1.4903, 3.5805, 1.5098, 0.5635),
    (CALL, 90.0, 110.0): (1.2055, 0.3098, 0.0477, 0.5537, 0.0441, 0.0011),
    (PUT, 50.0, 150.0): (1.8825, 3.7855, 5.7191, 2.1374, 4.7033, 7.1683),
    (PUT, 60.0, 140.0): (1.8825, 3.7845, 5.6060, 2.1374, 4.6236, 6.1062),
    (PUT, 70.0, 130.0): (1.8825, 3.7014, 4.6472, 2.1325, 3.8944, 3.5868),
    (PUT, 80.0, 120.0): (1.8600, 2.6866, 2.0719, 1.8883, 1.7851, 0.8244),
    (PUT, 90.0, 110.0): (0.9473, 0.3449, 0.0578, 0.4555, 0.0491, 0.0013),
}  # fmt: skip
"""Option, lower, upper: printed at T = 0.25 then 0.5, each at 15, 25 and 35 % volatility."""


def double_barrier_rows() -> list[dict[str, object]]:
    """Return Haug's table of double knock-outs, printed and ours (21.4)."""
    out: list[dict[str, object]] = []
    for (option, lower, upper), printed in HAUG_DOUBLE.items():
        ours = [double_barrier_value(option, knock_out=True, spot=100.0, strike=100.0, lower=lower,
                                     upper=upper, time=time, rate=0.10, dividend_yield=0.0,
                                     volatility=volatility)
                for time in (0.25, 0.5) for volatility in (0.15, 0.25, 0.35)]  # fmt: skip
        out.append({"option": option.value, "lower": lower, "upper": upper, "printed": printed,
                    "ours": tuple(ours)})  # fmt: skip
    return out


_BARRIER_MARKET = Market(date(2026, 1, 2), 100.0, 0.25, FlatRate(0.05), DividendYield(0.02),
                         DayCount.ACT_365F)  # fmt: skip
_NEW_BARRIERS: tuple[tuple[str, Barrier | DoubleBarrier], ...] = (
    ("out at 80 and 130", DoubleBarrier(True, 80.0, 130.0)),
    *((f"out below 90, {words}",
       Barrier(BarrierKind.DOWN_AND_OUT, 90.0, window=BarrierWindow(watched, date(2026, 7, 2))))
      for watched, words in ((Watched.UNTIL, "until day 181"),
                             (Watched.FROM_BEYOND_KNOCKS, "from day 181, beyond knocks"),
                             (Watched.FROM_CROSSING_ONLY, "from day 181, crossing only"))),
)  # fmt: skip


def _ql_new_barrier(ql: Any, option: OptionType, barrier: Barrier | DoubleBarrier,
                    market: Market, strike: float, expiry: date) -> float:  # fmt: skip
    """Return QuantLib's double (five terms) or partial-time knock-out."""

    def day(when: date) -> Any:
        return ql.Date(when.day, when.month, when.year)

    today = day(market.valuation_date)
    ql.Settings.instance().evaluationDate = today
    counter = ql.Actual365Fixed()
    rate, q = market.rates.zero_rate(1.0), market.dividends
    assert isinstance(q, DividendYield)
    curves = [ql.YieldTermStructureHandle(ql.FlatForward(today, x, counter))
              for x in (q.rate, rate)]  # fmt: skip
    volatility = ql.BlackVolTermStructureHandle(
        ql.BlackConstantVol(today, ql.NullCalendar(), market.volatility, counter))  # fmt: skip
    process = ql.BlackScholesMertonProcess(
        ql.QuoteHandle(ql.SimpleQuote(market.spot)), *curves, volatility)  # fmt: skip
    payoff = ql.PlainVanillaPayoff(ql.Option.Call if option is CALL else ql.Option.Put, strike)
    exercise = ql.EuropeanExercise(day(expiry))
    if isinstance(barrier, DoubleBarrier):
        found = ql.DoubleBarrierOption(ql.DoubleBarrier.KnockOut, barrier.lower, barrier.upper,
                                       0.0, payoff, exercise)  # fmt: skip
        found.setPricingEngine(ql.AnalyticDoubleBarrierEngine(process, 5))
        return float(found.NPV())
    assert barrier.window is not None
    parts = {
        Watched.UNTIL: ql.PartialBarrier.Start,
        Watched.FROM_BEYOND_KNOCKS: ql.PartialBarrier.EndB2,
        Watched.FROM_CROSSING_ONLY: ql.PartialBarrier.EndB1,
    }
    part = parts[barrier.window.watched]
    kind = ql.Barrier.DownOut if barrier.kind.down else ql.Barrier.UpOut
    found = ql.PartialTimeBarrierOption(kind, part, barrier.level, 0.0, day(barrier.window.date),
                                        payoff, exercise)  # fmt: skip
    found.setPricingEngine(ql.AnalyticPartialTimeBarrierOptionEngine(process))
    return float(found.NPV())


def new_barrier_rows(ql: Any) -> list[dict[str, object]]:
    """Return each new barrier by its formula, a second one, the grid, the paths and QuantLib."""
    out: list[dict[str, object]] = []
    expiry, market = date(2027, 1, 2), _BARRIER_MARKET
    inputs: dict[str, Any] = {"spot": 100.0, "strike": 100.0, "time": 1.0, "rate": 0.05,
                              "dividend_yield": 0.02, "volatility": 0.25}  # fmt: skip
    for option in (CALL, PUT):
        for name, barrier in _NEW_BARRIERS:
            contract = OptionContract(option, ExerciseStyle.EUROPEAN, 100.0, expiry,
                                      "Textbook stock", "USD", barrier)  # fmt: skip
            if isinstance(barrier, DoubleBarrier):
                second = double_barrier_sines(option, lower=barrier.lower, upper=barrier.upper,
                                              **inputs).price  # fmt: skip
            else:
                assert barrier.window is not None
                second = partial_barrier_integral(
                    option, barrier.kind, barrier.window.watched, barrier=barrier.level,
                    window_time=market.time_to_window(barrier.window), **inputs)  # fmt: skip
            # there QuantLib's engine leaves out a call struck above the barrier
            refused = (option is CALL and not isinstance(barrier, DoubleBarrier)
                       and barrier.window is not None
                       and barrier.window.watched is Watched.FROM_BEYOND_KNOCKS)  # fmt: skip
            paths = exotic_monte_carlo_value(
                contract, market, paths=2**17, generator="pseudo", antithetic=True,
                control_variate=True, replications=None, seed=MONTE_CARLO_SEED).price  # fmt: skip
            out.append({
                "contract": f"{option.value}, {name}",
                "ours": exotic_value(contract, market).price, "second": second,
                "grid": pde_value(contract, market, spot_steps=400, time_steps=400).price,
                "paths": paths.value, "error": paths.standard_error,
                "quantlib": None if refused
                else _ql_new_barrier(ql, option, barrier, market, 100.0, expiry),
            })  # fmt: skip
    return out


def new_barrier_trials() -> dict[str, float]:
    """Return the largest gap between the two formulas of each new barrier, on random options."""
    rng = np.random.default_rng(214)
    double = partial = 0.0
    compared = 0
    for i in range(1000):
        option, time = CALL if i % 2 else PUT, 10 ** rng.uniform(-2, 1)
        inputs: dict[str, Any] = {
            "spot": 100.0, "strike": 100 * math.exp(rng.uniform(-0.8, 0.8)), "time": time,
            "rate": rng.uniform(-0.02, 0.12), "dividend_yield": rng.uniform(-0.02, 0.12),
            "volatility": 10 ** rng.uniform(-1.3, 0)}  # fmt: skip
        gaps = 10 ** rng.uniform(-2, 0, 2)
        both: list[SeriesValue] = [
            series(option, lower=100 * math.exp(-gaps[0]), upper=100 * math.exp(gaps[1]), **inputs)
            for series in (double_barrier_images, double_barrier_sines)]  # fmt: skip
        watched = list(Watched)[i % 3]
        kind = BarrierKind.DOWN_AND_OUT if i % 4 < 2 else BarrierKind.UP_AND_OUT
        gap = rng.uniform(0.01, 0.6) * (-1 if kind.down else 1)
        window: dict[str, Any] = {"barrier": 100 * math.exp(gap),
                                  "window_time": time * rng.uniform(0.02, 0.98)}  # fmt: skip
        formula = partial_barrier_formula(option, kind, watched, **window, **inputs)
        if max(both[0].rounding, both[1].rounding, formula.rounding) > 1e-9:
            continue
        compared += 1
        double = max(double, abs(both[0].price - both[1].price))
        integral = partial_barrier_integral(option, kind, watched, **window, **inputs)
        partial = max(partial, abs(formula.price - integral))
    return {"trials": 1000.0, "compared": compared, "double": double, "partial": partial}


def _new_barriers_section(ql: Any) -> list[str]:
    """Return the page's section on double and partial-time barriers (21.4)."""
    lines = [
        "## Double and partial-time barriers",
        "",
        "A double barrier knocks at either of two levels (21.4). Haug's table of double",
        "knock-outs, as reprinted in QuantLib's test suite: spot and strike 100, a rate of 10 %,",
        "no dividends, a quarter and half a year, volatilities of 15, 25 and 35 %.",
        "",
        "| Option | Levels | Row | 0.25, 15 % | 25 % | 35 % | 0.5, 15 % | 25 % | 35 % |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    gaps = []
    for row in double_barrier_rows():
        printed, ours = row["printed"], row["ours"]
        gaps += [(abs(a - b), round(a, 4) == round(b, 4))
                 for a, b in zip(ours, printed, strict=True)]  # type: ignore[call-overload]  # fmt: skip
        for name, values in (("printed", printed), ("ours", ours)):
            cells = " | ".join(f"{x:.4f}" for x in values)  # type: ignore[attr-defined]
            lines.append(f"| {row['option']} | {row['lower']:g} and {row['upper']:g} | {name} | "
                         f"{cells} |")  # fmt: skip
    same, trials = sum(equal for _, equal in gaps), new_barrier_trials()
    lines += [
        "",
        f"{same} of the {len(gaps)} round to the printed value; the largest difference is "
        f"{max(gap for gap, _ in gaps):.6f}.",
        "",
        "A partial-time barrier is watched only until a date, or only from one. Watched from a",
        "date, a price already beyond the level either knocks at once or waits for a later",
        "crossing. Spot and strike 100, a year, rate 5 %, yield 2 %, volatility 25 %. The second",
        "formula is the series of sines for the double, and for the others one integral over the",
        "price on the window's date. The grid has 400 steps each way, the paths are 131,072.",
        "",
        "| Contract | Formula | Second formula | Grid | Paths (s.e.) | QuantLib |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    lines += [
        f"| {row['contract']} | {row['ours']:.6f} | {row['second']:.6f} | {row['grid']:.4f} | "
        f"{row['paths']:.4f} ({row['error']:.4f}) | {_cell(row['quantlib'], '.6f')} |"
        for row in new_barrier_rows(ql)
    ]
    return [
        *lines,
        "",
        f"On {trials['trials']:.0f} random options of each kind the two formulas differ by "
        f"{_below(trials['double'], 1e-9)}",
        f"for the double and {_below(trials['partial'], 1e-9)} for the partial-time one, on the "
        f"{trials['compared']:.0f} where neither",
        "loses digits to rounding; the rest have a volatility so low that the drift dominates.",
        "",
        "**QuantLib's limits here.** Its partial-time engine uses an older bivariate normal",
        "(Drezner 1978): with that one in our formula the two agree to rounding, so the gaps",
        "above are its. It leaves out some strikes when a price beyond the barrier knocks at",
        "once (the dash). Its double engine is right for a strike between the levels only.",
        "",
    ]


def _bates_section(ql: Any) -> list[str]:
    """Return the page's section on jumps in the price (21.3)."""
    lines = [
        "## Jumps on Heston (Bates)",
        "",
        "Jumps with a log-normal size, at random times, multiply Heston's characteristic",
        "function by one more factor. Briani, Caramellino, Terenzi and Zanette",
        "(arXiv:1603.07225v4, Tables 1 and 6, column CF) print calls with strike 100: v0 = 0.04,",
        "kappa = 2, theta = 0.04, a rate of 3 % and a yield of 5 %, five jumps a year of 0 on",
        "average and a deviation of 0.1.",
        "",
        "| Years | sigma | rho | Row | S = 80 | 90 | 100 | 110 | 120 |",
        "|---:|---:|---:|---|---:|---:|---:|---:|---:|",
    ]
    for row in bates_rows():
        for name in ("printed", "ours"):
            values = " | ".join(f"{x:.4f}" for x in row[name])  # type: ignore[attr-defined]
            lines.append(f"| {row['years']:g} | {row['sigma']:g} | {row['rho']:g} | {name} | "
                         f"{values} |")  # fmt: skip
    found, trials = bates_published(), bates_trials(ql)
    lines += [
        "",
        "Broadie and Kaya (Winter Simulation Conference 2004) use parameters estimated on the",
        "S&P 500: v0 = 0.008836, kappa = 3.99, theta = 0.014, sigma = 0.27, rho = -0.79, 0.11",
        "jumps a year of -12 % on average with a deviation of 0.15, a rate of 3.19 %. Their call",
        f"of one year at 100 is printed 6.7578; ours is {found['call']:.4f}. Their call",
        "knocked out above 120 on four dates is a simulation, 5.1731 (0.0345);",
        f"ours, on 65,536 paths, is {found['knock_out']:.4f} ({found['knock_out_error']:.4f}).",
        "",
        f"On {trials['trials']:.0f} random options, from a week to ten years, the largest",
        f"difference from QuantLib's `BatesEngine` is {_below(trials['quantlib'], 1e-6)}, "
        "and from Lewis's",
        f"integral {_below(trials['lewis'], 1e-6)}.",
        "",
        "**Barriers watched continuously.** The bridge of each step is cut at every jump's time,",
        "so with a constant variance the paths must be exact whatever the step. The judge is an",
        "exact simulation that moves from jump to jump: 182 days, a volatility of 20 %, a rate of",
        "3 %, strike 100, standard errors in brackets.",
        "",
        "| Contract | Jumps a year | Exact | 2 steps | 8 steps |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in bates_barrier_rows():
        ours = " | ".join(f"{v:.4f} ({e:.4f})" for v, e in row["ours"])  # type: ignore[attr-defined]
        lines.append(f"| {row['contract']} | {row['intensity']:g} | {row['exact']:.4f} "
                     f"({row['exact_error']:.4f}) | {ours} |")  # fmt: skip
    return [
        *lines,
        "",
        "Under Heston's moving variance the bridge keeps the approximation described above: the",
        "variance is taken as constant within each step. No independent value was found for a",
        "continuous barrier with both, so the lab marks it as not checked.",
        "",
    ]


_FITTED = HestonParameters(v0=0.0533156, kappa=3.21763, theta=0.0481962, sigma=0.807082,
                           rho=-0.638609)  # fmt: skip
_EXTREME = HestonParameters(v0=0.04, kappa=0.5, theta=0.04, sigma=1.5, rho=-0.9)
STOCHASTIC_LOCAL_CASES = (  # name, parameters, mixing weight
    ("Fitted, weight 0", _FITTED, 0.0),
    ("Fitted, weight 1", _FITTED, 1.0),
    ("Extreme, weight 1", _EXTREME, 1.0),
)
_LEVERAGE_OPTIONS = (
    LeverageOption(CALL, 100.0, 1.0),
    LeverageOption(CALL, 100.0, 1.0, (BarrierKind.UP_AND_OUT, 120.0)),
    LeverageOption(CALL, 100.0, 1.0, (BarrierKind.UP_AND_OUT, 130.0)),
    LeverageOption(CALL, 100.0, 1.0, (BarrierKind.DOWN_AND_OUT, 85.0)),
)
_LEVERAGE_NAMES = ("Call", "Up-and-out at 120", "Up-and-out at 130", "Down-and-out at 85")


@functools.cache
def _leverage_surface() -> LocalVolatility:
    """Return the 17.5 example's stated surface, a spot of 100, 3 % and 1 %."""
    shape = SsviParameters(rho=-0.6, eta=1.0, gamma=0.4)
    slices = tuple(ssvi_slice(d / 365, v * v * d / 365, shape)
                   for d, v in zip(_SURFACE_DAYS, _SURFACE_ATM, strict=True))  # fmt: skip
    return LocalVolatility.flat_carry(VolSurface(slices), spot=100.0, rate=0.03,
                                      dividend_yield=0.01)  # fmt: skip


@functools.cache
def stochastic_local_rows() -> tuple[dict[str, Any], ...]:
    """Return each case's values and its largest error on the surface's own options (21.6)."""
    model = _leverage_surface()
    times = leverage_times(model, [1.0], steps_per_year=200, steps_between_expiries=50)
    guard = repricing_options(model, 1.0)
    rows = []
    for name, parameters, weight in STOCHASTIC_LOCAL_CASES:
        mixed = mixed_parameters(parameters, weight)
        fine, coarse = (calibrate_leverage(model, mixed, times=times, particles=50_000,
                                           seed=2161, halved=halved)
                        for halved in (False, True))  # fmt: skip
        values = leverage_values([*_LEVERAGE_OPTIONS, *guard], fine=fine, coarse=coarse,
                                 paths=200_000, seed=2162)  # fmt: skip
        errors = repricing_errors(model, guard, values[len(_LEVERAGE_OPTIONS) :])
        worst = max(errors, key=lambda e: abs(e.error))
        rows.append({"name": name, "values": values[: len(_LEVERAGE_OPTIONS)],
                     "error": 100 * worst.error, "standard_error": 100 * worst.standard_error,
                     "within": within_limit(errors, 0.005)})  # fmt: skip
    return tuple(rows)


def quantlib_stochastic_local(ql: Any, weight: float) -> list[float]:
    """Return QuantLib's values of the same contracts: bins, then a grid."""
    model, today = _leverage_surface(), ql.Date(2, 1, 2026)
    ql.Settings.instance().evaluationDate = today
    counter = ql.Actual365Fixed()
    rate, dividend = (ql.YieldTermStructureHandle(ql.FlatForward(today, r, counter))
                      for r in (0.03, 0.01))  # fmt: skip
    days = (1, 3, 7, 14, 21, 31, 45, 60, 75, 90, 120, 150, 181, 220, 260, 300, 330, 365, 380)
    strikes = 100 * np.exp(np.linspace(-1.0, 0.8, 181))
    matrix = ql.Matrix(strikes.size, len(days))
    for j, day in enumerate(days):
        for i, volatility in enumerate(model.volatility(strikes, day / 365)):
            matrix[i][j] = float(volatility)
    local = ql.FixedLocalVolSurface(today, [today + d for d in days],
                                    [float(k) for k in strikes], matrix, counter)  # fmt: skip
    p = _FITTED
    heston_model = ql.HestonModel(ql.HestonProcess(
        rate, dividend, ql.QuoteHandle(ql.SimpleQuote(100.0)), p.v0, p.kappa, p.theta, p.sigma,
        p.rho))  # fmt: skip
    end = ql.Date(2, 1, 2027)
    found = ql.HestonSLVMCModel(local, heston_model, ql.MTBrownianGeneratorFactory(1), end, 182,
                                100, 2**16, ql.DateVector(), weight)  # fmt: skip
    leverage = found.leverageFunction()
    payoff, exercise = ql.PlainVanillaPayoff(ql.Option.Call, 100.0), ql.EuropeanExercise(end)
    settings = (100, 200, 50, 0, ql.FdmSchemeDesc.Hundsdorfer(), leverage, weight)
    vanilla = ql.VanillaOption(payoff, exercise)
    vanilla.setPricingEngine(ql.FdHestonVanillaEngine(heston_model, *settings))
    out = [float(vanilla.NPV())]
    for kind, level in ((ql.Barrier.UpOut, 120.0), (ql.Barrier.UpOut, 130.0),
                        (ql.Barrier.DownOut, 85.0)):  # fmt: skip
        option = ql.BarrierOption(kind, level, 0.0, payoff, exercise)
        option.setPricingEngine(ql.FdHestonBarrierEngine(heston_model, *settings))
        out.append(float(option.NPV()))
    return out


def _stochastic_local_section(ql: Any) -> list[str]:
    model, rows = _leverage_surface(), stochastic_local_rows()
    lines = [
        "## Stochastic local volatility",
        "",
        "Heston with a leverage function found by particles (21.6), on the SSVI example's stated",
        "surface: a spot of 100, a rate of 3 % and a yield of 1 %. The fitted parameters are",
        "(0.0533, 3.218, 0.0482, 0.807, -0.639), the example's calibration. The extreme ones,",
        "(0.04, 0.5, 0.04, 1.5, -0.9), are chosen to break the method. 50,000 particles, 252",
        "steps to one year, 200,000 other paths for the values.",
        "",
        "First, the surface's own options, at 31, 90, 181 and 365 days and at -2, -1, 0, 1 and 2",
        "standard deviations: the largest of the 20 errors, and whether every one of them, plus",
        "two standard errors, is within half a volatility point.",
        "",
        "| Case | Largest error (points) | Its standard error | Within half a point |",
        "|---|---:|---:|---|",
    ]
    for row in rows:
        lines.append(f"| {row['name']} | {row['error']:+.2f} | {row['standard_error']:.2f} | "
                     f"{_YES_NO[row['within']]} |")  # fmt: skip
    lines += [
        "",
        "The extreme case raises no error of its own: only this check finds it.",
        "",
        "Then one-year calls at 100. At a weight of 0 the model is local volatility, whose grid",
        "is the reference. QuantLib's `HestonSLVMCModel` finds the leverage by 100 bins on 65,536",
        "paths and 182 steps, and its finite-difference engines value on 100 by 200 by 50 steps.",
        "",
        "| Contract | Weight | Ours (s.e.) | Less half the steps (s.e.) | Reference | Gap |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row, weight in zip(rows, (0.0, 1.0), strict=False):
        if weight == 0:
            theirs = [local_vol_grid(CALL, model=model, strike=100.0, time=1.0, spot_steps=800,
                                     time_steps=400, barrier=o.barrier, vega=False).price
                      for o in _LEVERAGE_OPTIONS]  # fmt: skip
        else:
            theirs = quantlib_stochastic_local(ql, weight)
        source = "our grid" if weight == 0 else "QuantLib"
        for name, value, other in zip(_LEVERAGE_NAMES, row["values"], theirs, strict=True):
            price, bias = value.price, value.bias
            lines.append(f"| {name} | {weight:g} | {price.value:.3f} ({price.standard_error:.3f}) "
                         f"| {bias.value:+.3f} ({bias.standard_error:.3f}) | {other:.3f}, {source} "
                         f"| {price.value - other:+.3f} |")  # fmt: skip
    lines += [
        "",
        "The call's exact value is 8.993. The standard errors here leave out the noise of our",
        "leverage: on the same paths, another seed for the particles moves the barriers by about",
        "0.02, as much as the paths themselves, and the call by less than 0.01.",
        "",
        "The barrier at 130 is the one real disagreement, and one seed overstates it. Measured",
        "apart from this page, our mean over 18 seeds is 5.70 and QuantLib's over 19 is 5.65: a",
        "gap of 0.045, or 0.8 %, that neither more particles, nor more steps, nor other bins",
        "remove. At a weight near 0, where the exact value is known (5.143), ours is 0.010 below",
        "it and QuantLib's 0.018. So part of the gap may be either's, and which one is nearer at",
        "a weight of 1 is not known.",
        "",
        "What both show is the size of the effect: from a weight of 0 to 1 the up-and-out call at",
        "120 gains about a third, while the surface stays the same.",
        "",
    ]
    return lines


def _heston_american_section(ql: Any) -> list[str]:
    """Return the page's section on American options under Heston (21.2)."""
    lines = [
        "## American options under Heston",
        "",
        "On the same grid, exercise at any time is Ikonen and Toivanen's splitting, as Haentjens",
        "and in 't Hout adapt it to these schemes (arXiv:1309.0110v1). The ten standard puts:",
        "strike 10, a quarter of a year, a rate of 10 %, kappa = 5, theta = 0.16, sigma = 0.9 and",
        "rho = 0.1. The two printed rows are as reprinted there; ours has n = 200.",
        "",
        "| v0 | Row | S = 8 | 9 | 10 | 11 | 12 |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for v0, ours in heston_american_puts().items():
        named = (*zip(("Ikonen-Toivanen", "Zvan-Forsyth-Vetzal"), AMERICAN_PUTS[v0], strict=True),
                 ("ours", ours))  # fmt: skip
        lines += [f"| {v0:g} | {name} | {' | '.join(f'{x:.4f}' for x in row)} |"
                  for name, row in named]  # fmt: skip
    lines += [
        "",
        "Cases with another exact or independent value, spot 100 unless stated. The last two use",
        "the symmetry that turns a call into a put with the spot and the strike, and the two",
        "rates, exchanged.",
        "",
        "| Contract | n = 50 | n = 100 | n = 200 | Other value | From |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for row in heston_american_limits():
        values = " | ".join(f"{x:.4f}" for x in row["ours"])  # type: ignore[attr-defined]
        lines.append(f"| {row['contract']} | {values} | {row['other']:.4f} | {row['source']} |")
    lines += [
        "",
        "Haentjens and in 't Hout also print one grid's values for six other sets of parameters",
        "(their Table 5). At the strike, for the four on which QuantLib's own grid settles:",
        "",
        "| Set | Printed | Ours | QuantLib |",
        "|---|---:|---:|---:|",
    ]
    lines += [f"| {row['case']} | {row['printed']:.4f} | {row['ours']:.4f} | "
              f"{row['quantlib']:.4f} |" for row in heston_american_printed(ql)]  # fmt: skip
    lines += [
        "",
        "Where the printed value differs, QuantLib agrees with ours. Its American option is",
        "exercised at the end of each time step, an error of first order in time, so its column is",
        "twice the value at 400 steps less the one at 200. The third set takes 91 days for our",
        "value and for QuantLib's, against the printed quarter of a year: that explains 0.005 of",
        "its gap. The other two sets, of 10 and 15 years, are left out: QuantLib's value had not",
        "settled at those steps.",
        "",
        "**On paths,** exercise is on 25 equal dates in a year, strike 100: Longstaff and",
        "Schwartz's rule gives a low estimate on new paths, and Andersen and Broadie's dual a high",
        "one. The grid takes the same dates. 65,536 paths of 50 steps by QE, 500 outer and 200",
        "inner; standard errors in brackets.",
        "",
        "| Contract | European | Low | High | Grid |",
        "|---|---:|---:|---:|---:|",
    ]
    lines += [f"| {row['contract']} | {row['european']:.4f} | {row['low']:.4f} "
              f"({row['low_error']:.4f}) | {row['high']:.4f} ({row['high_error']:.4f}) | "
              f"{row['grid']:.4f} |" for row in heston_american_paths()]  # fmt: skip
    trials = heston_american_trials()
    lines += [
        "",
        "**The measured error against the true one,** the same rule as above on "
        f"{trials['trials']:.0f} random",
        "American options (18 days to 5 years, 50 x 25 x 25 steps), the true value taken from a",
        f"grid four times finer: it covers the error in {trials['covered']:.0f}, and the error is "
        f"at most {trials['largest_share']:.0%}",
        f"of it. The median error is {trials['median_error']:.1e}, the largest "
        f"{trials['largest_error']:.1e}.",
        "",
    ]
    return lines


def _heston_grid_section(ql: Any) -> list[str]:
    """Return the page's section on the grid of 21.1."""

    def cells(errors: object, spec: str) -> str:
        return " | ".join(format(value, spec) for value in errors)  # type: ignore[attr-defined]

    lines = [
        "## Heston on a grid",
        "",
        "Heston's equation on a grid in the logarithm of the spot and the variance (21.1), by the",
        "ADI schemes of In 't Hout and Foulon (ADI finite difference schemes for option pricing",
        "in the Heston model with correlation, 2010), started with two implicit half steps. A",
        "grid of n has n steps in the spot, n/2 in the variance and n/2 in time.",
        "",
        "Calls at the money, spot 100, no rate and no dividends, by Hundsdorfer-Verwer: the",
        "grid's value less Lewis's.",
        "",
        "| Case | Years | Lewis | n = 50 | n = 100 | n = 200 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    lines += [f"| {row['case']} | {row['time']:g} | {row['exact']:.6f} | "
              f"{cells(row['errors'], '+.1e')} |" for row in heston_grid_rows()]  # fmt: skip
    lines += [
        "",
        "The error in time alone, on the first case at 200 x 100 steps in space, against 800 time",
        "steps:",
        "",
        "| Scheme | 25 steps | 50 | 100 |",
        "|---|---:|---:|---:|",
    ]
    lines += [f"| {row['scheme']} | {cells(row['errors'], '.1e')} |"
              for row in heston_grid_time_rows()]  # fmt: skip
    exact, others = heston_grid_barrier_rows(ql)
    lines += [
        "",
        "Knock-outs watched continuously, the first case with a correlation of zero. The spot is",
        "then symmetric given the variance's path, and the reflection principle gives an exact",
        "value from vanillas:",
        "",
        "| Contract | Strike | Barrier | Exact | n = 50 | n = 100 | n = 200 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    lines += [f"| {row['contract']} | {row['strike']:g} | {row['level']:g} | "
              f"{row['exact']:.6f} | {cells(row['errors'], '+.1e')} |"
              for row in exact]  # fmt: skip
    lines += [
        "",
        "With the case's own correlation, a rate of 3 % and a yield of 1 % there is no exact",
        "value. Beside QuantLib's `FdHestonBarrierEngine` on as many steps, strike 100:",
        "",
        "| Contract | Barrier | Ours, n = 100 | Ours, 200 | QuantLib, 100 | QuantLib, 200 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    lines += [f"| {row['contract']} | {row['level']:g} | {cells(row['ours'], '.4f')} | "
              f"{cells(row['quantlib'], '.4f')} |" for row in others]  # fmt: skip
    trials = heston_grid_trials()
    lines += [
        "",
        "The errors fall about four times as the grid doubles; the up-and-out call's, whose payoff",
        "jumps at its barrier, fall more slowly on both libraries' grids. In time, Douglas halves",
        "its error with the step, and the other two divide it by three to four.",
        "",
        "**The measured error against the true one.** The lab states an error for each value,",
        "three times its largest change from a quarter to twice the steps. On "
        f"{trials['trials']:.0f} random European",
        "options (18 days to 10 years, the volatility of variance from 0.02 to 1.5, 100 x 50 x 50",
        f"steps) it covers the true error in {trials['covered']:.0f}, and the error is at most "
        f"{trials['largest_share']:.0%} of it. The",
        f"median error is {trials['median_error']:.1e}, the largest {trials['largest_error']:.1e}.",
        "",
    ]
    return lines


def _hedge_paths(volatility: float, steps: int) -> tuple[np.ndarray, np.ndarray]:
    times = hedge_times(1.0, steps)
    rng = np.random.default_rng([HEDGING_SEED, steps, round(1000 * volatility)])
    spots = world_paths(GbmWorld(drift=0.0, volatility=volatility), spot=100.0, times=times,
                        dividend_yield=0.0, paths=HEDGING_PATHS, rng=rng)  # fmt: skip
    return times, spots


def _daily(spots: np.ndarray, times: np.ndarray, premium: float, volatility: float) -> Any:
    hedge = Hedge(CALL, 100.0, rate=0.0, dividend_yield=0.0, premium=premium,
                  volatility=volatility, every=1, cost=0.0)  # fmt: skip
    return delta_hedge(spots, times, hedge)


def hedging_rows() -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Return the width at N dates (note 17.7, example 2) and the identities (example 3)."""
    value = bsm_value(CALL, spot=100.0, strike=100.0, time=1.0, rate=0.0, dividend_yield=0.0,
                      volatility=0.20)  # fmt: skip
    premium, vega = value.price, value.vega
    widths: list[dict[str, object]] = []
    for steps in HEDGING_STEPS:
        times, spots = _hedge_paths(0.20, steps)
        out = _daily(spots, times, premium, 0.20)
        mean = float(out.pnl.mean())
        error = float(out.pnl.std(ddof=1)) / math.sqrt(out.pnl.size)
        widths.append({
            "steps": steps, "mean": mean, "standard_error": error,
            "simulated": float(out.pnl.std(ddof=1)),
            "leading": leading_width(CALL, spot=100.0, strike=100.0, time=1.0, rate=0.0,
                                     dividend_yield=0.0, volatility=0.20, drift=0.0,
                                     step=1.0 / steps),
            "derman_kamal": math.sqrt(math.pi / 4) * vega * 0.20 / math.sqrt(steps),
            "within": abs(mean) <= 4 * error,
        })  # fmt: skip
    gap = premium - bsm_value(CALL, spot=100.0, strike=100.0, time=1.0, rate=0.0,
                              dividend_yield=0.0, volatility=0.25).price  # fmt: skip
    times, spots = _hedge_paths(0.25, 252)
    identity: list[dict[str, object]] = []
    for volatility in (0.20, 0.25):
        out = _daily(spots, times, premium, volatility)
        mean = float(out.pnl.mean())
        error = float(out.pnl.std(ddof=1)) / math.sqrt(out.pnl.size)
        identity.append({
            "hedge_volatility": volatility, "mean": mean, "standard_error": error, "gap": gap,
            "sd": float(out.pnl.std(ddof=1)), "within": abs(mean - gap) <= 4 * error,
        })  # fmt: skip
    step = 1.0 / 52
    closed = (0.002 * math.sqrt(2 / math.pi) * vega / math.sqrt(step)
              + 2 * 0.002 * 100.0 * value.delta)  # fmt: skip
    quadrature = leading_cost(CALL, spot=100.0, strike=100.0, time=1.0, rate=0.0,
                              dividend_yield=0.0, volatility=0.20, drift=0.0, step=step,
                              cost=0.002)  # fmt: skip
    identity.append({"hedge_volatility": None, "mean": quadrature, "standard_error": None,
                     "gap": closed, "sd": None,
                     "within": abs(quadrature - closed) <= 1e-9 * closed})  # fmt: skip
    return widths, identity


_HEDGE_WORLD = HestonParameters(v0=0.04, kappa=2.0, theta=0.04, sigma=0.5, rho=-0.7)


def _hedge_row(name: str, free: HedgeOutcome, paid: HedgeOutcome) -> dict[str, Any]:
    mean = float(free.pnl.mean())
    error = float(free.pnl.std(ddof=1)) / math.sqrt(free.pnl.size)
    return {"hedge": name, "mean": mean, "standard_error": error, "within": abs(mean) <= 4 * error,
            "cost": float(paid.costs.mean()), "width": float(paid.pnl.std(ddof=1))}  # fmt: skip


def band_rows() -> list[dict[str, Any]]:
    """Return Leland's hedge and the bands beside fixed dates at the same cost (note 21.5)."""
    times = hedge_times(1.0, 252)
    rng = np.random.default_rng([HEDGING_SEED, 215])
    spots = world_paths(GbmWorld(drift=0.02, volatility=0.20), spot=100.0, times=times,
                        dividend_yield=0.0, paths=HEDGING_PATHS, rng=rng)  # fmt: skip
    premium = bsm_value(CALL, spot=100.0, strike=100.0, time=1.0, rate=0.02, dividend_yield=0.0,
                        volatility=0.20).price  # fmt: skip
    common = {"strike": 100.0, "rate": 0.02, "dividend_yield": 0.0, "volatility": 0.20}
    left = [1.0 - float(t) for t in times[:-1]]
    deltas = [bs_delta(CALL, spots[:, i], time=t, **common) for i, t in enumerate(left)]
    gammas = [bs_gamma(spots[:, i], time=t, **common) for i, t in enumerate(left)]

    def hedge(cost: float, every: int, volatility: float = 0.20) -> Hedge:
        return Hedge(CALL, 100.0, rate=0.02, dividend_yield=0.0, premium=premium,
                     volatility=volatility, every=every, cost=cost)  # fmt: skip

    fixed = [delta_hedge(spots, times, hedge(0.0005, k)) for k in (63, 21, 5, 1)]
    logs = [math.log(float(out.costs.mean())) for out in fixed]
    widths = [float(out.pnl.std(ddof=1)) for out in fixed]
    rows = []
    leland = leland_volatility(0.20, cost=0.0005, interval=1 / 252, position="short")
    rows.append(_hedge_row("Leland's volatility, every day",
                           delta_hedge(spots, times, hedge(0.0, 1, leland)),
                           delta_hedge(spots, times, hedge(0.0005, 1, leland))))  # fmt: skip
    for risk in (0.1, 1.0, 10.0):
        band = [whalley_wilmott_band(spots[:, i], gammas[i], cost=0.0005, risk_aversion=risk,
                                     time=t, rate=0.02) for i, t in enumerate(left)]  # fmt: skip
        free, paid = (hedge_paths(spots, times, hedge(c, 1), deltas.__getitem__,
                                  band=band.__getitem__) for c in (0.0, 0.0005))  # fmt: skip
        rows.append(_hedge_row(f"Band, risk aversion {risk:g}", free, paid))
    for row in rows:
        row["same"] = float(np.interp(math.log(row["cost"]), logs, widths))
    return rows


def heston_hedge_rows() -> list[dict[str, Any]]:
    """Return four hedges every 5 days in a Heston world, without costs (note 21.5)."""
    p, times = _HEDGE_WORLD, hedge_times(1.0, 252)
    rng = np.random.default_rng([HEDGING_SEED, 216])
    world = simulate_world(HestonWorld(drift=0.02, parameters=p), spot=100.0, times=times,
                           dividend_yield=0.0, paths=HEDGING_PATHS, rng=rng)  # fmt: skip
    spots, variance = world.spot, world.variance
    assert variance is not None

    def greeks(i: int, strike: float, expiry: float) -> HestonGreeks:
        return heston_surface(CALL, spots[:, i], variance[:, i], strike=strike,
                              time=expiry - float(times[i]), rate=0.02, dividend_yield=0.0,
                              parameters=p)  # fmt: skip

    dates = range(0, 252, 5)
    first = {i: greeks(i, 100.0, 1.0) for i in dates}
    second = {i: greeks(i, 110.0, 1.25) for i in (*dates, 252)}
    pair = {i: vega_neutral_hedge(first[i], second[i], max_units=3.0) for i in dates}
    premium = heston_lewis(CALL, forward=100.0 * math.exp(0.02), strike=100.0, time=1.0,
                           discount=math.exp(-0.02), parameters=p).price  # fmt: skip
    volatility = bsm_implied_volatility(premium, CALL, spot=100.0, strike=100.0, time=1.0,
                                        rate=0.02, dividend_yield=0.0)  # fmt: skip
    hedge = Hedge(CALL, 100.0, rate=0.02, dividend_yield=0.0, premium=premium,
                  volatility=volatility, every=5, cost=0.0)  # fmt: skip
    outcomes = {
        "Black-Scholes delta": delta_hedge(spots, times, hedge),
        "Heston's delta": hedge_paths(spots, times, hedge, lambda i: first[i].delta),
        "Minimum-variance delta": hedge_paths(
            spots, times, hedge, lambda i: minimum_variance_delta(first[i], spots[:, i], p)),
        "With a second option": hedge_paths(
            spots, times, hedge, lambda i: pair[i].shares,
            second=SecondOption(lambda i: second[i].value, lambda i: pair[i].units, 0.0)),
    }  # fmt: skip
    return [_hedge_row(name, out, out) for name, out in outcomes.items()]


def surface_gaps() -> list[dict[str, float]]:
    """Return Heston's surface against COS, the largest gaps with 252, 20 and 1 days left."""
    p, rng = _HEDGE_WORLD, np.random.default_rng([HEDGING_SEED, 217])
    rows = []
    for days in (252, 20, 1):
        time = days / 252
        spot = np.concatenate([rng.uniform(50, 180, 30), rng.uniform(97, 103, 30)])
        variance = rng.uniform(0.005, 0.4, 60)
        grid = heston_surface(CALL, spot, variance, strike=100.0, time=time, rate=0.02,
                              dividend_yield=0.0, parameters=p)  # fmt: skip
        gaps = np.zeros(3)
        for i in range(spot.size):

            def at(v: float, s: float = float(spot[i]), t: float = time) -> tuple[float, float]:
                out = heston_cos(CALL, forward=s * math.exp(0.02 * t), strikes=[100.0], time=t,
                                 discount=math.exp(-0.02 * t),
                                 parameters=replace(p, v0=v))  # fmt: skip
                return float(out.price[0]), float(out.delta[0]) * math.exp(0.02 * t)

            v = float(variance[i])
            value, delta = at(v)
            slope = (at(1.001 * v)[0] - at(0.999 * v)[0]) / (0.002 * v)
            gaps = np.maximum(gaps, np.abs([grid.value[i] - value, grid.delta[i] - delta,
                                            grid.variance_slope[i] - slope]))  # fmt: skip
        rows.append({"days": float(days), "value": float(gaps[0]), "delta": float(gaps[1]),
                     "slope": float(gaps[2])})  # fmt: skip
    return rows


def published_hedge_rows() -> list[dict[str, Any]]:
    """Return three intervals of Daglish and Neely's Table 2 beside ours (note 21.5).

    As in their paper, the gains earn no interest and are not discounted, and the second option
    is not held where either slope in the variance is below 0.1.
    """
    p = HestonParameters(v0=0.04, kappa=2.0, theta=0.04, sigma=0.2, rho=0.1)
    times = hedge_times(1.0, 1000)
    rng = np.random.default_rng([HEDGING_SEED, 218])
    world = simulate_world(HestonWorld(drift=-0.01, parameters=p, scheme="euler"), spot=50.0,
                           times=times, dividend_yield=0.03, paths=PUBLISHED_HEDGE_PATHS,
                           rng=rng)  # fmt: skip
    spots, variance = world.spot, world.variance
    assert variance is not None

    def greeks(i: int, strike: float) -> HestonGreeks:
        return heston_surface(CALL, spots[:, i], variance[:, i], strike=strike,
                              time=1.0 - float(times[i]), rate=0.02, dividend_yield=0.03,
                              parameters=p)  # fmt: skip

    dates = range(0, 1000, 5)
    first = {i: greeks(i, 49.0) for i in dates}
    second = {i: greeks(i, 47.5) for i in dates}
    units = {i: np.where((first[i].variance_slope < 0.1) | (second[i].variance_slope < 0.1), 0.0,
                         vega_neutral_hedge(first[i], second[i], max_units=1e9).units)
             for i in dates}  # fmt: skip
    values = {i: g.value for i, g in second.items()}
    values[1000] = np.maximum(spots[:, 1000] - 47.5, 0.0)  # it expires with the first
    pair = SecondOption(values.__getitem__, units.__getitem__, 0.0)
    rows = []
    for every, delta_printed, pair_printed in PUBLISHED_WIDTHS:
        hedge = Hedge(CALL, 49.0, rate=0.0, dividend_yield=0.03, premium=0.0, volatility=0.2,
                      every=every, cost=0.0)  # fmt: skip
        outcomes = (
            ("Heston's delta", delta_printed,
             hedge_paths(spots, times, hedge, lambda i: first[i].delta)),
            ("With a second option", pair_printed,
             hedge_paths(spots, times, hedge,
                         lambda i: first[i].delta - units[i] * second[i].delta, second=pair)),
        )  # fmt: skip
        for name, printed, out in outcomes:
            width = float(out.pnl.std(ddof=1))
            fourth = float(np.mean((out.pnl - out.pnl.mean()) ** 4))
            error = math.sqrt((fourth - width**4) / out.pnl.size) / (2 * width)
            rows.append({"years": every / 1000, "hedge": name, "width": width, "error": error,
                         "printed": printed})  # fmt: skip
    return rows


PUBLISHED_WIDTHS = ((5, 0.6957, 0.1840), (10, 0.9535, 0.4838), (100, 8.1001, 5.6697))
PUBLISHED_HEDGE_PATHS = 6_000


_SURFACE_DAYS = (31, 90, 181, 365, 731)  # the 17.5 example's expiries, from 2026-01-02
_SURFACE_ATM = (0.22, 0.21, 0.205, 0.20, 0.20)
_HESTON_NAMES = ("v0", "kappa", "theta", "sigma", "rho")
IDENTITY = HestonParameters(v0=0.045, kappa=2.0, theta=0.05, sigma=0.7, rho=-0.65)
"""Note 17.6's example 6: the parameters that make the identity's quotes."""


def _surface_quotes() -> list[tuple[int, float, float, float, float, float]]:
    """Return the SSVI example's 40 quotes without noise: days, T, F, D, K, volatility."""
    rho, eta, gamma = -0.6, 1.0, 0.4
    rows = []
    for days, atm in zip(_SURFACE_DAYS, _SURFACE_ATM, strict=True):
        t = days / 365
        forward = 100.0 * math.exp(0.02 * t)  # a rate of 3 % and a yield of 1 %
        theta = atm * atm * t
        phi = eta * theta**-gamma * (1 + theta) ** (gamma - 1)
        for m in (-0.4, -0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3):
            k = m * math.sqrt(t)
            w = theta / 2 * (1 + rho * phi * k + math.sqrt((phi * k + rho) ** 2 + 1 - rho**2))
            rows.append((days, t, forward, math.exp(-0.03 * t), forward * math.exp(k),
                         math.sqrt(w / t)))  # fmt: skip
    return rows


def _as_quotes(rows: list[tuple[int, float, float, float, float, float]]) -> HestonQuotes:
    return HestonQuotes(*(np.array([row[i] for row in rows]) for i in range(1, 6)))


def calibration_rows(ql: Any) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Return the identity from two starts, and our fit against QuantLib's calibration."""
    rows = _surface_quotes()
    base = _as_quotes(rows)
    made = replace(base, volatility=heston_model_volatility(base, IDENTITY))
    identity = calibrate_heston(made, heston_starts(2, float(np.mean(made.volatility**2))))
    recovered = [{"start": i + 1, "kappa_start": fit.start.kappa, "sigma_start": fit.start.sigma,
                  "largest_gap": max(abs(getattr(fit.parameters, n) - getattr(IDENTITY, n))
                                     for n in _HESTON_NAMES),
                  "rmse_points": 100 * fit.rmse, "evaluations": fit.evaluations}
                 for i, fit in enumerate(identity.fits)]  # fmt: skip
    ours = calibrate_heston(base, heston_starts(1, float(np.mean(base.volatility**2))))
    p = ours.parameters
    today = ql.Date(2, 1, 2026)
    ql.Settings.instance().evaluationDate = today
    counter = ql.Actual365Fixed()
    rates = ql.YieldTermStructureHandle(ql.FlatForward(today, 0.03, counter))
    dividends = ql.YieldTermStructureHandle(ql.FlatForward(today, 0.01, counter))
    process = ql.HestonProcess(rates, dividends, ql.QuoteHandle(ql.SimpleQuote(100.0)),
                               1.1 * p.v0, 0.8 * p.kappa, 0.9 * p.theta, 1.1 * p.sigma,
                               0.95 * p.rho)  # fmt: skip
    model = ql.HestonModel(process)
    engine = ql.AnalyticHestonEngine(model, 1e-14, 100000)
    helpers = []
    for days, _, _, _, strike, vol in rows:
        helper = ql.HestonModelHelper(ql.Period(days, ql.Days), ql.NullCalendar(), 100.0, strike,
                                      ql.QuoteHandle(ql.SimpleQuote(vol)), rates, dividends,
                                      ql.BlackCalibrationHelper.ImpliedVolError)  # fmt: skip
        helper.setPricingEngine(engine)
        helpers.append(helper)
    model.calibrate(helpers, ql.LevenbergMarquardt(1e-12, 1e-12, 1e-12),
                    ql.EndCriteria(2000, 200, 1e-14, 1e-14, 1e-14))  # fmt: skip
    theta, kappa, sigma, rho, v0 = model.params()
    errors = np.array([helper.calibrationError() for helper in helpers])
    theirs = {"v0": v0, "kappa": kappa, "theta": theta, "sigma": sigma, "rho": rho,
              "rmse_points": 100 * float(np.sqrt(np.mean(errors**2)))}  # fmt: skip
    mine = {**{n: getattr(p, n) for n in _HESTON_NAMES}, "rmse_points": 100 * ours.rmse}
    compared = [{"quantity": name, "ours": mine[name], "quantlib": theirs[name]}
                for name in (*_HESTON_NAMES, "rmse_points")]  # fmt: skip
    return recovered, compared


def _below(value: object, bound: float = 1e-9) -> str:
    """Return ``below 1e-9`` for a number at rounding's level, or the number itself."""
    number = float(value)  # type: ignore[arg-type]
    return f"below {bound:.0e}" if abs(number) < bound else f"{number:.2e}"


_YES_NO: dict[object, str] = {True: "yes", False: "no"}
_DASH = "\u2014"


def _cell(value: object, spec: str) -> str:
    """Return a number in ``spec``, or a dash where QuantLib has no such method."""
    return "\u2014" if value is None else format(float(value), spec)  # type: ignore[arg-type]


_LAST_BITS = 1e-12


def _tiny(value: object, spec: str) -> str:
    """Return a gap in ``spec``, ``< 1e-12`` below that, or a dash where there is none.

    Below 1e-12 a gap is rounding in the last bits, and those differ between platforms
    (CI, 2026-12-02: 1.4e-14 on Windows, 1.3e-14 on Linux). The checks keep their own
    tolerances; only the printing stops at 1e-12.
    """
    if value is None:
        return "\u2014"
    number = float(value)  # type: ignore[arg-type]
    return f"< {_LAST_BITS:.0e}" if abs(number) < _LAST_BITS else format(number, spec)


def main(argv: Sequence[str] | None = None) -> int:
    """Write the page (no arguments)."""
    args = list(sys.argv[1:] if argv is None else argv)
    if args:
        print("usage: derivatives_validation.py", file=sys.stderr)
        return 2
    import QuantLib as ql  # type: ignore[import-untyped]  # noqa: N813 - test-only dependency

    OUTPUT.write_bytes(page(ql).encode("utf-8"))
    print(f"wrote {OUTPUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":  # pragma: no cover - run by hand
    raise SystemExit(main())
