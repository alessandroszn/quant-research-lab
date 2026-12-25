"""Our Black-Scholes values against QuantLib's, an independent implementation (note 17.1).

QuantLib is a test-only dependency: the library never imports it (``test_architecture``).
"""

from __future__ import annotations

import importlib
import math
from dataclasses import replace
from datetime import date, timedelta
from typing import Any

import numpy as np
import pytest

from qrlab.derivatives import (
    Barrier,
    BarrierKind,
    CashDividends,
    DayCount,
    DividendYield,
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
    PriceJumps,
    SsviParameters,
    SviSlice,
    Watched,
    asset_or_nothing_value,
    barrier_value,
    bivariate_normal,
    black76_implied_volatility,
    black76_value,
    black_scholes,
    bsm_implied_volatility,
    calibrate_heston,
    calibrate_leverage,
    cash_or_nothing_value,
    compound_value,
    double_barrier_value,
    geometric_asian_value,
    heston,
    heston_grid,
    heston_model_volatility,
    heston_monte_carlo,
    heston_starts,
    heston_step,
    kemna_vorst_value,
    leverage_times,
    leverage_values,
    local_vol_grid,
    lookback_value,
    mixed_parameters,
    monte_carlo_value,
    partial_barrier_formula,
    pde_value,
    ssvi_slice,
    tree_value,
)
from qrlab.derivatives.surface import VolSurface

ql = pytest.importorskip("QuantLib")

TODAY = date(2026, 1, 2)
EXPIRY = date(2026, 10, 15)


def _ql_date(day: date) -> Any:
    return ql.Date(day.day, day.month, day.year)


def _quantlib(kind: OptionType, spot: float, strike: float, rate: float, vol: float,
              q: float = 0.0, cash: tuple[tuple[date, float], ...] = ()) -> Any:  # fmt: skip
    ql.Settings.instance().evaluationDate = _ql_date(TODAY)
    counter = ql.Actual365Fixed()
    ql_kind = ql.Option.Call if kind is OptionType.CALL else ql.Option.Put
    option = ql.VanillaOption(
        ql.PlainVanillaPayoff(ql_kind, strike), ql.EuropeanExercise(_ql_date(EXPIRY))
    )
    process = ql.BlackScholesMertonProcess(
        ql.QuoteHandle(ql.SimpleQuote(spot)),
        ql.YieldTermStructureHandle(ql.FlatForward(_ql_date(TODAY), q, counter)),
        ql.YieldTermStructureHandle(ql.FlatForward(_ql_date(TODAY), rate, counter)),
        ql.BlackVolTermStructureHandle(
            ql.BlackConstantVol(_ql_date(TODAY), ql.TARGET(), vol, counter)
        ),
    )
    if cash:
        engine = ql.AnalyticDividendEuropeanEngine(
            process, ql.DividendVector([_ql_date(d) for d, _ in cash], [a for _, a in cash])
        )
    else:
        engine = ql.AnalyticEuropeanEngine(process)
    option.setPricingEngine(engine)
    return option


CASES = [
    (OptionType.CALL, 100.0, 95.0, 0.03, 0.25, 0.0),
    (OptionType.PUT, 100.0, 95.0, 0.03, 0.25, 0.0),
    (OptionType.CALL, 4200.0, 4500.0, 0.025, 0.18, 0.031),
    (OptionType.PUT, 4200.0, 4500.0, 0.025, 0.18, 0.031),
    (OptionType.PUT, 50.0, 80.0, -0.004, 0.6, 0.0),
]


@pytest.mark.parametrize(("kind", "spot", "strike", "rate", "vol", "q"), CASES)
def test_prices_and_greeks_agree_with_quantlib(
    kind: OptionType, spot: float, strike: float, rate: float, vol: float, q: float
) -> None:
    market = Market(TODAY, spot, vol, FlatRate(rate), DividendYield(q), DayCount.ACT_365F)
    contract = OptionContract(kind, ExerciseStyle.EUROPEAN, strike, EXPIRY, "x", "EUR")
    ours = black_scholes(contract, market)
    theirs = _quantlib(kind, spot, strike, rate, vol, q)
    assert ours.price == pytest.approx(theirs.NPV(), rel=1e-10)
    assert ours.delta == pytest.approx(theirs.delta(), rel=1e-10)
    assert ours.gamma == pytest.approx(theirs.gamma(), rel=1e-10)
    assert ours.vega == pytest.approx(theirs.vega(), rel=1e-10)
    assert ours.rho == pytest.approx(theirs.rho(), rel=1e-10)
    assert ours.theta == pytest.approx(theirs.theta(), rel=1e-10)  # per year, both


@pytest.mark.parametrize("kind", [OptionType.CALL, OptionType.PUT])
def test_escrowed_dividends_agree_with_quantlib(kind: OptionType) -> None:
    cash = ((date(2026, 3, 16), 0.9), (date(2026, 9, 15), 1.1))
    market = Market(TODAY, 60.0, 0.28, FlatRate(0.03), CashDividends(cash), DayCount.ACT_365F)
    contract = OptionContract(kind, ExerciseStyle.EUROPEAN, 58.0, EXPIRY, "x", "EUR")
    ours = black_scholes(contract, market)
    theirs = _quantlib(kind, 60.0, 58.0, 0.03, 0.28, cash=cash)
    assert ours.price == pytest.approx(theirs.NPV(), rel=1e-10)
    assert ours.delta == pytest.approx(theirs.delta(), rel=1e-9)
    assert ours.gamma == pytest.approx(theirs.gamma(), rel=1e-9)


@pytest.mark.parametrize("kind", [OptionType.CALL, OptionType.PUT])
def test_black76_agrees_with_quantlib(kind: OptionType) -> None:
    ql_kind = ql.Option.Call if kind is OptionType.CALL else ql.Option.Put
    t, r, vol = 0.8, 0.035, 0.32
    discount = float(ql.FlatForward(0, ql.NullCalendar(), r, ql.Actual365Fixed()).discount(t))
    theirs = ql.blackFormula(ql_kind, 70.0, 75.0, vol * t**0.5, discount)
    ours = black76_value(kind, forward=75.0, strike=70.0, time=t, rate=r, volatility=vol)
    assert ours.price == pytest.approx(theirs, rel=1e-12)


def test_implied_volatility_agrees_with_quantlib() -> None:
    market = Market(TODAY, 100.0, 0.25, FlatRate(0.03), DividendYield(0.0), DayCount.ACT_365F)
    contract = OptionContract(OptionType.CALL, ExerciseStyle.EUROPEAN, 110.0, EXPIRY, "x", "EUR")
    option = _quantlib(OptionType.CALL, 100.0, 110.0, 0.03, 0.25)
    price = 4.10
    counter = ql.Actual365Fixed()
    process = ql.BlackScholesMertonProcess(
        ql.QuoteHandle(ql.SimpleQuote(100.0)),
        ql.YieldTermStructureHandle(ql.FlatForward(_ql_date(TODAY), 0.0, counter)),
        ql.YieldTermStructureHandle(ql.FlatForward(_ql_date(TODAY), 0.03, counter)),
        ql.BlackVolTermStructureHandle(
            ql.BlackConstantVol(_ql_date(TODAY), ql.TARGET(), 0.25, counter)
        ),
    )
    theirs = option.impliedVolatility(price, process, 1e-12, 500, 1e-4, 5.0)
    t = market.time_to(contract.expiry)
    ours = bsm_implied_volatility(price, OptionType.CALL, spot=100.0, strike=110.0, time=t,
                                  rate=0.03, dividend_yield=0.0)  # fmt: skip
    assert ours == pytest.approx(theirs, rel=1e-8)


# Trees (17.2a): American exercise against QuantLib's finite differences on a fine grid ------


def _american_quantlib(kind: OptionType, spot: float, strike: float, rate: float, vol: float,
                       q: float) -> float:  # fmt: skip
    ql.Settings.instance().evaluationDate = _ql_date(TODAY)
    counter = ql.Actual365Fixed()
    ql_kind = ql.Option.Call if kind is OptionType.CALL else ql.Option.Put
    option = ql.VanillaOption(
        ql.PlainVanillaPayoff(ql_kind, strike),
        ql.AmericanExercise(_ql_date(TODAY), _ql_date(EXPIRY)),
    )
    process = ql.BlackScholesMertonProcess(
        ql.QuoteHandle(ql.SimpleQuote(spot)),
        ql.YieldTermStructureHandle(ql.FlatForward(_ql_date(TODAY), q, counter)),
        ql.YieldTermStructureHandle(ql.FlatForward(_ql_date(TODAY), rate, counter)),
        ql.BlackVolTermStructureHandle(
            ql.BlackConstantVol(_ql_date(TODAY), ql.TARGET(), vol, counter)
        ),
    )
    option.setPricingEngine(ql.FdBlackScholesVanillaEngine(process, 2000, 2000))
    return float(option.NPV())


@pytest.mark.parametrize(
    ("kind", "spot", "strike", "rate", "vol", "q"),
    [
        (OptionType.PUT, 100.0, 100.0, 0.05, 0.25, 0.0),
        (OptionType.PUT, 90.0, 110.0, 0.03, 0.35, 0.01),
        (OptionType.CALL, 100.0, 95.0, 0.02, 0.30, 0.06),  # a yield above the rate: exercised
    ],
)
@pytest.mark.parametrize("method", ["binomial", "trinomial"])
def test_american_trees_agree_with_quantlib(
    kind: OptionType, spot: float, strike: float, rate: float, vol: float, q: float, method: str
) -> None:
    market = Market(TODAY, spot, vol, FlatRate(rate), DividendYield(q), DayCount.ACT_365F)
    contract = OptionContract(kind, ExerciseStyle.AMERICAN, strike, EXPIRY, "x", "EUR")
    ours = tree_value(contract, market, method=method, steps=2000)  # type: ignore[arg-type]
    theirs = _american_quantlib(kind, spot, strike, rate, vol, q)
    assert ours.price == pytest.approx(theirs, rel=5e-4)
    european = black_scholes(replace(contract, style=ExerciseStyle.EUROPEAN), market).price
    assert ours.price >= european - 1e-9


# Barriers and the grid (17.2b) ------------------------------------------------------------

_QL_BARRIER = {
    BarrierKind.DOWN_AND_OUT: "DownOut",
    BarrierKind.UP_AND_OUT: "UpOut",
    BarrierKind.DOWN_AND_IN: "DownIn",
    BarrierKind.UP_AND_IN: "UpIn",
}


def _process(spot: float, rate: float, vol: float, q: float) -> Any:
    ql.Settings.instance().evaluationDate = _ql_date(TODAY)
    counter = ql.Actual365Fixed()
    return ql.BlackScholesMertonProcess(
        ql.QuoteHandle(ql.SimpleQuote(spot)),
        ql.YieldTermStructureHandle(ql.FlatForward(_ql_date(TODAY), q, counter)),
        ql.YieldTermStructureHandle(ql.FlatForward(_ql_date(TODAY), rate, counter)),
        ql.BlackVolTermStructureHandle(
            ql.BlackConstantVol(_ql_date(TODAY), ql.TARGET(), vol, counter)
        ),
    )


def _barrier_option(kind: BarrierKind, option: OptionType, strike: float, level: float,
                    rebate: float) -> Any:  # fmt: skip
    ql_kind = ql.Option.Call if option is OptionType.CALL else ql.Option.Put
    return ql.BarrierOption(getattr(ql.Barrier, _QL_BARRIER[kind]), level, rebate,
                            ql.PlainVanillaPayoff(ql_kind, strike),
                            ql.EuropeanExercise(_ql_date(EXPIRY)))  # fmt: skip


@pytest.mark.parametrize("kind", list(BarrierKind))
@pytest.mark.parametrize("option", [OptionType.CALL, OptionType.PUT])
@pytest.mark.parametrize("strike", [90.0, 110.0])
def test_the_barrier_formula_agrees_with_quantlib(
    kind: BarrierKind, option: OptionType, strike: float
) -> None:
    level = 95.0 if kind.down else 105.0
    t = (EXPIRY - TODAY).days / 365
    ours = barrier_value(option, kind, spot=100.0, strike=strike, barrier=level, time=t,
                         rate=0.05, dividend_yield=0.02, volatility=0.3, rebate=2.0)  # fmt: skip
    theirs = _barrier_option(kind, option, strike, level, 2.0)
    theirs.setPricingEngine(ql.AnalyticBarrierEngine(_process(100.0, 0.05, 0.3, 0.02)))
    assert ours == pytest.approx(theirs.NPV(), rel=1e-10)


@pytest.mark.parametrize(
    ("kind", "option", "strike"),
    [
        (BarrierKind.DOWN_AND_OUT, OptionType.CALL, 100.0),
        (BarrierKind.UP_AND_OUT, OptionType.PUT, 100.0),
        (BarrierKind.DOWN_AND_IN, OptionType.PUT, 100.0),
    ],
)
def test_barriers_on_the_grid_agree_with_quantlibs_grid(
    kind: BarrierKind, option: OptionType, strike: float
) -> None:
    level = 90.0 if kind.down else 110.0
    market = Market(TODAY, 100.0, 0.3, FlatRate(0.05), DividendYield(0.02), DayCount.ACT_365F)
    contract = OptionContract(option, ExerciseStyle.EUROPEAN, strike, EXPIRY, "x", "EUR",
                              Barrier(kind, level))  # fmt: skip
    ours = pde_value(contract, market, spot_steps=800, time_steps=800)
    theirs = _barrier_option(kind, option, strike, level, 0.0)
    theirs.setPricingEngine(
        ql.FdBlackScholesBarrierEngine(_process(100.0, 0.05, 0.3, 0.02), 800, 800)
    )
    assert ours.price == pytest.approx(theirs.NPV(), abs=2e-3)


@pytest.mark.parametrize(
    ("kind", "spot", "strike", "rate", "vol", "q"),
    [
        (OptionType.PUT, 100.0, 100.0, 0.05, 0.25, 0.0),
        (OptionType.CALL, 100.0, 95.0, 0.02, 0.30, 0.06),
    ],
)
def test_american_options_on_the_grid_agree_with_quantlib(
    kind: OptionType, spot: float, strike: float, rate: float, vol: float, q: float
) -> None:
    market = Market(TODAY, spot, vol, FlatRate(rate), DividendYield(q), DayCount.ACT_365F)
    contract = OptionContract(kind, ExerciseStyle.AMERICAN, strike, EXPIRY, "x", "EUR")
    ours = pde_value(contract, market, spot_steps=800, time_steps=800)
    assert ours.price == pytest.approx(
        _american_quantlib(kind, spot, strike, rate, vol, q), rel=5e-4
    )


@pytest.mark.parametrize("antithetic", [False, True])
@pytest.mark.parametrize(
    ("kind", "spot", "strike", "rate", "vol", "q"),
    [CASES[0], CASES[1], CASES[3]],
)
def test_monte_carlo_and_its_error_agree_with_quantlib(
    kind: OptionType, spot: float, strike: float, rate: float, vol: float, q: float,
    antithetic: bool,
) -> None:  # fmt: skip
    """QuantLib's MCEuropeanEngine draws other numbers: its error estimate is ours."""
    market = Market(TODAY, spot, vol, FlatRate(rate), DividendYield(q), DayCount.ACT_365F)
    contract = OptionContract(kind, ExerciseStyle.EUROPEAN, strike, EXPIRY, "x", "EUR")
    paths = 131_072
    ours = monte_carlo_value(contract, market, paths=paths, generator="pseudo",
                             antithetic=antithetic, control_variate=False, replications=None,
                             seed=3)  # fmt: skip
    option = _quantlib(kind, spot, strike, rate, vol, q)
    option.setPricingEngine(ql.MCEuropeanEngine(
        _process(spot, rate, vol, q), "pseudorandom", timeSteps=1,
        requiredSamples=paths // 2 if antithetic else paths, seed=42,
        antitheticVariate=antithetic,
    ))  # fmt: skip
    theirs, error = float(option.NPV()), float(option.errorEstimate())
    assert ours.price.standard_error == pytest.approx(error, rel=0.05)
    assert abs(ours.price.value - theirs) < 4 * math.hypot(ours.price.standard_error, error)


# Exotic options in closed form (design note 17.4a) ------------------------------------------

_ANY = date(2026, 1, 2)


def _ql360(spot: float, rate: float, q: float, vol: float) -> Any:
    today = _ql_date(_ANY)
    ql.Settings.instance().evaluationDate = today
    counter = ql.Actual360()
    return ql.BlackScholesMertonProcess(
        ql.QuoteHandle(ql.SimpleQuote(spot)),
        ql.YieldTermStructureHandle(ql.FlatForward(today, q, counter)),
        ql.YieldTermStructureHandle(ql.FlatForward(today, rate, counter)),
        ql.BlackVolTermStructureHandle(ql.BlackConstantVol(today, ql.TARGET(), vol, counter)),
    )


def _ql_day(years: float) -> Any:
    return _ql_date(_ANY) + round(years * 360)  # Actual/360: whole days


@pytest.mark.parametrize("kind", [OptionType.CALL, OptionType.PUT])
@pytest.mark.parametrize(("spot", "strike", "t", "r", "q", "vol"),
                         [(100, 80, 0.75, 0.06, 0.06, 0.35), (70, 65, 0.5, 0.07, 0.05, 0.27),
                          (100, 110, 1.0, 0.02, -0.01, 0.15)])  # fmt: skip
def test_digitals_agree_with_quantlib(kind: OptionType, spot: float, strike: float, t: float,
                                      r: float, q: float, vol: float) -> None:  # fmt: skip
    ql_kind = ql.Option.Call if kind is OptionType.CALL else ql.Option.Put
    args = {"spot": spot, "strike": strike, "time": t, "rate": r, "dividend_yield": q,
            "volatility": vol}  # fmt: skip
    for payoff, ours in ((ql.CashOrNothingPayoff(ql_kind, strike, 10.0),
                          cash_or_nothing_value(kind, amount=10.0, **args)),
                         (ql.AssetOrNothingPayoff(ql_kind, strike),
                          asset_or_nothing_value(kind, **args))):  # fmt: skip
        option = ql.VanillaOption(payoff, ql.EuropeanExercise(_ql_day(t)))
        option.setPricingEngine(ql.AnalyticEuropeanEngine(_ql360(spot, r, q, vol)))
        assert ours == pytest.approx(option.NPV(), rel=1e-12)


@pytest.mark.parametrize("kind", [OptionType.CALL, OptionType.PUT])
def test_geometric_asians_agree_with_quantlib(kind: OptionType) -> None:
    ql_kind = ql.Option.Call if kind is OptionType.CALL else ql.Option.Put
    process = _ql360(80.0, 0.05, -0.03, 0.2)
    continuous = ql.ContinuousAveragingAsianOption(ql.Average.Geometric,
                                                   ql.PlainVanillaPayoff(ql_kind, 85.0),
                                                   ql.EuropeanExercise(_ql_day(0.25)))  # fmt: skip
    continuous.setPricingEngine(ql.AnalyticContinuousGeometricAveragePriceAsianEngine(process))
    ours = kemna_vorst_value(kind, spot=80, strike=85, time=0.25, rate=0.05, dividend_yield=-0.03,
                             volatility=0.2)  # fmt: skip
    assert ours == pytest.approx(continuous.NPV(), rel=1e-12)
    days = [30 * i for i in range(1, 13)]  # monthly on Actual/360
    dates = [_ql_date(_ANY) + d for d in days]
    discrete = ql.DiscreteAveragingAsianOption(ql.Average.Geometric, 1.0, 0, dates,
                                               ql.PlainVanillaPayoff(ql_kind, 100.0),
                                               ql.EuropeanExercise(dates[-1]))  # fmt: skip
    discrete.setPricingEngine(
        ql.AnalyticDiscreteGeometricAveragePriceAsianEngine(_ql360(100.0, 0.05, 0.01, 0.25))
    )
    ours = geometric_asian_value(kind, spot=100, strike=100, times=np.array(days) / 360,
                                 expiry=1.0, discount=FlatRate(0.05).discount,
                                 dividend_yield=0.01, volatility=0.25)  # fmt: skip
    assert ours == pytest.approx(discrete.NPV(), rel=1e-12)


@pytest.mark.parametrize(
    ("kind", "strike_kind", "extreme", "strike"),
    [
        (OptionType.CALL, LookbackStrike.FLOATING, 100.0, None),
        (OptionType.PUT, LookbackStrike.FLOATING, 125.0, None),
        (OptionType.CALL, LookbackStrike.FIXED, 125.0, 115.0),
        (OptionType.CALL, LookbackStrike.FIXED, 125.0, 130.0),
        (OptionType.PUT, LookbackStrike.FIXED, 110.0, 105.0),
        (OptionType.PUT, LookbackStrike.FIXED, 110.0, 118.0),
    ],
)
@pytest.mark.parametrize("q", [0.04, 0.0])
def test_lookbacks_agree_with_quantlib(
    kind: OptionType, strike_kind: LookbackStrike, extreme: float, strike: float | None, q: float
) -> None:
    ql_kind = ql.Option.Call if kind is OptionType.CALL else ql.Option.Put
    exercise = ql.EuropeanExercise(_ql_day(0.5))
    if strike_kind is LookbackStrike.FLOATING:
        option = ql.ContinuousFloatingLookbackOption(extreme, ql.FloatingTypePayoff(ql_kind),
                                                     exercise)  # fmt: skip
        option.setPricingEngine(ql.AnalyticContinuousFloatingLookbackEngine(
            _ql360(120.0, 0.10, q, 0.30)))  # fmt: skip
    else:
        assert strike is not None
        option = ql.ContinuousFixedLookbackOption(extreme, ql.PlainVanillaPayoff(ql_kind, strike),
                                                  exercise)  # fmt: skip
        option.setPricingEngine(ql.AnalyticContinuousFixedLookbackEngine(
            _ql360(120.0, 0.10, q, 0.30)))  # fmt: skip
    ours = lookback_value(kind, strike_kind, spot=120, extreme=extreme, strike=strike, time=0.5,
                          rate=0.10, dividend_yield=q, volatility=0.30)  # fmt: skip
    assert ours == pytest.approx(option.NPV(), rel=1e-10)


@pytest.mark.parametrize("kind", [OptionType.CALL, OptionType.PUT])
@pytest.mark.parametrize("underlying", [OptionType.CALL, OptionType.PUT])
def test_compounds_agree_with_quantlib_within_its_bivariate_normal(
    kind: OptionType, underlying: OptionType
) -> None:
    """QuantLib's compound engine uses a less precise bivariate normal (Drezner 1978).

    Its error of about 1e-7 per call is multiplied by the spot of 500; ours agrees with
    quadrature to 1e-10 (``test_exotics``).
    """
    ql_type = {OptionType.CALL: ql.Option.Call, OptionType.PUT: ql.Option.Put}
    option = ql.CompoundOption(ql.PlainVanillaPayoff(ql_type[kind], 50.0),
                               ql.EuropeanExercise(_ql_day(0.25)),
                               ql.PlainVanillaPayoff(ql_type[underlying], 520.0),
                               ql.EuropeanExercise(_ql_day(0.5)))  # fmt: skip
    option.setPricingEngine(ql.AnalyticCompoundOptionEngine(_ql360(500.0, 0.08, 0.03, 0.35)))
    ours = compound_value(kind, underlying, spot=500, strike=50, underlying_strike=520,
                          time=0.25, underlying_time=0.5, rate=0.08, dividend_yield=0.03,
                          volatility=0.35)  # fmt: skip
    assert ours == pytest.approx(option.NPV(), abs=2e-4)


def test_our_bivariate_normal_agrees_with_quantlibs_precise_one() -> None:
    for rho in (-0.999, -0.95, -0.7, -0.3, 0.0, 0.25, 0.5, 0.8, 0.93, 0.999):
        precise = ql.BivariateCumulativeNormalDistributionWe04DP(rho)
        for a in (-4.0, -1.3, 0.0, 0.4, 2.7):
            for b in (-3.1, -0.6, 0.0, 1.1, 3.9):
                assert bivariate_normal(a, b, rho) == pytest.approx(precise(a, b), abs=1e-14)


# --- 21.4: double and partial-time barriers ----------------------------------------------------


@pytest.mark.parametrize("kind", [OptionType.CALL, OptionType.PUT])
def test_double_barriers_agree_with_quantlib_for_a_strike_between_the_levels(
    kind: OptionType, rng: np.random.Generator
) -> None:
    """With five terms of its series, which are enough when the levels are not too near."""
    ql_type = {OptionType.CALL: ql.Option.Call, OptionType.PUT: ql.Option.Put}[kind]
    for _ in range(60):
        time, volatility = 0.25 * int(rng.integers(1, 9)), rng.uniform(0.1, 0.4)
        root = volatility * math.sqrt(time)
        lower, upper = 100 * np.exp(rng.uniform(0.6, 3.0, 2) * root * np.array([-1, 1]))
        strike, rate, q = rng.uniform(lower, upper), rng.uniform(0, 0.1), rng.uniform(0, 0.06)
        option = ql.DoubleBarrierOption(ql.DoubleBarrier.KnockOut, float(lower), float(upper), 0.0,
                                        ql.PlainVanillaPayoff(ql_type, strike),
                                        ql.EuropeanExercise(_ql_day(time)))  # fmt: skip
        option.setPricingEngine(
            ql.AnalyticDoubleBarrierEngine(_ql360(100.0, rate, q, volatility), 5))  # fmt: skip
        ours = double_barrier_value(kind, knock_out=True, spot=100.0, strike=strike,
                                    lower=float(lower), upper=float(upper), time=time, rate=rate,
                                    dividend_yield=q, volatility=volatility)  # fmt: skip
        assert ours == pytest.approx(option.NPV(), abs=1e-6)


_PARTIAL = {Watched.UNTIL: "Start", Watched.FROM_BEYOND_KNOCKS: "EndB2",
            Watched.FROM_CROSSING_ONLY: "EndB1"}  # fmt: skip


@pytest.mark.parametrize("watched", list(Watched))
@pytest.mark.parametrize("kind", [OptionType.CALL, OptionType.PUT])
def test_partial_time_barriers_agree_with_quantlib_and_exactly_with_its_bivariate_normal(
    kind: OptionType, watched: Watched, rng: np.random.Generator, monkeypatch: pytest.MonkeyPatch
) -> None:
    """QuantLib's engine takes Drezner's (1978) bivariate normal, as its compound one does."""
    ql_type = {OptionType.CALL: ql.Option.Call, OptionType.PUT: ql.Option.Put}[kind]
    cases = []
    for down in (True, False) * 15:
        months, start = int(rng.integers(2, 25)), rng.random()
        window = max(1, min(months - 1, round(start * months))) / 12
        time, volatility = months / 12, rng.uniform(0.1, 0.5)
        level = 100 * math.exp((-1 if down else 1) * rng.uniform(0.02, 0.4))
        strike, rate, q = 100 * math.exp(rng.uniform(-0.4, 0.4)), rng.uniform(0, 0.1), 0.03
        if watched is Watched.FROM_BEYOND_KNOCKS:  # it leaves out the other strikes
            above = kind is OptionType.PUT
            strike = level * math.exp((1 if above else -1) * rng.uniform(0.01, 0.4))
        option = ql.PartialTimeBarrierOption(
            ql.Barrier.DownOut if down else ql.Barrier.UpOut,
            getattr(ql.PartialBarrier, _PARTIAL[watched]), level, 0.0, _ql_day(window),
            ql.PlainVanillaPayoff(ql_type, strike), ql.EuropeanExercise(_ql_day(time)))  # fmt: skip
        engine = ql.AnalyticPartialTimeBarrierOptionEngine(_ql360(100.0, rate, q, volatility))
        option.setPricingEngine(engine)
        out = BarrierKind.DOWN_AND_OUT if down else BarrierKind.UP_AND_OUT
        inputs = {"spot": 100.0, "strike": strike, "barrier": level, "window_time": window,
                  "time": time, "rate": rate, "dividend_yield": q,
                  "volatility": volatility}  # fmt: skip
        cases.append((out, inputs, option.NPV()))
    for out, inputs, theirs in cases:
        assert partial_barrier_formula(kind, out, watched, **inputs).price == pytest.approx(
            theirs, abs=2e-3
        )
    monkeypatch.setattr(
        importlib.import_module("qrlab.derivatives.barriers"), "bivariate_normal",
        lambda a, b, rho: ql.BivariateCumulativeNormalDistributionDr78(rho)(a, b))  # fmt: skip
    for out, inputs, theirs in cases:
        assert partial_barrier_formula(kind, out, watched, **inputs).price == pytest.approx(
            theirs, abs=1e-8
        )


# --- 17.5a: SVI slices and Black-76's implied volatility --------------------------------------

_SVI_SLICES = (
    SviSlice(time=1.0, a=-0.0410, b=0.1331, m=0.3586, rho=0.3060, sigma=0.4153),  # Vogt's
    ssvi_slice(1.0, 0.04, SsviParameters(rho=-0.6, eta=1.0, gamma=0.4)),  # hand example 2
    ssvi_slice(0.25, 0.0121, SsviParameters(rho=0.3, eta=1.2, gamma=0.5)),
)


@pytest.mark.parametrize("piece", _SVI_SLICES)
def test_svi_slices_agree_with_quantlibs_svi_smile_section(piece: SviSlice) -> None:
    """QuantLib's parameters are in the order (a, b, sigma, rho, m)."""
    forward = 103.0
    section = ql.SviSmileSection(piece.time, forward,
                                 [piece.a, piece.b, piece.sigma, piece.rho, piece.m])  # fmt: skip
    for strike in np.linspace(40.0, 260.0, 45):
        ours = float(piece.implied_volatility(math.log(strike / forward)))
        assert ours == pytest.approx(section.volatility(float(strike)), abs=1e-14)
        assert piece.time * ours**2 == pytest.approx(section.variance(float(strike)), abs=1e-14)


@pytest.mark.parametrize("kind", [OptionType.CALL, OptionType.PUT])
@pytest.mark.parametrize(("strike", "time", "vol"), [(70.0, 0.1, 0.45), (100.0, 1.0, 0.2),
                                                     (150.0, 3.0, 0.31)])  # fmt: skip
def test_black76_implied_volatility_agrees_with_quantlib(
    kind: OptionType, strike: float, time: float, vol: float
) -> None:
    forward, discount = 104.0, math.exp(-0.025 * time)
    price = black76_value(kind, forward=forward, strike=strike, time=time, rate=0.025,
                          volatility=vol).price  # fmt: skip
    ql_type = {OptionType.CALL: ql.Option.Call, OptionType.PUT: ql.Option.Put}[kind]
    theirs = ql.blackFormulaImpliedStdDev(ql_type, strike, forward, price, discount, 0.0, 0.3,
                                          1e-14, 200) / math.sqrt(time)  # fmt: skip
    ours = black76_implied_volatility(price, kind, forward=forward, strike=strike, time=time,
                                      discount=discount)  # fmt: skip
    assert ours == pytest.approx(theirs, abs=1e-10)
    assert ours == pytest.approx(vol, abs=1e-10)


# --- 17.5b: local volatility ------------------------------------------------------------------


@pytest.fixture(scope="module")
def local_model() -> tuple[LocalVolatility, Any]:
    """Return the example's SSVI surface, ours and QuantLib's.

    QuantLib gets our implied volatilities on every day to two years and on 601 strikes,
    spaced in log from 10 to 1,000, interpolated bicubically. Our expiries fall on its days
    (73, 146, 365 and 730 days, Actual/365), so its time interpolation is ours.
    """
    parameters = SsviParameters(rho=-0.6, eta=1.0, gamma=0.4)
    times, vols = (73 / 365, 146 / 365, 1.0, 2.0), (0.22, 0.21, 0.2, 0.2)
    surface = VolSurface(tuple(ssvi_slice(t, v * v * t, parameters)
                               for t, v in zip(times, vols, strict=True)))  # fmt: skip
    model = LocalVolatility.flat_carry(surface, spot=100.0, rate=0.03, dividend_yield=0.01)
    today = _ql_date(TODAY)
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
    process = ql.BlackScholesMertonProcess(
        ql.QuoteHandle(ql.SimpleQuote(100.0)),
        dividends,
        rates,
        ql.BlackVolTermStructureHandle(black),
    )
    local = ql.LocalVolSurface(ql.BlackVolTermStructureHandle(black), rates, dividends, 100.0)
    return model, (process, local, today)


def test_local_volatility_agrees_with_quantlibs_local_vol_surface(
    local_model: tuple[LocalVolatility, Any],
) -> None:
    """QuantLib differentiates its interpolated surface; ours differentiates SVI exactly."""
    model, (_, local, _) = local_model
    for t in (0.1, 0.3, 0.75, 1.5):
        for strike in (80.0, 90.0, 100.0, 110.0, 120.0):
            ours = float(model.volatility(strike, t))
            assert ours == pytest.approx(local.localVol(t, strike, True), abs=1e-5)


def test_quantlibs_local_volatility_engines_converge_to_ours(
    local_model: tuple[LocalVolatility, Any],
) -> None:
    """QuantLib's grids converge at first order here; the gap falls as its grid grows."""
    model, (process, _, today) = local_model
    expiry = today + 365
    scheme = ql.FdmSchemeDesc.CrankNicolson()
    vanilla = ql.VanillaOption(ql.PlainVanillaPayoff(ql.Option.Call, 100.0),
                               ql.EuropeanExercise(expiry))  # fmt: skip
    vanilla.setPricingEngine(ql.FdBlackScholesVanillaEngine(process, 100, 100, 0, scheme, True))
    ours = local_vol_grid(OptionType.CALL, model=model, strike=100.0, time=1.0, spot_steps=800,
                          time_steps=800, vega=False).price  # fmt: skip
    assert vanilla.NPV() == pytest.approx(ours, abs=1e-2)
    theirs = []
    for n in (100, 200):
        option = ql.BarrierOption(ql.Barrier.UpOut, 130.0, 0.0,
                                  ql.PlainVanillaPayoff(ql.Option.Call, 100.0),
                                  ql.EuropeanExercise(expiry))  # fmt: skip
        option.setPricingEngine(ql.FdBlackScholesBarrierEngine(process, n, n, 0, scheme, True))
        theirs.append(option.NPV())
    ours = local_vol_grid(OptionType.CALL, model=model, strike=100.0, time=1.0, spot_steps=800,
                          time_steps=800, barrier=(BarrierKind.UP_AND_OUT, 130.0),
                          vega=False).price  # fmt: skip
    assert abs(theirs[1] - ours) < abs(theirs[0] - ours) < 3e-2


# --- 21.6: stochastic local volatility -------------------------------------------------------


@pytest.mark.parametrize("weight", [0.5, 1.0])
def test_stochastic_local_volatility_agrees_with_quantlibs(weight: float) -> None:
    """QuantLib finds the leverage by bins and values on a grid; ours by a kernel and on paths.

    Both approximate, so the gap allowed is the paths' noise and 0.06: QuantLib's own call is up
    to 0.02 from its exact value, 8.993, and its barrier at 130 is 0.04 to 0.06 below ours.
    """
    shape = SsviParameters(rho=-0.6, eta=1.0, gamma=0.4)
    times = [d / 365 for d in (31, 90, 181, 365, 731)]
    model = LocalVolatility.flat_carry(
        VolSurface(tuple(ssvi_slice(t, v * v * t, shape)
                         for t, v in zip(times, (0.22, 0.21, 0.205, 0.20, 0.20), strict=True))),
        spot=100.0, rate=0.03, dividend_yield=0.01)  # fmt: skip
    p = HestonParameters(v0=0.0533156, kappa=3.21763, theta=0.0481962, sigma=0.807082,
                         rho=-0.638609)  # fmt: skip
    grid = leverage_times(model, [1.0], steps_per_year=100, steps_between_expiries=30)
    fine, coarse = (calibrate_leverage(model, mixed_parameters(p, weight), times=grid,
                                       particles=20_000, seed=3, halved=halved)
                    for halved in (False, True))  # fmt: skip
    kinds = ((ql.Barrier.UpOut, BarrierKind.UP_AND_OUT, 120.0),
             (ql.Barrier.UpOut, BarrierKind.UP_AND_OUT, 130.0),
             (ql.Barrier.DownOut, BarrierKind.DOWN_AND_OUT, 85.0))  # fmt: skip
    barriers = [None, *((kind, level) for _, kind, level in kinds)]
    options = [LeverageOption(OptionType.CALL, 100.0, 1.0, barrier) for barrier in barriers]
    ours = leverage_values(options, fine=fine, coarse=coarse, paths=60_000, seed=4)

    today = _ql_date(TODAY)
    ql.Settings.instance().evaluationDate = today
    counter, end = ql.Actual365Fixed(), today + 365
    days = [1, 3, 7, 14, 21, 31, 45, 60, 75, 90, 120, 150, 181, 220, 260, 300, 330, 365, 380]
    strikes = 100 * np.exp(np.linspace(-1.0, 0.8, 181))
    matrix = ql.Matrix(strikes.size, len(days))
    for j, day in enumerate(days):
        for i, vol in enumerate(model.volatility(strikes, day / 365)):
            matrix[i][j] = float(vol)
    local = ql.FixedLocalVolSurface(today, [today + d for d in days],
                                    [float(k) for k in strikes], matrix, counter)  # fmt: skip
    rates, dividends = (ql.YieldTermStructureHandle(ql.FlatForward(today, r, counter))
                        for r in (0.03, 0.01))  # fmt: skip
    heston_model = ql.HestonModel(ql.HestonProcess(
        rates, dividends, ql.QuoteHandle(ql.SimpleQuote(100.0)), p.v0, p.kappa, p.theta, p.sigma,
        p.rho))  # fmt: skip
    leverage = ql.HestonSLVMCModel(local, heston_model, ql.MTBrownianGeneratorFactory(1), end,
                                   182, 100, 2**15, ql.DateVector(),
                                   weight).leverageFunction()  # fmt: skip
    settings = (100, 200, 50, 0, ql.FdmSchemeDesc.Hundsdorfer(), leverage, weight)
    payoff, exercise = ql.PlainVanillaPayoff(ql.Option.Call, 100.0), ql.EuropeanExercise(end)
    vanilla = ql.VanillaOption(payoff, exercise)
    vanilla.setPricingEngine(ql.FdHestonVanillaEngine(heston_model, *settings))
    theirs = [vanilla.NPV()]
    for kind, _, level in kinds:
        option = ql.BarrierOption(kind, level, 0.0, payoff, exercise)
        option.setPricingEngine(ql.FdHestonBarrierEngine(heston_model, *settings))
        theirs.append(option.NPV())
    for mine, other in zip(ours, theirs, strict=True):
        assert abs(mine.price.value - other) < 3 * mine.price.standard_error + 0.06


# --- 17.6a: Heston by its characteristic function --------------------------------------------

_FO = HestonParameters(v0=0.0175, kappa=1.5768, theta=0.0398, sigma=0.5751, rho=-0.5711)
_HESTON_CASES = [  # (parameters, expiry, rate, dividend yield)
    (_FO, date(2027, 1, 2), 0.0, 0.0),  # Fang and Oosterlee's benchmark
    (_FO, date(2027, 1, 2), 0.03, 0.01),
    (_FO, date(2036, 1, 2), 0.02, 0.0),
    (HestonParameters(v0=0.04, kappa=0.5, theta=0.04, sigma=1.0, rho=-0.9), date(2036, 1, 2),
     0.0, 0.0),  # Andersen's case I
    (HestonParameters(v0=0.04, kappa=0.3, theta=0.04, sigma=0.9, rho=-0.5), date(2041, 1, 2),
     0.01, 0.02),  # Andersen's case II, 15 years: the branch of the logarithm
    (HestonParameters(v0=0.04, kappa=1.5, theta=0.04, sigma=0.5, rho=0.4), date(2026, 3, 2),
     -0.005, 0.0),  # short, skewed up, a negative rate
]  # fmt: skip


def _heston_option(kind: OptionType, strike: float, parameters: HestonParameters, expiry: date,
                   rate: float, q: float, engine: str = "analytic") -> Any:  # fmt: skip
    today = _ql_date(TODAY)
    ql.Settings.instance().evaluationDate = today
    counter = ql.Actual365Fixed()
    process = ql.HestonProcess(
        ql.YieldTermStructureHandle(ql.FlatForward(today, rate, counter)),
        ql.YieldTermStructureHandle(ql.FlatForward(today, q, counter)),
        ql.QuoteHandle(ql.SimpleQuote(100.0)), parameters.v0, parameters.kappa,
        parameters.theta, parameters.sigma, parameters.rho,
    )  # fmt: skip
    model = ql.HestonModel(process)
    ql_kind = ql.Option.Call if kind is OptionType.CALL else ql.Option.Put
    option = ql.VanillaOption(ql.PlainVanillaPayoff(ql_kind, strike),
                              ql.EuropeanExercise(_ql_date(expiry)))  # fmt: skip
    if engine == "analytic":
        option.setPricingEngine(ql.AnalyticHestonEngine(model, 1e-14, 100000))
    elif engine == "cos":
        option.setPricingEngine(ql.COSHestonEngine(model))  # its defaults, L = 16, N = 200
    else:
        option.setPricingEngine(ql.COSHestonEngine(model, 16, 512))
    return option


@pytest.mark.parametrize(("parameters", "expiry", "rate", "q"), _HESTON_CASES)
@pytest.mark.parametrize("kind", [OptionType.CALL, OptionType.PUT])
def test_heston_agrees_with_quantlibs_analytic_engine(
    parameters: HestonParameters, expiry: date, rate: float, q: float, kind: OptionType
) -> None:
    market = Market(valuation_date=TODAY, spot=100.0, volatility=0.2, rates=FlatRate(rate),
                    dividends=DividendYield(q), day_count=DayCount.ACT_365F)  # fmt: skip
    for strike in (60.0, 90.0, 100.0, 115.0, 160.0):
        contract = OptionContract(option_type=kind, style=ExerciseStyle.EUROPEAN, strike=strike,
                                  expiry=expiry, underlying="Test", currency="EUR")  # fmt: skip
        ours = heston(contract, market, parameters)
        theirs = _heston_option(kind, strike, parameters, expiry, rate, q).NPV()
        assert ours.price == pytest.approx(theirs, abs=1e-8)
        assert ours.lewis == pytest.approx(theirs, abs=1e-8)


def test_quantlibs_cos_engine_at_its_defaults_misses_by_the_range() -> None:
    """Its defaults (L = 16 on c2 alone, N = 200) are 7.4e-7 below Lewis's value; ours 5e-10.

    Of the 7.4e-7, 6.6e-7 is the range: at 512 terms QuantLib's engine is still 6.6e-7 below.

    The printed 5.785155435... is Carr-Madan's with 2^18 points; QuantLib's analytic engine
    and our Lewis integral agree on 5.7851554344, 6e-10 below it.
    """
    contract = OptionContract(option_type=OptionType.CALL, style=ExerciseStyle.EUROPEAN,
                              strike=100.0, expiry=date(2027, 1, 2), underlying="Test",
                              currency="EUR")  # fmt: skip
    market = Market(valuation_date=TODAY, spot=100.0, volatility=0.2, rates=FlatRate(0.0),
                    dividends=None, day_count=DayCount.ACT_365F)  # fmt: skip
    theirs = _heston_option(OptionType.CALL, 100.0, _FO, date(2027, 1, 2), 0.0, 0.0, "cos").NPV()
    ours = heston(contract, market, _FO)
    assert ours.price == pytest.approx(5.785155435, abs=2e-9)  # printed (Fang and Oosterlee)
    assert abs(ours.difference) < 1e-9
    assert theirs - ours.lewis == pytest.approx(-7.37e-7, abs=0.01e-7)
    wider = _heston_option(OptionType.CALL, 100.0, _FO, date(2027, 1, 2), 0.0, 0.0, "cos512")
    assert wider.NPV() - ours.lewis == pytest.approx(-6.64e-7, abs=0.01e-7)


# --- 21.3: jumps on Heston, the model of Bates ------------------------------------------------


def test_bates_agrees_with_quantlibs_engine_on_random_options(rng: np.random.Generator) -> None:
    """QuantLib's adaptive integration: its fixed number of points is not always enough."""
    ql.Settings.instance().evaluationDate = _ql_date(TODAY)
    basis = ql.Actual365Fixed()

    def curve(rate: float) -> Any:
        return ql.YieldTermStructureHandle(ql.FlatForward(_ql_date(TODAY), rate, basis))

    for _ in range(40):
        parameters = HestonParameters(
            v0=rng.uniform(0.005, 0.2), kappa=rng.uniform(0.3, 6.0), theta=rng.uniform(0.01, 0.2),
            sigma=rng.uniform(0.05, 1.2), rho=rng.uniform(-0.95, 0.5),
        )  # fmt: skip
        jumps = PriceJumps(10 ** rng.uniform(-2, 1), rng.uniform(-0.35, 0.25), rng.uniform(0, 0.4))
        days = int(10 ** rng.uniform(0.85, 3.55))
        rate, q = rng.uniform(0.0, 0.06), rng.uniform(0.0, 0.04)
        strike = 100 * math.exp(rng.uniform(-1, 1) * min(1.0, 0.5 * math.sqrt(days / 365) + 0.1))
        kind = OptionType.CALL if rng.random() < 0.5 else OptionType.PUT
        expiry = TODAY + timedelta(days=days)
        contract = OptionContract(option_type=kind, style=ExerciseStyle.EUROPEAN,
                                  strike=strike, expiry=expiry,
                                  underlying="Index", currency="EUR")  # fmt: skip
        market = Market(spot=100.0, valuation_date=TODAY, volatility=0.2, rates=FlatRate(rate),
                        dividends=DividendYield(q), day_count=DayCount.ACT_365F)  # fmt: skip
        ours = heston(contract, market, parameters, jumps)
        process = ql.BatesProcess(
            curve(rate), curve(q), ql.QuoteHandle(ql.SimpleQuote(100.0)), parameters.v0,
            parameters.kappa, parameters.theta, parameters.sigma, parameters.rho, jumps.intensity,
            jumps.log_mean, jumps.volatility,
        )  # fmt: skip
        option = ql.VanillaOption(
            ql.PlainVanillaPayoff(ql.Option.Call if kind is OptionType.CALL else ql.Option.Put,
                                  strike), ql.EuropeanExercise(_ql_date(expiry)))  # fmt: skip
        option.setPricingEngine(ql.BatesEngine(ql.BatesModel(process), 1e-10, 100000))
        assert ours.price == pytest.approx(option.NPV(), abs=1e-6)
        assert ours.price == pytest.approx(ours.lewis, abs=1e-6)


# --- 17.6b: Heston on paths -------------------------------------------------------------------

_STEP_SCHEMES = {"qe": "QuadraticExponential", "qe_m": "QuadraticExponentialMartingale",
                 "euler": "FullTruncation"}  # fmt: skip


def _heston_process(parameters: HestonParameters, rate: float, q: float,
                    scheme: str = "qe_m") -> Any:  # fmt: skip
    today = _ql_date(TODAY)
    ql.Settings.instance().evaluationDate = today
    counter = ql.Actual365Fixed()
    return ql.HestonProcess(
        ql.YieldTermStructureHandle(ql.FlatForward(today, rate, counter)),
        ql.YieldTermStructureHandle(ql.FlatForward(today, q, counter)),
        ql.QuoteHandle(ql.SimpleQuote(100.0)), parameters.v0, parameters.kappa,
        parameters.theta, parameters.sigma, parameters.rho,
        getattr(ql.HestonProcess, _STEP_SCHEMES[scheme]),
    )  # fmt: skip


@pytest.mark.parametrize("scheme", ["qe", "qe_m", "euler"])
@pytest.mark.parametrize("parameters", [case[0] for case in _HESTON_CASES[2:]])
def test_heston_steps_agree_with_quantlibs_evolve(
    rng: np.random.Generator, scheme: str, parameters: HestonParameters
) -> None:
    """One step from many states: the same normals give the same step, both QE branches.

    QuantLib's ``evolve`` takes the spot's normal first and the variance's second. Under QE
    the spot's is the independent one; under full truncation it is the correlated one, so
    ours are mapped to it.
    """
    rate, q = 0.03, 0.01
    process = _heston_process(parameters, rate, q, scheme)
    root = math.sqrt(1.0 - parameters.rho**2)
    for _ in range(40):
        v = float(rng.uniform(0.0, 0.3))
        dt = float(rng.choice([0.01, 0.1, 0.5, 1.0]))
        zv, zx = (float(z) for z in rng.standard_normal(2))
        ours = heston_step(np.array([math.log(100.0)]), np.array([v]), step=dt,
                           drift=(rate - q) * dt, parameters=parameters,
                           scheme=scheme,  # type: ignore[arg-type]
                           z_variance=np.array([zv]), z_spot=np.array([zx]))  # fmt: skip
        if scheme == "euler":
            spot = parameters.rho * zv + root * zx
            normals = [spot, (zv - parameters.rho * spot) / root]
        else:
            normals = [zx, zv]
        theirs = process.evolve(0.0, ql.Array([100.0, v]), dt, ql.Array(normals))
        assert ours.variance[0] == pytest.approx(theirs[1], abs=1e-12)
        assert ours.log_spot[0] == pytest.approx(math.log(theirs[0]), abs=1e-12)


def test_qe_m_agrees_with_quantlibs_monte_carlo_engine() -> None:
    """Andersen's case III, five years, 20 steps: two independent runs of the same scheme."""
    parameters = HestonParameters(v0=0.09, kappa=1.0, theta=0.09, sigma=1.0, rho=-0.3)
    expiry = date(2031, 1, 2)
    market = Market(valuation_date=TODAY, spot=100.0, volatility=0.2, rates=FlatRate(0.02),
                    dividends=DividendYield(0.01), day_count=DayCount.ACT_365F)  # fmt: skip
    for kind, strike in ((OptionType.CALL, 100.0), (OptionType.PUT, 80.0)):
        contract = OptionContract(option_type=kind, style=ExerciseStyle.EUROPEAN, strike=strike,
                                  expiry=expiry, underlying="Test", currency="EUR")  # fmt: skip
        ours = heston_monte_carlo(contract, market, parameters, scheme="qe_m", steps=20,
                                  paths=2**15, antithetic=False, control_variate=False,
                                  seed=23).price  # fmt: skip
        ql_kind = ql.Option.Call if kind is OptionType.CALL else ql.Option.Put
        option = ql.VanillaOption(ql.PlainVanillaPayoff(ql_kind, strike),
                                  ql.EuropeanExercise(_ql_date(expiry)))  # fmt: skip
        option.setPricingEngine(ql.MCEuropeanHestonEngine(
            _heston_process(parameters, 0.02, 0.01), "pseudorandom", timeSteps=20,
            requiredSamples=2**15, seed=42))  # fmt: skip
        gap = ours.value - option.NPV()
        assert abs(gap) < 3.5 * math.hypot(ours.standard_error, option.errorEstimate())


def test_a_barrier_on_the_bridge_agrees_with_quantlibs_grid() -> None:
    """A down-and-out call watched continuously, QE-M with the bridge at 64 steps a year.

    The bridge takes each step's whole integrated variance; QuantLib's grid is the
    two-dimensional ``FdHestonBarrierEngine``.
    """
    parameters = HestonParameters(v0=0.04, kappa=1.5, theta=0.04, sigma=0.5, rho=-0.7)
    expiry = date(2027, 1, 2)
    market = Market(valuation_date=TODAY, spot=100.0, volatility=0.2, rates=FlatRate(0.02),
                    dividends=DividendYield(0.01), day_count=DayCount.ACT_365F)  # fmt: skip
    contract = OptionContract(option_type=OptionType.CALL, style=ExerciseStyle.EUROPEAN,
                              strike=100.0, expiry=expiry, underlying="Test", currency="EUR",
                              barrier=Barrier(BarrierKind.DOWN_AND_OUT, 80.0))  # fmt: skip
    ours = heston_monte_carlo(contract, market, parameters, scheme="qe_m", steps=64,
                              paths=2**16, antithetic=True, control_variate=True,
                              seed=29)  # fmt: skip
    option = ql.BarrierOption(ql.Barrier.DownOut, 80.0, 0.0,
                              ql.PlainVanillaPayoff(ql.Option.Call, 100.0),
                              ql.EuropeanExercise(_ql_date(expiry)))  # fmt: skip
    option.setPricingEngine(ql.FdHestonBarrierEngine(
        ql.HestonModel(_heston_process(parameters, 0.02, 0.01)), 200, 200, 100))  # fmt: skip
    grid = option.NPV()
    assert ours.price.covers(grid, 0.9995)
    assert ours.plain.covers(grid, 0.9995)


# --- 21.1: Heston on a grid -------------------------------------------------------------------


@pytest.mark.parametrize(("parameters", "expiry", "rate", "q", "error"), [
    (*_HESTON_CASES[0], 3e-3), (*_HESTON_CASES[1], 3e-3), (*_HESTON_CASES[5], 1e-3),
])  # fmt: skip
def test_the_heston_grid_agrees_with_quantlibs_grid(
    parameters: HestonParameters, expiry: date, rate: float, q: float, error: float
) -> None:
    """Both of 200 spot, 100 variance and 100 time steps, by Hundsdorfer-Verwer.

    The two discretise differently (QuantLib's far edges and spacing are its own).
    """
    engine = ql.FdHestonVanillaEngine(
        ql.HestonModel(_heston_process(parameters, rate, q)), 100, 200, 100, 0,
        ql.FdmSchemeDesc.Hundsdorfer())  # fmt: skip
    for kind, strike in ((OptionType.CALL, 100.0), (OptionType.PUT, 90.0)):
        option = _heston_option(kind, strike, parameters, expiry, rate, q)
        option.setPricingEngine(engine)
        ours = heston_grid(kind, spot=100.0, strike=strike,
                           time=(expiry - TODAY).days / 365, rate=rate, dividend_yield=q,
                           parameters=parameters, spot_steps=200, variance_steps=100,
                           time_steps=100, scheme="hundsdorfer_verwer")  # fmt: skip
        assert ours.price == pytest.approx(option.NPV(), abs=error)


@pytest.mark.parametrize(("kind", "barrier", "engine_kind", "level", "error"), [
    (OptionType.CALL, BarrierKind.DOWN_AND_OUT, "DownOut", 90.0, 1e-3),
    (OptionType.CALL, BarrierKind.DOWN_AND_IN, "DownIn", 90.0, 2e-3),
    (OptionType.PUT, BarrierKind.UP_AND_OUT, "UpOut", 115.0, 2e-3),
    # the payoff jumps at the barrier: QuantLib's value is still falling towards ours, by
    # 0.006 and 0.007 on its last two doublings (design note 21.1, section D)
    (OptionType.CALL, BarrierKind.UP_AND_OUT, "UpOut", 120.0, 3e-2),
])  # fmt: skip
def test_barriers_on_the_heston_grid_agree_with_quantlibs(
    kind: OptionType, barrier: BarrierKind, engine_kind: str, level: float, error: float
) -> None:
    expiry = date(2027, 1, 2)
    option = ql.BarrierOption(
        getattr(ql.Barrier, engine_kind), level, 0.0,
        ql.PlainVanillaPayoff(
            ql.Option.Call if kind is OptionType.CALL else ql.Option.Put, 100.0),
        ql.EuropeanExercise(_ql_date(expiry)))  # fmt: skip
    option.setPricingEngine(ql.FdHestonBarrierEngine(
        ql.HestonModel(_heston_process(_FO, 0.03, 0.01)), 100, 200, 100))  # fmt: skip
    ours = heston_grid(kind, spot=100.0, strike=100.0, time=1.0, rate=0.03, dividend_yield=0.01,
                       parameters=_FO, spot_steps=200, variance_steps=100, time_steps=100,
                       scheme="hundsdorfer_verwer", barrier=(barrier, level))  # fmt: skip
    assert ours.price == pytest.approx(option.NPV(), abs=error)


# --- 21.2: American options under Heston ------------------------------------------------------


@pytest.mark.parametrize("dates", [None, 10])
@pytest.mark.parametrize(("kind", "spot", "rate", "q"), [
    (OptionType.PUT, 100.0, 0.05, 0.0), (OptionType.PUT, 90.0, 0.05, 0.0),
    (OptionType.CALL, 100.0, 0.02, 0.06), (OptionType.CALL, 115.0, 0.02, 0.06),
])  # fmt: skip
def test_the_american_heston_grid_agrees_with_quantlibs(
    kind: OptionType, spot: float, rate: float, q: float, dates: int | None
) -> None:
    """At any time and on ten dates, both of 200 spot, 100 variance and 200 time steps.

    A Bermudan option of QuantLib takes calendar dates, up to half a day from equal ones. Its
    American option is exercised at the end of each time step only, so its value rises by half as
    much at every doubling of the steps (first order, measured up to 1,600): the comparison is
    with its limit, twice the value at 400 steps less the one at 200.
    """
    process = ql.HestonProcess(
        ql.YieldTermStructureHandle(ql.FlatForward(_ql_date(TODAY), rate, ql.Actual365Fixed())),
        ql.YieldTermStructureHandle(ql.FlatForward(_ql_date(TODAY), q, ql.Actual365Fixed())),
        ql.QuoteHandle(ql.SimpleQuote(spot)), _FO.v0, _FO.kappa, _FO.theta, _FO.sigma, _FO.rho,
    )  # fmt: skip
    if dates is None:
        exercise = ql.AmericanExercise(_ql_date(TODAY), _ql_date(date(2027, 1, 2)))
    else:
        exercise = ql.BermudanExercise([_ql_date(TODAY + timedelta(days=round(365 * i / dates)))
                                        for i in range(1, dates + 1)])  # fmt: skip
    ql_kind = ql.Option.Call if kind is OptionType.CALL else ql.Option.Put
    option = ql.VanillaOption(ql.PlainVanillaPayoff(ql_kind, 100.0), exercise)

    def theirs(steps: int) -> float:
        option.setPricingEngine(ql.FdHestonVanillaEngine(
            ql.HestonModel(process), steps, 200, 100, 0,
            ql.FdmSchemeDesc.Hundsdorfer()))  # fmt: skip
        return float(option.NPV())

    expected = theirs(200) if dates else 2 * theirs(400) - theirs(200)
    ours = heston_grid(kind, spot=spot, strike=100.0, time=1.0, rate=rate, dividend_yield=q,
                       parameters=_FO, spot_steps=200, variance_steps=100, time_steps=200,
                       scheme="hundsdorfer_verwer", exercise=ExerciseStyle.AMERICAN,
                       exercise_dates=dates)  # fmt: skip
    assert ours.price == pytest.approx(expected, abs=4e-3)


# --- 17.6c: calibration -----------------------------------------------------------------------

_SURFACE_DAYS = (31, 90, 181, 365, 731)  # the 17.5 example's expiries, from 2026-01-02
_SURFACE_ATM = (0.22, 0.21, 0.205, 0.20, 0.20)


def _surface_rows(rate: float, q: float) -> list[tuple[int, float, float, float, float, float]]:
    """Return the SSVI example's 40 quotes: days, time, forward, discount, strike, volatility."""
    rho, eta, gamma = -0.6, 1.0, 0.4
    rows = []
    for days, atm in zip(_SURFACE_DAYS, _SURFACE_ATM, strict=True):
        t = days / 365
        forward = 100.0 * math.exp((rate - q) * t)
        theta = atm * atm * t
        phi = eta * theta**-gamma * (1 + theta) ** (gamma - 1)
        for m in (-0.4, -0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3):
            k = m * math.sqrt(t)
            w = theta / 2 * (1 + rho * phi * k + math.sqrt((phi * k + rho) ** 2 + 1 - rho**2))
            rows.append((days, t, forward, math.exp(-rate * t), forward * math.exp(k),
                         math.sqrt(w / t)))  # fmt: skip
    return rows


def _rows_to_quotes(rows: list[tuple[int, float, float, float, float, float]]) -> HestonQuotes:
    return HestonQuotes(*(np.array([row[i] for row in rows]) for i in range(1, 6)))


def test_the_models_volatility_agrees_with_quantlibs_at_the_quotes() -> None:
    parameters = HestonParameters(v0=0.045, kappa=2.0, theta=0.05, sigma=0.7, rho=-0.65)
    rows = _surface_rows(0.03, 0.01)
    ours = heston_model_volatility(_rows_to_quotes(rows), parameters)
    for (days, t, forward, discount, strike, _), vol in zip(rows, ours, strict=True):
        kind = OptionType.PUT if strike < forward else OptionType.CALL
        expiry = date.fromordinal(TODAY.toordinal() + days)
        price = _heston_option(kind, strike, parameters, expiry, 0.03, 0.01).NPV()
        theirs = black76_implied_volatility(price, kind, forward=forward, strike=strike, time=t,
                                            discount=discount)  # fmt: skip
        assert vol == pytest.approx(theirs, abs=1e-8)


def test_quantlibs_calibration_reaches_the_same_fit() -> None:
    """QuantLib's own calibration, from another start, on the same quotes and the same loss."""
    rows = _surface_rows(0.03, 0.01)
    quotes = _rows_to_quotes(rows)
    ours = calibrate_heston(quotes, heston_starts(1, float(np.mean(quotes.volatility**2))))
    p = ours.parameters
    today = _ql_date(TODAY)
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
    assert kappa == pytest.approx(p.kappa, abs=1e-4)
    for theirs, mine in ((v0, p.v0), (theta, p.theta), (sigma, p.sigma), (rho, p.rho)):
        assert theirs == pytest.approx(mine, abs=1e-5)
    errors = np.array([helper.calibrationError() for helper in helpers])
    assert float(np.sqrt(np.mean(errors**2))) == pytest.approx(ours.rmse, abs=1e-9)
