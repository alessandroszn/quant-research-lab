"""Our Black-Scholes values against QuantLib's, an independent implementation (note 17.1).

QuantLib is a test-only dependency: the library never imports it (``test_architecture``).
"""

from __future__ import annotations

import math
from dataclasses import replace
from datetime import date
from typing import Any

import pytest

from qrlab.derivatives import (
    Barrier,
    BarrierKind,
    CashDividends,
    DayCount,
    DividendYield,
    ExerciseStyle,
    FlatRate,
    Market,
    OptionContract,
    OptionType,
    barrier_value,
    black76_value,
    black_scholes,
    bsm_implied_volatility,
    monte_carlo_value,
    pde_value,
    tree_value,
)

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
