"""Our Black-Scholes values against QuantLib's, an independent implementation (note 17.1).

QuantLib is a test-only dependency: the library never imports it (``test_architecture``).
"""

from __future__ import annotations

from dataclasses import replace
from datetime import date
from typing import Any

import pytest

from qrlab.derivatives import (
    CashDividends,
    DayCount,
    DividendYield,
    ExerciseStyle,
    FlatRate,
    Market,
    OptionContract,
    OptionType,
    black76_value,
    black_scholes,
    bsm_implied_volatility,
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
