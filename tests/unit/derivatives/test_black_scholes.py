"""Black-Scholes-Merton, Black-76 and the implied volatility (design note 17.1, step 17.1a).

Every expected value is the note's hand calculation, to four decimals, written before the
code; Hull's printed values are to two.
"""

from __future__ import annotations

import math
from datetime import date

import pytest

from qrlab.core.errors import ValidationError
from qrlab.derivatives import (
    CashDividends,
    DayCount,
    DividendYield,
    ExerciseStyle,
    FlatRate,
    Market,
    OptionContract,
    OptionType,
    OptionValue,
    black76,
    black76_value,
    black_scholes,
    bsm_implied_volatility,
    bsm_value,
    implied_volatility,
)

CALL, PUT = OptionType.CALL, OptionType.PUT


def _bsm(kind: OptionType, s: float, k: float, t: float, r: float, sigma: float,
         q: float = 0.0) -> OptionValue:  # fmt: skip
    return bsm_value(kind, spot=s, strike=k, time=t, rate=r, dividend_yield=q, volatility=sigma)


# 1. A European call and put (Hull, Example 15.6) ------------------------------------------


def test_hulls_call_and_put() -> None:
    call = _bsm(CALL, 42, 40, 0.5, 0.10, 0.20)
    put = _bsm(PUT, 42, 40, 0.5, 0.10, 0.20)
    assert call.d1 == pytest.approx(0.7693, abs=5e-5)
    assert call.d2 == pytest.approx(0.6278, abs=5e-5)
    assert call.price == pytest.approx(4.7594, abs=5e-5)
    assert put.price == pytest.approx(0.8086, abs=5e-5)


# 2. Put-call parity -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("s", "k", "t", "r", "q", "sigma"),
    [(42, 40, 0.5, 0.10, 0.0, 0.20), (930, 900, 2 / 12, 0.08, 0.03, 0.20),
     (100, 150, 3.0, -0.005, 0.02, 0.45), (1e-3, 1.0, 1.0, 0.03, 0.0, 0.3),
     (1e3, 1.0, 1.0, 0.03, 0.0, 0.3)],
)  # fmt: skip
def test_put_call_parity(s: float, k: float, t: float, r: float, q: float, sigma: float) -> None:
    call = _bsm(CALL, s, k, t, r, sigma, q)
    put = _bsm(PUT, s, k, t, r, sigma, q)
    forward_gap = s * math.exp(-q * t) - k * math.exp(-r * t)
    assert call.price - put.price == pytest.approx(forward_gap, rel=1e-12, abs=1e-12 * k)
    assert all(math.isfinite(v) for v in (call.price, put.price, call.delta, put.gamma))


def test_the_parity_example_by_hand() -> None:
    call = _bsm(CALL, 42, 40, 0.5, 0.10, 0.20)
    put = _bsm(PUT, 42, 40, 0.5, 0.10, 0.20)
    assert call.price - put.price == pytest.approx(3.9508, abs=5e-5)
    assert 42 - 40 * math.exp(-0.05) == pytest.approx(3.9508, abs=5e-5)


# 3. The Greeks (Hull, chapter 19) ---------------------------------------------------------


def test_hulls_greeks_and_their_units() -> None:
    value = _bsm(CALL, 49, 50, 20 / 52, 0.05, 0.20)
    assert value.price == pytest.approx(2.4005, abs=5e-5)
    assert value.delta == pytest.approx(0.5216, abs=5e-5)
    assert value.gamma == pytest.approx(0.0655, abs=5e-5)
    assert value.vega == pytest.approx(12.1055, abs=5e-5)  # per 1.00 of volatility
    assert value.vega_per_point == pytest.approx(0.1211, abs=5e-5)
    assert value.theta == pytest.approx(-4.3053, abs=5e-5)  # per year
    assert value.rho == pytest.approx(8.9070, abs=5e-5)  # per 1.00 of rate
    assert value.time == pytest.approx(20 / 52)


def test_put_greeks_by_their_identities() -> None:
    call = _bsm(CALL, 930, 900, 2 / 12, 0.08, 0.20, 0.03)
    put = _bsm(PUT, 930, 900, 2 / 12, 0.08, 0.20, 0.03)
    q, r, t = 0.03, 0.08, 2 / 12
    assert call.delta - put.delta == pytest.approx(math.exp(-q * t), rel=1e-12)
    assert call.gamma == pytest.approx(put.gamma, rel=1e-12)
    assert call.vega == pytest.approx(put.vega, rel=1e-12)
    # theta and rho of the parity c - p = S e^{-qt} - K e^{-rt}
    assert call.theta - put.theta == pytest.approx(
        q * 930 * math.exp(-q * t) - r * 900 * math.exp(-r * t), rel=1e-10
    )
    assert call.rho - put.rho == pytest.approx(900 * t * math.exp(-r * t), rel=1e-10)


# 4. Black-76 ------------------------------------------------------------------------------


def test_hulls_futures_put() -> None:
    put = black76_value(PUT, forward=20, strike=20, time=4 / 12, rate=0.09, volatility=0.25)
    assert put.price == pytest.approx(1.1166, abs=5e-5)
    call = black76_value(CALL, forward=20, strike=20, time=4 / 12, rate=0.09, volatility=0.25)
    assert call.price == pytest.approx(put.price, rel=1e-12)  # at the money forward


def test_black76_greeks_against_finite_differences() -> None:
    args = {"strike": 95.0, "time": 0.75, "rate": 0.03, "volatility": 0.3}
    value = black76_value(CALL, forward=100.0, **args)

    def price(f: float = 100.0, vol: float = 0.3, t: float = 0.75, r: float = 0.03) -> float:
        return black76_value(CALL, forward=f, strike=95.0, time=t, rate=r, volatility=vol).price

    h = 1e-4
    assert value.delta == pytest.approx((price(f=100 + h) - price(f=100 - h)) / (2 * h), rel=1e-7)
    g = 1e-2  # a second difference needs a larger step, or rounding dominates
    assert value.gamma == pytest.approx(
        (price(f=100 + g) - 2 * price() + price(f=100 - g)) / g**2, rel=1e-5
    )
    assert value.vega == pytest.approx(
        (price(vol=0.3 + h) - price(vol=0.3 - h)) / (2 * h), rel=1e-7
    )
    assert value.theta == pytest.approx(
        -(price(t=0.75 + h) - price(t=0.75 - h)) / (2 * h), rel=1e-6
    )
    assert value.rho == pytest.approx((price(r=0.03 + h) - price(r=0.03 - h)) / (2 * h), rel=1e-7)


# 5. Implied volatility --------------------------------------------------------------------


def test_hulls_implied_volatility() -> None:
    iv = bsm_implied_volatility(1.875, CALL, spot=21, strike=20, time=0.25, rate=0.10,
                                dividend_yield=0.0)  # fmt: skip
    assert iv == pytest.approx(0.2345, abs=5e-5)


@pytest.mark.parametrize("sigma", [0.05, 0.2, 0.8, 2.5])
@pytest.mark.parametrize("kind", [CALL, PUT])
def test_the_implied_volatility_round_trip(kind: OptionType, sigma: float) -> None:
    price = _bsm(kind, 100, 110, 1.5, 0.02, sigma, 0.01).price
    iv = bsm_implied_volatility(price, kind, spot=100, strike=110, time=1.5, rate=0.02,
                                dividend_yield=0.01)  # fmt: skip
    assert iv == pytest.approx(sigma, rel=1e-8)


def test_prices_outside_the_bounds_are_refused() -> None:
    args = {"spot": 21.0, "strike": 20.0, "time": 0.25, "rate": 0.10, "dividend_yield": 0.0}
    with pytest.raises(ValidationError, match=r"below the lower bound 1\.4938"):
        bsm_implied_volatility(1.40, CALL, **args)
    with pytest.raises(ValidationError, match="not below the upper bound 21"):
        bsm_implied_volatility(21.0, CALL, **args)
    with pytest.raises(ValidationError, match="upper bound"):
        bsm_implied_volatility(20.0, PUT, **args)  # a put is worth less than K e^{-rT}


# 6. A continuous dividend yield -----------------------------------------------------------


def test_hulls_index_option() -> None:
    assert _bsm(CALL, 930, 900, 2 / 12, 0.08, 0.20, 0.03).price == pytest.approx(51.8330, abs=5e-5)


# 7. Discrete dividends (escrowed) ---------------------------------------------------------


def test_hulls_escrowed_dividends_by_hand() -> None:
    pv = 0.5 * math.exp(-0.09 * 2 / 12) + 0.5 * math.exp(-0.09 * 5 / 12)
    assert pv == pytest.approx(0.9742, abs=5e-5)
    assert _bsm(CALL, 40 - pv, 40, 0.5, 0.09, 0.30).price == pytest.approx(3.6712, abs=5e-5)


def _market(**changes: object) -> Market:
    base: dict[str, object] = {
        "valuation_date": date(2026, 1, 1),
        "spot": 40.0,
        "volatility": 0.30,
        "rates": FlatRate(0.09),
        "dividends": CashDividends(((date(2026, 3, 1), 0.5), (date(2026, 6, 1), 0.5))),
        "day_count": DayCount.ACT_365F,
    }
    base.update(changes)
    return Market(**base)  # type: ignore[arg-type]


def _contract(kind: OptionType = CALL, *, expiry: date = date(2026, 7, 2),
              strike: float = 40.0, style: ExerciseStyle = ExerciseStyle.EUROPEAN,
              ) -> OptionContract:  # fmt: skip
    return OptionContract(kind, style, strike, expiry, "an index", "EUR")


def test_dated_dividends_are_the_escrowed_model() -> None:
    market = _market()
    t = 182 / 365
    pv = 0.5 * math.exp(-0.09 * 59 / 365) + 0.5 * math.exp(-0.09 * 151 / 365)
    expected = _bsm(CALL, 40 - pv, 40, t, 0.09, 0.30)
    value = black_scholes(_contract(), market)
    assert value.price == pytest.approx(expected.price, rel=1e-13)
    assert value.time == pytest.approx(t)


# Greeks of the dated layer against finite differences ------------------------------------


@pytest.mark.parametrize("kind", [CALL, PUT])
@pytest.mark.parametrize(
    "dividends",
    [None, DividendYield(0.02), CashDividends(((date(2026, 3, 1), 0.5), (date(2026, 6, 1), 0.5)))],
)
def test_dated_greeks_against_finite_differences(
    kind: OptionType, dividends: DividendYield | CashDividends | None
) -> None:
    market = _market(dividends=dividends)
    contract = _contract(kind)
    value = black_scholes(contract, market)

    def price(**changes: object) -> float:
        return black_scholes(contract, _market(dividends=dividends, **changes)).price

    h = 1e-4
    assert value.delta == pytest.approx(
        (price(spot=40 + h) - price(spot=40 - h)) / (2 * h), rel=1e-7
    )
    assert value.gamma == pytest.approx(
        (price(spot=40 + h) - 2 * value.price + price(spot=40 - h)) / h**2, rel=1e-4
    )
    assert value.vega == pytest.approx(
        (price(volatility=0.3 + h) - price(volatility=0.3 - h)) / (2 * h), rel=1e-7
    )
    assert value.rho == pytest.approx(
        (price(rates=FlatRate(0.09 + h)) - price(rates=FlatRate(0.09 - h))) / (2 * h), rel=1e-6
    )
    day = 1 / 365  # the valuation date one day either side, every cash flow's rate held
    later = price(valuation_date=date(2026, 1, 2))
    earlier = price(valuation_date=date(2025, 12, 31))
    assert value.theta == pytest.approx((later - earlier) / (2 * day), rel=1e-3)
    assert value.theta_per_day == pytest.approx(value.theta / 365, rel=1e-12)


# Black-76 and the implied volatility on contracts ----------------------------------------


def test_black76_on_a_contract() -> None:
    contract = _contract(PUT, expiry=date(2026, 5, 2), strike=20.0)
    value = black76(contract, futures_price=20.0, volatility=0.25, rates=FlatRate(0.09),
                    valuation_date=date(2026, 1, 2), day_count=DayCount.ACT_365F)  # fmt: skip
    expected = black76_value(PUT, forward=20, strike=20, time=120 / 365, rate=0.09, volatility=0.25)
    assert value.price == pytest.approx(expected.price, rel=1e-13)


def test_implied_volatility_on_a_contract() -> None:
    market = _market()
    price = black_scholes(_contract(PUT), market).price
    assert implied_volatility(price, _contract(PUT), _market(volatility=0.9)) == pytest.approx(
        0.30, rel=1e-8
    )


# 8. Edge cases ----------------------------------------------------------------------------


def test_one_day_and_a_tiny_volatility() -> None:
    one_day = _bsm(CALL, 100, 100, 1 / 365, 0.02, 0.2)
    assert one_day.price > 0
    assert math.isfinite(one_day.gamma)
    flat = _bsm(CALL, 110, 100, 1.0, 0.05, 1e-4)
    assert flat.price == pytest.approx(110 - 100 * math.exp(-0.05), rel=1e-9)
    otm = _bsm(PUT, 110, 100, 1.0, 0.05, 1e-4)
    assert otm.price == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"spot": 0.0}, "spot"),
        ({"spot": -1.0}, "spot"),
        ({"volatility": 0.0}, "volatility"),
        ({"volatility": math.nan}, "volatility"),
        ({"valuation_date": date(2026, 7, 2)}, "expiry"),
        ({"dividends": CashDividends(((date(2026, 8, 1), 0.5),))}, "after the expiry"),
        ({"dividends": CashDividends(((date(2026, 1, 1), 0.5),))}, "after the valuation date"),
        ({"dividends": CashDividends(((date(2026, 3, 1), 50.0),))}, "spot"),
    ],
)
def test_markets_are_checked(changes: dict[str, object], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        black_scholes(_contract(), _market(**changes))


def test_contracts_are_checked() -> None:
    with pytest.raises(ValidationError, match="strike"):
        _contract(strike=0.0)
    with pytest.raises(ValidationError, match=r"American exercise needs the trees of 17\.2"):
        black_scholes(_contract(style=ExerciseStyle.AMERICAN), _market())
    with pytest.raises(ValidationError, match="currency"):
        OptionContract(CALL, ExerciseStyle.EUROPEAN, 40.0, date(2026, 7, 2), "x", "euro")
    with pytest.raises(ValidationError, match="underlying"):
        OptionContract(CALL, ExerciseStyle.EUROPEAN, 40.0, date(2026, 7, 2), " ", "EUR")


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"spot": 0.0}, "spot"),
        ({"strike": -1.0}, "strike"),
        ({"time": 0.0}, "time"),
        ({"volatility": -0.1}, "volatility"),
        ({"rate": math.inf}, "rate"),
        ({"dividend_yield": math.nan}, "dividend_yield"),
    ],
)
def test_the_formula_checks_its_numbers(kwargs: dict[str, float], message: str) -> None:
    base = {"spot": 100.0, "strike": 100.0, "time": 1.0, "rate": 0.02, "dividend_yield": 0.0,
            "volatility": 0.2}  # fmt: skip
    base.update(kwargs)
    with pytest.raises(ValidationError, match=message):
        bsm_value(CALL, **base)


def test_theta_per_day_needs_a_day_count() -> None:
    with pytest.raises(ValidationError, match="day count"):
        _ = _bsm(CALL, 100, 100, 1.0, 0.02, 0.2).theta_per_day


def test_prices_the_search_cannot_reach_are_refused() -> None:
    args = {"spot": 100.0, "strike": 100.0, "time": 1.0, "rate": 0.0, "dividend_yield": 0.0}
    # Inside the bounds (0, 100) but below the value at the lowest volatility (about 0.004)
    with pytest.raises(ValidationError, match=r"below what volatilities from 0.0001 to 5 give"):
        bsm_implied_volatility(0.001, CALL, **args)
    # ... or above the value at the highest (about 98.76)
    with pytest.raises(ValidationError, match="above what volatilities"):
        bsm_implied_volatility(99.5, CALL, **args)


def test_black76_checks_its_contract() -> None:
    def value(style: ExerciseStyle, today: date) -> OptionValue:
        return black76(_contract(style=style), futures_price=40.0, volatility=0.2,
                       rates=FlatRate(0.02), valuation_date=today,
                       day_count=DayCount.ACT_360)  # fmt: skip

    with pytest.raises(ValidationError, match="American"):
        value(ExerciseStyle.AMERICAN, date(2026, 1, 1))
    with pytest.raises(ValidationError, match="after the valuation date"):
        value(ExerciseStyle.EUROPEAN, date(2026, 7, 2))
    assert value(ExerciseStyle.EUROPEAN, date(2026, 1, 1)).days_per_year == 360
