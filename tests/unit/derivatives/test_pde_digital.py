"""Digital options on the Crank-Nicolson grid (design note 17.4, step 17.4b).

The expected values are 17.4a's closed forms. A digital's payoff jumps at the strike: the
Rannacher start keeps the jump from oscillating, and the node whose cell holds the strike
takes the payoff's average over its cell (Pooley, Vetzal and Forsyth 2003), so the error
falls at second order wherever the strike lies between nodes. The order is measured, not
assumed.
"""

from __future__ import annotations

from datetime import date
from typing import Any

import pytest

from qrlab.core.errors import ValidationError
from qrlab.derivatives import (
    Asian,
    Average,
    Barrier,
    BarrierKind,
    CashDividends,
    DayCount,
    Digital,
    DigitalKind,
    DividendYield,
    ExerciseStyle,
    FlatRate,
    Market,
    OptionContract,
    OptionType,
    asset_or_nothing_value,
    cash_or_nothing_value,
    crank_nicolson,
    exotic_monte_carlo_value,
    exotic_value,
    pde_value,
)

CALL, PUT = OptionType.CALL, OptionType.PUT
CASH, ASSET = Digital(DigitalKind.CASH, 10.0), Digital(DigitalKind.ASSET)
MARKET: dict[str, Any] = {"spot": 100.0, "time": 0.75, "rate": 0.06, "dividend_yield": 0.02,
                          "volatility": 0.35}  # fmt: skip
TODAY, EXPIRY = date(2026, 1, 2), date(2027, 1, 2)


def _exact(kind: OptionType, digital: Digital, strike: float) -> float:
    if digital.kind is DigitalKind.CASH:
        assert digital.amount is not None
        return cash_or_nothing_value(kind, strike=strike, amount=digital.amount, **MARKET)
    return asset_or_nothing_value(kind, strike=strike, **MARKET)


def _grid(kind: OptionType, digital: Digital, strike: float, n: int) -> Any:
    return crank_nicolson(kind, ExerciseStyle.EUROPEAN, strike=strike, spot_steps=n,
                          time_steps=n, digital=digital, **MARKET)  # fmt: skip


@pytest.mark.parametrize("digital", [CASH, ASSET])
@pytest.mark.parametrize("kind", [CALL, PUT])
@pytest.mark.parametrize("strike", [80.0, 107.3])
def test_a_digital_converges_at_second_order(kind: OptionType, digital: Digital,
                                             strike: float) -> None:  # fmt: skip
    exact = _exact(kind, digital, strike)
    errors = [abs(_grid(kind, digital, strike, n).price - exact) for n in (200, 400, 800)]
    assert errors[2] < 2e-4 * max(exact, 1.0)
    assert errors[0] / errors[2] > 10  # second order: 16 by halving twice


@pytest.mark.parametrize("digital", [CASH, ASSET])
def test_a_strike_on_a_node_takes_half_the_jump(digital: Digital) -> None:
    exact = _exact(CALL, digital, 100.0)
    assert _grid(CALL, digital, 100.0, 400).price == pytest.approx(exact, rel=1e-3)


def test_a_strike_beyond_the_grid() -> None:
    # Far beyond the grid's five standard deviations, no cell holds the strike.
    assert _grid(CALL, CASH, 1e4, 50).price == pytest.approx(0.0, abs=1e-12)
    assert _grid(PUT, ASSET, 1e4, 50).price == pytest.approx(_exact(PUT, ASSET, 1e4), rel=1e-3)


def test_the_digital_parities_on_the_grid() -> None:
    calls = _grid(CALL, CASH, 107.3, 400).price + _grid(PUT, CASH, 107.3, 400).price
    assert calls == pytest.approx(_exact(CALL, CASH, 1e-9), rel=1e-6)  # 10 e^{-rT}


def _market(**changes: Any) -> Market:
    args: dict[str, Any] = {"valuation_date": TODAY, "spot": 100.0, "volatility": 0.20,
                            "rates": FlatRate(0.05), "dividends": DividendYield(0.02),
                            "day_count": DayCount.ACT_365F}  # fmt: skip
    args.update(changes)
    return Market(**args)


def _contract(kind: OptionType, strike: float, **changes: Any) -> OptionContract:
    return OptionContract(kind, ExerciseStyle.EUROPEAN, strike, EXPIRY, "x", "USD", **changes)


@pytest.mark.parametrize("digital", [CASH, ASSET])
@pytest.mark.parametrize("kind", [CALL, PUT])
def test_three_methods_agree_on_a_digital(kind: OptionType, digital: Digital) -> None:
    contract = _contract(kind, 105.0, payoff=digital)
    market = _market()
    exact = exotic_value(contract, market)
    grid = pde_value(contract, market, spot_steps=400, time_steps=400)
    assert grid.method == "crank_nicolson"
    scale = max(exact.price, 1.0)
    assert grid.price == pytest.approx(exact.price, abs=1e-4 * scale)
    assert grid.delta == pytest.approx(exact.delta, abs=1e-4 * scale)
    assert grid.gamma == pytest.approx(exact.gamma, abs=1e-4 * scale)
    assert grid.vega == pytest.approx(exact.vega, abs=1e-3 * scale)
    assert grid.rho == pytest.approx(exact.rho, abs=1e-3 * scale)
    mc = exotic_monte_carlo_value(contract, market, paths=65_536, generator="pseudo",
                                  antithetic=True, control_variate=True, replications=None,
                                  seed=11)  # fmt: skip
    assert mc.price.covers(exact.price, 0.9999)
    assert mc.price.covers(grid.price, 0.9999)


def test_three_methods_agree_on_a_continuous_barrier() -> None:
    contract = _contract(CALL, 100.0, barrier=Barrier(BarrierKind.DOWN_AND_OUT, 90.0))
    market = _market()
    exact = exotic_value(contract, market).price
    grid = pde_value(contract, market, spot_steps=400, time_steps=400).price
    mc = exotic_monte_carlo_value(contract, market, paths=65_536, generator="pseudo",
                                  antithetic=True, control_variate=True, replications=None,
                                  seed=11)  # fmt: skip
    assert grid == pytest.approx(exact, abs=1e-3)
    assert mc.price.covers(exact, 0.9999)
    assert mc.price.covers(grid, 0.9999)


def test_a_digital_with_cash_dividends_on_the_grid() -> None:
    contract = _contract(CALL, 95.0, payoff=ASSET)
    market = _market(dividends=CashDividends(((date(2026, 7, 2), 2.0),)))
    exact = exotic_value(contract, market).price
    grid = pde_value(contract, market, spot_steps=400, time_steps=400).price
    assert grid == pytest.approx(exact, rel=1e-4)


def test_the_grid_refuses_what_it_cannot_value() -> None:
    with pytest.raises(ValidationError, match="European"):
        crank_nicolson(CALL, ExerciseStyle.AMERICAN, strike=100.0, spot_steps=50,
                       time_steps=50, digital=CASH, **MARKET)  # fmt: skip
    with pytest.raises(ValidationError, match="barrier"):
        crank_nicolson(CALL, ExerciseStyle.EUROPEAN, strike=100.0, spot_steps=50,
                       time_steps=50, digital=CASH, barrier=(BarrierKind.DOWN_AND_OUT, 80.0),
                       **MARKET)  # fmt: skip
    asian = _contract(CALL, 100.0, payoff=Asian(Average.GEOMETRIC, 4))
    with pytest.raises(ValidationError, match="exotic_value"):
        pde_value(asian, _market(), spot_steps=50, time_steps=50)
