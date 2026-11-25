"""Crank-Nicolson on the Black-Scholes equation (design note 17.2, step 17.2b).

The expected values are the closed forms of 17.1, Haug's barrier formulas and the trees of
17.2a; the convergence order is measured, not assumed.
"""

from __future__ import annotations

from datetime import date
from typing import Any

import pytest

from qrlab.core.errors import ValidationError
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
    black_scholes,
    bsm_value,
    crank_nicolson,
    crr_value,
    pde,
    pde_value,
    tree_value,
)

CALL, PUT = OptionType.CALL, OptionType.PUT
EUROPEAN, AMERICAN = ExerciseStyle.EUROPEAN, ExerciseStyle.AMERICAN
HULL: dict[str, Any] = {"spot": 50.0, "strike": 50.0, "time": 5 / 12, "rate": 0.10,
                        "dividend_yield": 0.0, "volatility": 0.40}  # fmt: skip


def _grid(n: int, **changes: Any) -> Any:
    args = {**HULL, **changes}
    kind = args.pop("kind", PUT)
    exercise = args.pop("exercise", EUROPEAN)
    return crank_nicolson(kind, exercise, spot_steps=n, time_steps=n, **args)


# 5. Convergence: halving both steps divides the error by about four ----------------------


@pytest.mark.parametrize("kind", [CALL, PUT])
def test_european_values_converge_at_second_order(kind: OptionType) -> None:
    exact = bsm_value(kind, **HULL)
    errors = [abs(_grid(n, kind=kind).price - exact.price) for n in (200, 400, 800)]
    assert errors[2] < 1e-4
    assert errors[0] / errors[1] == pytest.approx(4.0, rel=0.05)  # measured: 4.00
    assert errors[1] / errors[2] == pytest.approx(4.0, rel=0.05)
    fine = _grid(400, kind=kind)
    assert fine.delta == pytest.approx(exact.delta, abs=1e-4)
    assert fine.gamma == pytest.approx(exact.gamma, abs=1e-4)
    assert fine.theta == pytest.approx(exact.theta, rel=5e-3)


def test_the_spot_is_a_grid_node_and_the_grid_is_stated() -> None:
    value = _grid(50)
    assert (value.spot_steps, value.time_steps) == (50, 50)


# American exercise ----------------------------------------------------------------------------


def test_hulls_american_put_agrees_with_the_tree() -> None:
    grid = _grid(800, exercise=AMERICAN).price
    tree = crr_value(PUT, AMERICAN, steps=4000, **HULL).price
    assert grid == pytest.approx(tree, abs=1e-3)  # both near 4.284
    assert grid > _grid(800).price  # the early-exercise premium


def test_an_american_call_without_dividends_is_european() -> None:
    american = _grid(200, kind=CALL, exercise=AMERICAN)
    european = _grid(200, kind=CALL)
    assert american.price == pytest.approx(european.price, rel=1e-10)
    assert american.boundary == ()


def test_the_put_boundary_rises_to_the_strike() -> None:
    value = _grid(400, exercise=AMERICAN)
    times = [t for t, _ in value.boundary]
    spots = [s for _, s in value.boundary]
    assert times == sorted(times)
    assert all(s <= 50.0 for s in spots)
    assert spots[0] < spots[-1]
    # Near expiry the boundary approaches K only like K(1 - sigma sqrt(tau ln(1/tau))): at the
    # first half step (tau = 0.0005) that is about 48.4, not K. Both methods agree on it.
    assert 48.0 < spots[-1] < 50.0
    tree = crr_value(PUT, AMERICAN, steps=400, **HULL).boundary
    assert spots[0] == pytest.approx(tree[0][1], rel=0.02)
    assert spots[-1] == pytest.approx(tree[-1][1], rel=0.02)


def test_cash_dividends_follow_the_escrowed_model() -> None:
    cash = ((3.5 / 12, 2.06),)
    args = {**HULL, "spot": 52.0}
    grid = crank_nicolson(PUT, AMERICAN, spot_steps=600, time_steps=600, cash=cash, **args)
    tree = crr_value(PUT, AMERICAN, steps=3000, cash=cash, **args)
    assert grid.price == pytest.approx(tree.price, abs=2e-3)  # Hull's put, near 4.22


# 6. Barriers --------------------------------------------------------------------------------

HAUG: dict[str, Any] = {"spot": 100.0, "time": 0.5, "rate": 0.08, "dividend_yield": 0.04,
                        "volatility": 0.25}  # fmt: skip


@pytest.mark.parametrize(
    ("kind", "option", "level", "strike"),
    [
        (BarrierKind.DOWN_AND_OUT, CALL, 95.0, 90.0),
        (BarrierKind.DOWN_AND_OUT, PUT, 95.0, 100.0),
        (BarrierKind.UP_AND_OUT, CALL, 105.0, 90.0),
        (BarrierKind.UP_AND_OUT, PUT, 105.0, 110.0),
        (BarrierKind.DOWN_AND_IN, CALL, 95.0, 100.0),
        (BarrierKind.UP_AND_IN, PUT, 105.0, 100.0),
    ],
)
def test_barriers_on_the_grid_agree_with_the_closed_form(
    kind: BarrierKind, option: OptionType, level: float, strike: float
) -> None:
    exact = barrier_value(option, kind, strike=strike, barrier=level, rebate=0.0, **HAUG)
    grid = crank_nicolson(option, EUROPEAN, strike=strike, spot_steps=800, time_steps=800,
                          barrier=(kind, level), **HAUG)  # fmt: skip
    assert grid.price == pytest.approx(exact, abs=2e-3)


def test_a_far_barrier_is_almost_no_barrier() -> None:
    far = crank_nicolson(CALL, EUROPEAN, strike=100.0, spot_steps=400, time_steps=400,
                         barrier=(BarrierKind.DOWN_AND_OUT, 40.0), **HAUG)  # fmt: skip
    closed = barrier_value(CALL, BarrierKind.DOWN_AND_OUT, strike=100.0, barrier=40.0,
                           rebate=0.0, **HAUG)  # fmt: skip
    vanilla = bsm_value(CALL, strike=100.0, **HAUG).price
    assert far.price == pytest.approx(closed, abs=2e-3)
    assert closed == pytest.approx(vanilla, abs=1e-6)


def test_an_american_knock_out_is_worth_at_least_the_european() -> None:
    args = {"strike": 100.0, "spot_steps": 300, "time_steps": 300,
            "barrier": (BarrierKind.UP_AND_OUT, 110.0), **HAUG}  # fmt: skip
    american = crank_nicolson(PUT, AMERICAN, **args).price
    assert american >= crank_nicolson(PUT, EUROPEAN, **args).price


# The dated layer ----------------------------------------------------------------------------


def _market(**changes: object) -> Market:
    base: dict[str, object] = {"valuation_date": date(2026, 1, 1), "spot": 100.0,
                               "volatility": 0.25, "rates": FlatRate(0.08),
                               "dividends": DividendYield(0.04),
                               "day_count": DayCount.ACT_365F}  # fmt: skip
    base.update(changes)
    return Market(**base)  # type: ignore[arg-type]


def _contract(kind: OptionType = CALL, style: ExerciseStyle = EUROPEAN,
              barrier: Barrier | None = None) -> OptionContract:  # fmt: skip
    return OptionContract(kind, style, 100.0, date(2026, 7, 1), "x", "EUR", barrier)


def test_a_dated_contract_on_the_grid() -> None:
    value = pde_value(_contract(), _market(), spot_steps=400, time_steps=400)
    closed = black_scholes(_contract(), _market())
    assert value.method == "crank_nicolson"
    assert value.price == pytest.approx(closed.price, abs=2e-3)
    assert value.vega == pytest.approx(closed.vega, rel=1e-3)
    assert value.rho == pytest.approx(closed.rho, rel=1e-3)
    out = Barrier(BarrierKind.DOWN_AND_OUT, 90.0)
    barred = pde_value(_contract(barrier=out), _market(), spot_steps=400, time_steps=400)
    assert barred.price < value.price


def test_barriers_are_refused_where_they_do_not_belong() -> None:
    out = Barrier(BarrierKind.DOWN_AND_OUT, 90.0)
    with pytest.raises(ValidationError, match="Crank-Nicolson"):
        black_scholes(_contract(barrier=out), _market())
    with pytest.raises(ValidationError, match="Crank-Nicolson"):
        tree_value(_contract(barrier=out), _market(), method="binomial", steps=50)
    into = Barrier(BarrierKind.DOWN_AND_IN, 90.0)
    with pytest.raises(ValidationError, match="in-out parity holds for European"):
        pde_value(_contract(PUT, AMERICAN, into), _market(), spot_steps=50, time_steps=50)
    cash = _market(dividends=CashDividends(((date(2026, 3, 1), 1.0),)))
    with pytest.raises(ValidationError, match="cash dividends"):
        pde_value(_contract(barrier=out), cash, spot_steps=50, time_steps=50)


# 8. Refusals --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"spot_steps": 2}, "at least 4 spot steps"),
        ({"time_steps": 0}, "at least 2 time steps"),
        ({"barrier": (BarrierKind.DOWN_AND_OUT, 50.0)}, "at or beyond its barrier"),
        ({"barrier": (BarrierKind.UP_AND_OUT, 49.0)}, "at or beyond its barrier"),
        ({"volatility": 0.0}, "volatility"),
        ({"rate": 3.0, "volatility": 0.05, "spot_steps": 4}, "more spot steps"),
    ],
)
def test_the_grid_refuses(changes: dict[str, Any], message: str) -> None:
    args: dict[str, Any] = {**HULL, "spot_steps": 50, "time_steps": 50, **changes}
    with pytest.raises(ValidationError, match=message):
        crank_nicolson(PUT, EUROPEAN, **args)


def test_a_barrier_contract_is_checked() -> None:
    with pytest.raises(ValidationError, match="barrier level"):
        Barrier(BarrierKind.DOWN_AND_OUT, 0.0)


def test_the_remaining_refusals(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValidationError, match="barrier level"):
        crank_nicolson(PUT, EUROPEAN, spot_steps=50, time_steps=50,
                       barrier=(BarrierKind.DOWN_AND_OUT, -1.0), **HULL)  # fmt: skip
    with pytest.raises(ValidationError, match="present value"):
        crank_nicolson(PUT, EUROPEAN, spot_steps=50, time_steps=50, cash=((0.1, 60.0),),
                       **HULL)  # fmt: skip
    with pytest.raises(ValidationError, match="after the valuation date"):
        pde_value(_contract(), _market(valuation_date=date(2026, 7, 1)), spot_steps=50,
                  time_steps=50)  # fmt: skip
    monkeypatch.setattr(pde, "MAX_POLICY_ITERATIONS", 0)
    with pytest.raises(ValidationError, match="did not settle within 0 policy iterations"):
        _grid(50, exercise=AMERICAN)
