"""Binomial and trinomial trees, European and American (design note 17.2, step 17.2a).

Every expected value is the note's hand calculation, written before the code; Hull's printed
values are in the comments.
"""

from __future__ import annotations

import math
from datetime import date
from typing import Any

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
    binomial_lattice,
    black_scholes,
    bsm_value,
    crr_value,
    tree_value,
    trinomial_value,
)

CALL, PUT = OptionType.CALL, OptionType.PUT
EUROPEAN, AMERICAN = ExerciseStyle.EUROPEAN, ExerciseStyle.AMERICAN
HULL: dict[str, Any] = {"spot": 50.0, "strike": 50.0, "time": 5 / 12, "rate": 0.10,
                        "dividend_yield": 0.0, "volatility": 0.40}  # fmt: skip


# 1. A two-step tree (Hull's example; he prints 4.1923 and 5.0894 with p rounded to 0.6282) --


def _two_step(exercise: ExerciseStyle) -> float:
    return binomial_lattice(PUT, exercise, spot=50, strike=52, time=2.0, rate=0.05,
                            dividend_yield=0.0, up=1.2, down=0.8, steps=2).price  # fmt: skip


def test_the_two_step_tree_by_hand() -> None:
    p = (math.exp(0.05) - 0.8) / 0.4
    assert p == pytest.approx(0.628178, abs=5e-7)
    european = math.exp(-0.1) * (2 * p * (1 - p) * 4 + (1 - p) ** 2 * 20)
    assert european == pytest.approx(4.1927, abs=5e-5)
    assert _two_step(EUROPEAN) == pytest.approx(european, rel=1e-14)
    assert _two_step(AMERICAN) == pytest.approx(5.0896, abs=5e-5)


def test_the_two_step_greeks_by_hand() -> None:
    value = binomial_lattice(PUT, AMERICAN, spot=50, strike=52, time=2.0, rate=0.05,
                             dividend_yield=0.0, up=1.2, down=0.8, steps=2)  # fmt: skip
    p, disc = (math.exp(0.05) - 0.8) / 0.4, math.exp(-0.05)
    up = disc * (1 - p) * 4  # S = 60: continuing, 1.4147
    down = 12.0  # S = 40: exercised (continuing is 9.4639)
    assert value.delta == pytest.approx((up - down) / (60 - 40), rel=1e-12)
    gamma = ((0.0 - 4.0) / (72 - 48) - (4.0 - 20.0) / (48 - 32)) / (0.5 * (72 - 32))
    assert value.gamma == pytest.approx(gamma, rel=1e-12)
    # theta from the middle node two steps on (S = 48, worth 4) and the root
    assert value.theta == pytest.approx((4.0 - value.price) / 2.0, rel=1e-12)


# 2. An American put on a CRR tree (Hull, Example 21.1: 4.49, 4.263, 4.272, 4.278) ----------


@pytest.mark.parametrize(
    ("steps", "expected"), [(5, 4.4885), (30, 4.2634), (50, 4.2720), (100, 4.2781)]
)
def test_hulls_american_put(steps: int, expected: float) -> None:
    assert crr_value(PUT, AMERICAN, steps=steps, **HULL).price == pytest.approx(expected, abs=5e-5)


# 3. A known dividend (Hull: 4.44) ----------------------------------------------------------


def test_hulls_put_with_a_known_dividend() -> None:
    args = {**HULL, "spot": 52.0}
    value = crr_value(PUT, AMERICAN, steps=5, cash=((3.5 / 12, 2.06),), **args)
    assert value.price == pytest.approx(4.4404, abs=5e-5)
    european = crr_value(PUT, EUROPEAN, steps=2000, cash=((3.5 / 12, 2.06),), **args).price
    escrowed = 52.0 - 2.06 * math.exp(-0.10 * 3.5 / 12)
    closed = bsm_value(PUT, spot=escrowed, strike=50, time=5 / 12, rate=0.10, dividend_yield=0.0,
                       volatility=0.40).price  # fmt: skip
    assert european == pytest.approx(closed, abs=2e-3)  # the same escrowed model


# 4. No early exercise for a call without dividends -----------------------------------------


@pytest.mark.parametrize("method", [crr_value, trinomial_value])
def test_an_american_call_without_dividends_is_european(method: object) -> None:
    assert callable(method)
    american = method(CALL, AMERICAN, steps=200, **HULL)
    european = method(CALL, EUROPEAN, steps=200, **HULL)
    assert american.price == pytest.approx(european.price, rel=1e-13)
    assert american.boundary == ()  # never exercised


def test_an_american_call_with_a_yield_is_worth_more() -> None:
    args = {**HULL, "dividend_yield": 0.08}
    american = crr_value(CALL, AMERICAN, steps=200, **args).price
    assert american > crr_value(CALL, EUROPEAN, steps=200, **args).price


# 5. Convergence ----------------------------------------------------------------------------


def test_crr_converges_like_one_over_n() -> None:
    exact = bsm_value(PUT, **HULL).price
    errors = {n: abs(crr_value(PUT, EUROPEAN, steps=n, **HULL).price - exact)
              for n in (5, 30, 500)}  # fmt: skip
    assert crr_value(PUT, EUROPEAN, steps=5, **HULL).price == pytest.approx(4.3190, abs=5e-5)
    assert crr_value(PUT, EUROPEAN, steps=30, **HULL).price == pytest.approx(4.0337, abs=5e-5)
    assert errors[500] < errors[30] < errors[5]
    assert errors[500] * 500 < 2.0  # about 1/N: the error times N stays bounded


def test_the_trinomial_tree_by_hand_on_two_steps() -> None:
    dt = (5 / 12) / 2
    up = math.exp(0.40 * math.sqrt(3 * dt))
    tilt = math.sqrt(dt / (12 * 0.40**2)) * (0.10 - 0.08)
    p_up, p_mid, p_down = 1 / 6 + tilt, 2 / 3, 1 / 6 - tilt
    payoff = [max(50 - 50 * up**k, 0.0) for k in (2, 1, 0, -1, -2)]
    disc = math.exp(-0.10 * dt)
    level = [disc * (p_up * payoff[i] + p_mid * payoff[i + 1] + p_down * payoff[i + 2])
             for i in range(3)]  # fmt: skip
    root = disc * (p_up * level[0] + p_mid * level[1] + p_down * level[2])
    assert trinomial_value(PUT, EUROPEAN, steps=2, **HULL).price == pytest.approx(root, rel=1e-14)


def test_the_trinomial_tree_converges_like_one_over_n_and_agrees() -> None:
    exact = bsm_value(PUT, **HULL).price
    error = {n: trinomial_value(PUT, EUROPEAN, steps=n, **HULL).price - exact
             for n in (500, 1000, 2000)}  # fmt: skip
    assert abs(error[2000]) < 1e-3
    assert error[500] / error[1000] == pytest.approx(2.0, rel=0.01)  # measured: halves
    assert error[1000] / error[2000] == pytest.approx(2.0, rel=0.01)
    crr = crr_value(PUT, AMERICAN, steps=2000, **HULL).price
    assert trinomial_value(PUT, AMERICAN, steps=1000, **HULL).price == pytest.approx(crr, abs=2e-3)


def test_greeks_tend_to_the_closed_forms() -> None:
    exact = bsm_value(CALL, **HULL)
    for method in (crr_value, trinomial_value):
        value = method(CALL, EUROPEAN, steps=1000, **HULL)
        assert value.delta == pytest.approx(exact.delta, abs=2e-3)
        assert value.gamma == pytest.approx(exact.gamma, abs=2e-3)
        assert value.theta == pytest.approx(exact.theta, rel=2e-2)


# The early-exercise boundary ---------------------------------------------------------------


def test_the_put_boundary_rises_to_the_strike() -> None:
    value = crr_value(PUT, AMERICAN, steps=400, **HULL)
    times = [t for t, _ in value.boundary]
    spots = [s for _, s in value.boundary]
    assert times == sorted(times)
    assert spots[-1] == pytest.approx(50.0, rel=0.02)  # near expiry, near K
    assert all(s <= 50.0 for s in spots)
    assert spots[0] < spots[-1]


# The dated layer ---------------------------------------------------------------------------


def _market(**changes: object) -> Market:
    base: dict[str, object] = {"valuation_date": date(2026, 1, 1), "spot": 50.0,
                               "volatility": 0.40, "rates": FlatRate(0.10), "dividends": None,
                               "day_count": DayCount.ACT_365F}  # fmt: skip
    base.update(changes)
    return Market(**base)  # type: ignore[arg-type]


def _contract(kind: OptionType = PUT, style: ExerciseStyle = AMERICAN) -> OptionContract:
    return OptionContract(kind, style, 50.0, date(2026, 6, 1), "x", "EUR")


def test_a_dated_american_put_and_its_bumped_greeks() -> None:
    value = tree_value(_contract(), _market(), method="binomial", steps=300)
    t = 151 / 365
    plain = crr_value(PUT, AMERICAN, spot=50, strike=50, time=t, rate=0.10, dividend_yield=0.0,
                      volatility=0.40, steps=300)  # fmt: skip
    assert value.price == pytest.approx(plain.price, rel=1e-14)
    assert value.method == "binomial"
    assert value.steps == 300
    up = tree_value(_contract(), _market(volatility=0.40 + 1e-4), method="binomial", steps=300)
    down = tree_value(_contract(), _market(volatility=0.40 - 1e-4), method="binomial", steps=300)
    assert value.vega == pytest.approx((up.price - down.price) / 2e-4, rel=1e-12)
    assert value.theta_per_day == pytest.approx(value.theta / 365)
    assert value.vega_per_point == pytest.approx(value.vega / 100)


def test_a_dated_european_tree_tends_to_black_scholes() -> None:
    contract = _contract(CALL, EUROPEAN)
    market = _market(dividends=DividendYield(0.03))
    closed = black_scholes(contract, market)
    value = tree_value(contract, market, method="trinomial", steps=1000)
    assert value.price == pytest.approx(closed.price, abs=2e-3)
    assert value.rho == pytest.approx(closed.rho, rel=1e-2)
    cash = _market(dividends=CashDividends(((date(2026, 3, 1), 1.0),)))
    assert tree_value(contract, cash, method="binomial", steps=1500).price == pytest.approx(
        black_scholes(contract, cash).price, abs=3e-3
    )


# 8. Refusals -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"steps": 1}, "at least 2 steps"),
        ({"steps": 0}, "at least 2 steps"),
        ({"up": 0.8, "down": 1.2}, "up must be above down"),
        ({"up": 1.01, "down": 0.99}, "probability"),
        ({"spot": 0.0}, "spot"),
    ],
)
def test_the_lattice_refuses(kwargs: dict[str, float], message: str) -> None:
    base: dict[str, object] = {"spot": 50.0, "strike": 52.0, "time": 2.0, "rate": 0.05,
                               "dividend_yield": 0.0, "up": 1.2, "down": 0.8,
                               "steps": 2}  # fmt: skip
    base.update(kwargs)
    with pytest.raises(ValidationError, match=message):
        binomial_lattice(PUT, EUROPEAN, **base)  # type: ignore[arg-type]


def test_crr_names_the_steps_it_needs() -> None:
    with pytest.raises(ValidationError, match=r"CRR needs more than \d+ steps"):
        crr_value(PUT, EUROPEAN, spot=50, strike=50, time=10.0, rate=0.30, dividend_yield=0.0,
                  volatility=0.05, steps=10)  # fmt: skip


def test_the_dated_layer_refuses() -> None:
    with pytest.raises(ValidationError, match="method"):
        tree_value(_contract(), _market(), method="pde", steps=10)  # type: ignore[arg-type]
    with pytest.raises(ValidationError, match="after the valuation date"):
        tree_value(_contract(), _market(valuation_date=date(2026, 6, 1)), method="binomial",
                   steps=10)  # fmt: skip
    with pytest.raises(ValidationError, match="dividend"):
        tree_value(_contract(), _market(dividends=CashDividends(((date(2026, 7, 1), 1.0),))),
                   method="binomial", steps=10)  # fmt: skip


def test_the_trees_refuse_their_own_inputs() -> None:
    with pytest.raises(ValidationError, match="volatility"):
        crr_value(PUT, EUROPEAN, **{**HULL, "volatility": 0.0}, steps=10)
    with pytest.raises(ValidationError, match="volatility"):
        trinomial_value(PUT, EUROPEAN, **{**HULL, "volatility": -0.1}, steps=10)
    with pytest.raises(ValidationError, match=r"the tree needs more than \d+ steps"):
        trinomial_value(PUT, EUROPEAN, spot=50, strike=50, time=10.0, rate=0.30,
                        dividend_yield=0.0, volatility=0.05, steps=10)  # fmt: skip
    with pytest.raises(ValidationError, match="present value"):
        crr_value(PUT, EUROPEAN, **HULL, steps=10, cash=((0.1, 60.0),))
