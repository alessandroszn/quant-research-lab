"""Heston on a two-dimensional grid (design note 21.1).

The hand examples of the note:

- 1, one implicit Douglas step on three by three nodes, solved on paper;
- 2, the mixed derivative on uneven nodes, exact for x^2 v;
- 3, the Black-Scholes value when the volatility of variance is zero;
- 4, barriers by reflection, exact when the correlation is zero and the rate is the yield.

The European values are Lewis's integral (17.6). The regression tests of the note's three traps
name the trap. QuantLib's grids are in ``test_against_quantlib.py``.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import replace
from datetime import date
from typing import Any

import numpy as np
import pytest

from qrlab.core.errors import ValidationError
from qrlab.derivatives import (
    ADI_SCHEMES,
    AdiScheme,
    Asian,
    Average,
    Barrier,
    BarrierKind,
    CashDividends,
    DayCount,
    DividendYield,
    ExerciseStyle,
    FlatRate,
    HestonGridValue,
    HestonParameters,
    Market,
    OptionContract,
    OptionType,
    check_heston_pde,
    heston,
    heston_grid,
    heston_lewis,
    heston_pde_value,
)
from qrlab.derivatives import heston_pde as module

CALL, PUT = OptionType.CALL, OptionType.PUT
DOWN_OUT, UP_OUT = BarrierKind.DOWN_AND_OUT, BarrierKind.UP_AND_OUT
FO = HestonParameters(v0=0.0175, kappa=1.5768, theta=0.0398, sigma=0.5751, rho=-0.5711)
"""Fang and Oosterlee's (2008) test."""
CASES = {  # (years, parameters, the largest error allowed at n = 100)
    "fang_oosterlee": (1.0, FO, 4e-3),
    "andersen_1": (10.0, HestonParameters(v0=0.04, kappa=0.5, theta=0.04, sigma=1.0, rho=-0.9),
                   4e-2),
    "andersen_2": (15.0, HestonParameters(v0=0.04, kappa=0.3, theta=0.04, sigma=0.9, rho=-0.5),
                   3e-2),
    "andersen_3": (5.0, HestonParameters(v0=0.09, kappa=1.0, theta=0.09, sigma=1.0, rho=-0.3),
                   1.2e-2),
    "feller_holds": (1.0, HestonParameters(v0=0.04, kappa=3.0, theta=0.06, sigma=0.3, rho=-0.5),
                     5e-3),
}  # fmt: skip
TODAY = date(2026, 1, 2)


def grid(parameters: HestonParameters = FO, n: int = 100, kind: OptionType = CALL,
         **changes: Any) -> HestonGridValue:  # fmt: skip
    settings: dict[str, Any] = {
        "spot": 100.0, "strike": 100.0, "time": 1.0, "rate": 0.0, "dividend_yield": 0.0,
        "spot_steps": n, "variance_steps": n // 2, "time_steps": n // 2,
        "scheme": "hundsdorfer_verwer",
    }  # fmt: skip
    return heston_grid(kind, parameters=parameters, **(settings | changes))


def exact(parameters: HestonParameters = FO, kind: OptionType = CALL, *, spot: float = 100.0,
          strike: float = 100.0, time: float = 1.0, rate: float = 0.0,
          q: float = 0.0) -> float:  # fmt: skip
    return heston_lewis(kind, forward=spot * math.exp((rate - q) * time), strike=strike,
                        time=time, discount=math.exp(-rate * time),
                        parameters=parameters).price  # fmt: skip


def reflected(parameters: HestonParameters, kind: OptionType, barrier: BarrierKind, strike: float,
              level: float) -> float:  # fmt: skip
    """Return a knock-out's exact value at rho = 0 and r = q = 0, one year, spot 100.

    Given the variance's path the spot is symmetric, so V = E[f(S)] - E[(S/H) f(H^2/S)].
    """
    k, h, image = strike, level, level**2 / strike

    def call(at: float) -> float:
        return exact(parameters, CALL, strike=at)

    def put(at: float) -> float:
        return exact(parameters, PUT, strike=at)

    if kind is CALL and barrier is DOWN_OUT:
        return call(k) - k / h * put(image)
    if kind is PUT and barrier is UP_OUT:
        return put(k) - k / h * call(image)
    step = 1e-3
    above = -(call(h + step) - call(h - step)) / (2 * step)  # P(S_T > H)
    if kind is CALL:
        return call(k) - (1 - k / h) * call(h) - 2 * (h - k) * above - k / h * call(image)
    return put(k) - (1 - k / h) * put(h) - 2 * (k - h) * (1 - above) - k / h * put(image)


# --- the hand examples ------------------------------------------------------------------------


def test_one_implicit_douglas_step_solved_by_hand() -> None:
    """Example 1: 1.75a - b + 0.25c = 0 and its two companions give a, b and c."""
    x = math.log(100.0) + np.array([-0.5, 0.0, 0.5])
    v = np.array([0.0, 0.04, 0.08])
    p = HestonParameters(v0=0.04, kappa=2.0, theta=0.04, sigma=0.3, rho=-0.5)
    operators = module._operators(x, v, p, 0.0, 0.0)
    start = np.tile(np.maximum(100.0 - np.exp(x), 0.0), (3, 1))
    start[:, 1] = 0.0  # 100 - e^{ln 100} is a rounding error, not a payoff
    edges = (100.0 * (1 - math.exp(-0.5)), 0.0)
    solver = module._solver(operators, 0.25)
    after = module._advance(operators, solver, start, edges, 0.25, "douglas", 1.0)
    a = (0.945840 + 0.28125 * 1.214411 - 1.5625 * 0.303603) / (2 * 1.5625 - 2 * 0.28125)
    assert after[:, 1] == pytest.approx([a, 2 * a + 0.303603, a + 1.214411], abs=2e-6)
    assert after[:, 1] == pytest.approx([0.317274, 0.938150, 1.531685], abs=1e-6)
    assert after[:, 0] == pytest.approx([39.346934] * 3, abs=1e-6)


def test_the_mixed_derivative_is_exact_for_x_squared_v_on_uneven_nodes() -> None:
    x, v = np.array([0.0, 1.0, 2.5, 3.0]), np.array([0.0, 0.5, 2.0, 2.2])
    p = HestonParameters(v0=0.5, kappa=1.0, theta=0.5, sigma=0.5, rho=0.8)
    operators = module._operators(x, v, p, 0.0, 0.0)
    mixed = operators.mixed(np.outer(v, x**2))
    for j in (1, 2):  # rho sigma v V_xv, and V_xv = 2x
        assert mixed[j, 1:3] == pytest.approx(0.8 * 0.5 * v[j] * 2 * x[1:3], abs=1e-12)
    assert not mixed[0].any()
    assert not mixed[-1].any()  # left out at the highest variance


def test_with_no_volatility_of_variance_it_is_black_scholes_at_the_average_variance() -> None:
    """Example 3: 10.693818, note 17.6's value at 24.82 %."""
    p = HestonParameters(v0=0.09, kappa=2.0, theta=0.04, sigma=0.0, rho=-0.5)
    value = grid(p, 200, rate=0.03, dividend_yield=0.01)
    assert value.price == pytest.approx(10.6938179, abs=1e-3)
    assert value.one_sided_rows > 50


@pytest.mark.parametrize(("kind", "barrier", "strike", "level", "value", "error"), [
    (CALL, DOWN_OUT, 100.0, 90.0, 5.017135, 5e-4),
    (PUT, UP_OUT, 100.0, 120.0, 5.714802, 1e-3),
    (CALL, UP_OUT, 100.0, 120.0, 1.906095, 8e-4),
    (PUT, DOWN_OUT, 105.0, 85.0, 3.368081, 2e-3),
])  # fmt: skip
def test_barriers_against_the_reflection_formula(kind: OptionType, barrier: BarrierKind,
                                                 strike: float, level: float, value: float,
                                                 error: float) -> None:  # fmt: skip
    """Example 4, at 100 x 50 x 50 steps, and at least three times closer at the double."""
    p = replace(FO, rho=0.0)
    truth = reflected(p, kind, barrier, strike, level)
    assert truth == pytest.approx(value, abs=1e-6)
    gaps = [abs(grid(p, n, kind, strike=strike, barrier=(barrier, level)).price - truth)
            for n in (100, 200)]  # fmt: skip
    assert gaps[0] < error
    assert gaps[1] < gaps[0] / 3


# --- European values --------------------------------------------------------------------------


@pytest.mark.parametrize("name", CASES)
def test_european_values_against_lewis_and_their_order(name: str) -> None:
    years, p, error = CASES[name]
    truth = exact(p, time=years)
    gaps = [abs(grid(p, n, time=years).price - truth) for n in (100, 200)]
    assert gaps[0] < error
    assert gaps[1] < gaps[0] / 3  # second order would be four


def test_puts_calls_and_parity() -> None:
    common = {"strike": 95.0, "rate": 0.03, "dividend_yield": 0.01}
    call, put = grid(FO, 200, CALL, **common).price, grid(FO, 200, PUT, **common).price
    assert call == pytest.approx(exact(FO, CALL, strike=95.0, rate=0.03, q=0.01), abs=2e-3)
    assert put == pytest.approx(exact(FO, PUT, strike=95.0, rate=0.03, q=0.01), abs=2e-3)
    assert call - put == pytest.approx(100 * math.exp(-0.01) - 95 * math.exp(-0.03), abs=1e-4)


def test_the_greeks_against_differences_of_the_exact_value() -> None:
    value = grid(FO, 200, rate=0.03, dividend_yield=0.01)

    def at(spot: float = 100.0, time: float = 1.0, v0: float = FO.v0) -> float:
        return exact(replace(FO, v0=v0), spot=spot, time=time, rate=0.03, q=0.01)

    assert value.delta == pytest.approx((at(100.1) - at(99.9)) / 0.2, abs=2e-4)
    assert value.gamma == pytest.approx((at(100.1) - 2 * at() + at(99.9)) / 0.01, abs=5e-5)
    assert value.theta == pytest.approx(-(at(time=1.001) - at(time=0.999)) / 0.002, abs=5e-3)
    assert value.d_v0 == pytest.approx((at(v0=0.0176) - at(v0=0.0174)) / 2e-4, abs=0.05)


def test_one_grid_gives_the_profile_across_the_spot() -> None:
    value = grid(FO, 200)
    spots = np.linspace(50.0, 150.0, 21)
    prices, deltas, gammas = value.at(spots)
    for spot, price in zip(spots, prices, strict=True):
        assert price == pytest.approx(exact(spot=float(spot)), abs=2e-3)
    assert value.at([100.0])[0][0] == pytest.approx(value.price, abs=1e-12)
    assert deltas[10] == pytest.approx(value.delta, abs=1e-4)
    assert gammas[10] == pytest.approx(value.gamma, abs=1e-4)


def test_the_profile_beyond_the_grid_is_the_asymptote_and_beyond_a_barrier_zero() -> None:
    week = grid(FO, 50, PUT, time=7 / 365, rate=0.03, dividend_yield=0.01)
    price, delta, gamma = week.at([20.0, 500.0])
    forward = 100 * math.exp(-0.03 * 7 / 365) - 20 * math.exp(-0.01 * 7 / 365)
    assert price == pytest.approx([forward, 0.0], abs=1e-12)
    assert delta == pytest.approx([-math.exp(-0.01 * 7 / 365), 0.0], abs=1e-12)
    assert gamma == pytest.approx([0.0, 0.0], abs=1e-12)
    knocked = grid(FO, 50, barrier=(DOWN_OUT, 90.0))
    assert knocked.at([80.0, 90.0])[0] == pytest.approx([0.0, 0.0], abs=1e-12)
    into = grid(FO, 50, barrier=(BarrierKind.DOWN_AND_IN, 90.0))
    assert into.at([80.0])[0] == pytest.approx(grid(FO, 50).at([80.0])[0], abs=1e-12)


# --- the schemes ------------------------------------------------------------------------------


def _time_errors(scheme: AdiScheme) -> list[float]:
    reference = grid(FO, 60, time_steps=800, variance_steps=30).price
    return [abs(grid(FO, 60, time_steps=m, variance_steps=30, scheme=scheme).price - reference)
            for m in (20, 40)]  # fmt: skip


def test_douglas_is_of_first_order_in_time_and_the_others_of_second() -> None:
    first, half = _time_errors("douglas")
    assert 1.7 < first / half < 2.4
    for scheme in ("craig_sneyd", "hundsdorfer_verwer"):
        coarse, fine = _time_errors(scheme)
        assert coarse / fine > 3
        assert fine < half / 20


def test_the_schemes_parameters_are_the_papers() -> None:
    """In 't Hout and Foulon (2010), section 2.5."""
    assert pytest.approx({
        "douglas": 0.5, "craig_sneyd": 0.5, "hundsdorfer_verwer": 0.5 + math.sqrt(3) / 6,
    }) == ADI_SCHEMES  # fmt: skip


# --- the three traps --------------------------------------------------------------------------


@pytest.mark.parametrize("sigma", [0.001, 0.01, 0.03, 0.1])
def test_trap_1_and_2_a_small_volatility_of_variance_does_not_explode(sigma: float) -> None:
    """Central differences gave -4,100 at sigma = 0.001; V_v = 0 at the top still exploded."""
    p = HestonParameters(v0=0.09, kappa=2.0, theta=0.04, sigma=sigma, rho=-0.5)
    truth = exact(p, rate=0.03, q=0.01)
    for n, error in ((50, 3e-2), (100, 6e-3)):
        assert grid(p, n, rate=0.03, dividend_yield=0.01).price == pytest.approx(truth, abs=error)


def test_trap_3_the_range_of_the_variance_follows_its_tail() -> None:
    """At 15 standard deviations case II's error stopped falling; a wider range agrees now."""
    years, p, _ = CASES["andersen_2"]
    value = grid(p, 100, time=years)
    scale = p.sigma**2 * (1 - math.exp(-p.kappa * years)) / (2 * p.kappa)
    assert value.highest_variance > 4 * scale
    wider = grid(p, 100, time=years, range_scale=1.5)
    assert wider.highest_variance == pytest.approx(1.5 * value.highest_variance)
    assert wider.price == pytest.approx(value.price, abs=2e-2)


# --- barriers and edge cases ------------------------------------------------------------------


@pytest.mark.parametrize(("into", "out", "level"), [
    (BarrierKind.DOWN_AND_IN, DOWN_OUT, 90.0), (BarrierKind.UP_AND_IN, UP_OUT, 115.0),
])  # fmt: skip
def test_a_knock_in_and_its_knock_out_are_the_vanilla(into: BarrierKind, out: BarrierKind,
                                                      level: float) -> None:  # fmt: skip
    common: dict[str, Any] = {"rate": 0.03, "dividend_yield": 0.01}
    whole = grid(FO, 50, **common)
    parts = [grid(FO, 50, barrier=(kind, level), **common) for kind in (into, out)]
    for name in ("price", "delta", "gamma", "theta", "d_v0"):
        assert sum(getattr(part, name) for part in parts) == pytest.approx(getattr(whole, name))


@pytest.mark.parametrize("barrier", [(DOWN_OUT, 5.0), (UP_OUT, 2000.0)])
def test_a_barrier_far_away_leaves_the_vanilla(barrier: tuple[BarrierKind, float]) -> None:
    assert grid(FO, 200, barrier=barrier).price == pytest.approx(exact(), abs=3e-3)


def test_a_spot_next_to_its_barrier_is_worth_almost_nothing() -> None:
    value = grid(FO, 100, barrier=(DOWN_OUT, 99.999))
    assert 0 < value.price < 2e-3
    assert value.delta > 0


@pytest.mark.parametrize(("changes", "years"), [
    ({"v0": 0.0}, 1.0), ({"v0": 1e-5}, 1.0), ({"rho": -0.95}, 1.0), ({"rho": 0.5}, 1.0),
    ({"kappa": 0.01}, 1.0), ({"kappa": 10.0}, 1.0), ({"sigma": 2.0}, 1.0), ({}, 7 / 365),
])  # fmt: skip
def test_edge_cases_against_lewis(changes: dict[str, float], years: float) -> None:
    p = replace(HestonParameters(v0=0.04, kappa=1.5, theta=0.04, sigma=0.5, rho=-0.7), **changes)
    truth = exact(p, time=years, rate=0.03, q=0.01)
    value = grid(p, 100, time=years, rate=0.03, dividend_yield=0.01)
    assert value.price == pytest.approx(truth, abs=4e-2 if p.sigma > 1 else 2.5e-2)
    assert math.isfinite(value.d_v0)


def test_three_times_the_change_between_grids_covers_the_error(rng: np.random.Generator) -> None:
    """The rule of 17.2 on random cases (the validation page has 300)."""
    for _ in range(12):
        p = HestonParameters(v0=rng.uniform(0.005, 0.25), kappa=math.exp(rng.uniform(-1.6, 2.0)),
                             theta=rng.uniform(0.01, 0.16),
                             sigma=math.exp(rng.uniform(-3.9, 0.4)),
                             rho=rng.uniform(-0.95, 0.5))  # fmt: skip
        years, r, q = math.exp(rng.uniform(-3, 2.3)), rng.uniform(-0.01, 0.06), 0.01
        truth = exact(p, time=years, rate=r, q=q)
        values = [grid(p, n, time=years, rate=r, dividend_yield=q).price
                  for n in (24, 48, 96, 192)]  # fmt: skip
        change = max(abs(b - a) for a, b in itertools.pairwise(values))
        assert abs(values[2] - truth) <= 3 * change + 1e-6


# --- dated contracts and refusals -------------------------------------------------------------


def contract(**changes: Any) -> OptionContract:
    fields: dict[str, Any] = {
        "option_type": CALL, "style": ExerciseStyle.EUROPEAN, "strike": 100.0,
        "expiry": date(2027, 1, 2), "underlying": "Test", "currency": "EUR",
    }  # fmt: skip
    return OptionContract(**(fields | changes))


def market(**changes: Any) -> Market:
    fields: dict[str, Any] = {
        "valuation_date": TODAY, "spot": 100.0, "volatility": 0.2, "rates": FlatRate(0.03),
        "dividends": DividendYield(0.01), "day_count": DayCount.ACT_365F,
    }  # fmt: skip
    return Market(**(fields | changes))


STEPS: dict[str, Any] = {"spot_steps": 100, "variance_steps": 50, "time_steps": 50,
                         "scheme": "craig_sneyd"}  # fmt: skip


def test_a_dated_contract_and_the_change_on_a_wider_range() -> None:
    found = heston_pde_value(contract(), market(), FO, **STEPS)
    same = grid(FO, 100, rate=0.03, dividend_yield=0.01, scheme="craig_sneyd")
    assert found.time == pytest.approx(1.0)
    assert found.grid.price == pytest.approx(same.price, abs=1e-12)
    wider = grid(FO, 100, rate=0.03, dividend_yield=0.01, scheme="craig_sneyd", range_scale=1.5)
    assert found.range_error == pytest.approx(abs(wider.price - same.price), abs=1e-12)
    assert found.grid.price == pytest.approx(heston(contract(), market(), FO).price, abs=5e-3)


@pytest.mark.parametrize(("bad", "message"), [
    ({"style": ExerciseStyle.AMERICAN}, "21.2"),
    ({"payoff": Asian(Average.ARITHMETIC, 12)}, "asian payoff"),
    ({"expiry": TODAY}, "after the valuation date"),
    ({"barrier": Barrier(DOWN_OUT, 90.0, rebate=1.0)}, "rebate"),
    ({"barrier": Barrier(DOWN_OUT, 90.0, monitoring=12)}, "continuously"),
    ({"barrier": Barrier(DOWN_OUT, 110.0)}, "beyond its barrier"),
])  # fmt: skip
def test_contracts_the_grid_refuses(bad: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        check_heston_pde(contract(**bad), market())
    with pytest.raises(ValidationError, match=message):
        heston_pde_value(contract(**bad), market(), FO, **STEPS)


def test_cash_dividends_are_refused() -> None:
    paying = market(dividends=CashDividends(((date(2026, 6, 1), 2.0),)))
    with pytest.raises(ValidationError, match="cash dividends"):
        check_heston_pde(contract(), paying)


@pytest.mark.parametrize(("changes", "message"), [
    ({"spot": 0.0}, "spot"), ({"strike": -1.0}, "strike"), ({"time": 0.0}, "time"),
    ({"rate": math.nan}, "rate"), ({"spot_steps": 9}, "spot steps"),
    ({"variance_steps": 9}, "variance steps"), ({"time_steps": 3}, "time steps"),
    ({"scheme": "euler"}, "scheme"), ({"range_scale": 0.0}, "range_scale"),
    ({"barrier": (DOWN_OUT, 0.0)}, "barrier level"),
    ({"barrier": (UP_OUT, 100.0)}, "beyond its barrier"),
])  # fmt: skip
def test_settings_the_grid_refuses(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        grid(FO, 50, **changes)
