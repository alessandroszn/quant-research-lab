"""American options under Heston on the grid (design note 21.2, part a).

- the note's hand example 1, the splitting's update;
- ten published puts (Ikonen and Toivanen; Zvan, Forsyth and Vetzal), as reprinted in Haentjens
  and in 't Hout (arXiv:1309.0110v1, Tables 2 and 3), and Fang and Oosterlee's values with
  exercise on dates (Table 4);
- the limits with another exact or independent value: no volatility of variance (17.2's grid), a
  call without dividends (COS), and the mirror symmetry of calls and puts;
- the splitting against the whole complementarity problem solved by policy iteration.

QuantLib's American grid is in ``test_against_quantlib.py``.
"""

from __future__ import annotations

import itertools
import math
from datetime import date
from typing import Any

import numpy as np
import pytest

from qrlab.core.errors import ValidationError
from qrlab.derivatives import (
    Barrier,
    BarrierKind,
    DayCount,
    DividendYield,
    ExerciseStyle,
    FlatRate,
    HestonGridValue,
    HestonParameters,
    Market,
    OptionContract,
    OptionType,
    ZeroCurve,
    check_heston_pde,
    crank_nicolson,
    heston_grid,
    heston_lewis,
    heston_pde_value,
)
from qrlab.derivatives import heston_pde as module

CALL, PUT = OptionType.CALL, OptionType.PUT
AMERICAN, EUROPEAN = ExerciseStyle.AMERICAN, ExerciseStyle.EUROPEAN
FO = HestonParameters(v0=0.0175, kappa=1.5768, theta=0.0398, sigma=0.5751, rho=-0.5711)
TODAY = date(2026, 1, 2)
PUBLISHED = {  # v0: the values at spots 8 to 12, by Ikonen-Toivanen and by Zvan-Forsyth-Vetzal
    0.0625: ((2.0000, 1.1076, 0.5199, 0.2135, 0.0820), (2.0000, 1.1076, 0.5202, 0.2138, 0.0821)),
    0.25: ((2.0785, 1.3336, 0.7959, 0.4482, 0.2427), (2.0784, 1.3337, 0.7961, 0.4483, 0.2428)),
}


def grid(parameters: HestonParameters = FO, n: int = 100, kind: OptionType = PUT,
         **changes: Any) -> HestonGridValue:  # fmt: skip
    settings: dict[str, Any] = {
        "spot": 100.0, "strike": 100.0, "time": 1.0, "rate": 0.05, "dividend_yield": 0.0,
        "spot_steps": n, "variance_steps": n // 2, "time_steps": n // 2,
        "scheme": "hundsdorfer_verwer", "exercise": AMERICAN,
    }  # fmt: skip
    return heston_grid(kind, parameters=parameters, **(settings | changes))


def mirrored(p: HestonParameters) -> HestonParameters:
    """Return the parameters of the mirrored option: spot and strike, rate and yield exchanged."""
    kappa = p.kappa - p.rho * p.sigma
    return HestonParameters(v0=p.v0, kappa=kappa, theta=p.kappa * p.theta / kappa, sigma=p.sigma,
                            rho=-p.rho)  # fmt: skip


# --- the update -------------------------------------------------------------------------------


def test_the_splittings_update_by_hand() -> None:
    """Example 1: g = 2, h = 0.1 and lambda = 0.5 before the step."""
    reached = np.array([1.90, 2.02, 2.10])
    after, push = module._exercise(reached, np.full(3, 0.5), 0.1, np.full(3, 2.0))
    assert after == pytest.approx([2.0, 2.0, 2.05], abs=1e-12)
    assert push == pytest.approx([1.5, 0.3, 0.0], abs=1e-12)


def _policy_iteration(n: int, steps: int) -> float:
    """Return the put on an n by n/2 grid by policy iteration on every implicit system.

    Crank-Nicolson on the whole operator, unsplit, from two implicit half steps.
    """
    problem = module._Problem(PUT, 100.0, 1.0, 0.05, 0.0, None, AMERICAN)
    x = module._spot_nodes(problem, 100.0, FO, n, 1.0)
    top = module._variance_range(FO, 1.0)
    v = module._sinh_nodes(0.0, top, 0.0, top * module._VARIANCE_DENSITY, n // 2, FO.v0)
    operators = module._operators(x, v, FO, 0.05, 0.0)
    shape, size = (v.size, x.size), v.size * x.size
    whole = np.empty((size, size))
    for i in range(size):
        unit = np.zeros(size)
        unit[i] = 1.0
        u = unit.reshape(shape)
        whole[:, i] = (operators.mixed(u) + operators.in_spot(u) + operators.in_variance(u)).ravel()
    payoff = np.tile(problem.payoff(np.exp(x)), (v.size, 1)).ravel()
    given = np.zeros(shape, dtype=bool)
    given[:, [0, -1]] = True
    fixed = given.ravel()
    values: np.ndarray = np.tile(module._initial(problem, x), (v.size, 1)).ravel()
    values[fixed] = payoff[fixed]
    h, tau = 1.0 / steps, 0.0
    for step, theta in [(h / 2, 1.0)] * 2 + [(h, 0.5)] * (steps - 1):
        tau += step
        edge = np.zeros(shape)
        edge[:, 0], edge[:, -1] = problem.edges(x, tau)
        right = values + (1 - theta) * step * (whole @ values)
        right[fixed] = edge.ravel()[fixed]
        matrix = np.eye(size) - theta * step * whole
        exercised = (values <= payoff) & ~fixed
        for _ in range(50):
            rows = matrix.copy()
            rows[exercised] = 0.0
            rows[exercised, exercised] = 1.0
            values = np.linalg.solve(rows, np.where(exercised, payoff, right))
            chosen = ((values - payoff) < (matrix @ values - right)) & ~fixed
            if np.array_equal(chosen, exercised):
                break
            exercised = chosen
        else:
            pytest.fail("policy iteration did not settle")
    surface = values.reshape(shape)
    j, across = module._around(v, FO.v0)
    i, along = module._around(x, math.log(100.0))
    return float(along[0] @ (across[0] @ surface[j : j + 3])[i : i + 3])


def test_the_splitting_agrees_with_policy_iteration_on_the_whole_problem() -> None:
    judge = _policy_iteration(30, 40)
    for scheme in ("craig_sneyd", "hundsdorfer_verwer"):
        ours = grid(FO, 30, time_steps=160, scheme=scheme).price
        assert ours == pytest.approx(judge, abs=4e-3)
    assert judge > grid(FO, 30, time_steps=160, exercise=EUROPEAN).price + 0.3


# --- published values and limits --------------------------------------------------------------


@pytest.mark.parametrize("v0", PUBLISHED)
def test_ten_published_puts(v0: float) -> None:
    p = HestonParameters(v0=v0, kappa=5.0, theta=0.16, sigma=0.9, rho=0.1)
    for spot, *others in zip(range(8, 13), *PUBLISHED[v0], strict=True):
        ours = grid(p, 200, spot=float(spot), strike=10.0, time=0.25, rate=0.1).price
        for other in others:  # printed to four decimals; the authors differ by up to 3e-4
            assert ours == pytest.approx(other, abs=3e-4), spot


def test_exercise_on_dates_against_fang_and_oosterlee() -> None:
    """At spot 90; at 100 theirs is 0.001 above ours and QuantLib's (the note's section D)."""
    p = HestonParameters(v0=0.0348, kappa=1.15, theta=0.0348, sigma=0.39, rho=-0.64)
    for dates, value in ((20, 9.9784), (40, 9.9916)):
        ours = grid(p, 200, spot=90.0, time=0.25, rate=0.04, time_steps=10 * dates,
                    exercise_dates=dates)  # fmt: skip
        assert ours.price == pytest.approx(value, abs=3e-4)


def test_with_a_constant_variance_it_is_the_american_put_of_the_one_dimensional_grid() -> None:
    p = HestonParameters(v0=0.16, kappa=2.0, theta=0.16, sigma=0.0, rho=0.0)
    ours = grid(p, 200, spot=50.0, strike=50.0, time=5 / 12, rate=0.1).price
    flat = crank_nicolson(PUT, AMERICAN, spot=50.0, strike=50.0, time=5 / 12, rate=0.1,
                          dividend_yield=0.0, volatility=0.4, spot_steps=800,
                          time_steps=800)  # fmt: skip
    assert ours == pytest.approx(flat.price, abs=1e-3)


def test_a_call_without_dividends_is_never_exercised_early() -> None:
    value = grid(FO, 200, CALL)
    exact = heston_lewis(CALL, forward=100 * math.exp(0.05), strike=100.0, time=1.0,
                         discount=math.exp(-0.05), parameters=FO).price  # fmt: skip
    assert value.price == pytest.approx(exact, abs=1.5e-3)
    assert value.price == pytest.approx(grid(FO, 200, CALL, exercise=EUROPEAN).price, abs=1e-4)
    assert value.boundary == ()


@pytest.mark.parametrize(("strike", "rate", "q"), [(105.0, 0.05, 0.02), (100.0, 0.06, 0.02)])
def test_a_put_is_the_mirrored_call(strike: float, rate: float, q: float) -> None:
    put = grid(FO, 200, strike=strike, rate=rate, dividend_yield=q).price
    call = grid(mirrored(FO), 200, CALL, spot=strike, strike=100.0, rate=q,
                dividend_yield=rate).price  # fmt: skip
    assert put == pytest.approx(call, abs=1.5e-3)


def test_craig_sneyd_and_hundsdorfer_verwer_stay_of_second_order_in_time() -> None:
    reference = grid(FO, 60, time_steps=1600, scheme="craig_sneyd").price
    for scheme in ("craig_sneyd", "hundsdorfer_verwer"):
        gaps = [abs(grid(FO, 60, time_steps=m, scheme=scheme).price - reference)
                for m in (12, 24, 48)]  # fmt: skip
        assert gaps[0] / gaps[2] > 7  # second order would be sixteen, first order four


# --- what must always hold --------------------------------------------------------------------


@pytest.mark.parametrize("kind", [PUT, CALL])
def test_early_exercise_is_worth_something_and_more_dates_are_worth_more(kind: OptionType) -> None:
    common: dict[str, Any] = {"rate": 0.04, "dividend_yield": 0.04, "time_steps": 96}
    european = grid(FO, 100, kind, exercise=EUROPEAN, **common).price
    dates = [grid(FO, 100, kind, exercise_dates=m, **common).price for m in (2, 4, 12)]
    whole = grid(FO, 100, kind, **common).price
    ladder = [european, *dates, whole]
    assert all(b > a for a, b in itertools.pairwise(ladder))
    one = grid(FO, 100, kind, exercise_dates=1, **common).price  # only at expiry
    assert one == pytest.approx(european, abs=1e-12)


def test_the_value_is_never_below_the_payoff_across_the_spot() -> None:
    value = grid(FO, 100)
    spots = np.linspace(20.0, 180.0, 81)
    prices, deltas, _ = value.at(spots)
    assert (prices >= np.maximum(100.0 - spots, 0.0)).all()
    low = spots <= 80.0
    assert prices[low] == pytest.approx(100.0 - spots[low], abs=5e-5)
    assert deltas[low] == pytest.approx(-1.0, abs=5e-5)
    far, slope, bend = value.at([0.5, 5000.0])  # beyond the grid
    assert far == pytest.approx([99.5, 0.0], abs=1e-9)
    assert slope == pytest.approx([-1.0, 0.0], abs=1e-9)
    assert bend == pytest.approx([0.0, 0.0], abs=1e-9)


def test_an_option_to_exercise_now_is_its_payoff_and_stands_still() -> None:
    value = grid(FO, 100, spot=70.0)
    assert value.price == pytest.approx(30.0, abs=1e-9)
    assert value.delta == pytest.approx(-1.0, abs=5e-4)  # a parabola through the nodes
    assert value.gamma == pytest.approx(0.0, abs=1e-4)
    assert value.theta == pytest.approx(0.0, abs=1e-4)
    later = grid(FO, 100, spot=70.0, exercise_dates=25, time_steps=50)
    assert 29.7 < later.price < 30.0  # today is not one of its dates
    wait = 100 * math.exp(-0.05 / 25) - 70.0  # the first date is a 25th of a year away
    assert later.price == pytest.approx(wait, abs=5e-3)


def test_the_critical_spot_falls_with_the_variance_and_rises_to_the_strike() -> None:
    value = grid(FO, 200)
    points = {v: [(t, s) for t, u, s in value.boundary if u == v]
              for v in sorted({u for _, u, _ in value.boundary})}  # fmt: skip
    assert list(points) == pytest.approx([FO.v0 / 2, FO.v0, 2 * FO.v0])
    today = [line[0] for line in points.values()]
    assert [t for t, _ in today] == [0.0] * 3
    assert today[0][1] > today[1][1] > today[2][1]
    assert today[1][1] == pytest.approx(89.2, abs=0.6)
    line = points[FO.v0]
    assert line[-1][1] > line[0][1]
    assert 97.0 < line[-1][1] < 100.0
    call = grid(FO, 100, CALL, rate=0.02, dividend_yield=0.06)
    assert min(s for _, _, s in call.boundary) > 100.0


def test_a_put_at_a_zero_rate_has_no_critical_spot() -> None:
    """Waiting costs nothing: the discrete operator's rounding must not look like exercise."""
    value = grid(FO, 100, rate=0.0)
    assert value.boundary == ()
    european = grid(FO, 100, rate=0.0, exercise=EUROPEAN)
    assert value.price == pytest.approx(european.price, abs=2e-3)


def test_edge_cases_give_a_finite_value_between_its_bounds() -> None:
    for changes in ({"v0": 0.0}, {"rho": -0.95}, {"kappa": 0.01}, {"sigma": 2.0}, {"sigma": 0.001}):
        p = HestonParameters(**({"v0": 0.04, "kappa": 1.5, "theta": 0.04, "sigma": 0.5, "rho": -0.7}
                                | changes))  # fmt: skip
        value = grid(p, 100)
        european = grid(p, 100, exercise=EUROPEAN)
        assert european.price < value.price < 100.0, changes
        assert math.isfinite(value.d_v0)


# --- dated contracts and refusals -------------------------------------------------------------


def contract(**changes: Any) -> OptionContract:
    fields: dict[str, Any] = {
        "option_type": PUT, "style": AMERICAN, "strike": 100.0, "expiry": date(2027, 1, 2),
        "underlying": "Test", "currency": "EUR",
    }  # fmt: skip
    return OptionContract(**(fields | changes))


def market(**changes: Any) -> Market:
    fields: dict[str, Any] = {
        "valuation_date": TODAY, "spot": 100.0, "volatility": 0.2, "rates": FlatRate(0.05),
        "dividends": DividendYield(0.0), "day_count": DayCount.ACT_365F,
    }  # fmt: skip
    return Market(**(fields | changes))


STEPS: dict[str, Any] = {"spot_steps": 40, "variance_steps": 20, "time_steps": 20,
                         "scheme": "hundsdorfer_verwer"}  # fmt: skip


def test_a_dated_american_contract_is_the_grids_value() -> None:
    found = heston_pde_value(contract(), market(), FO, **STEPS)
    assert found.grid.price == pytest.approx(grid(FO, 40).price, abs=1e-12)
    dated = heston_pde_value(contract(), market(), FO, exercise_dates=5, **STEPS)
    assert dated.grid.price == pytest.approx(grid(FO, 40, exercise_dates=5).price, abs=1e-12)
    assert dated.grid.boundary == ()


def test_american_contracts_the_grid_refuses() -> None:
    barrier = Barrier(BarrierKind.DOWN_AND_OUT, 90.0)
    with pytest.raises(ValidationError, match="American option with a barrier"):
        check_heston_pde(contract(barrier=barrier), market())
    curve = ZeroCurve((1.0, 2.0), (0.02, 0.03), below_first="refuse")
    with pytest.raises(ValidationError, match="flat rate"):
        check_heston_pde(contract(), market(rates=curve))
    check_heston_pde(contract(style=EUROPEAN), market(rates=curve))


@pytest.mark.parametrize(("changes", "message"), [
    ({"exercise_dates": 0}, "exercise_dates"),
    ({"exercise_dates": 7}, "multiple of the exercise dates"),
    ({"exercise_dates": 5, "exercise": EUROPEAN}, "American"),
    ({"barrier": (BarrierKind.DOWN_AND_OUT, 90.0)}, "American option with a barrier"),
])  # fmt: skip
def test_settings_the_american_grid_refuses(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        grid(FO, 40, **changes)
