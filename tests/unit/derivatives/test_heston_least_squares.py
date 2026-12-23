"""American options under Heston on paths (design note 21.2, part b).

- example 2 of the note, Longstaff and Schwartz's own eight paths (2001, section 1);
- example 3, the low and the high bound on a two-step tree, solved by hand;
- the range of low and high estimates around the grid's value with the same dates, and around
  the exact values of the limits.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from datetime import date
from typing import Any

import numpy as np
import pytest

from qrlab.core.errors import ValidationError
from qrlab.derivatives import (
    Asian,
    Average,
    Barrier,
    BarrierKind,
    CashDividends,
    DayCount,
    DividendYield,
    ExerciseStyle,
    FlatRate,
    HestonLeastSquaresValue,
    HestonParameters,
    Market,
    OptionContract,
    OptionType,
    ZeroCurve,
    check_heston_least_squares,
    dual_payoffs,
    fit_exercise_rule,
    heston,
    heston_grid,
    heston_least_squares,
)
from qrlab.derivatives.heston_least_squares import (
    _Control,
    _estimate,
    _fit_control,
    _Simulation,
)

CALL, PUT = OptionType.CALL, OptionType.PUT
AMERICAN, EUROPEAN = ExerciseStyle.AMERICAN, ExerciseStyle.EUROPEAN
FO = HestonParameters(v0=0.0175, kappa=1.5768, theta=0.0398, sigma=0.5751, rho=-0.5711)
TODAY = date(2026, 1, 2)
LEVEL = 0.9999
SETTINGS: dict[str, Any] = {
    "exercise_dates": 10, "steps_per_date": 2, "paths": 2**14, "outer_paths": 200,
    "inner_paths": 100, "scheme": "qe_m", "antithetic": True, "control_variate": True, "seed": 212,
}  # fmt: skip


def contract(**changes: Any) -> OptionContract:
    fields: dict[str, Any] = {
        "option_type": PUT, "style": AMERICAN, "strike": 100.0, "expiry": date(2027, 1, 2),
        "underlying": "Test", "currency": "EUR",
    }  # fmt: skip
    return OptionContract(**(fields | changes))


def market(rate: float = 0.05, q: float = 0.0, **changes: Any) -> Market:
    fields: dict[str, Any] = {
        "valuation_date": TODAY, "spot": 100.0, "volatility": 0.2, "rates": FlatRate(rate),
        "dividends": DividendYield(q), "day_count": DayCount.ACT_365F,
    }  # fmt: skip
    return Market(**(fields | changes))


def value(parameters: HestonParameters = FO, option: OptionContract | None = None,
          world: Market | None = None, **changes: Any) -> HestonLeastSquaresValue:  # fmt: skip
    return heston_least_squares(option or contract(), world or market(), parameters,
                                **(SETTINGS | changes))  # fmt: skip


@pytest.fixture(scope="module")
def put() -> HestonLeastSquaresValue:
    return value()


# --- the hand examples ------------------------------------------------------------------------


def test_longstaff_and_schwartzs_eight_paths() -> None:
    """Example 2: K = 1.10, three dates, 6 % a year; 0.1144 American and 0.0564 European."""
    paths = np.array([
        [1.09, 1.08, 1.34], [1.16, 1.26, 1.54], [1.22, 1.07, 1.03], [0.93, 0.97, 0.92],
        [1.11, 1.56, 1.52], [0.76, 0.77, 0.90], [0.92, 0.84, 1.01], [0.88, 1.22, 1.34],
    ])  # fmt: skip
    discount = np.exp(-0.06 * np.arange(1, 4))
    payoffs = [np.maximum(1.10 - paths[:, i], 0.0) * discount[i] for i in range(3)]
    rule, cash = fit_exercise_rule([paths[:, [i]] for i in range(2)], payoffs, degree=2, fewest=3)
    assert payoffs[-1].mean() == pytest.approx(0.0564, abs=5e-5)
    assert cash.mean() == pytest.approx(0.1144, abs=5e-5)
    spots = np.array([[0.8], [0.9], [1.0]])
    s = spots[:, 0]
    assert rule.waiting(2, spots) / discount[1] == pytest.approx(
        -1.070 + 2.983 * s - 1.814 * s**2, abs=2e-3)  # fmt: skip
    assert rule.waiting(1, spots) / discount[0] == pytest.approx(
        2.038 - 3.335 * s + 1.356 * s**2, abs=2e-3)  # fmt: skip
    first = rule.exercises(1, paths[:, [0]], payoffs[0])
    assert list(np.flatnonzero(first) + 1) == [4, 6, 7, 8]  # the paths the paper exercises


def test_the_two_bounds_on_a_tree_by_hand() -> None:
    """Example 3: the true value is 4.56, the low 2.56, the high 5.1111 and then 4.56."""
    up, d = 7 / 9, 0.9
    weights = np.array([up * up, up * (1 - up), (1 - up) * up, (1 - up) ** 2])
    discounted = np.array([[0.0, 0.0], [0.0, 4 * d**2], [20 * d, 4 * d**2], [20 * d, 36 * d**2]])
    never = float(weights @ discounted[:, 1])
    assert never == pytest.approx(2.56)
    nothing = dual_payoffs(discounted, np.zeros((4, 2)))
    assert nothing == pytest.approx([0.0, 3.24, 18.0, 29.16])
    assert float(weights @ nothing) == pytest.approx(5.1111, abs=5e-5)
    european = np.array([d * 0.8, d * 0.8, d * 10.0, d * 10.0])  # its value after one step
    martingale = np.column_stack([european, discounted[:, 1]]) - never
    assert weights @ martingale == pytest.approx([0.0, 0.0])
    assert float(weights @ dual_payoffs(discounted, martingale)) == pytest.approx(4.56)


def test_a_date_left_out_does_not_count() -> None:
    payoffs = np.array([[-np.inf, 1.0], [3.0, 2.0]])
    assert dual_payoffs(payoffs, np.array([[-9.0, 0.5], [1.0, 1.0]])) == pytest.approx([0.5, 2.0])


# --- the range --------------------------------------------------------------------------------


def _on_the_same_dates(kind: OptionType, rate: float, q: float, dates: int,
                       p: HestonParameters = FO) -> float:  # fmt: skip
    return heston_grid(kind, spot=100.0, strike=100.0, time=1.0, rate=rate, dividend_yield=q,
                       parameters=p, spot_steps=200, variance_steps=100, time_steps=20 * dates,
                       scheme="hundsdorfer_verwer", exercise=AMERICAN,
                       exercise_dates=dates).price  # fmt: skip


@pytest.mark.parametrize(("kind", "rate", "q"), [(PUT, 0.05, 0.0), (CALL, 0.02, 0.06)])
def test_the_grid_with_the_same_dates_lies_in_the_range(kind: OptionType, rate: float,
                                                        q: float) -> None:  # fmt: skip
    found = value(option=contract(option_type=kind), world=market(rate, q))
    grid = _on_the_same_dates(kind, rate, q, 10)
    low, high = found.range_at(LEVEL)
    assert low <= grid <= high
    assert high - low < 0.06 * grid  # the range says something
    assert found.vanilla < found.low.value
    assert 0 < found.gap.value < 0.03 * grid


def test_the_low_estimate_is_low_on_average_and_the_high_one_high() -> None:
    """Over eight seeds, without the band: the bias of each estimate has the right sign."""
    grid = _on_the_same_dates(PUT, 0.05, 0.0, 10)
    found = [value(paths=2**13, seed=s) for s in range(8)]
    lows, highs = (np.array([getattr(v, k).value for v in found]) for k in ("low", "high"))
    error = lows.std(ddof=1) / math.sqrt(lows.size)
    assert lows.mean() < grid + error
    assert highs.mean() > grid - error
    ratio = lows.std(ddof=1) / np.mean([v.low.standard_error for v in found])
    assert 0.4 < ratio < 1.8  # the stated error is the estimates' spread


def test_the_result_says_what_it_did(put: HestonLeastSquaresValue) -> None:
    assert put.high.value == pytest.approx(put.low.value + put.gap.value, abs=1e-12)
    assert put.high.standard_error == pytest.approx(
        math.hypot(put.low.standard_error, put.gap.standard_error), abs=1e-15)  # fmt: skip
    assert (put.steps, put.exercise_dates) == (20, 10)
    assert put.time == pytest.approx(1.0)
    assert put.dates_without_rule == 0
    assert 0.1 < put.early < 0.9
    exact = heston(contract(style=EUROPEAN), market(), FO).price
    assert put.vanilla == pytest.approx(exact, abs=1e-12)
    assert put.european.covers(put.vanilla, LEVEL)


def test_the_control_removes_most_of_the_noise_and_no_value(put: HestonLeastSquaresValue) -> None:
    assert put.plain.standard_error > 2.5 * put.low.standard_error
    assert abs(put.plain.value - put.low.value) < 4 * put.plain.standard_error
    bare = value(control_variate=False)
    assert bare.low.value == bare.plain.value
    assert bare.low.value == pytest.approx(put.plain.value, abs=1e-12)  # the same paths
    assert bare.gap.value > put.gap.value  # the inner paths' noise only raises it


def test_the_control_has_mean_zero_on_paths_it_was_not_fitted_to() -> None:
    model = _Simulation(sign=-1.0, strike=100.0, spot=100.0, rate=0.05, dividend_yield=0.0,
                        parameters=FO, scheme="qe_m", dates=5, per_date=2, step=0.1)  # fmt: skip
    first = list(model.walk(np.random.default_rng(1), 2**13, True))
    rule, _ = fit_exercise_rule([m.states for m in first[2:-1:2]],
                                [model.payoff(m.step, m.log_spot) for m in first[2::2]],
                                degree=3, fewest=200)  # fmt: skip
    control = _fit_control(model, first, rule)
    assert isinstance(control, _Control)
    total = np.zeros(2**15)
    for m in model.walk(np.random.default_rng(2), total.size, False):
        if m.step < model.steps:
            step = control.increment(m.step, m.states, m.z_variance, m.z_spot)
            assert _estimate(step, False).covers(0.0, 0.999999), m.step
            total += step
    whole = _estimate(total, False)
    assert whole.covers(0.0, LEVEL)
    assert whole.standard_error * math.sqrt(total.size) > 1.0  # it does move with the option


def test_a_seed_gives_the_same_numbers_and_the_streams_are_apart(
    put: HestonLeastSquaresValue,
) -> None:
    again = value()
    assert (again.low, again.gap, again.early) == (put.low, put.gap, put.early)
    assert again.high.value == put.high.value
    other = value(outer_paths=100, inner_paths=60)
    assert other.low == put.low  # the high estimate's settings do not touch the low one
    assert other.gap != put.gap
    assert value(seed=np.random.SeedSequence([212, 7])).low != put.low


# --- limits -----------------------------------------------------------------------------------


def test_a_call_without_dividends_is_worth_its_european_value() -> None:
    found = value(option=contract(option_type=CALL))
    low, high = found.range_at(LEVEL)
    assert low <= found.vanilla <= high
    assert found.low.value == pytest.approx(found.vanilla, abs=5 * found.low.standard_error)


def test_with_a_constant_variance_it_is_the_one_dimensional_problem() -> None:
    p = HestonParameters(v0=0.04, kappa=2.0, theta=0.04, sigma=0.0, rho=0.0)
    found = value(p)
    low, high = found.range_at(LEVEL)
    assert low <= _on_the_same_dates(PUT, 0.05, 0.0, 10, p) <= high


def test_a_put_far_out_of_the_money_has_no_rule_and_is_european() -> None:
    found = value(option=contract(strike=40.0))
    assert found.dates_without_rule == 9
    assert found.early == 0.0
    assert found.plain == found.european


@pytest.mark.parametrize("scheme", ["qe", "euler"])
def test_the_other_schemes_run_without_pairs(scheme: str) -> None:
    found = value(scheme=scheme, antithetic=False, outer_paths=101, steps_per_date=4)
    low, high = found.range_at(LEVEL)
    assert low <= _on_the_same_dates(PUT, 0.05, 0.0, 10) <= high + 0.05
    assert found.scheme == scheme


# --- refusals ---------------------------------------------------------------------------------


@pytest.mark.parametrize(("call", "message"), [
    (lambda: value(option=contract(style=EUROPEAN)), "American option"),
    (lambda: value(option=contract(barrier=Barrier(BarrierKind.DOWN_AND_OUT, 90.0))), "barrier"),
    (lambda: value(option=contract(style=EUROPEAN, payoff=Asian(Average.ARITHMETIC, 12))),
     "asian payoff"),
    (lambda: value(option=contract(expiry=TODAY)), "after the valuation date"),
    (lambda: value(world=market(dividends=CashDividends(((date(2026, 6, 1), 2.0),)))),
     "cash dividends"),
    (lambda: value(world=market(rates=ZeroCurve((1.0, 2.0), (0.02, 0.03), below_first="refuse"))),
     "flat rate"),
    (lambda: value(exercise_dates=1), "exercise_dates"),
    (lambda: value(steps_per_date=0), "steps_per_date"),
    (lambda: value(paths=1000), "at least 1024 paths"),
    (lambda: value(paths=2**20, steps_per_date=4), "above the limit"),
    (lambda: value(outer_paths=49), "outer_paths"),
    (lambda: value(outer_paths=51), "even number of outer paths"),
    (lambda: value(inner_paths=True), "inner_paths"),
    (lambda: value(outer_paths=4000, inner_paths=1000), "above the limit"),
    (lambda: value(scheme="milstein"), "scheme"),
    (lambda: value(seed=-1), "seed"),
])  # fmt: skip
def test_what_least_squares_refuse(call: Callable[[], object], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        call()


def test_the_check_draws_no_path() -> None:
    settings = {k: v for k, v in SETTINGS.items() if k not in ("control_variate", "seed")}
    curve = ZeroCurve((1.0, 2.0), (0.02, 0.03), below_first="refuse")
    check_heston_least_squares(contract(), market(), **settings)
    with pytest.raises(ValidationError, match="flat rate"):
        check_heston_least_squares(contract(), market(rates=curve), **settings)


def test_the_rule_and_the_dual_refuse_shapes_that_do_not_match() -> None:
    with pytest.raises(ValidationError, match="every date but the last"):
        fit_exercise_rule([], [], degree=2, fewest=3)
    with pytest.raises(ValidationError, match="one row per path"):
        dual_payoffs(np.zeros((3, 2)), np.zeros((3, 1)))
