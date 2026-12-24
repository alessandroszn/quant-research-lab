"""Double and partial-time barriers: formulas, grid and paths (design note 21.4).

The hand examples share one market: spot and strike 100, one year, rate 5 %, yield 2 %,
volatility 25 %. Haug's table (*The Complete Guide to Option Pricing Formulas*, 2nd ed., p. 156
on, as reprinted in QuantLib's test suite) has S = K = 100, r = 10 %, q = 0.
"""

from __future__ import annotations

import inspect
import math
from collections.abc import Callable
from dataclasses import replace
from datetime import date
from typing import Any

import numpy as np
import pytest

from qrlab.core.errors import ValidationError
from qrlab.derivatives import (
    Barrier,
    BarrierKind,
    BarrierWindow,
    DayCount,
    Digital,
    DigitalKind,
    DividendYield,
    DoubleBarrier,
    ExerciseStyle,
    FlatRate,
    HestonParameters,
    Market,
    OptionContract,
    OptionType,
    Watched,
    barrier_value,
    black76,
    black_scholes,
    bridge_survival,
    bridge_survival_between,
    bsm_value,
    call_line,
    check_heston_contract,
    check_heston_least_squares,
    check_heston_pde,
    double_barrier_grid,
    double_barrier_images,
    double_barrier_sines,
    double_barrier_value,
    exotic_monte_carlo_value,
    exotic_value,
    heston,
    heston_least_squares,
    heston_monte_carlo,
    heston_pde_value,
    heston_sensitivities,
    implied_volatility,
    monte_carlo_value,
    partial_barrier_formula,
    partial_barrier_grid,
    partial_barrier_integral,
    partial_barrier_value,
    pde_value,
    require_plain_barrier,
    tree_value,
)

CALL, PUT = OptionType.CALL, OptionType.PUT
DO, UO, DI, UI = (BarrierKind.DOWN_AND_OUT, BarrierKind.UP_AND_OUT, BarrierKind.DOWN_AND_IN,
                  BarrierKind.UP_AND_IN)  # fmt: skip
UNTIL, KNOCKS, CROSSING = Watched
HAND: dict[str, Any] = {"spot": 100.0, "strike": 100.0, "time": 1.0, "rate": 0.05,
                        "dividend_yield": 0.02, "volatility": 0.25}  # fmt: skip
JULY = 181 / 365
TODAY, WINDOW, EXPIRY = date(2026, 1, 2), date(2026, 7, 2), date(2027, 1, 2)
MARKET = Market(TODAY, 100.0, 0.25, FlatRate(0.05), DividendYield(0.02), DayCount.ACT_365F)


def _contract(barrier: Barrier | DoubleBarrier, option_type: OptionType = CALL,
              **changes: Any) -> OptionContract:  # fmt: skip
    plain = OptionContract(option_type, ExerciseStyle.EUROPEAN, 100.0, EXPIRY, "Test", "EUR",
                           barrier)  # fmt: skip
    return replace(plain, **changes)


# Hand examples --------------------------------------------------------------------------------


def test_the_images_one_by_one() -> None:
    """N = 0 alone, then with n = -1 and 1, then with -2 and 2, of the call out at 80 and 130."""
    sums = [double_barrier_images(CALL, lower=80.0, upper=130.0, terms=n, **HAND).price
            for n in (1, 2, 3)]  # fmt: skip
    assert sums == pytest.approx([4.058332, 1.881593, 1.881584], abs=5e-7)


def test_the_sines_one_by_one() -> None:
    sums = [double_barrier_sines(CALL, lower=80.0, upper=130.0, terms=n, **HAND).price
            for n in (1, 2, 3)]  # fmt: skip
    assert sums == pytest.approx([1.893992, 1.881633, 1.881584], abs=5e-7)


@pytest.mark.parametrize("option", [CALL, PUT])
@pytest.mark.parametrize("kind", [DO, DI])
def test_a_window_at_the_ends_of_the_life(option: OptionType, kind: BarrierKind) -> None:
    whole = barrier_value(option, kind, barrier=90.0, rebate=0.0, **HAND)
    vanilla = bsm_value(option, **HAND).price

    def value(watched: Watched, window_time: float) -> float:
        return partial_barrier_value(option, kind, watched, barrier=90.0, window_time=window_time,
                                     **HAND)  # fmt: skip

    assert value(UNTIL, 1.0) == pytest.approx(whole, abs=1e-12)
    assert value(KNOCKS, 0.0) == pytest.approx(whole, abs=1e-12)
    assert value(CROSSING, 0.0) == pytest.approx(whole, abs=1e-12)
    never = vanilla if kind is DO else 0.0
    assert value(UNTIL, 0.0) == pytest.approx(never, abs=1e-12)
    assert value(CROSSING, 1.0) == pytest.approx(never, abs=1e-12)


def test_a_watch_from_today_with_the_price_beyond() -> None:
    beyond = {**HAND, "spot": 85.0, "barrier": 90.0, "window_time": 0.0}
    assert partial_barrier_value(CALL, DO, KNOCKS, **beyond) == 0.0
    up = barrier_value(CALL, UO, rebate=0.0, **{k: v for k, v in beyond.items()
                                                if k != "window_time"})  # fmt: skip
    assert partial_barrier_value(CALL, DO, CROSSING, **beyond) == pytest.approx(up, abs=1e-14)
    assert partial_barrier_value(CALL, DO, CROSSING, **(beyond | {"spot": 90.0})) == 0.0


@pytest.mark.parametrize("option", [CALL, PUT])
def test_a_far_level_leaves_the_single_barrier(option: OptionType) -> None:
    double = double_barrier_value(option, knock_out=True, lower=90.0, upper=1e4, **HAND)
    single = barrier_value(option, DO, barrier=90.0, rebate=0.0, **HAND)
    assert double == pytest.approx(single, abs=1e-12)


def test_the_bridge_between_two_levels_by_hand() -> None:
    """From 0 to 0 between -1 and 1 with variance 1: 1 - 2(e^-2 - e^-8 + e^-18 - ...)."""
    expected = 1 - 2 * (math.exp(-2) - math.exp(-8) + math.exp(-18) - math.exp(-32))
    zero = np.zeros(1)
    assert bridge_survival_between(zero, zero, -1.0, 1.0, 1.0)[0] == pytest.approx(
        expected, abs=1e-14
    )
    outside = bridge_survival_between(np.zeros(4), np.array([-1.0, -1.5, 1.0, 2.0]), -1.0, 1.0, 1.0)
    assert (outside == 0).all()


def test_the_bridge_with_one_level_far_is_the_single_one(rng: np.random.Generator) -> None:
    a, b = rng.uniform(0.0, 1.0, 50), rng.uniform(-0.2, 1.0, 50)
    ours = bridge_survival_between(a, b, 0.0, 50.0, 0.3)
    assert ours == pytest.approx(bridge_survival(a, b, 0.0, 0.3, down=True), abs=1e-14)


# The table of section A -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("option", "printed"),
    [(CALL, (11.1238, 8.1388, 8.3502, 10.1518, 10.1518, 1.8816)),
     (PUT, (8.2268, 0.0868, 1.3857, 0.1315, 3.3937, 1.0813))],
)  # fmt: skip
def test_the_notes_table(option: OptionType, printed: tuple[float, ...]) -> None:
    ours = [black_scholes(replace(_contract(Barrier(DO, 90.0), option), barrier=None),
                          MARKET).price]  # fmt: skip
    ours.append(exotic_value(_contract(Barrier(DO, 90.0), option), MARKET).price)
    for watched in Watched:
        barrier = Barrier(DO, 90.0, window=BarrierWindow(watched, WINDOW))
        ours.append(exotic_value(_contract(barrier, option), MARKET).price)
    ours.append(exotic_value(_contract(DoubleBarrier(True, 80.0, 130.0), option), MARKET).price)
    assert ours == pytest.approx(printed, abs=5e-5)


# Second formulas --------------------------------------------------------------------------------


def _random_double(rng: np.random.Generator) -> dict[str, Any]:
    return {
        "spot": 100.0,
        "strike": 100 * math.exp(rng.uniform(-0.8, 0.8)),
        "lower": 100 * math.exp(-(10 ** rng.uniform(-2, 0))),
        "upper": 100 * math.exp(10 ** rng.uniform(-2, 0)),
        "time": 10 ** rng.uniform(-2, 1),
        "rate": rng.uniform(-0.02, 0.12),
        "dividend_yield": rng.uniform(-0.02, 0.12),
        "volatility": 10 ** rng.uniform(-2, 0),
    }


def test_images_and_sines_agree_wherever_both_keep_their_digits(rng: np.random.Generator) -> None:
    compared = 0
    for i in range(600):
        option = CALL if i % 2 else PUT
        inputs = _random_double(rng)
        a, b = double_barrier_images(option, **inputs), double_barrier_sines(option, **inputs)
        value = double_barrier_value(option, knock_out=True, **inputs)
        assert min(a.rounding, b.rounding) < 1e-9
        better = a if a.rounding < b.rounding else b
        assert value == pytest.approx(better.price, abs=1e-8)
        if a.rounding + b.rounding < 1e-9:
            compared += 1
            assert a.price == pytest.approx(b.price, abs=1e-8), inputs
    assert compared > 500


def test_a_drift_that_dominates_leaves_the_sines_unusable() -> None:
    inputs = {**HAND, "lower": 90.0, "upper": 120.0, "volatility": 0.005, "dividend_yield": 0.0}
    sines = double_barrier_sines(CALL, **inputs)
    assert sines.rounding > 1
    # the forward 105.13 is 10 deviations from both levels: the vanilla option
    value = double_barrier_value(CALL, knock_out=True, **inputs)
    vanilla = {k: v for k, v in inputs.items() if k not in ("lower", "upper")}
    assert value == pytest.approx(bsm_value(CALL, **vanilla).price, abs=1e-10)


def test_the_partial_formula_against_the_integral(rng: np.random.Generator) -> None:
    kinds = list(BarrierKind)
    for i in range(240):
        kind, watched = kinds[i % 4], list(Watched)[i % 3]
        gap = rng.uniform(0.01, 0.6) * (-1 if kind.down else 1)
        if watched is not UNTIL:
            gap = rng.uniform(-0.6, 0.6)
        time = 10 ** rng.uniform(-2, 1)
        inputs = {
            "spot": 100.0,
            "strike": 100 * math.exp(rng.uniform(-0.8, 0.8)),
            "barrier": 100 * math.exp(gap),
            "window_time": time * rng.uniform(0.02, 0.98),
            "time": time,
            "rate": rng.uniform(-0.02, 0.12),
            "dividend_yield": rng.uniform(-0.02, 0.12),
            "volatility": 10 ** rng.uniform(-1.3, 0),
        }
        option = CALL if rng.random() < 0.5 else PUT
        formula = partial_barrier_formula(option, kind, watched, **inputs)
        out = DO if kind.down else UO
        integral = partial_barrier_integral(option, out, watched, **inputs)
        if formula.rounding < 1e-9:
            assert formula.price == pytest.approx(integral, abs=1e-8), (kind, watched, inputs)
        value = partial_barrier_value(option, kind, watched, **inputs)
        second = partial_barrier_integral(option, kind, watched, **inputs)
        assert value == pytest.approx(second, abs=1e-8)


def test_a_tiny_volatility_takes_the_integral() -> None:
    inputs = {**HAND, "volatility": 0.01, "barrier": 120.0, "window_time": 0.5}
    assert partial_barrier_formula(CALL, DO, CROSSING, **inputs).rounding > 1e-7
    value = partial_barrier_value(CALL, DO, CROSSING, **inputs)
    vanilla = bsm_value(CALL, **(HAND | {"volatility": 0.01})).price
    assert value == pytest.approx(vanilla, abs=1e-9)  # 120 is 15 deviations away


# Published values -------------------------------------------------------------------------------

# (lower, upper): calls then puts, each at T = 0.25 (vol 0.15, 0.25, 0.35) then T = 0.5
HAUG = {
    (50.0, 150.0): (
        4.3515, 6.1644, 7.0373, 6.9853, 7.9336, 6.5088,
        1.8825, 3.7855, 5.7191, 2.1374, 4.7033, 7.1683,
    ),
    (60.0, 140.0): (
        4.3505, 5.8500, 5.7726, 6.8082, 6.3383, 4.3841,
        1.8825, 3.7845, 5.6060, 2.1374, 4.6236, 6.1062,
    ),
    (70.0, 130.0): (
        4.3139, 4.8293, 3.7765, 5.9697, 4.0004, 2.2563,
        1.8825, 3.7014, 4.6472, 2.1325, 3.8944, 3.5868,
    ),
    (80.0, 120.0): (
        3.7516, 2.6387, 1.4903, 3.5805, 1.5098, 0.5635,
        1.8600, 2.6866, 2.0719, 1.8883, 1.7851, 0.8244,
    ),
    (90.0, 110.0): (
        1.2055, 0.3098, 0.0477, 0.5537, 0.0441, 0.0011,
        0.9473, 0.3449, 0.0578, 0.4555, 0.0491, 0.0013,
    ),
}  # fmt: skip


@pytest.mark.parametrize("levels", list(HAUG))
def test_haugs_double_barriers(levels: tuple[float, float]) -> None:
    cases = [(option, time, volatility) for option in (CALL, PUT) for time in (0.25, 0.5)
             for volatility in (0.15, 0.25, 0.35)]  # fmt: skip
    for (option, time, volatility), printed in zip(cases, HAUG[levels], strict=True):
        ours = double_barrier_value(option, knock_out=True, spot=100.0, strike=100.0,
                                    lower=levels[0], upper=levels[1], time=time, rate=0.10,
                                    dividend_yield=0.0, volatility=volatility)  # fmt: skip
        assert ours == pytest.approx(printed, abs=1e-4)


# Identities and order ---------------------------------------------------------------------------


@pytest.mark.parametrize("option", [CALL, PUT])
def test_in_plus_out_is_the_vanilla(option: OptionType) -> None:
    vanilla = bsm_value(option, **HAND).price
    levels = {"lower": 80.0, "upper": 130.0}
    pair = [double_barrier_value(option, knock_out=out, **levels, **HAND) for out in (True, False)]
    assert sum(pair) == pytest.approx(vanilla, abs=1e-12)
    for watched in Watched:
        for out, knock_in in ((DO, DI), (UO, UI)):
            level = 90.0 if out is DO else 115.0
            pair = [partial_barrier_value(option, kind, watched, barrier=level, window_time=JULY,
                                          **HAND) for kind in (out, knock_in)]  # fmt: skip
            assert sum(pair) == pytest.approx(vanilla, abs=1e-12)


@pytest.mark.parametrize("option", [CALL, PUT])
def test_a_longer_watch_or_a_second_level_is_worth_no_more(option: OptionType) -> None:
    double = double_barrier_value(option, knock_out=True, lower=90.0, upper=115.0, **HAND)
    for kind, level in ((DO, 90.0), (UO, 115.0)):
        whole = barrier_value(option, kind, barrier=level, rebate=0.0, **HAND)
        assert 0 <= double <= whole
        until = [partial_barrier_value(option, kind, UNTIL, barrier=level, window_time=t, **HAND)
                 for t in (0.0, 0.25, 0.5, 0.75, 1.0)]  # fmt: skip
        assert (np.diff(until) <= 1e-12).all()
        since = [partial_barrier_value(option, kind, KNOCKS, barrier=level, window_time=t, **HAND)
                 for t in (0.25, 0.75)]  # fmt: skip
        either = [partial_barrier_value(option, kind, CROSSING, barrier=level, window_time=t,
                                        **HAND) for t in (0.25, 0.75)]  # fmt: skip
        assert whole <= since[0] <= since[1]
        assert since[0] <= either[0] <= either[1]


def test_a_down_and_an_up_barrier_are_one_when_only_crossings_count() -> None:
    inputs = {**HAND, "barrier": 95.0, "window_time": JULY}
    assert partial_barrier_value(PUT, DO, CROSSING, **inputs) == partial_barrier_value(
        PUT, UO, CROSSING, **inputs
    )


# The negative rate ------------------------------------------------------------------------------


@pytest.mark.parametrize("kind", [DO, DI])
def test_a_negative_rate_without_a_rebate(kind: BarrierKind) -> None:
    """Regression: a root only the rebate needs stopped the formula with a math domain error."""
    inputs: dict[str, Any] = {"spot": 100.0, "strike": 100.0, "time": 1.0, "rate": -0.01,
                              "dividend_yield": -0.01, "volatility": 0.2}  # fmt: skip
    value = barrier_value(CALL, kind, barrier=90.0, rebate=0.0, **inputs)
    far = double_barrier_images(CALL, lower=90.0, upper=1e4, **inputs).price
    vanilla = bsm_value(CALL, **inputs).price
    assert far == pytest.approx(6.532366, abs=1e-6)
    assert value == pytest.approx(far if kind is DO else vanilla - far, abs=1e-12)


def test_a_rebate_at_the_hit_with_a_rate_too_negative_is_refused() -> None:
    inputs = {"spot": 100.0, "strike": 100.0, "time": 1.0, "rate": -0.01, "dividend_yield": -0.01,
              "volatility": 0.2, "barrier": 90.0, "rebate": 2.0}  # fmt: skip
    with pytest.raises(ValidationError, match="too negative"):
        barrier_value(CALL, DO, **inputs)
    assert barrier_value(CALL, DI, **inputs) > 0  # paid at expiry: no root is needed


# The grid ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("option", [CALL, PUT])
def test_the_grid_reaches_the_formulas_at_second_order(option: OptionType) -> None:
    def errors(value: Callable[[int], float], exact: float) -> list[float]:
        return [abs(value(n) - exact) for n in (50, 100, 200)]

    exact = double_barrier_value(option, knock_out=True, lower=80.0, upper=130.0, **HAND)
    found = errors(lambda n: double_barrier_grid(option, knock_out=True, lower=80.0, upper=130.0,
                                                 spot_steps=n, time_steps=n, **HAND).price,
                   exact)  # fmt: skip
    assert found[2] < 2e-4
    assert found[0] > 2.5 * found[1] > 6 * found[2]
    for watched in Watched:
        window = {"barrier": 90.0, "window_time": JULY}
        exact = partial_barrier_value(option, DO, watched, **window, **HAND)
        found = errors(
            lambda n, w=watched, at=window: (
                partial_barrier_grid(  # type: ignore[misc]
                    option, DO, w, spot_steps=n, time_steps=n, **at, **HAND
                ).price
            ),
            exact,
        )
        assert found[2] < 1e-2
        assert found[0] > 2.5 * found[1] > 6 * found[2]


@pytest.mark.parametrize(
    "barrier",
    [DoubleBarrier(True, 80.0, 130.0), DoubleBarrier(False, 80.0, 130.0),
     *(Barrier(kind, level, window=BarrierWindow(watched, WINDOW))
       for kind, level in ((DO, 90.0), (UI, 115.0)) for watched in Watched)],
)  # fmt: skip
def test_the_grids_greeks_against_the_formulas(barrier: Barrier | DoubleBarrier) -> None:
    contract = _contract(barrier, PUT)
    grid, exact = (pde_value(contract, MARKET, spot_steps=400, time_steps=400),
                   exotic_value(contract, MARKET))  # fmt: skip
    assert grid.price == pytest.approx(exact.price, abs=2e-3)
    assert grid.delta == pytest.approx(exact.delta, abs=5e-4)
    assert grid.gamma == pytest.approx(exact.gamma, abs=2e-4)
    for greek in ("vega", "rho", "theta"):
        assert getattr(grid, greek) == pytest.approx(getattr(exact, greek), abs=0.06), greek


# Paths ------------------------------------------------------------------------------------------


@pytest.mark.parametrize("option", [CALL, PUT])
@pytest.mark.parametrize(
    "barrier",
    [DoubleBarrier(True, 80.0, 130.0), DoubleBarrier(False, 80.0, 130.0),
     *(Barrier(kind, level, window=BarrierWindow(watched, WINDOW))
       for kind, level in ((DO, 90.0), (UI, 115.0)) for watched in Watched)],
)  # fmt: skip
def test_the_paths_against_the_formulas(barrier: Barrier | DoubleBarrier,
                                        option: OptionType) -> None:  # fmt: skip
    contract = _contract(barrier, option)
    found = exotic_monte_carlo_value(contract, MARKET, paths=2**15, generator="pseudo",
                                     antithetic=True, control_variate=True, replications=None,
                                     seed=20261224)  # fmt: skip
    exact = exotic_value(contract, MARKET)
    for greek in ("price", "delta", "vega"):
        estimate = getattr(found, greek)
        assert abs(estimate.value - getattr(exact, greek)) < 4 * estimate.standard_error, greek


def test_a_double_barrier_on_dates_is_worth_more_and_nears_the_continuous_one() -> None:
    exact = exotic_value(_contract(DoubleBarrier(True, 80.0, 130.0)), MARKET).price
    found = [exotic_monte_carlo_value(_contract(DoubleBarrier(True, 80.0, 130.0, dates)), MARKET,
                                      paths=2**14, generator="pseudo", antithetic=True,
                                      control_variate=True, replications=None, seed=4).price
             for dates in (4, 52, 250)]  # fmt: skip
    assert found[0].value > found[1].value > found[2].value
    assert found[2].value > exact + 2 * found[2].standard_error


def test_one_date_is_a_payoff_cut_at_the_two_levels() -> None:
    """Watched at expiry only: a call struck at 100, less one at 130, less 30 digitals."""
    found = exotic_monte_carlo_value(_contract(DoubleBarrier(True, 80.0, 130.0, 1)), MARKET,
                                     paths=2**15, generator="pseudo", antithetic=True,
                                     control_variate=True, replications=None, seed=4)  # fmt: skip
    high = bsm_value(CALL, **(HAND | {"strike": 130.0})).price
    digital = replace(_contract(Barrier(DO, 90.0)), barrier=None, strike=130.0,
                      payoff=Digital(DigitalKind.CASH, 30.0))  # fmt: skip
    exact = bsm_value(CALL, **HAND).price - high - exotic_value(digital, MARKET).price
    assert abs(found.price.value - exact) < 4 * found.price.standard_error


# Contracts and refusals -------------------------------------------------------------------------


def test_the_contracts_refuse_what_is_out_of_scope() -> None:
    window = BarrierWindow(UNTIL, WINDOW)
    with pytest.raises(ValidationError, match="no rebate"):
        Barrier(DO, 90.0, rebate=1.0, window=window)
    with pytest.raises(ValidationError, match="continuously, not on dates"):
        Barrier(DO, 90.0, monitoring=12, window=window)
    with pytest.raises(ValidationError, match="must be below the upper"):
        DoubleBarrier(True, 130.0, 80.0)
    with pytest.raises(ValidationError, match="lower barrier must be above zero"):
        DoubleBarrier(True, 0.0, 80.0)
    with pytest.raises(ValidationError, match="monitoring"):
        DoubleBarrier(True, 80.0, 130.0, 0)
    for barrier in (Barrier(DO, 90.0, window=window), DoubleBarrier(True, 80.0, 130.0)):
        with pytest.raises(ValidationError, match="European here"):
            _contract(barrier, style=ExerciseStyle.AMERICAN)
    with pytest.raises(ValidationError, match="before the expiry"):
        _contract(Barrier(DO, 90.0, window=BarrierWindow(UNTIL, EXPIRY)))


def test_touched_looks_at_the_watch() -> None:
    assert DoubleBarrier(True, 80.0, 130.0).touched(130.0)
    assert not DoubleBarrier(True, 80.0, 130.0).touched(80.01)
    assert Barrier(DO, 90.0, window=BarrierWindow(UNTIL, WINDOW)).touched(90.0)
    assert not Barrier(DO, 90.0, window=BarrierWindow(KNOCKS, WINDOW)).touched(50.0)


def test_a_window_that_is_over_or_has_begun_is_refused() -> None:
    late = replace(MARKET, valuation_date=WINDOW)
    with pytest.raises(ValidationError, match="a vanilla one now"):
        exotic_value(_contract(Barrier(DO, 90.0, window=BarrierWindow(UNTIL, WINDOW))), late)
    with pytest.raises(ValidationError, match="an ordinary barrier now"):
        exotic_value(_contract(Barrier(DO, 90.0, window=BarrierWindow(KNOCKS, WINDOW))), late)


def test_a_spot_outside_and_dates_are_refused() -> None:
    outside = _contract(DoubleBarrier(True, 101.0, 130.0))
    until = _contract(Barrier(UO, 99.0, window=BarrierWindow(UNTIL, WINDOW)))
    for contract in (outside, until):
        for value in (
            lambda c: exotic_value(c, MARKET),
            lambda c: pde_value(c, MARKET, spot_steps=20, time_steps=20),
            _simulated,
        ):
            with pytest.raises(ValidationError, match="knocked out or"):
                value(contract)
    dates = _contract(DoubleBarrier(True, 80.0, 130.0, 12))
    with pytest.raises(ValidationError, match="needs Monte Carlo"):
        exotic_value(dates, MARKET)
    with pytest.raises(ValidationError, match="needs Monte Carlo"):
        pde_value(dates, MARKET, spot_steps=20, time_steps=20)


def _simulated(contract: OptionContract) -> object:
    return exotic_monte_carlo_value(contract, MARKET, paths=1024, generator="pseudo",
                                    antithetic=False, control_variate=False, replications=None,
                                    seed=1)  # fmt: skip


HESTON = HestonParameters(v0=0.04, kappa=2.0, theta=0.04, sigma=0.3, rho=-0.5)
_PATHS: dict[str, Any] = {"paths": 1024, "antithetic": False, "control_variate": False, "seed": 1}
_NESTED: dict[str, Any] = {"exercise_dates": 4, "steps_per_date": 2, "paths": 1024,
                           "outer_paths": 64, "inner_paths": 64, "scheme": "qe_m",
                           "antithetic": False}  # fmt: skip
_ELSEWHERE: dict[str, Callable[[OptionContract], object]] = {
    "black_scholes": lambda c: black_scholes(c, MARKET),
    "black76": lambda c: black76(
        c, futures_price=100.0, volatility=0.2, rates=FlatRate(0.05), valuation_date=TODAY,
        day_count=DayCount.ACT_365F),
    "implied_volatility": lambda c: implied_volatility(5.0, c, MARKET),
    "call_line": lambda c: call_line(c, MARKET),
    "tree_value": lambda c: tree_value(c, MARKET, method="binomial", steps=10),
    "monte_carlo_value": lambda c: monte_carlo_value(
        c, MARKET, generator="pseudo", replications=None, **_PATHS),
    "heston": lambda c: heston(c, MARKET, HESTON),
    "heston_sensitivities": lambda c: heston_sensitivities(c, MARKET, HESTON),
    "check_heston_contract": lambda c: check_heston_contract(c, MARKET, 8),
    "heston_monte_carlo": lambda c: heston_monte_carlo(
        c, MARKET, HESTON, scheme="qe_m", steps=8, **_PATHS),
    "check_heston_pde": lambda c: check_heston_pde(c, MARKET),
    "heston_pde_value": lambda c: heston_pde_value(
        c, MARKET, HESTON, spot_steps=20, variance_steps=10, time_steps=8,
        scheme="hundsdorfer_verwer"),
    "check_heston_least_squares": lambda c: check_heston_least_squares(c, MARKET, **_NESTED),
    "heston_least_squares": lambda c: heston_least_squares(
        c, MARKET, HESTON, control_variate=False, seed=1, **_NESTED),
}  # fmt: skip
_AMERICAN = {"check_heston_least_squares", "heston_least_squares"}
"""They take American options only, which cannot carry the new barriers at all."""


@pytest.mark.parametrize("method", list(_ELSEWHERE))
@pytest.mark.parametrize(
    "barrier",
    [DoubleBarrier(True, 80.0, 130.0), Barrier(DO, 90.0, window=BarrierWindow(UNTIL, WINDOW))],
)
def test_every_other_method_refuses_them(method: str, barrier: Barrier | DoubleBarrier) -> None:
    with pytest.raises(ValidationError, match="American" if method in _AMERICAN else "barrier"):
        _ELSEWHERE[method](_contract(barrier))


def test_no_other_function_takes_a_contract() -> None:
    """A new method that takes a contract must be added here, or value the new barriers."""
    import qrlab.derivatives as library

    takes = {name for name in library.__all__
             if inspect.isfunction(f := getattr(library, name))
             and "contract" in inspect.signature(f).parameters}  # fmt: skip
    values = {"exotic_value", "pde_value", "exotic_monte_carlo_value", "path_dimensions"}
    helpers = {"require_plain_barrier", "require_vanilla"}
    assert takes - values - helpers - set(_ELSEWHERE) == set()


def test_the_plain_barrier_passes() -> None:
    assert require_plain_barrier(_contract(Barrier(DO, 90.0)), "x") == Barrier(DO, 90.0)
    with pytest.raises(ValidationError, match="a double barrier is valued by"):
        require_plain_barrier(_contract(DoubleBarrier(True, 80.0, 130.0)), "x")


# Next to a level --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "barrier",
    [Barrier(DO, 99.95), DoubleBarrier(True, 80.0, 100.05), DoubleBarrier(True, 99.95, 130.0),
     Barrier(DO, 99.95, window=BarrierWindow(UNTIL, WINDOW))],
)  # fmt: skip
def test_a_spot_next_to_a_level_has_its_greeks(barrier: Barrier | DoubleBarrier) -> None:
    """Regression: the bump of the spot crossed the barrier and the value was refused."""
    contract = _contract(barrier)
    value = exotic_value(contract, MARKET)

    def price(spot: float) -> float:
        return exotic_value(contract, replace(MARKET, spot=spot)).price

    assert value.delta == pytest.approx((price(100.01) - price(99.99)) / 0.02, abs=1e-4)
    level = 100.05 if isinstance(barrier, DoubleBarrier) and barrier.upper < 101 else 99.95
    # the value is zero on the level, so it is close to delta times the distance
    assert value.price == pytest.approx(value.delta * (100.0 - level), rel=0.02)
    assert math.isfinite(value.gamma)
