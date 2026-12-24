"""Jumps on Heston's paths, and barriers whose bridge each jump cuts (design note 21.3).

The judges: COS for a vanilla (``test_jumps.py`` checks it against published prices); Broadie and
Kaya's knock-out on dates (Winter Simulation Conference 2004, Table 4, model SVJ); and, for a
barrier watched continuously, an exact simulation of Merton's model written here on its own
(exponential times between jumps, a bridge between them), which the paths must match at any step
when the variance is constant.
"""

from __future__ import annotations

import importlib
import math
from datetime import date, timedelta

import numpy as np
import pytest

from qrlab.core.errors import ValidationError
from qrlab.derivatives import (
    MAX_EXPECTED_JUMPS,
    Barrier,
    BarrierKind,
    DayCount,
    DividendYield,
    ExerciseStyle,
    FlatRate,
    HestonMonteCarloValue,
    HestonParameters,
    HestonStep,
    Market,
    OptionContract,
    OptionType,
    PriceJumps,
    check_heston_contract,
    heston,
    heston_monte_carlo,
)

module = importlib.import_module("qrlab.derivatives.heston_monte_carlo")
CALL, PUT = OptionType.CALL, OptionType.PUT
TODAY = date(2026, 1, 2)
BK = HestonParameters(v0=0.094**2, kappa=3.99, theta=0.014, sigma=0.27, rho=-0.79)
BK_JUMPS = PriceJumps(intensity=0.11, average=-0.12, volatility=0.15)
CONSTANT = HestonParameters(v0=0.04, kappa=1.0, theta=0.04, sigma=0.0, rho=0.0)


def _log(mean: float, volatility: float, intensity: float) -> PriceJumps:
    return PriceJumps(intensity, math.expm1(mean + volatility**2 / 2), volatility)


def _contract(kind: OptionType, days: int = 365, strike: float = 100.0,
              barrier: Barrier | None = None) -> OptionContract:  # fmt: skip
    return OptionContract(option_type=kind, style=ExerciseStyle.EUROPEAN, strike=strike,
                          expiry=TODAY + timedelta(days=days), underlying="Index",
                          currency="USD", barrier=barrier)  # fmt: skip


def _market(rate: float = 0.03, q: float = 0.0) -> Market:
    return Market(spot=100.0, valuation_date=TODAY, volatility=0.2, rates=FlatRate(rate),
                  dividends=DividendYield(q), day_count=DayCount.ACT_365F)  # fmt: skip


def _value(contract: OptionContract, parameters: HestonParameters, jumps: PriceJumps | None,
           *, steps: int, paths: int = 2**16, seed: int = 213, control: bool = False,
           antithetic: bool = True, rate: float = 0.03,
           scheme: str = "qe_m") -> HestonMonteCarloValue:  # fmt: skip
    return heston_monte_carlo(contract, _market(rate), parameters, scheme=scheme,  # type: ignore[arg-type]
                              steps=steps, paths=paths, antithetic=antithetic,
                              control_variate=control, seed=seed, jumps=jumps)  # fmt: skip


# --- the note's step by hand ---------------------------------------------------------------------


def _step(jumps: list[tuple[float, float]], normals: list[float], level: float = 90.0) -> float:
    """Return the survival of a step from 100 to 102 (without jumps) of variance 0.01."""
    landed = module._Landed(np.zeros(len(jumps), dtype=np.int64), np.array([f for f, _ in jumps]),
                            np.array([s for _, s in jumps]), np.arange(len(jumps)))  # fmt: skip
    step = HestonStep(log_spot=np.log([102.0]), variance=np.array([0.04]),
                      integrated=np.array([0.01]))  # fmt: skip
    found = module._survival_with_jumps(np.log([100.0]), step, landed, math.log(level), True,
                                        np.array(normals))  # fmt: skip
    return float(found[0])


def test_a_step_with_one_jump_by_hand() -> None:
    """A jump of -0.05 at 40 % of the step: the bridge is at ln 103.30 before, 98.26 after."""
    before = math.log(100) + 0.4 * math.log(1.02) + math.sqrt(0.4 * 0.6 * 0.01) * 0.5
    assert before == pytest.approx(4.637586, abs=1e-6)
    first = 1 - math.exp(-2 * math.log(100 / 90) * (before - math.log(90)) / 0.004)
    second = 1 - math.exp(-2 * (before - 0.05 - math.log(90))
                          * (math.log(102 / 90) - 0.05) / 0.006)  # fmt: skip
    assert (first, second) == pytest.approx((0.999296, 0.889106), abs=1e-6)
    assert _step([(0.4, -0.05)], [0.5]) == pytest.approx(0.888480, abs=1e-6)
    assert _step([(0.4, -0.05)], [0.5]) == pytest.approx(first * second, rel=1e-12)


def test_a_jump_across_the_barrier_kills_the_path_even_if_it_comes_back() -> None:
    assert _step([(0.4, -0.2)], [0.0]) == 0.0
    assert _step([(0.4, -0.2), (0.41, 0.2)], [0.0, 0.0]) == 0.0


def test_a_jump_of_nothing_cuts_the_bridge_without_changing_it_on_average(
    rng: np.random.Generator,
) -> None:
    """The law of total probability: cut at two points, the pieces' product averages the whole."""
    whole = 1 - math.exp(-2 * math.log(100 / 95) * math.log(102 / 95) / 0.01)
    draws = rng.standard_normal((20_000, 2))
    cut = np.array([_step([(0.3, 0.0), (0.7, 0.0)], list(z), level=95.0) for z in draws])
    assert abs(cut.mean() - whole) < 4 * cut.std() / math.sqrt(cut.size)
    assert _step([], [], level=95.0) == pytest.approx(whole, rel=1e-12)


def test_every_jump_lands_in_its_step_on_both_runs(rng: np.random.Generator) -> None:
    jumps = PriceJumps(30.0, -0.01, 0.1)
    fine, coarse = module._draw_jumps(jumps, 1.0, 500, True, 8, rng)
    totals = [sum(run.on(i).total(500) for i in range(n)) for run, n in ((fine, 8), (coarse, 4))]
    np.testing.assert_allclose(totals[0], totals[1], atol=1e-12)
    counts = np.bincount(fine.path, minlength=500)
    np.testing.assert_array_equal(counts[:250], counts[250:])  # pairs share the number
    assert counts.mean() == pytest.approx(30.0, abs=4 * math.sqrt(30 / 250))
    np.testing.assert_allclose((totals[0][:250] + totals[0][250:]) / 2,
                               counts[:250] * jumps.log_mean, atol=1e-12)  # fmt: skip
    for i in range(8):
        landed = fine.on(i)
        assert np.all((landed.fraction >= 0) & (landed.fraction <= 1))
        for path in np.unique(landed.path):
            mine = landed.path == path
            np.testing.assert_array_equal(landed.rank[mine], np.arange(mine.sum()))
            assert np.all(np.diff(landed.fraction[mine]) >= 0)


# --- vanillas ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kind", "parameters", "jumps", "days", "scheme", "steps"),
    [
        (CALL, BK, BK_JUMPS, 365, "qe_m", 32),
        (PUT, HestonParameters(0.04, 2.0, 0.04, 0.4, -0.5), PriceJumps(5.0, 0.0, 0.1), 182,
         "qe_m", 32),
        (PUT, HestonParameters(0.09, 1.0, 0.05, 0.5, -0.3), PriceJumps(0.5, -0.3, 0.0), 730,
         "qe", 32),
        (CALL, CONSTANT, PriceJumps(2.0, 0.1, 0.2), 90, "euler", 2),
    ],
)  # fmt: skip
def test_a_vanilla_covers_its_cos_value(kind: OptionType, parameters: HestonParameters,
                                        jumps: PriceJumps, days: int, scheme: str,
                                        steps: int) -> None:  # fmt: skip
    contract = _contract(kind, days)
    exact = heston(contract, _market(), parameters, jumps).price
    for control in (False, True):
        found = _value(contract, parameters, jumps, steps=steps, scheme=scheme, control=control)
        assert found.vanilla == exact
        assert abs(found.price.value - exact) < 3.9 * found.price.standard_error
    assert found.control == "terminal"


def test_the_diffusions_numbers_are_the_same_with_and_without() -> None:
    """Jumps that cannot move the price leave every estimate as it was, bit for bit."""
    for barrier in (None, Barrier(BarrierKind.DOWN_AND_OUT, 85.0),
                    Barrier(BarrierKind.UP_AND_IN, 115.0, monitoring=4)):  # fmt: skip
        contract = _contract(PUT, barrier=barrier)
        plain = _value(contract, BK, None, steps=8, paths=2**12)
        same = _value(contract, BK, PriceJumps(0.0, -0.12, 0.15), steps=8, paths=2**12)
        assert same == plain


# --- barriers ------------------------------------------------------------------------------------


def test_broadie_and_kayas_knock_out_on_dates() -> None:
    barrier = Barrier(BarrierKind.UP_AND_OUT, 120.0, monitoring=4)
    found = _value(_contract(CALL, barrier=barrier), BK, BK_JUMPS, steps=32, rate=0.0319)
    band = 3.9 * math.hypot(0.0345, found.price.standard_error)
    assert abs(found.price.value - 5.1731) < band
    assert found.price.standard_error < 0.02


def _exact(kind: OptionType, level: float, down: bool, jumps: PriceJumps, paths: int,
           rng: np.random.Generator) -> tuple[float, float]:  # fmt: skip
    """Merton's model with a volatility of 20 %, half a year, knocked out at ``level``, exactly."""
    time, variance, barrier = 182 / 365, 0.04, math.log(level)
    drift = 0.03 - jumps.intensity * jumps.average - variance / 2
    sign = 1.0 if down else -1.0
    x, now, alive = np.full(paths, math.log(100.0)), np.zeros(paths), np.ones(paths)
    live = np.arange(paths)
    while live.size:
        wait = rng.exponential(1 / jumps.intensity, live.size)
        last = now[live] + wait >= time
        dt = np.where(last, time - now[live], wait)
        y = x[live] + drift * dt + np.sqrt(variance * dt) * rng.standard_normal(live.size)
        a, b = sign * (x[live] - barrier), sign * (y - barrier)
        alive[live] *= np.where((a > 0) & (b > 0), -np.expm1(-2 * a * b / (variance * dt)), 0.0)
        size = jumps.log_mean + jumps.volatility * rng.standard_normal(live.size)
        y = y + np.where(last, 0.0, size)
        alive[live] *= sign * (y - barrier) > 0
        x[live], now[live] = y, now[live] + dt
        live = live[~last & (alive[live] > 0)]
    pay = np.maximum((1.0 if kind is CALL else -1.0) * (np.exp(x) - 100.0), 0.0) * alive
    pay *= math.exp(-0.03 * time)
    return float(pay.mean()), float(pay.std(ddof=1)) / math.sqrt(paths)


@pytest.mark.parametrize(
    ("kind", "barrier", "level", "jumps"),
    [
        (PUT, BarrierKind.DOWN_AND_OUT, 80.0, _log(-0.1, 0.15, 1.0)),
        (CALL, BarrierKind.UP_AND_OUT, 125.0, _log(-0.02, 0.1, 5.0)),
        (CALL, BarrierKind.DOWN_AND_OUT, 95.0, _log(-0.01, 0.05, 20.0)),
    ],
)
def test_with_a_constant_variance_the_cut_bridge_is_exact_at_any_step(
    rng: np.random.Generator, kind: OptionType, barrier: BarrierKind, level: float,
    jumps: PriceJumps
) -> None:  # fmt: skip
    exact, error = _exact(kind, level, barrier.down, jumps, 2**18, rng)
    contract = _contract(kind, 182, barrier=Barrier(barrier, level))
    for steps in (2, 8):
        found = _value(contract, CONSTANT, jumps, steps=steps, paths=2**17)
        band = 3.9 * math.hypot(error, found.price.standard_error)
        assert abs(found.price.value - exact) < band
        assert abs(found.bias.value) < 3.9 * found.bias.standard_error


@pytest.mark.parametrize("monitoring", ["continuous", 4])
def test_in_and_out_add_up_to_the_vanilla(monitoring: object) -> None:
    values = [
        _value(_contract(PUT, barrier=None if kind is None else
                         Barrier(kind, 85.0, monitoring=monitoring)),  # type: ignore[arg-type]
               BK, PriceJumps(3.0, -0.05, 0.1), steps=8, paths=2**12).price.value
        for kind in (BarrierKind.DOWN_AND_OUT, BarrierKind.DOWN_AND_IN, None)
    ]  # fmt: skip
    assert values[0] + values[1] == pytest.approx(values[2], rel=1e-12)
    assert 0 < values[0] < values[2]


# --- refusals ------------------------------------------------------------------------------------


def test_too_many_jumps_are_refused() -> None:
    many = PriceJumps(MAX_EXPECTED_JUMPS / 0.9, 0.0, 0.01)
    with pytest.raises(ValidationError, match="at most 200 jumps expected"):
        check_heston_contract(_contract(CALL), _market(), 8, many)
    check_heston_contract(_contract(CALL, 300), _market(), 8, many)
