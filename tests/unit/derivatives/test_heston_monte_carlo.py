"""Heston's model on paths: QE, QE-M and full-truncation Euler (design note 17.6, step 17.6b).

The expected values are hand examples, computed by an independent script written from
Andersen's formulas (Andersen 2006, "Efficient simulation of the Heston stochastic volatility
model", working paper, eqs. (17)-(36) and Propositions 5-9), and checked against QuantLib's
``HestonProcess.evolve`` to 1e-15 (in ``test_against_quantlib.py``):

- one step of each scheme, in each branch of QE;
- the variance's exact moments (note 17.6, example 5), which QE matches at any step;
- the martingale, which QE-M keeps and QE does not;
- Andersen's Table 2, case I at K = 100, the biases his paper prints;
- at sigma = 0 with v0 = theta, Black-Scholes: Black-76 for vanillas and Reiner and
  Rubinstein's closed form for barriers watched continuously, which the bridge makes exact.
"""

from __future__ import annotations

import math
from dataclasses import replace
from datetime import date, timedelta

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
    HestonParameters,
    Market,
    OptionContract,
    OptionType,
    barrier_value,
    black76_value,
    check_heston_contract,
    exotic_monte_carlo_value,
    heston_lewis,
    heston_monte_carlo,
    heston_paths,
    heston_step,
)

CALL, PUT = OptionType.CALL, OptionType.PUT
START = date(2026, 1, 2)
CASE_I = HestonParameters(v0=0.04, kappa=0.5, theta=0.04, sigma=1.0, rho=-0.9)
CASE_III = HestonParameters(v0=0.09, kappa=1.0, theta=0.09, sigma=1.0, rho=-0.3)
QUADRATIC = HestonParameters(v0=0.04, kappa=1.5, theta=0.06, sigma=0.5, rho=-0.7)
FLAT = HestonParameters(v0=0.04, kappa=1.5, theta=0.04, sigma=0.0, rho=-0.7)
"""sigma = 0 and v0 = theta: Black-Scholes at 20 %."""
LEWIS_I = 13.084670  # note 17.6, example 3: case I, K = 100, by Lewis's integral


def market(rate: float = 0.0, dividend: float = 0.0) -> Market:
    return Market(valuation_date=START, spot=100.0, volatility=0.2, rates=FlatRate(rate),
                  dividends=DividendYield(dividend), day_count=DayCount.ACT_365F)  # fmt: skip


def contract(kind: OptionType = CALL, strike: float = 100.0, years: int = 1,
             **extra: object) -> OptionContract:  # fmt: skip
    fields: dict[str, object] = {"style": ExerciseStyle.EUROPEAN, **extra}
    return OptionContract(option_type=kind, strike=strike,
                          expiry=START + timedelta(days=365 * years), underlying="Test stock",
                          currency="EUR", **fields)  # type: ignore[arg-type]  # fmt: skip


def one(value: float) -> np.ndarray:
    return np.array([value])


# --- One step, by hand ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("scheme", "log_spot"),
    [("qe", -0.040357881578207015), ("qe_m", -0.04036585016515785)],
)
def test_a_quadratic_step(scheme: str, log_spot: float) -> None:
    # m = 0.042785840471, s^2 = 8.9628e-4, psi = 0.4896 <= 1.5; b^2 = 6.634888, a = 0.0056040
    out = heston_step(one(0.0), one(0.04), step=0.1, drift=0.0, parameters=QUADRATIC,
                      scheme=scheme, z_variance=one(0.3), z_spot=one(-0.7))  # type: ignore[arg-type]  # fmt: skip
    assert out.variance[0] == pytest.approx(0.046347157308480574, abs=1e-15)
    assert out.log_spot[0] == pytest.approx(log_spot, abs=1e-15)
    assert out.integrated[0] == pytest.approx(0.1 * (0.04 + 0.046347157308480574) / 2, abs=1e-16)


@pytest.mark.parametrize(
    ("variance", "step", "z", "after", "qe", "qe_m"),
    [
        # psi = 9.8367: p = 0.81542, and U = N(0.3) = 0.618 is below it, so v' = 0
        (0.04, 0.5, (0.3, -0.7), 0.0, 0.004987707395215292, 0.005084729606836751),
        # psi = 2.7155: p = 0.46171, beta = 6.39865, U = N(1.5) = 0.93319 is above it
        (0.09, 0.25, (1.5, -1.0), 0.3260966759444704, -0.3568082268420116,
         -0.3566863131863681),
    ],
)  # fmt: skip
def test_an_exponential_step(variance: float, step: float, z: tuple[float, float], after: float,
                             qe: float, qe_m: float) -> None:  # fmt: skip
    for scheme, expected in (("qe", qe), ("qe_m", qe_m)):
        out = heston_step(one(0.0), one(variance), step=step, drift=0.0, parameters=CASE_I,
                          scheme=scheme, z_variance=one(z[0]), z_spot=one(z[1]))  # type: ignore[arg-type]  # fmt: skip
        assert out.variance[0] == pytest.approx(after, abs=1e-14)
        assert out.log_spot[0] == pytest.approx(expected, abs=1e-15)


@pytest.mark.parametrize(
    ("parameters", "variance", "step", "z", "after", "log_spot"),
    [
        (QUADRATIC, 0.04, 0.1, (0.3, -0.7), 0.05248683298050514, -0.04689801758648859),
        (CASE_I, 0.04, 0.5, (0.3, -0.7), 0.08242640687119285, -0.09133466420485639),
        (CASE_I, 0.09, 0.25, (1.5, -1.0), 0.30874999999999997, -0.27913348415311007),
        (CASE_I, -0.02, 0.5, (0.3, -0.7), -0.02 + 0.5 * 0.04 * 0.5, 0.0),  # below zero: v+ = 0
    ],
)  # fmt: skip
def test_a_full_truncation_euler_step(parameters: HestonParameters, variance: float, step: float,
                                      z: tuple[float, float], after: float,
                                      log_spot: float) -> None:  # fmt: skip
    out = heston_step(one(0.0), one(variance), step=step, drift=0.0, parameters=parameters,
                      scheme="euler", z_variance=one(z[0]), z_spot=one(z[1]))  # fmt: skip
    assert out.variance[0] == pytest.approx(after, abs=1e-15)
    assert out.log_spot[0] == pytest.approx(log_spot, abs=1e-15)
    assert out.integrated[0] == pytest.approx(max(variance, 0.0) * step, abs=1e-17)


@pytest.mark.parametrize("scheme", ["qe", "qe_m", "euler"])
def test_the_drift_is_added_to_the_log_spot(scheme: str) -> None:
    common = {"step": 0.25, "parameters": CASE_I, "scheme": scheme,
              "z_variance": one(0.4), "z_spot": one(-0.2)}  # fmt: skip
    base = heston_step(one(4.0), one(0.04), drift=0.0, **common)  # type: ignore[arg-type]
    moved = heston_step(one(4.0), one(0.04), drift=0.0125, **common)  # type: ignore[arg-type]
    assert moved.log_spot[0] - base.log_spot[0] == pytest.approx(0.0125, abs=1e-15)
    assert moved.variance[0] == base.variance[0]


def test_at_sigma_zero_the_variance_and_its_integral_are_exact() -> None:
    p = HestonParameters(v0=0.09, kappa=2.0, theta=0.04, sigma=0.0, rho=-0.5)
    out = heston_step(one(0.0), one(0.09), step=0.5, drift=0.0, parameters=p, scheme="qe_m",
                      z_variance=one(1.7), z_spot=one(0.0))  # fmt: skip
    e = math.exp(-1.0)
    assert out.variance[0] == pytest.approx(0.04 + 0.05 * e, abs=1e-16)
    integral = 0.04 * 0.5 + 0.05 * (1 - e) / 2.0
    assert out.integrated[0] == pytest.approx(integral, abs=1e-16)
    assert out.log_spot[0] == pytest.approx(-0.5 * integral, abs=1e-16)


def test_the_martingale_correction_is_refused_where_it_is_undefined() -> None:
    # rho = 0.9 and a step of five years from v = 10: psi = 2.095, the exponential branch,
    # and A = K2 + K4 / 2 = 0.9 (1 + 0.5 * 0.5 * 5) - 0.5 * 0.5 * 5 * 0.81 = 1.0125 is not
    # below beta = (1 - p) / m = 0.754, so E[exp(A v')] does not exist
    p = HestonParameters(v0=10.0, kappa=0.5, theta=0.04, sigma=1.0, rho=0.9)
    with pytest.raises(ValidationError, match=r"martingale correction is undefined.*beta"):
        heston_step(one(0.0), one(10.0), step=5.0, drift=0.0, parameters=p, scheme="qe_m",
                    z_variance=one(0.0), z_spot=one(0.0))  # fmt: skip
    out = heston_step(one(0.0), one(10.0), step=5.0, drift=0.0, parameters=p, scheme="qe",
                      z_variance=one(0.0), z_spot=one(0.0))  # fmt: skip
    assert math.isfinite(out.log_spot[0])  # without the correction the step is defined


def test_the_quadratic_branch_refuses_its_own_condition() -> None:
    # rho = 0.9, sigma = 2 and a step of five years: psi = 0.80, the quadratic branch, and
    # A = 5.0625 is not below 1 / (2a) = 4.436
    p = HestonParameters(v0=0.04, kappa=5.0, theta=0.5, sigma=2.0, rho=0.9)
    with pytest.raises(ValidationError, match=r"1 / \(2a\)"):
        heston_step(one(0.0), one(0.04), step=5.0, drift=0.0, parameters=p, scheme="qe_m",
                    z_variance=one(0.0), z_spot=one(0.0))  # fmt: skip


@pytest.mark.parametrize(
    ("change", "words"),
    [
        ({"scheme": "milstein"}, "scheme"),
        ({"step": 0.0}, "step"),
        ({"step": math.nan}, "step"),
        ({"z_spot": np.zeros(2)}, "shape"),
        ({"variance": np.array([0.04, 0.04])}, "shape"),
        ({"variance": one(-0.01), "scheme": "qe"}, "variance"),
    ],
)
def test_a_step_refuses(change: dict[str, object], words: str) -> None:
    arguments: dict[str, object] = {"log_spot": one(0.0), "variance": one(0.04), "step": 0.5,
                                    "drift": 0.0, "parameters": CASE_I, "scheme": "qe_m",
                                    "z_variance": one(0.0), "z_spot": one(0.0)}  # fmt: skip
    arguments.update(change)
    with pytest.raises(ValidationError, match=words):
        heston_step(**arguments)  # type: ignore[arg-type]


# --- Paths: moments and the martingale -------------------------------------------------------


def _normals(rng: np.random.Generator, paths: int, steps: int) -> tuple[np.ndarray, np.ndarray]:
    return rng.standard_normal((paths, steps)), rng.standard_normal((paths, steps))


@pytest.mark.parametrize("steps", [1, 4])
def test_qe_matches_the_variances_exact_moments_at_any_step(rng: np.random.Generator,
                                                            steps: int) -> None:  # fmt: skip
    # note 17.6, example 5: E[v_T] = 0.0555373968 and Var[v_T] = 0.0041732544
    p = HestonParameters(v0=0.04, kappa=1.5, theta=0.06, sigma=0.5, rho=-0.5)
    zv, zx = _normals(rng, 2**17, steps)
    out = heston_paths(spot=100.0, times=np.linspace(1 / steps, 1.0, steps), discount=lambda t: 1.0,
                       dividend_yield=0.0, parameters=p, scheme="qe", z_variance=zv,
                       z_spot=zx)  # fmt: skip
    v = out.variance[:, -1]
    n = v.size
    assert abs(v.mean() - 0.0555373968) < 4 * v.std(ddof=1) / math.sqrt(n)
    squares = (v - v.mean()) ** 2
    assert abs(v.var(ddof=1) - 0.0041732544) < 4 * squares.std(ddof=1) / math.sqrt(n)


def test_the_paths_carry_their_grid_and_their_variance(rng: np.random.Generator) -> None:
    zv, zx = _normals(rng, 8, 3)
    out = heston_paths(spot=100.0, times=np.array([0.5, 1.0, 2.0]),
                       discount=lambda t: math.exp(-0.03 * t), dividend_yield=0.01,
                       parameters=CASE_I, scheme="qe_m", z_variance=zv, z_spot=zx)  # fmt: skip
    assert out.times.tolist() == [0.0, 0.5, 1.0, 2.0]
    assert out.spot.shape == out.variance.shape == (8, 4)
    assert out.integrated.shape == (8, 3)
    assert np.all(out.spot[:, 0] == 100.0)
    assert np.all(out.variance[:, 0] == 0.04)
    assert np.all(out.variance >= 0)
    assert np.all(out.integrated >= 0)


@pytest.mark.parametrize(
    ("change", "words"),
    [
        ({"times": np.array([0.5, 0.5])}, "increasing"),
        ({"times": np.array([0.0, 1.0])}, "after the valuation"),
        ({"z_spot": np.zeros((4, 3))}, "normals"),
        ({"spot": 0.0}, "spot"),
    ],
)
def test_paths_refuse(change: dict[str, object], words: str) -> None:
    arguments: dict[str, object] = {"spot": 100.0, "times": np.array([0.5, 1.0]),
                                    "discount": lambda t: 1.0, "dividend_yield": 0.0,
                                    "parameters": CASE_I, "scheme": "qe_m",
                                    "z_variance": np.zeros((4, 2)),
                                    "z_spot": np.zeros((4, 2))}  # fmt: skip
    arguments.update(change)
    with pytest.raises(ValidationError, match=words):
        heston_paths(**arguments)  # type: ignore[arg-type]


@pytest.mark.parametrize(("scheme", "kept"), [("qe_m", True), ("euler", True), ("qe", False)])
def test_the_martingale_on_case_i(rng: np.random.Generator, scheme: str, kept: bool) -> None:
    # ten steps of a year: QE's drift error is about +0.58 on a forward of 100, QE-M's none
    zv, zx = _normals(rng, 2**17, 10)
    out = heston_paths(spot=100.0, times=np.arange(1.0, 11.0), discount=lambda t: 1.0,
                       dividend_yield=0.0, parameters=CASE_I, scheme=scheme,  # type: ignore[arg-type]
                       z_variance=zv, z_spot=zx)  # fmt: skip
    s = out.spot[:, -1]
    gap = (s.mean() - 100.0) / (s.std(ddof=1) / math.sqrt(s.size))
    assert bool(abs(gap) < 3.5) == kept


# --- Values: Andersen's table, the bias by halving, the controls ------------------------------

ANDERSEN_TABLE_2 = {  # case I, K = 100: e = C - C_hat (standard error) at steps of 1 and 1/2
    "euler": ((-6.394, 0.029), (-3.685, 0.021)),
    "qe": ((-1.022, 0.013), (-0.311, 0.013)),
    "qe_m": ((-0.233, 0.013), (-0.133, 0.013)),
}


@pytest.mark.parametrize("scheme", ["euler", "qe", "qe_m"])
def test_andersens_table_2(scheme: str) -> None:
    value = heston_monte_carlo(contract(years=10), market(), CASE_I, scheme=scheme,  # type: ignore[arg-type]
                               steps=20, paths=2**16, antithetic=True, control_variate=False,
                               seed=17)  # fmt: skip
    (coarse, coarse_error), (fine, fine_error) = ANDERSEN_TABLE_2[scheme]
    for estimate, printed, error in ((value.coarse, coarse, coarse_error),
                                     (value.plain, fine, fine_error)):  # fmt: skip
        bias = LEWIS_I - estimate.value
        assert abs(bias - printed) < 3.5 * math.hypot(estimate.standard_error, error)
    # the bias by halving: the fine run less the coarse, path by path
    assert value.bias.value == pytest.approx(value.plain.value - value.coarse.value, abs=1e-10)
    assert abs(value.bias.value - (coarse - fine)) < 3.5 * math.hypot(
        value.bias.standard_error, math.hypot(coarse_error, fine_error)
    )
    assert value.vanilla == pytest.approx(LEWIS_I, abs=1e-6)


def test_a_vanilla_covers_its_cos_value_and_the_control_helps() -> None:
    m = market(0.03, 0.01)
    c = contract(PUT, 90.0, years=5)
    plain = heston_monte_carlo(c, m, CASE_III, scheme="qe_m", steps=40, paths=2**15,
                               antithetic=True, control_variate=False, seed=3)  # fmt: skip
    controlled = heston_monte_carlo(c, m, CASE_III, scheme="qe_m", steps=40, paths=2**15,
                                    antithetic=True, control_variate=True, seed=3)  # fmt: skip
    assert plain.control is None
    assert plain.control_correlation is None
    assert plain.price == plain.plain
    assert controlled.control == "terminal"
    assert controlled.control_correlation is not None
    assert controlled.control_correlation < 0
    assert controlled.plain == plain.plain  # the same paths
    assert controlled.price.standard_error < plain.price.standard_error
    for estimate in (plain.price, controlled.price):
        assert estimate.covers(controlled.vanilla, 0.9995)
    assert (controlled.scheme, controlled.steps, controlled.paths) == ("qe_m", 40, 2**15)
    assert controlled.antithetic
    assert controlled.time == pytest.approx(5.0, abs=1e-12)


def test_at_sigma_zero_a_vanilla_is_black_76_at_the_average_variance() -> None:
    p = HestonParameters(v0=0.09, kappa=2.0, theta=0.04, sigma=0.0, rho=-0.5)
    m = market(0.03, 0.01)
    value = heston_monte_carlo(contract(), m, p, scheme="qe_m", steps=4, paths=2**14,
                               antithetic=True, control_variate=True, seed=5)  # fmt: skip
    d = math.exp(-0.03)
    volatility = math.sqrt(p.average_variance(1.0))
    black = black76_value(CALL, forward=100 * math.exp(-0.01) / d, strike=100.0, time=1.0,
                          rate=0.03, volatility=volatility).price  # fmt: skip
    assert value.vanilla == pytest.approx(black, abs=1e-10)
    assert value.price.covers(black, 0.9995)
    assert value.bias.covers(0.0, 0.9995)  # exact at any step, so no bias in the mean


# --- Barriers --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kind", "level", "rebate"),
    [
        (BarrierKind.DOWN_AND_OUT, 90.0, 0.0),
        (BarrierKind.UP_AND_OUT, 125.0, 0.0),
        (BarrierKind.DOWN_AND_IN, 90.0, 3.0),
        (BarrierKind.UP_AND_IN, 125.0, 0.0),
    ],
)
def test_at_sigma_zero_the_bridge_is_exact(kind: BarrierKind, level: float, rebate: float) -> None:
    # v0 = theta and sigma = 0: Black-Scholes at 20 %, and the bridge on one step is exact
    m = market(0.03, 0.01)
    c = contract(barrier=Barrier(kind, level, rebate))
    value = heston_monte_carlo(c, m, FLAT, scheme="qe_m", steps=2, paths=2**15,
                               antithetic=True, control_variate=True, seed=11)  # fmt: skip
    exact = barrier_value(CALL, kind, spot=100.0, strike=100.0, barrier=level, time=1.0,
                          rate=0.03, dividend_yield=0.01, volatility=0.2,
                          rebate=rebate)  # fmt: skip
    assert value.control == "vanilla"
    assert value.price.covers(exact, 0.9995)
    assert value.plain.covers(exact, 0.9995)
    assert value.bias.covers(0.0, 0.9995)  # zero in the mean, not path by path


@pytest.mark.parametrize("monitoring", ["continuous", 4])
def test_in_and_out_add_up_to_the_vanilla_path_by_path(monitoring: object) -> None:
    m = market(0.02, 0.0)
    common = {"scheme": "qe_m", "steps": 8, "paths": 2**12, "antithetic": True,
              "control_variate": False, "seed": 2}  # fmt: skip
    vanilla = heston_monte_carlo(contract(PUT), m, QUADRATIC, **common)  # type: ignore[arg-type]
    total = 0.0
    coarse = 0.0
    for kind in (BarrierKind.UP_AND_OUT, BarrierKind.UP_AND_IN):
        c = contract(PUT, barrier=Barrier(kind, 115.0, 0.0, monitoring))  # type: ignore[arg-type]
        value = heston_monte_carlo(c, m, QUADRATIC, **common)  # type: ignore[arg-type]
        total += value.plain.value
        coarse += value.coarse.value
    assert total == pytest.approx(vanilla.plain.value, abs=1e-12)
    assert coarse == pytest.approx(vanilla.coarse.value, abs=1e-12)


def test_a_knock_out_on_dates_pays_its_rebate_at_the_hit() -> None:
    # sigma = 0, v0 = theta: the same option as 17.4's Monte Carlo at 20 %, on other numbers
    m = market(0.03, 0.01)
    c = contract(barrier=Barrier(BarrierKind.DOWN_AND_OUT, 92.0, 4.0, 12))
    value = heston_monte_carlo(c, m, FLAT, scheme="qe_m", steps=24, paths=2**15,
                               antithetic=True, control_variate=False, seed=13)  # fmt: skip
    reference = exotic_monte_carlo_value(c, m, paths=2**15, generator="pseudo", antithetic=True,
                                         control_variate=False, replications=None,
                                         seed=13).price  # fmt: skip
    gap = value.price.value - reference.value
    assert abs(gap) < 3.5 * math.hypot(value.price.standard_error, reference.standard_error)
    assert value.bias.covers(0.0, 0.9995)  # the dates are nodes of both runs


@pytest.mark.parametrize("steps", [2, 16])
def test_with_a_deterministic_variance_the_bridge_is_exact_in_business_time(steps: int) -> None:
    # sigma = 0, v0 != theta, no rates: ln S is a Brownian motion with drift -1/2 run on the
    # clock I(t), the integrated variance, and a crossing does not depend on the clock. So the
    # barrier is Reiner and Rubinstein's at the average variance, and the bridge on each step,
    # with the step's whole integrated variance, is exact at any step
    p = HestonParameters(v0=0.09, kappa=2.0, theta=0.04, sigma=0.0, rho=-0.9)
    c = contract(barrier=Barrier(BarrierKind.DOWN_AND_OUT, 85.0))
    value = heston_monte_carlo(c, market(), p, scheme="qe_m", steps=steps, paths=2**15,
                               antithetic=True, control_variate=True, seed=19)  # fmt: skip
    exact = barrier_value(CALL, BarrierKind.DOWN_AND_OUT, spot=100.0, strike=100.0,
                          barrier=85.0, time=1.0, rate=0.0, dividend_yield=0.0,
                          volatility=math.sqrt(p.average_variance(1.0)), rebate=0.0)  # fmt: skip
    assert value.price.covers(exact, 0.9995)
    assert value.bias.covers(0.0, 0.9995)


# --- Refusals ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("change", "words"),
    [
        ({"scheme": "exact"}, "scheme"),
        ({"steps": 3}, "even"),
        ({"steps": 0}, "even"),
        ({"steps": True}, "even"),
        ({"paths": 1000}, "at least 1024"),
        ({"paths": 1025, "antithetic": False}, None),
        ({"paths": 1025}, "even"),
        ({"seed": -1}, "seed"),
    ],
)
def test_the_settings_are_checked(change: dict[str, object], words: str | None) -> None:
    arguments: dict[str, object] = {"scheme": "qe_m", "steps": 2, "paths": 1024,
                                    "antithetic": True, "control_variate": False,
                                    "seed": 1}  # fmt: skip
    arguments.update(change)
    if words is None:
        heston_monte_carlo(contract(), market(), CASE_III, **arguments)  # type: ignore[arg-type]
        return
    with pytest.raises(ValidationError, match=words):
        heston_monte_carlo(contract(), market(), CASE_III, **arguments)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("make", "words"),
    [
        (lambda: (contract(style=ExerciseStyle.AMERICAN), market()), "American"),
        (lambda: (contract(payoff=Asian(Average.ARITHMETIC, 12)), market()), "asian"),
        (lambda: (contract(years=0), market()), "after the valuation"),
        (lambda: (contract(), replace(market(), dividends=CashDividends(((date(2026, 6, 1),
                                                                          1.0),)))), "cash"),
        (lambda: (contract(barrier=Barrier(BarrierKind.DOWN_AND_OUT, 100.0)), market()),
         "knocked"),
        (lambda: (contract(barrier=Barrier(BarrierKind.UP_AND_IN, 99.0)), market()), "knocked"),
        (lambda: (contract(barrier=Barrier(BarrierKind.DOWN_AND_OUT, 90.0, 1.0)), market()),
         "rebate"),
        (lambda: (contract(barrier=Barrier(BarrierKind.DOWN_AND_OUT, 90.0, 0.0, 3)), market()),
         "multiple"),
    ],
)  # fmt: skip
def test_what_paths_do_not_value_is_refused(make: object, words: str) -> None:
    c, m = make()  # type: ignore[operator]
    with pytest.raises(ValidationError, match=words):
        heston_monte_carlo(c, m, CASE_III, scheme="qe_m", steps=4, paths=1024, antithetic=True,
                           control_variate=False, seed=1)  # fmt: skip
    with pytest.raises(ValidationError, match=words):  # the same, without a path (17.6c)
        check_heston_contract(c, m, 4)


def test_a_contract_paths_value_passes_the_check() -> None:
    check_heston_contract(contract(barrier=Barrier(BarrierKind.DOWN_AND_OUT, 90.0, 0.0, 2)),
                          market(), 4)  # fmt: skip
    with pytest.raises(ValidationError, match="even"):
        check_heston_contract(contract(), market(), 3)


def test_a_lewis_check_is_the_vanilla_reference() -> None:
    value = heston_monte_carlo(contract(PUT, 110.0, years=5), market(0.02, 0.0), CASE_III,
                               scheme="euler", steps=2, paths=1024, antithetic=False,
                               control_variate=False, seed=4)  # fmt: skip
    d = math.exp(-0.02 * 5)
    reference = heston_lewis(PUT, forward=100 / d, strike=110.0, time=5.0, discount=d,
                             parameters=CASE_III).price  # fmt: skip
    assert value.vanilla == pytest.approx(reference, abs=1e-7)
    assert value.price.degrees_of_freedom is None
