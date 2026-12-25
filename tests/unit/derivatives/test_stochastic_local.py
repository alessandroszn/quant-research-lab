"""Stochastic local volatility: Heston with a leverage function (design note 21.6).

The worked examples are the note's section H, recomputed there by a script of their own. The
cases with a known answer: a leverage of 1 is today's Heston step, no volatility of variance is
17.5's local volatility, and on the surface Heston itself makes the leverage must be 1.
"""

from __future__ import annotations

import importlib
import itertools
import math
from dataclasses import replace
from typing import ClassVar

import numpy as np
import pytest
from numpy.typing import ArrayLike, NDArray

from qrlab.core.errors import ValidationError
from qrlab.derivatives import (
    BarrierKind,
    HestonParameters,
    Leverage,
    LeverageOption,
    LocalVolatility,
    OptionType,
    RepricingError,
    SsviParameters,
    VolSurface,
    calibrate_leverage,
    conditional_mean,
    heston_step,
    leverage_times,
    leverage_values,
    local_vol_grid,
    mixed_parameters,
    repricing_errors,
    repricing_options,
    ssvi_slice,
    within_limit,
)
from qrlab.derivatives.heston import heston_exponents

Array = NDArray[np.float64]
FITTED = HestonParameters(v0=0.0533156, kappa=3.21763, theta=0.0481962, sigma=0.807082,
                          rho=-0.638609)  # fmt: skip
CALL, PUT = OptionType.CALL, OptionType.PUT


def _surface(vols: tuple[float, ...] = (0.22, 0.21, 0.205, 0.20)) -> LocalVolatility:
    """Return the example's stated SSVI surface, to one year."""
    shape = SsviParameters(rho=-0.6, eta=1.0, gamma=0.4)
    times = [d / 365 for d in (31, 90, 181, 365)]
    slices = tuple(ssvi_slice(t, v * v * t, shape) for t, v in zip(times, vols, strict=False))
    return LocalVolatility.flat_carry(VolSurface(slices), spot=100.0, rate=0.03,
                                      dividend_yield=0.01)  # fmt: skip


def _flat(volatility: float) -> LocalVolatility:
    """Return a flat surface: SSVI with almost no smile is flat to rounding."""
    shape = SsviParameters(rho=0.0, eta=1e-9, gamma=0.5)
    slices = tuple(ssvi_slice(t, volatility**2 * t, shape) for t in (0.5, 1.0))
    return LocalVolatility.flat_carry(VolSurface(slices), spot=100.0, rate=0.02,
                                      dividend_yield=0.0)  # fmt: skip


# --- the worked examples (section H) ----------------------------------------------------------


def test_example_one_the_first_steps_leverage() -> None:
    p = HestonParameters(v0=0.0225, kappa=1.0, theta=0.0225, sigma=0.3, rho=-0.5)
    found = calibrate_leverage(_flat(0.20), p, times=[0.0, 0.01, 0.02], particles=1000, seed=1)
    assert found.at([80.0, 100.0, 130.0], 0) == pytest.approx([1.333333] * 3, abs=1e-6)


def test_example_two_the_weighted_average() -> None:
    x = [-0.05, 0.0, 0.05, 0.08, 0.2]
    v = [0.06, 0.05, 0.03, 0.02, 0.01]
    mean = conditional_mean(x, v, [0.0], bandwidth=0.1, least=1)
    weights = [0.5625, 1.0, 0.5625, 0.1296, 0.0]
    assert sum(weights) == pytest.approx(2.2546)
    assert mean[0] == pytest.approx(0.103217 / 2.2546, rel=1e-6)
    assert mean[0] == pytest.approx(0.0457806, abs=5e-8)
    assert 0.20 / math.sqrt(mean[0]) == pytest.approx(0.934736, abs=5e-7)


@pytest.mark.parametrize(("variance", "zv", "zx", "price", "after"),
                         [(0.04, 0.5, -1.0, 97.345997, 0.0469309),
                          (0.0005, 1.0, 0.5, 100.022161, 0.0043192)])  # fmt: skip
def test_example_three_one_step(variance: float, zv: float, zx: float, price: float,
                                after: float) -> None:  # fmt: skip
    out = heston_step([math.log(100.0)], [variance], step=0.01, drift=0.0002, parameters=FITTED,
                      scheme="qe_m", z_variance=[zv], z_spot=[zx], leverage=[1.25])  # fmt: skip
    assert math.exp(out.log_spot[0]) == pytest.approx(price, abs=5e-7)
    assert out.variance[0] == pytest.approx(after, abs=5e-8)
    assert out.integrated[0] == pytest.approx(1.25**2 * 0.005 * (variance + out.variance[0]))


class _HestonsOwn(LocalVolatility):
    """The surface Heston makes: its local variance is E[v | S], by COS (example four)."""

    def variance(self, spot: object, time: float) -> Array:
        """Return E[v_t | S_t] from the characteristic function."""
        p = FITTED
        x = np.log(np.asarray(spot, dtype=float) / self.forward(time))
        mean_v = p.theta * time + (p.v0 - p.theta) * -math.expm1(-p.kappa * time) / p.kappa
        half = 14 * math.sqrt(mean_v) + 0.15 * p.sigma * math.sqrt(time)
        a, b = -1.4 * half, half
        u = np.arange(1, 2048 if time < 0.05 else 1024) * math.pi / (b - a)
        big_a, big_d = heston_exponents(u, time, p)
        phi = np.exp(big_a + big_d * p.v0) * np.exp(-1j * u * a)
        square = u * u + 1j * u
        d_t = (-0.5 * square + (p.rho * p.sigma * 1j * u - p.kappa) * big_d
               + 0.5 * p.sigma**2 * big_d**2)  # fmt: skip
        weighted = -2 * phi * (p.kappa * p.theta * big_d + d_t * p.v0) / square
        at = np.linspace(float(x.min()), float(x.max()), 500) if x.size > 500 else np.sort(x)
        cosines = np.cos(np.outer(at - a, u))
        mean = p.theta + (p.v0 - p.theta) * math.exp(-p.kappa * time)
        density = 0.5 + cosines @ phi.real
        moment = 0.5 * mean + cosines @ weighted.real
        good = density > 1e-6 * density.max()
        out: Array = np.interp(x, at[good], moment[good] / density[good])
        return out


def _hestons_own() -> _HestonsOwn:
    plain = _surface()
    return _HestonsOwn(plain.surface, plain.spot, plain.discounts, plain.forwards)


def test_example_four_the_average_variance_in_heston() -> None:
    found = _hestons_own().variance([80.0, 100.0, 120.0], 0.5)
    assert found == pytest.approx([0.105191, 0.038075, 0.021191], abs=5e-7)


# --- the step ---------------------------------------------------------------------------------


@pytest.mark.parametrize("scheme", ["qe_m", "qe"])
def test_a_leverage_of_one_is_todays_step(rng: np.random.Generator, scheme: str) -> None:
    n = 20_000
    x = math.log(100.0) + 0.1 * rng.standard_normal(n)
    v = 0.05 * rng.exponential(size=n)
    zv, zx = rng.standard_normal((2, n))
    for p in (FITTED, replace(FITTED, sigma=0.0)):
        plain = heston_step(x, v, step=0.01, drift=0.0, parameters=p, scheme=scheme,  # type: ignore[arg-type]
                            z_variance=zv, z_spot=zx)  # fmt: skip
        one = heston_step(x, v, step=0.01, drift=0.0, parameters=p, scheme=scheme,  # type: ignore[arg-type]
                          z_variance=zv, z_spot=zx, leverage=np.ones(n))  # fmt: skip
        np.testing.assert_allclose(one.log_spot, plain.log_spot, rtol=0, atol=4e-15)
        np.testing.assert_array_equal(one.variance, plain.variance)
        np.testing.assert_allclose(one.integrated, plain.integrated, rtol=1e-15)


@pytest.mark.parametrize("variance", [0.0, 0.0005, 0.002, 0.04, 0.3])
@pytest.mark.parametrize("leverage", [0.3, 1.25, 3.0])
def test_the_price_keeps_its_mean_for_any_leverage(variance: float, leverage: float) -> None:
    """E[S'/S] = e^drift: the independent normal by its closed form, the other by quadrature."""
    z = np.linspace(-9, 9, 20_001)
    n = z.size
    ones = np.ones(n)
    out = heston_step(0.0 * z, variance * ones, step=0.01, drift=0.0, parameters=FITTED,
                      scheme="qe_m", z_variance=z, z_spot=0.0 * z,
                      leverage=leverage * ones)  # fmt: skip
    noise = (1 - FITTED.rho**2) * out.integrated
    density = np.exp(-0.5 * z**2) / math.sqrt(2 * math.pi)
    mean = np.trapezoid(np.exp(out.log_spot + 0.5 * noise) * density, z)
    # the exponential branch has a corner where the variance leaves zero
    assert mean == pytest.approx(1.0, abs=1e-6)


def test_without_volatility_of_variance_the_step_is_local_volatilitys(
    rng: np.random.Generator,
) -> None:
    module = importlib.import_module("qrlab.derivatives.local_volatility")
    model, p = _surface(), replace(FITTED, sigma=0.0)
    x = math.log(100.0) + 0.1 * rng.standard_normal(5_000)
    z = rng.standard_normal(x.size)
    t0, t1 = 0.30, 0.31
    v0 = p.theta + (p.v0 - p.theta) * math.exp(-p.kappa * t0)
    mean = p.theta + (v0 - p.theta) * -math.expm1(-p.kappa * 0.01) / (p.kappa * 0.01)
    leverage = np.sqrt(model.variance(np.exp(x), 0.305) / mean)
    ours = heston_step(x, np.full(x.size, v0), step=0.01, drift=0.02 * 0.01, parameters=p,
                       scheme="qe_m", z_variance=z, z_spot=z, leverage=leverage)  # fmt: skip
    theirs = module._euler(model, x, t0, t1, math.sqrt(t1 - t0) * z)
    np.testing.assert_allclose(ours.log_spot, theirs, rtol=0, atol=1e-12)


@pytest.mark.parametrize(("leverage", "message"),
                         [([1.0, 1.0], "one leverage per path"), ([0.0], "above zero"),
                          ([math.nan], "above zero")])  # fmt: skip
def test_a_bad_leverage_is_refused(leverage: list[float], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        heston_step([4.6], [0.04], step=0.01, drift=0.0, parameters=FITTED, scheme="qe_m",
                    z_variance=[0.0], z_spot=[0.0], leverage=leverage)  # fmt: skip


def test_euler_takes_no_leverage() -> None:
    with pytest.raises(ValidationError, match="QE"):
        heston_step([4.6], [0.04], step=0.01, drift=0.0, parameters=FITTED, scheme="euler",
                    z_variance=[0.0], z_spot=[0.0], leverage=[1.0])  # fmt: skip


def test_the_correction_that_does_not_exist_names_its_condition() -> None:
    """From v = 10 in a step of 5 years, beta = 0.754 and A = 2.025 L - 1.0125 L^2.

    With a leverage of 0.4, A = 0.648 and the step exists; with 1 it is 1.0125: it does not.
    """
    p = HestonParameters(v0=10.0, kappa=0.5, theta=0.04, sigma=1.0, rho=0.9)
    two = {"step": 5.0, "drift": 0.0, "parameters": p, "scheme": "qe_m",
           "z_variance": [0.0, 0.0], "z_spot": [0.0, 0.0]}  # fmt: skip
    out = heston_step([0.0, 0.0], [10.0, 10.0], leverage=[0.4, 0.3], **two)  # type: ignore[arg-type]
    assert np.all(np.isfinite(out.log_spot))
    with pytest.raises(ValidationError, match=r"undefined.*A = 1\.0125 .*beta = 0\.75"):
        heston_step([0.0, 0.0], [10.0, 10.0], leverage=[0.4, 1.0], **two)  # type: ignore[arg-type]


# --- the weighted average ---------------------------------------------------------------------


def test_the_average_against_a_direct_sum(rng: np.random.Generator) -> None:
    x, v = rng.standard_normal(3_000), rng.exponential(size=3_000)
    nodes = np.array([-1.5, 0.0, 0.7])
    found = conditional_mean(x, v, nodes, bandwidth=0.4, least=10)
    for node, value in zip(nodes, found, strict=True):
        w = np.maximum(1 - ((x - node) / 0.4) ** 2, 0) ** 2
        assert value == pytest.approx(float((w * v).sum() / w.sum()), rel=1e-12)


def test_the_window_widens_where_particles_are_few() -> None:
    """Beyond the data the two nearest particles decide, and the average stays in their range."""
    mean = conditional_mean([0.0, 1.0, 1.1], [1.0, 2.0, 4.0], [5.0], bandwidth=0.1, least=2)
    assert 2.0 < mean[0] < 4.0
    assert conditional_mean([0.0, 0.0], [1.0, 3.0], [0.0], bandwidth=0.1, least=2) == 2.0


def test_the_average_of_a_constant_is_the_constant(rng: np.random.Generator) -> None:
    x = rng.standard_normal(500)
    found = conditional_mean(x, np.full(500, 0.04), [-9.0, 0.0, 2.0], bandwidth=0.3, least=50)
    np.testing.assert_allclose(found, 0.04, rtol=1e-12)


@pytest.mark.parametrize(("x", "v", "bandwidth", "least", "message"),
                         [([], [], 0.1, 1, "at least one"),
                          ([0.0], [1.0, 2.0], 0.1, 1, "one value"),
                          ([0.0], [1.0], 0.0, 1, "bandwidth"), ([0.0], [1.0], 0.1, 0, "least"),
                          ([math.nan], [1.0], 0.1, 1, "finite")])  # fmt: skip
def test_a_bad_average_is_refused(x: list[float], v: list[float], bandwidth: float, least: int,
                                  message: str) -> None:  # fmt: skip
    with pytest.raises(ValidationError, match=message):
        conditional_mean(x, v, [0.0], bandwidth=bandwidth, least=least)


# --- the time grid ----------------------------------------------------------------------------


def test_the_grid_gives_every_interval_its_steps() -> None:
    model = _surface()
    times = leverage_times(model, [1.0, 0.75], steps_per_year=200, steps_between_expiries=50)
    edges = [0.0, 31 / 365, 90 / 365, 181 / 365, 0.75, 1.0]
    counts = [int(np.sum((times > a + 1e-12) & (times < b + 1e-12)))
              for a, b in itertools.pairwise(edges)]  # fmt: skip
    assert counts == [50, 50, 50, 52, 50]  # 0.254 years need 50.8 steps, made even
    for edge in edges:
        assert np.min(np.abs(times - edge)) < 1e-12
    np.testing.assert_allclose(times[1::2], 0.5 * (times[:-2:2] + times[2::2]), atol=1e-15)


@pytest.mark.parametrize(("until", "per_year", "between", "message"),
                         [([], 200, 50, "at least one"), ([1.5], 200, 50, "beyond"),
                          ([0.0], 200, 50, "above zero"), ([1.0], 0, 50, "steps_per_year"),
                          ([1.0], 200, 1, "steps_between_expiries")])  # fmt: skip
def test_a_bad_grid_is_refused(until: list[float], per_year: int, between: int,
                               message: str) -> None:  # fmt: skip
    with pytest.raises(ValidationError, match=message):
        leverage_times(_surface(), until, steps_per_year=per_year,
                       steps_between_expiries=between)  # fmt: skip


# --- the leverage -----------------------------------------------------------------------------


def test_mixing_scales_the_volatility_of_variance() -> None:
    assert mixed_parameters(FITTED, 1.0) == FITTED
    assert mixed_parameters(FITTED, 0.5) == replace(FITTED, sigma=0.807082 / 2)
    assert mixed_parameters(FITTED, 0.0).sigma == 0.0
    for bad in (-0.1, 1.1, math.nan):
        with pytest.raises(ValidationError, match="between 0 and 1"):
            mixed_parameters(FITTED, bad)


def _both(model: LocalVolatility, p: HestonParameters, times: Array, *, particles: int,
          seed: int) -> tuple[Leverage, Leverage]:  # fmt: skip
    return (calibrate_leverage(model, p, times=times, particles=particles, seed=seed),
            calibrate_leverage(model, p, times=times, particles=particles, seed=seed,
                               halved=True))  # fmt: skip


def test_on_hestons_own_surface_the_leverage_is_one() -> None:
    model = _hestons_own()
    times = leverage_times(model, [0.5], steps_per_year=100, steps_between_expiries=20)
    found = calibrate_leverage(model, FITTED, times=times, particles=60_000, seed=5)
    for when in (0.1, 0.25, 0.5):
        spots = model.forward(when) * np.exp(0.2 * math.sqrt(when) * np.array([-1.0, 0.0, 1.0]))
        assert found.at_time(spots, when) == pytest.approx([1.0] * 3, abs=0.04), when


def test_the_leverage_is_flat_in_variance_beyond_its_nodes() -> None:
    model = _surface()
    times = leverage_times(model, [0.25], steps_per_year=40, steps_between_expiries=4)
    found = calibrate_leverage(model, FITTED, times=times, particles=5_000, seed=2)
    step = len(times) - 2
    low, high = found.range_at(float(times[-1]))
    far = found.conditional_variance([0.5 * low, low, high, 2 * high], step)
    assert far[0] == far[1]
    assert far[2] == far[3]
    middle = 0.5 * (times[-1] + times[-2])
    expected = np.sqrt(model.variance([90.0], middle) / found.conditional_variance([90.0], step))
    assert found.at([90.0], step) == pytest.approx(expected, rel=1e-15)
    assert found.at_time([90.0], float(times[-1])) == found.at([90.0], step)


@pytest.mark.parametrize("halved", [False, True])
def test_the_particles_move_as_the_surface_says(halved: bool) -> None:
    """Heston runs at 30 % and the surface at 20 %: only the leverage brings the prices back.

    On a flat surface the price is lognormal at its 20 %, whatever the variance does. The nodes
    end at the 0.1 % and 99.9 % quantiles, so at half a year they span 2 * 3.0902 * 0.2 *
    sqrt(0.5) = 0.8741 in log price; without the leverage it would be 1.311. The run with half
    the steps adds its normals in pairs, and a wrong scale would show here too.
    """
    p = HestonParameters(v0=0.09, kappa=2.0, theta=0.09, sigma=0.4, rho=-0.5)
    found = calibrate_leverage(_flat(0.20), p, times=np.linspace(0.0, 0.6, 61), particles=20_000,
                               seed=5, halved=halved)  # fmt: skip
    nodes = found.log_spots[found.times.tolist().index(0.5)]
    assert nodes[-1] - nodes[0] == pytest.approx(0.8741, rel=0.08)


class _Recording(LocalVolatility):
    """A surface that keeps the times at which its local variance is asked."""

    asked: ClassVar[list[float]] = []

    def variance(self, spot: ArrayLike, time: float) -> Array:
        """Return the local variance, and note the time."""
        self.asked.append(time)
        return super().variance(spot, time)


def test_the_local_volatility_is_taken_at_the_middle_of_the_step() -> None:
    """While the leverage is found and when it is used."""
    flat = _flat(0.20)
    model = _Recording(flat.surface, flat.spot, flat.discounts, flat.forwards)
    _Recording.asked.clear()
    found = calibrate_leverage(model, FITTED, times=[0.0, 0.1, 0.3, 0.4], particles=1000, seed=1)
    assert _Recording.asked == pytest.approx([0.05, 0.2])  # the last step is not walked
    _Recording.asked.clear()
    found.at([100.0], 2)
    assert _Recording.asked == pytest.approx([0.35])


def test_the_same_seed_gives_the_same_leverage() -> None:
    model = _surface()
    times = leverage_times(model, [0.1], steps_per_year=20, steps_between_expiries=4)
    one = calibrate_leverage(model, FITTED, times=times, particles=2_000, seed=8)
    two = calibrate_leverage(model, FITTED, times=times, particles=2_000, seed=8)
    other = calibrate_leverage(model, FITTED, times=times, particles=2_000, seed=9)
    np.testing.assert_array_equal(one.variances[-1], two.variances[-1])
    assert not np.array_equal(one.variances[-1], other.variances[-1])


@pytest.mark.parametrize(("times", "particles", "halved", "message"),
                         [([0.0, 0.1], 999, False, "at least 1000"),
                          ([0.0, 0.1], 1001, False, "even"),
                          ([0.1, 0.2], 1000, False, "start at 0"),
                          ([0.0, 0.2, 0.1], 1000, False, "increasing"),
                          ([0.0, 1.2], 1000, False, "beyond"),
                          ([0.0, 0.1], 1000, True, "pairs"),
                          ([0.0, 0.05, 0.2], 1000, True, "pairs")])  # fmt: skip
def test_a_bad_calibration_is_refused(times: list[float], particles: int, halved: bool,
                                      message: str) -> None:  # fmt: skip
    with pytest.raises(ValidationError, match=message):
        calibrate_leverage(_surface(), FITTED, times=times, particles=particles, seed=1,
                           halved=halved)  # fmt: skip


def test_a_surface_with_calendar_arbitrage_is_refused() -> None:
    with pytest.raises(ValidationError, match="calendar arbitrage"):
        calibrate_leverage(_surface((0.40, 0.15, 0.205, 0.20)), FITTED,
                           times=np.linspace(0.0, 0.24, 25), particles=1_000, seed=1)  # fmt: skip


# --- the values -------------------------------------------------------------------------------

BARRIERS = (LeverageOption(CALL, 100.0, 1.0),
            LeverageOption(CALL, 100.0, 1.0, (BarrierKind.UP_AND_OUT, 120.0)),
            LeverageOption(CALL, 100.0, 1.0, (BarrierKind.UP_AND_IN, 120.0)),
            LeverageOption(CALL, 100.0, 1.0, (BarrierKind.DOWN_AND_OUT, 85.0)))  # fmt: skip


def test_without_volatility_of_variance_the_barriers_are_the_grids() -> None:
    model = _surface()
    times = leverage_times(model, [1.0], steps_per_year=100, steps_between_expiries=20)
    fine, coarse = _both(model, mixed_parameters(FITTED, 0.0), times, particles=1_000, seed=3)
    values = leverage_values(BARRIERS, fine=fine, coarse=coarse, paths=40_000, seed=4)
    for option, value in zip(BARRIERS, values, strict=True):
        grid = local_vol_grid(CALL, model=model, strike=100.0, time=1.0, spot_steps=400,
                              time_steps=200, barrier=option.barrier, vega=False).price  # fmt: skip
        allowed = 4 * value.price.standard_error + 0.03  # the noise, and the step's bias
        assert abs(value.price.value - grid) < allowed, option


def test_in_and_out_make_the_vanilla_path_by_path() -> None:
    model = _surface()
    times = leverage_times(model, [1.0], steps_per_year=20, steps_between_expiries=4)
    fine, coarse = _both(model, FITTED, times, particles=2_000, seed=3)
    vanilla, out, into, _ = leverage_values(BARRIERS, fine=fine, coarse=coarse, paths=2_000, seed=4)
    assert out.price.value + into.price.value == pytest.approx(vanilla.price.value, abs=1e-10)
    assert out.bias.value + into.bias.value == pytest.approx(vanilla.bias.value, abs=1e-10)


@pytest.fixture(scope="module")
def fitted() -> tuple[LocalVolatility, Leverage, Leverage]:
    model = _surface()
    times = leverage_times(model, [1.0], steps_per_year=100, steps_between_expiries=30)
    return model, *_both(model, FITTED, times, particles=20_000, seed=11)


def test_the_surface_is_repriced(fitted: tuple[LocalVolatility, Leverage, Leverage]) -> None:
    model, fine, coarse = fitted
    options = repricing_options(model, 1.0)
    assert [(round(o.time * 365), o.option_type) for o in options[:5]] == (
        [(31, PUT), (31, PUT), (31, CALL), (31, CALL), (31, CALL)])  # fmt: skip
    assert len(options) == 20
    values = leverage_values(options, fine=fine, coarse=coarse, paths=60_000, seed=12)
    errors = repricing_errors(model, options, values)
    assert [e.deviations for e in errors[:5]] == [-2.0, -1.0, 0.0, 1.0, 2.0]
    # so few steps and particles leave 0.25 to 0.45 points, over the five seeds tried
    assert max(abs(e.error) for e in errors) < 0.006
    assert within_limit(errors, 0.008)
    assert not within_limit(errors, 0.0001)


def test_an_extreme_volatility_of_variance_is_caught() -> None:
    """The prototype's extreme row: no error is raised, and the prices are points off."""
    model = _surface()
    p = HestonParameters(v0=0.04, kappa=0.5, theta=0.04, sigma=1.5, rho=-0.9)
    times = leverage_times(model, [1.0], steps_per_year=100, steps_between_expiries=30)
    fine, coarse = _both(model, p, times, particles=20_000, seed=11)
    options = repricing_options(model, 1.0)
    values = leverage_values(options, fine=fine, coarse=coarse, paths=20_000, seed=12)
    errors = repricing_errors(model, options, values)
    assert max(abs(e.error) for e in errors) > 0.02
    assert not within_limit(errors, 0.005)


def test_the_limit_counts_two_standard_errors() -> None:
    """0.3 points and 0.09 of noise pass a limit of 0.5; with 0.11 of noise they do not."""
    error = RepricingError(1.0, 100.0, 0.0, 0.2, 0.197, -0.003, 0.0009)
    assert within_limit([error], 0.005)
    assert not within_limit([error, replace(error, standard_error=0.0011)], 0.005)


def test_an_error_is_the_implied_volatility_less_the_surfaces(
    fitted: tuple[LocalVolatility, Leverage, Leverage],
) -> None:
    module = importlib.import_module("qrlab.derivatives")
    model, fine, coarse = fitted
    options = repricing_options(model, 0.75)
    dates = sorted({o.time for o in options})
    assert dates == pytest.approx([31 / 365, 90 / 365, 181 / 365, 0.75], abs=1e-12)
    chosen = [o for o in options if o.time < 0.5]
    values = leverage_values(chosen, fine=fine, coarse=coarse, paths=4_000, seed=1)
    one = repricing_errors(model, chosen, values)[6]
    option, value = chosen[6], values[6]
    implied = module.black76_implied_volatility(
        value.price.value, option.option_type, forward=model.forward(option.time),
        strike=option.strike, time=option.time, discount=model.discount(option.time))  # fmt: skip
    surface = float(model.implied_volatility(option.strike, option.time))
    assert one.error == pytest.approx(implied - surface, abs=1e-14)
    assert one.surface_volatility == surface
    bumped = [module.black76_value(option.option_type, forward=model.forward(option.time),
                                   strike=option.strike, time=option.time, rate=0.03,
                                   volatility=surface + h).price
              for h in (-1e-5, 1e-5)]  # fmt: skip
    vega = (bumped[1] - bumped[0]) / 2e-5
    assert one.standard_error == pytest.approx(value.price.standard_error / vega, rel=1e-4)


def test_a_price_without_an_implied_volatility_fails_the_limit(
    fitted: tuple[LocalVolatility, Leverage, Leverage],
) -> None:
    model, fine, coarse = fitted
    options = repricing_options(model, 31 / 365)
    values = leverage_values(options, fine=fine, coarse=coarse, paths=2_000, seed=1)
    broken = [replace(v, price=replace(v.price, value=-1.0)) for v in values]
    errors = repricing_errors(model, options, broken)
    assert all(math.isnan(e.error) for e in errors)
    assert not within_limit(errors, 10.0)
    with pytest.raises(ValidationError, match="at least one"):
        within_limit([], 0.005)


@pytest.mark.parametrize(("kwargs", "message"),
                         [({"strike": 0.0}, "strike"), ({"time": 0.0}, "time"),
                          ({"barrier": (BarrierKind.UP_AND_OUT, -1.0)}, "barrier")])  # fmt: skip
def test_a_bad_option_is_refused(kwargs: dict[str, object], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        LeverageOption(**{"option_type": CALL, "strike": 100.0, "time": 1.0, **kwargs})  # type: ignore[arg-type]


def test_bad_values_are_refused(fitted: tuple[LocalVolatility, Leverage, Leverage]) -> None:
    _, fine, coarse = fitted
    plain = BARRIERS[0]
    knocked = replace(plain, barrier=(BarrierKind.UP_AND_OUT, 95.0))
    for options, second, paths, message in (
        ([], coarse, 1_024, "at least one"), ([plain], fine, 1_024, "half the steps"),
        ([plain], coarse, 1_023, "even"), ([replace(plain, time=0.77)], coarse, 1_024, "a time of"),
        ([knocked], coarse, 1_024, "at or beyond the barrier")):  # fmt: skip
        with pytest.raises(ValidationError, match=message):
            leverage_values(options, fine=fine, coarse=second, paths=paths, seed=1)


def test_the_blocks_keep_every_pair(fitted: tuple[LocalVolatility, Leverage, Leverage]) -> None:
    """Over more than one block a path and its antithetic pair stay half the paths apart."""
    module = importlib.import_module("qrlab.derivatives.stochastic_local")
    _, fine, _ = fitted
    paths = module._BLOCK + 2_000
    ((_, spot),) = module._walk(fine, [LeverageOption(CALL, 100.0, float(fine.times[1]))], paths, 5)
    x = np.log(spot)
    assert np.corrcoef(x[: paths // 2], x[paths // 2 :])[0, 1] < -0.99  # one step: Z and -Z


def test_a_known_variance_needs_no_particles_anywhere() -> None:
    model = _surface()
    found = calibrate_leverage(model, mixed_parameters(FITTED, 0.0), times=[0.0, 0.1, 0.2],
                               particles=1_000, seed=1)  # fmt: skip
    assert found.range_at(0.2) == (0.0, math.inf)
    for bad in (0.0, 0.3):
        with pytest.raises(ValidationError, match="known up to"):
            found.at_time([100.0], bad)
