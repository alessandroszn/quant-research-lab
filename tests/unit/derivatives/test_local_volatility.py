"""Local volatility: Dupire, its grid and its Monte Carlo (design note 17.5, step 17.5b).

The expected values are the note's hand examples (3 and 4: Dupire between two SSVI slices,
flat and term-structure surfaces), the piecewise carry, the shifted surface of vega, and the
identities: on a flat surface the grid is 17.2's, and a vanilla valued under local
volatility returns its own implied volatility. QuantLib's ``LocalVolSurface`` and engines are
in ``test_against_quantlib.py``.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from qrlab.core.errors import ValidationError
from qrlab.derivatives import (
    VEGA_SHIFT,
    BarrierKind,
    Digital,
    DigitalKind,
    ExerciseStyle,
    LocalVolatility,
    OptionType,
    SsviParameters,
    SviSlice,
    VolSurface,
    bsm_implied_volatility,
    bsm_value,
    crank_nicolson,
    local_vol_grid,
    local_vol_monte_carlo,
    ssvi_slice,
    time_nodes,
)

CALL, PUT = OptionType.CALL, OptionType.PUT
SSVI = SsviParameters(rho=-0.6, eta=1.0, gamma=0.4)
TWO = VolSurface((ssvi_slice(0.5, 0.02, SSVI), ssvi_slice(1.0, 0.04, SSVI)))
"""Hand example 3: theta 0.02 at half a year, 0.04 at one."""
VOGT = SviSlice(time=1.0, a=-0.0410, b=0.1331, m=0.3586, rho=0.3060, sigma=0.4153)


def flat(sigma: float, time: float = 1.0) -> VolSurface:
    return VolSurface((SviSlice(time=time, a=sigma**2 * time, b=0.0, m=0.0, rho=0.0,
                                sigma=0.1),))  # fmt: skip


def example() -> LocalVolatility:
    """Return the example's surface: SSVI on four expiries, one rate and one yield."""
    times, vols = (0.2, 0.4, 1.0, 2.0), (0.22, 0.21, 0.2, 0.2)
    surface = VolSurface(
        tuple(ssvi_slice(t, v * v * t, SSVI) for t, v in zip(times, vols, strict=True))
    )
    return LocalVolatility.flat_carry(surface, spot=100.0, rate=0.03, dividend_yield=0.01)


# --- Dupire: the hand examples ----------------------------------------------------------------


@pytest.mark.parametrize(("k", "expected"), [(0.0, 0.196713), (-0.2, 0.286318)])
def test_dupire_between_two_slices(k: float, expected: float) -> None:
    model = LocalVolatility.flat_carry(TWO, spot=100.0, rate=0.03, dividend_yield=0.01)
    spot = model.forward(0.75) * math.exp(k)
    assert float(model.volatility(spot, 0.75)) == pytest.approx(expected, abs=5e-7)


def test_local_volatility_is_steeper_than_implied_below_the_money() -> None:
    model = LocalVolatility.flat_carry(TWO, spot=100.0, rate=0.0, dividend_yield=0.0)
    strikes = 100.0 * np.exp(np.array([-0.2, 0.0]))
    local = model.volatility(strikes, 0.75)
    implied = model.implied_volatility(strikes, 0.75)
    assert implied[0] == pytest.approx(0.247962, abs=5e-7)
    assert local[0] - local[1] > 1.5 * (implied[0] - implied[1])


@pytest.mark.parametrize(("k", "expected"), [(0.0, 0.198460), (-0.2, 0.329825)])
def test_dupire_before_the_first_expiry(k: float, expected: float) -> None:
    model = LocalVolatility.flat_carry(TWO, spot=100.0, rate=0.0, dividend_yield=0.0)
    assert float(model.volatility(100.0 * math.exp(k), 0.25)) == pytest.approx(expected, abs=5e-7)


def test_a_flat_surface_has_a_flat_local_volatility() -> None:
    model = LocalVolatility.flat_carry(flat(0.2), spot=100.0, rate=0.03, dividend_yield=0.01)
    spots = np.array([40.0, 80.0, 100.0, 125.0, 250.0])
    for t in (0.01, 0.5, 1.0):
        np.testing.assert_allclose(model.volatility(spots, t), 0.2, rtol=0, atol=1e-15)


def test_a_term_structure_alone_gives_the_forward_variance() -> None:
    slices = (SviSlice(time=0.5, a=0.01, b=0.0, m=0.0, rho=0.0, sigma=0.1),
              SviSlice(time=1.0, a=0.04, b=0.0, m=0.0, rho=0.0, sigma=0.1))  # fmt: skip
    model = LocalVolatility.flat_carry(VolSurface(slices), spot=100.0, rate=0.02,
                                       dividend_yield=0.0)  # fmt: skip
    assert float(model.volatility(90.0, 0.25)) == pytest.approx(math.sqrt(0.02), abs=1e-15)
    assert float(model.volatility(90.0, 0.75)) == pytest.approx(math.sqrt(0.06), abs=1e-15)
    assert float(model.volatility(90.0, 0.5)) == pytest.approx(math.sqrt(0.06), abs=1e-15)


def test_the_carry_is_piecewise_between_the_expiries() -> None:
    model = LocalVolatility(surface=TWO, spot=100.0, discounts=(math.exp(-0.01), math.exp(-0.03)),
                            forwards=(100 * math.exp(0.005), 100 * math.exp(0.015)))  # fmt: skip
    assert model.rates(0.0) == pytest.approx((0.02, 0.01), abs=1e-14)
    assert model.rates(0.25) == pytest.approx((0.02, 0.01), abs=1e-14)
    assert model.rates(0.5) == pytest.approx((0.04, 0.02), abs=1e-14)  # an expiry: the next
    assert model.rates(1.0) == pytest.approx((0.04, 0.02), abs=1e-14)  # the last: the last
    assert model.forward(0.75) == pytest.approx(101.005017, abs=5e-7)
    assert model.discount(0.75) == pytest.approx(0.980199, abs=5e-7)
    assert model.forward(0.0) == 100.0
    assert model.discount(0.0) == 1.0
    assert model.forward(1.0) == pytest.approx(100 * math.exp(0.015), rel=1e-15)
    assert model.discount(0.5) == pytest.approx(math.exp(-0.01), rel=1e-15)


def test_the_shifted_surface_of_vega() -> None:
    model = LocalVolatility.flat_carry(TWO, spot=100.0, rate=0.0, dividend_yield=0.0, shift=0.01)
    # at k = 0, w = 0.04 T: the shift gives (0.21)^2 T and a local volatility of 0.206382
    assert float(model.implied_volatility(100.0, 0.75)) == pytest.approx(0.21, abs=1e-15)
    assert float(model.volatility(100.0, 0.75)) == pytest.approx(0.206382, abs=5e-7)
    plain = LocalVolatility.flat_carry(flat(0.2), spot=100.0, rate=0.03, dividend_yield=0.01)
    shifted = plain.shifted(0.01)
    assert shifted.shift == 0.01
    assert plain.shift == 0.0
    np.testing.assert_allclose(shifted.volatility([70.0, 100.0, 140.0], 0.4), 0.21, atol=1e-14)


# --- Dupire: the refusals ---------------------------------------------------------------------


def test_calendar_arbitrage_is_refused_by_name() -> None:
    crossing = VolSurface(
        (
            ssvi_slice(0.5, 0.02, SSVI),
            ssvi_slice(1.0, 0.025, SsviParameters(rho=0.3, eta=1.0, gamma=0.4)),
        )
    )
    model = LocalVolatility.flat_carry(crossing, spot=100.0, rate=0.0, dividend_yield=0.0)
    assert float(model.variance(100.0 * math.exp(0.5), 0.75)) > 0  # above the crossing
    with pytest.raises(ValidationError, match=r"calendar arbitrage.*dw/dT = -") as caught:
        model.variance([100.0, 100.0 * math.exp(-1.0)], 0.75)
    assert "between the expiries 0.5 and 1" in str(caught.value)
    assert "log-moneyness -1.000000" in str(caught.value)


def test_butterfly_arbitrage_is_refused_by_name() -> None:
    model = LocalVolatility.flat_carry(VolSurface((VOGT,)), spot=100.0, rate=0.0,
                                       dividend_yield=0.0)  # fmt: skip
    with pytest.raises(ValidationError, match=r"butterfly arbitrage, the density factor g = -"):
        model.variance(100.0 * math.exp(0.8793), 1.0)
    with pytest.raises(ValidationError, match="up to the first expiry, 1"):
        model.variance(100.0 * math.exp(0.8793), 1.0)


def test_zero_variance_is_refused_not_divided() -> None:
    zero = VolSurface((SviSlice(time=1.0, a=0.0, b=0.0, m=0.0, rho=0.0, sigma=0.1),))
    model = LocalVolatility.flat_carry(zero, spot=100.0, rate=0.0, dividend_yield=0.0)
    with (np.errstate(divide="ignore", invalid="ignore"),
          pytest.raises(ValidationError, match="butterfly arbitrage")):  # fmt: skip
        model.variance(100.0, 0.5)
    with (np.errstate(divide="ignore", invalid="ignore"),
          pytest.raises(ValidationError, match="total variance above zero")):  # fmt: skip
        model.shifted(0.01).variance(100.0, 0.5)


def test_the_model_refuses_what_it_cannot_value() -> None:
    model = LocalVolatility.flat_carry(TWO, spot=100.0, rate=0.0, dividend_yield=0.0)
    with pytest.raises(ValidationError, match="time must be above zero"):
        model.variance(100.0, 0.0)
    with pytest.raises(ValidationError, match="outside the surface"):
        model.variance(100.0, 1.5)
    with pytest.raises(ValidationError, match="outside the surface"):
        model.rates(-0.1)
    with pytest.raises(ValidationError, match="every spot"):
        model.variance([100.0, 0.0], 0.5)
    with pytest.raises(ValidationError, match="every strike"):
        model.implied_volatility(math.nan, 0.5)
    with pytest.raises(ValidationError, match="takes implied volatility to zero"):
        model.shifted(-1.0).variance(100.0, 0.5)
    with pytest.raises(ValidationError, match="one value per expiry"):
        LocalVolatility(surface=TWO, spot=100.0, discounts=(1.0,), forwards=(100.0, 100.0))
    with pytest.raises(ValidationError, match="forwards must be above zero"):
        LocalVolatility(surface=TWO, spot=100.0, discounts=(1.0, 1.0), forwards=(100.0, -1.0))
    with pytest.raises(ValidationError, match="spot must be above zero"):
        LocalVolatility(surface=TWO, spot=0.0, discounts=(1.0, 1.0), forwards=(1.0, 1.0))
    with pytest.raises(ValidationError, match="shift"):
        LocalVolatility(surface=TWO, spot=1.0, discounts=(1.0, 1.0), forwards=(1.0, 1.0),
                        shift=math.inf)  # fmt: skip


# --- the time grid ----------------------------------------------------------------------------


def test_time_nodes_put_a_node_on_every_expiry() -> None:
    nodes = time_nodes(1.0, 10, (0.25, 0.5, 1.0, 2.0))
    assert nodes.size == 11
    assert {0.25, 0.5} <= set(nodes.tolist())
    np.testing.assert_allclose(nodes, [0, 1 / 12, 2 / 12, 0.25, 0.375, 0.5, 0.6, 0.7, 0.8, 0.9,
                                       1.0], atol=1e-15)  # fmt: skip
    np.testing.assert_allclose(time_nodes(1.0, 3, (0.01, 0.02)), [0, 0.01, 0.02, 1.0])
    np.testing.assert_allclose(time_nodes(0.5, 4, (1.0,)), [0, 0.125, 0.25, 0.375, 0.5])
    with pytest.raises(ValidationError, match="use at least 3"):
        time_nodes(1.0, 2, (0.3, 0.6))
    with pytest.raises(ValidationError, match="time must be above zero"):
        time_nodes(0.0, 2, ())


# --- the grid ---------------------------------------------------------------------------------


GRID_CASES = [
    {"option_type": CALL, "strike": 105.0},
    {"option_type": PUT, "strike": 95.0},
    {"option_type": CALL, "strike": 105.0, "barrier": (BarrierKind.DOWN_AND_OUT, 80.0)},
    {"option_type": PUT, "strike": 95.0, "barrier": (BarrierKind.UP_AND_OUT, 130.0)},
    {"option_type": CALL, "strike": 105.0, "barrier": (BarrierKind.UP_AND_IN, 130.0)},
    {"option_type": PUT, "strike": 95.0, "barrier": (BarrierKind.DOWN_AND_IN, 80.0)},
    {"option_type": CALL, "strike": 105.0, "digital": Digital(DigitalKind.CASH, 1.0)},
    {"option_type": PUT, "strike": 95.0, "digital": Digital(DigitalKind.ASSET)},
]


@pytest.mark.parametrize("case", GRID_CASES)
def test_on_a_flat_surface_the_grid_is_the_constant_one(case: dict[str, object]) -> None:
    model = LocalVolatility.flat_carry(flat(0.2), spot=100.0, rate=0.03, dividend_yield=0.01)
    kind, strike = case["option_type"], case["strike"]
    extra = {name: value for name, value in case.items() if name not in ("option_type", "strike")}
    ours = local_vol_grid(kind, model=model, strike=strike, time=1.0, spot_steps=200,  # type: ignore[arg-type]
                          time_steps=100, **extra)  # type: ignore[arg-type]  # fmt: skip

    def constant(sigma: float) -> float:
        return crank_nicolson(kind, ExerciseStyle.EUROPEAN, spot=100.0, strike=strike,  # type: ignore[arg-type]
                              time=1.0, rate=0.03, dividend_yield=0.01, volatility=sigma,
                              spot_steps=200, time_steps=100, width=5.0 * 0.2 / sigma,
                              **extra).price  # type: ignore[arg-type]  # fmt: skip

    theirs = crank_nicolson(kind, ExerciseStyle.EUROPEAN, spot=100.0, strike=strike,  # type: ignore[arg-type]
                            time=1.0, rate=0.03, dividend_yield=0.01, volatility=0.2,
                            spot_steps=200, time_steps=100, **extra)  # type: ignore[arg-type]  # fmt: skip
    assert ours.price == pytest.approx(theirs.price, abs=1e-12)
    assert ours.delta == pytest.approx(theirs.delta, abs=1e-12)
    assert ours.gamma == pytest.approx(theirs.gamma, abs=1e-12)
    assert ours.theta == pytest.approx(theirs.theta, abs=1e-11)
    vega = (constant(0.2 + VEGA_SHIFT) - constant(0.2 - VEGA_SHIFT)) / (2 * VEGA_SHIFT)
    assert ours.vega == pytest.approx(vega, abs=1e-7)
    assert (ours.spot_steps, ours.time_steps) == (200, 100)


def test_flat_vega_is_black_scholes_vega() -> None:
    model = LocalVolatility.flat_carry(flat(0.2), spot=100.0, rate=0.03, dividend_yield=0.01)
    ours = local_vol_grid(CALL, model=model, strike=100.0, time=1.0, spot_steps=400,
                          time_steps=200)  # fmt: skip
    exact = bsm_value(CALL, spot=100.0, strike=100.0, time=1.0, rate=0.03, dividend_yield=0.01,
                      volatility=0.2)  # fmt: skip
    assert ours.vega == pytest.approx(exact.vega, rel=1e-4)
    assert ours.price == pytest.approx(exact.price, abs=1e-3)


@pytest.mark.parametrize(("kind", "strike", "time"),
                         [(PUT, 80.0, 0.5), (CALL, 100.0, 0.5), (CALL, 120.0, 1.0),
                          (PUT, 90.0, 1.5), (CALL, 110.0, 2.0)])  # fmt: skip
def test_a_vanilla_returns_its_own_implied_volatility(kind: OptionType, strike: float,
                                                      time: float) -> None:  # fmt: skip
    model = example()
    value = local_vol_grid(kind, model=model, strike=strike, time=time, spot_steps=400,
                           time_steps=400, vega=False)  # fmt: skip
    implied = bsm_implied_volatility(value.price, kind, spot=100.0, strike=strike, time=time,
                                     rate=0.03, dividend_yield=0.01)  # fmt: skip
    assert implied == pytest.approx(float(model.implied_volatility(strike, time)), abs=3e-5)
    assert math.isnan(value.vega)


def test_the_round_trip_converges_at_second_order() -> None:
    model = example()
    target = float(model.implied_volatility(100.0, 1.0))
    errors = []
    for n in (100, 200, 400):
        price = local_vol_grid(CALL, model=model, strike=100.0, time=1.0, spot_steps=n,
                               time_steps=n, vega=False).price  # fmt: skip
        implied = bsm_implied_volatility(price, CALL, spot=100.0, strike=100.0, time=1.0,
                                         rate=0.03, dividend_yield=0.01)  # fmt: skip
        errors.append(abs(implied - target))
    assert errors[0] / errors[1] > 3.5
    assert errors[1] / errors[2] > 3.5


def test_in_out_parity_under_local_volatility() -> None:
    model = example()
    common = {"model": model, "strike": 100.0, "time": 1.0, "spot_steps": 200, "time_steps": 100}
    vanilla = local_vol_grid(CALL, **common)  # type: ignore[arg-type]
    out = local_vol_grid(CALL, barrier=(BarrierKind.DOWN_AND_OUT, 85.0), **common)  # type: ignore[arg-type]
    knocked_in = local_vol_grid(CALL, barrier=(BarrierKind.DOWN_AND_IN, 85.0), **common)  # type: ignore[arg-type]
    assert knocked_in.price == pytest.approx(vanilla.price - out.price, abs=1e-12)
    assert knocked_in.vega == pytest.approx(vanilla.vega - out.vega, abs=1e-8)
    assert 0 < out.price < vanilla.price


def test_digitals_under_local_volatility_against_the_vanilla_spread() -> None:
    model = example()
    common = {"model": model, "time": 1.0, "spot_steps": 800, "time_steps": 400, "vega": False}
    digital = local_vol_grid(CALL, strike=100.0, digital=Digital(DigitalKind.CASH, 1.0),
                             **common).price  # type: ignore[arg-type]  # fmt: skip
    h = 0.5
    up = local_vol_grid(CALL, strike=100.0 + h, **common).price  # type: ignore[arg-type]
    down = local_vol_grid(CALL, strike=100.0 - h, **common).price  # type: ignore[arg-type]
    assert digital == pytest.approx((down - up) / (2 * h), abs=2e-4)


def test_a_surface_with_arbitrage_is_refused_on_the_grid() -> None:
    model = LocalVolatility.flat_carry(VolSurface((VOGT,)), spot=100.0, rate=0.0,
                                       dividend_yield=0.0)  # fmt: skip
    with pytest.raises(ValidationError, match="butterfly arbitrage"):
        local_vol_grid(CALL, model=model, strike=100.0, time=1.0, spot_steps=200, time_steps=50)


def test_the_grid_refuses_what_it_cannot_value() -> None:
    model = example()
    common = {"model": model, "strike": 100.0, "time": 1.0, "spot_steps": 50, "time_steps": 20}
    with pytest.raises(ValidationError, match="beyond the surface's last"):
        local_vol_grid(CALL, **{**common, "time": 2.5})  # type: ignore[arg-type]
    with pytest.raises(ValidationError, match="American exercise under local volatility"):
        local_vol_grid(PUT, exercise=ExerciseStyle.AMERICAN, **common)  # type: ignore[arg-type]
    with pytest.raises(ValidationError, match="strike must be above zero"):
        local_vol_grid(CALL, **{**common, "strike": -1.0})  # type: ignore[arg-type]
    with pytest.raises(ValidationError, match="width must be above zero"):
        local_vol_grid(CALL, width=0.0, **common)  # type: ignore[arg-type]
    with pytest.raises(ValidationError, match="spot steps"):
        local_vol_grid(CALL, **{**common, "spot_steps": 3})  # type: ignore[arg-type]
    with pytest.raises(ValidationError, match="time steps"):
        local_vol_grid(CALL, **{**common, "time_steps": 1})  # type: ignore[arg-type]
    with pytest.raises(ValidationError, match="use at least 3"):
        local_vol_grid(CALL, **{**common, "time_steps": 2})  # type: ignore[arg-type]
    with pytest.raises(ValidationError, match="barrier on a digital"):
        local_vol_grid(CALL, digital=Digital(DigitalKind.CASH, 1.0),
                       barrier=(BarrierKind.UP_AND_OUT, 120.0), **common)  # type: ignore[arg-type]  # fmt: skip
    with pytest.raises(ValidationError, match="barrier level must be above zero"):
        local_vol_grid(CALL, barrier=(BarrierKind.UP_AND_OUT, -1.0), **common)  # type: ignore[arg-type]
    with pytest.raises(ValidationError, match="knocked out or in already"):
        local_vol_grid(CALL, barrier=(BarrierKind.DOWN_AND_OUT, 100.0), **common)  # type: ignore[arg-type]
    with pytest.raises(ValidationError, match="knocked out or in already"):
        local_vol_grid(CALL, barrier=(BarrierKind.UP_AND_OUT, 99.0), **common)  # type: ignore[arg-type]
    steep = LocalVolatility.flat_carry(flat(0.05), spot=100.0, rate=3.0, dividend_yield=0.0)
    with pytest.raises(ValidationError, match="not monotone"):
        local_vol_grid(CALL, model=steep, strike=100.0, time=1.0, spot_steps=4, time_steps=2)


# --- Monte Carlo ------------------------------------------------------------------------------


def test_monte_carlo_agrees_with_the_grid(rng: np.random.Generator) -> None:
    model = example()
    grid = local_vol_grid(PUT, model=model, strike=95.0, time=1.0, spot_steps=800,
                          time_steps=400, vega=False).price  # fmt: skip
    run = local_vol_monte_carlo(PUT, model=model, strike=95.0, time=1.0, paths=40_000,
                                steps=64, rng=rng)  # fmt: skip
    assert run.price.covers(grid - run.bias.value, 0.999)  # the fine run, less its own bias
    assert abs(run.price.value - grid) < 4 * run.price.standard_error + abs(run.bias.value)
    assert run.coarse.value - run.price.value == pytest.approx(-run.bias.value, abs=1e-12)
    assert (run.steps, run.paths, run.antithetic) == (64, 40_000, True)
    assert run.price.estimator == "mean"
    assert run.price.variance_ratio > 1


def test_log_euler_is_a_martingale_on_its_steps(rng: np.random.Generator) -> None:
    model = example()
    # a call struck near zero is the discounted terminal spot, less the strike
    run = local_vol_monte_carlo(CALL, model=model, strike=1e-9, time=2.0, paths=20_000, steps=8,
                                rng=rng, antithetic=False)  # fmt: skip
    exact = model.discount(2.0) * (model.forward(2.0) - 1e-9)
    assert run.price.covers(exact, 0.999)
    assert run.coarse.covers(exact, 0.999)
    assert run.price.variance_ratio == pytest.approx(1.0)


def test_monte_carlo_is_reproducible() -> None:
    model = example()
    a = local_vol_monte_carlo(CALL, model=model, strike=100.0, time=0.5, paths=1000, steps=8,
                              rng=np.random.default_rng(3))  # fmt: skip
    b = local_vol_monte_carlo(CALL, model=model, strike=100.0, time=0.5, paths=1000, steps=8,
                              rng=np.random.default_rng(3))  # fmt: skip
    assert a == b


def test_a_payoff_with_no_variance_has_no_ratio(rng: np.random.Generator) -> None:
    model = LocalVolatility.flat_carry(flat(0.2), spot=100.0, rate=0.0, dividend_yield=0.0)
    run = local_vol_monte_carlo(CALL, model=model, strike=1e6, time=0.5, paths=100, steps=2,
                                rng=rng)  # fmt: skip
    assert run.price.value == 0.0
    assert math.isnan(run.price.variance_ratio)


def test_monte_carlo_refuses_what_it_cannot_value(rng: np.random.Generator) -> None:
    model = example()
    common = {"model": model, "strike": 100.0, "time": 1.0, "paths": 100, "steps": 8, "rng": rng}
    with pytest.raises(ValidationError, match="beyond the surface's last"):
        local_vol_monte_carlo(CALL, **{**common, "time": 3.0})  # type: ignore[arg-type]
    with pytest.raises(ValidationError, match="strike must be above zero"):
        local_vol_monte_carlo(CALL, **{**common, "strike": 0.0})  # type: ignore[arg-type]
    with pytest.raises(ValidationError, match="even and at least 2"):
        local_vol_monte_carlo(CALL, **{**common, "steps": 7})  # type: ignore[arg-type]
    with pytest.raises(ValidationError, match="even and at least 2"):
        local_vol_monte_carlo(CALL, **{**common, "steps": 0})  # type: ignore[arg-type]
    with pytest.raises(ValidationError, match="paths must be at least 2"):
        local_vol_monte_carlo(CALL, **{**common, "paths": 101})  # type: ignore[arg-type]
    with pytest.raises(ValidationError, match="paths must be at least 2"):
        local_vol_monte_carlo(CALL, antithetic=False, **{**common, "paths": 1})  # type: ignore[arg-type]
