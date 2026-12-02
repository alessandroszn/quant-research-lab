"""Volatility surfaces: SVI, SSVI, the arbitrage checks and the fits (design note 17.5a).

The expected values are the note's hand examples: Vogt's slice and its butterfly arbitrage
(Gatheral and Jacquier 2014, Example 3.1), an SSVI slice as raw SVI, two slices that cross,
the linear interpolation between expiries, forwards by parity and the fits recovering what
they were made from. QuantLib's ``SviSmileSection`` is in ``test_against_quantlib.py``.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from qrlab.core.errors import ValidationError
from qrlab.derivatives import (
    OptionType,
    SsviParameters,
    SviSlice,
    VolSurface,
    black76_implied_volatility,
    black76_value,
    butterfly_check,
    calendar_check,
    check_surface,
    density_factor,
    fit_ssvi,
    fit_svi,
    parity_forward,
    ssvi_phi,
    ssvi_slice,
    synthetic_quotes,
)
from qrlab.derivatives.surface import _CONSTRAINTS, _bounds, _inner, _solved

CALL, PUT = OptionType.CALL, OptionType.PUT
VOGT = SviSlice(time=1.0, a=-0.0410, b=0.1331, m=0.3586, rho=0.3060, sigma=0.4153)
SSVI = SsviParameters(rho=-0.6, eta=1.0, gamma=0.4)
GRID = np.linspace(-3.0, 3.0, 6001)


def _raw(k: np.ndarray, a: float, b: float, m: float, rho: float, sigma: float) -> np.ndarray:
    """Return raw SVI's total variance, written out once more by hand."""
    return a + b * (rho * (k - m) + np.sqrt((k - m) ** 2 + sigma**2))


# --- the slice -------------------------------------------------------------------------------


def test_a_slice_is_raw_svi_with_its_derivatives_in_closed_form() -> None:
    k = np.linspace(-2.0, 2.0, 81)
    by_hand = _raw(k, -0.0410, 0.1331, 0.3586, 0.3060, 0.4153)
    np.testing.assert_allclose(VOGT.total_variance(k), by_hand, rtol=0, atol=1e-15)
    h = 1e-5
    numeric_slope = (VOGT.total_variance(k + h) - VOGT.total_variance(k - h)) / (2 * h)
    numeric_curvature = (VOGT.slope(k + h) - VOGT.slope(k - h)) / (2 * h)
    np.testing.assert_allclose(VOGT.slope(k), numeric_slope, atol=1e-10)
    np.testing.assert_allclose(VOGT.curvature(k), numeric_curvature, atol=1e-9)
    np.testing.assert_allclose(VOGT.implied_volatility(k), np.sqrt(VOGT.total_variance(k)))


def test_a_slices_wings_and_minimum() -> None:
    assert VOGT.left_wing == pytest.approx(0.1331 * (1 - 0.3060), abs=1e-15)
    assert VOGT.right_wing == pytest.approx(0.1331 * (1 + 0.3060), abs=1e-15)
    assert VOGT.minimum_variance == pytest.approx(
        -0.0410 + 0.1331 * 0.4153 * math.sqrt(1 - 0.3060**2), abs=1e-15
    )
    assert VOGT.minimum_variance == pytest.approx(0.011625, abs=5e-7)
    assert np.min(VOGT.total_variance(np.linspace(-5, 5, 100001))) >= VOGT.minimum_variance - 1e-15


def test_the_density_factor_is_gatherals_g() -> None:
    k = np.array([-1.0, 0.0, 0.5, 2.0])
    w, w1, w2 = VOGT.total_variance(k), VOGT.slope(k), VOGT.curvature(k)
    by_hand = (1 - k * w1 / (2 * w)) ** 2 - w1**2 / 4 * (1 / w + 0.25) + w2 / 2
    np.testing.assert_allclose(density_factor(k, w, w1, w2), by_hand, rtol=0, atol=1e-15)
    np.testing.assert_allclose(VOGT.density_factor(k), by_hand, rtol=0, atol=1e-15)


def test_a_flat_slice_has_a_density_factor_of_one() -> None:
    flat = SviSlice(time=2.0, a=0.08, b=0.0, m=0.0, rho=0.0, sigma=0.1)
    k = np.linspace(-1, 1, 11)
    np.testing.assert_allclose(flat.total_variance(k), 0.08 + 0.0 * k)
    np.testing.assert_allclose(flat.density_factor(k), 1.0)
    np.testing.assert_allclose(flat.implied_volatility(k), 0.2)


@pytest.mark.parametrize(
    ("changes", "word"),
    [
        ({"time": 0.0}, "time"),
        ({"time": math.nan}, "time"),
        ({"b": -0.01}, "b"),
        ({"rho": 1.0}, "rho"),
        ({"rho": -1.2}, "rho"),
        ({"sigma": 0.0}, "sigma"),
        ({"a": math.inf}, "a"),
        ({"a": -0.2}, "negative"),
    ],
)
def test_a_slice_refuses_what_is_not_svi(changes: dict[str, float], word: str) -> None:
    values = {"time": 1.0, "a": 0.01, "b": 0.1, "m": 0.0, "rho": -0.3, "sigma": 0.2} | changes
    with pytest.raises(ValidationError, match=word):
        SviSlice(**values)


def test_a_slice_refuses_non_finite_strikes() -> None:
    with pytest.raises(ValidationError, match="log-moneyness"):
        VOGT.total_variance(np.array([0.0, math.nan]))


# --- SSVI ------------------------------------------------------------------------------------


def test_ssvi_phi_is_the_modified_power_law() -> None:
    assert ssvi_phi(0.04, eta=1.0, gamma=0.4) == pytest.approx(3.5396147801, abs=1e-10)
    assert ssvi_phi(0.04, eta=1.0, gamma=0.4) == pytest.approx(
        0.04 ** (-0.4) * 1.04 ** (-0.6), rel=1e-15
    )
    np.testing.assert_allclose(ssvi_phi(np.array([0.02, 0.04]), eta=0.5, gamma=0.25),
                               0.5 / (np.array([0.02, 0.04]) ** 0.25
                                      * (1 + np.array([0.02, 0.04])) ** 0.75))  # fmt: skip


def test_an_ssvi_slice_is_raw_svi_hand_example_2() -> None:
    piece = ssvi_slice(1.0, 0.04, SSVI)
    assert piece.a == pytest.approx(0.0128, abs=1e-15)
    assert piece.b == pytest.approx(0.0707922956, abs=1e-10)
    assert piece.m == pytest.approx(0.1695099714, abs=1e-10)
    assert piece.rho == -0.6
    assert piece.sigma == pytest.approx(0.2260132951, abs=1e-10)
    assert float(piece.total_variance(0.0)) == pytest.approx(0.04, abs=1e-16)
    # Gatheral and Jacquier's eq. 4.1, written out
    k = np.linspace(-2, 2, 41)
    phi = ssvi_phi(0.04, eta=1.0, gamma=0.4)
    ssvi = 0.02 * (1 - 0.6 * phi * k + np.sqrt((phi * k - 0.6) ** 2 + 1 - 0.36))
    np.testing.assert_allclose(piece.total_variance(k), ssvi, rtol=0, atol=1e-16)


@pytest.mark.parametrize(
    ("rho", "eta", "gamma", "word"),
    [
        (1.0, 1.0, 0.4, "rho"),
        (-0.6, 0.0, 0.4, "eta"),
        (-0.6, 1.0, 0.0, "gamma"),
        (-0.6, 1.0, 0.6, "gamma"),
        (-0.6, 1.3, 0.4, "eta"),
        (0.2, math.nan, 0.4, "eta"),
    ],
)
def test_ssvi_parameters_must_meet_the_no_arbitrage_conditions(
    rho: float, eta: float, gamma: float, word: str
) -> None:
    with pytest.raises(ValidationError, match=word):
        SsviParameters(rho=rho, eta=eta, gamma=gamma)


def test_the_bound_on_eta_is_inclusive() -> None:
    SsviParameters(rho=-0.6, eta=2 / 1.6, gamma=0.5)


def test_an_ssvi_slice_refuses_a_non_positive_theta() -> None:
    with pytest.raises(ValidationError, match="theta"):
        ssvi_slice(1.0, 0.0, SSVI)


# --- the butterfly check ----------------------------------------------------------------------


def test_vogts_slice_fails_the_butterfly_check_hand_example_1() -> None:
    check = butterfly_check(VOGT, GRID)
    assert not check.passed
    assert check.minimum == pytest.approx(-0.032863573, abs=1e-9)
    assert check.at == pytest.approx(0.879262543, abs=1e-6)
    assert check.left_wing == pytest.approx(0.0923714, abs=1e-7)
    assert check.right_wing == pytest.approx(0.1738286, abs=1e-7)
    assert check.wings_passed
    # g is negative on (0.642407878, 1.256912992), as by hand
    assert float(VOGT.density_factor(0.6424)) > 0 > float(VOGT.density_factor(0.6425))
    assert float(VOGT.density_factor(1.2569)) < 0 < float(VOGT.density_factor(1.2570))


def test_an_ssvi_slice_passes_the_butterfly_check() -> None:
    check = butterfly_check(ssvi_slice(1.0, 0.04, SSVI), GRID)
    assert check.passed
    assert check.minimum == pytest.approx(0.287102140, abs=1e-9)
    assert check.at == pytest.approx(-3.0)  # g falls towards its wing's limit
    # the wings' limits, 1/4 - slope^2/16, are exact
    piece = ssvi_slice(1.0, 0.04, SSVI)
    assert check.left_limit == pytest.approx(0.25 - piece.left_wing**2 / 16, abs=1e-15)
    assert check.right_limit == pytest.approx(0.25 - piece.right_wing**2 / 16, abs=1e-15)


def test_a_wing_at_the_bound_fails_even_where_g_is_positive_on_the_grid() -> None:
    steeper = SviSlice(time=1.0, a=0.01, b=1.25, m=0.0, rho=0.7, sigma=0.5)
    check = butterfly_check(steeper, np.linspace(-0.1, 0.1, 21))
    assert not check.wings_passed
    assert not check.passed


@pytest.mark.parametrize(
    "grid",
    [np.array([0.0, 1.0]), np.array([0.0, 2.0, 1.0]), np.array([0.0, 0.0, 1.0]),
     np.array([0.0, math.nan, 1.0])],
)  # fmt: skip
def test_a_check_refuses_a_grid_that_is_not_one(grid: np.ndarray) -> None:
    with pytest.raises(ValidationError, match="grid"):
        butterfly_check(VOGT, grid)


# --- the calendar check -----------------------------------------------------------------------


def test_two_slices_that_cross_fail_the_calendar_check_hand_example_5() -> None:
    earlier = ssvi_slice(0.5, 0.02, SSVI)
    later = ssvi_slice(1.0, 0.025, SsviParameters(rho=0.3, eta=1.0, gamma=0.4))
    check = calendar_check(earlier, later, GRID)
    assert not check.passed
    assert check.minimum == pytest.approx(-0.120715582, abs=1e-9)
    assert check.at == pytest.approx(-3.0)
    assert check.crossings == pytest.approx((-0.058121706,), abs=1e-8)
    assert not check.left_wing_passed  # 0.037705 after 0.075605
    assert check.right_wing_passed


def test_ssvi_slices_pass_the_calendar_check() -> None:
    check = calendar_check(ssvi_slice(0.5, 0.02, SSVI), ssvi_slice(1.0, 0.04, SSVI), GRID)
    assert check.passed
    assert check.crossings == ()
    assert check.minimum > 0


def test_equal_wings_are_settled_by_their_intercepts() -> None:
    earlier = SviSlice(time=0.5, a=0.02, b=0.1, m=0.0, rho=0.0, sigma=0.2)
    above = SviSlice(time=1.0, a=0.03, b=0.1, m=0.0, rho=0.0, sigma=0.2)
    shifted = SviSlice(time=1.0, a=0.03, b=0.1, m=2.0, rho=0.0, sigma=0.2)
    assert calendar_check(earlier, above, GRID).passed
    # the same slopes, but moved right: far to the right it lies below the earlier slice
    narrow = np.linspace(-0.5, 0.5, 101)
    check = calendar_check(earlier, shifted, narrow)
    assert check.minimum > 0  # nothing on the grid
    assert not check.right_wing_passed
    assert not check.passed


def test_slices_that_touch_on_the_grid_cross_there_without_arbitrage() -> None:
    earlier = SviSlice(time=0.5, a=0.02, b=0.0, m=0.0, rho=0.0, sigma=0.1)
    later = SviSlice(time=1.0, a=0.01, b=0.5, m=0.0, rho=0.0, sigma=0.02)  # w(0) = 0.02
    check = calendar_check(earlier, later, np.array([-1.0, -0.5, 0.0, 0.5, 1.0]))
    assert check.crossings == (0.0,)
    assert check.minimum == 0.0
    assert check.passed


def test_a_calendar_check_refuses_slices_out_of_order() -> None:
    with pytest.raises(ValidationError, match="later"):
        calendar_check(ssvi_slice(1.0, 0.04, SSVI), ssvi_slice(0.5, 0.02, SSVI), GRID)


# --- the surface ------------------------------------------------------------------------------


def _two_slices() -> VolSurface:
    return VolSurface((ssvi_slice(0.5, 0.02, SSVI), ssvi_slice(1.0, 0.04, SSVI)))


def test_between_slices_total_variance_is_linear_in_time_hand_example_3() -> None:
    d = _two_slices().variance_derivatives(np.array([0.0, -0.2]), 0.75)
    np.testing.assert_allclose(d.total_variance, [0.03, 0.046114004136680], atol=1e-14)
    np.testing.assert_allclose(d.slope, [-0.070827080251273, -0.086589881931656], atol=1e-14)
    np.testing.assert_allclose(d.curvature, [0.151635368688719, 0.035814555188942], atol=1e-14)
    np.testing.assert_allclose(d.time_slope, [0.04, 0.052179247480318], atol=1e-14)
    np.testing.assert_allclose(d.density_factor, [1.033700193830633, 0.636502329453612],
                               atol=1e-13)  # fmt: skip
    np.testing.assert_allclose(_two_slices().implied_volatility(np.array([0.0, -0.2]), 0.75),
                               [0.2, 0.247962373857218], atol=1e-14)  # fmt: skip


def test_on_an_expiry_the_surface_is_its_slice() -> None:
    surface = _two_slices()
    k = np.linspace(-1, 1, 21)
    for piece in surface.slices:
        np.testing.assert_allclose(surface.total_variance(k, piece.time),
                                   piece.total_variance(k), rtol=0, atol=1e-16)  # fmt: skip
    # the time slope on an expiry is the next interval's, and the last one's at the last
    d = surface.variance_derivatives(k, 0.5)
    np.testing.assert_allclose(
        d.time_slope,
        (surface.slices[1].total_variance(k) - surface.slices[0].total_variance(k)) / 0.5,
    )
    np.testing.assert_allclose(surface.variance_derivatives(k, 1.0).time_slope, d.time_slope)


def test_before_the_first_expiry_the_first_slice_is_scaled() -> None:
    surface = _two_slices()
    first = surface.slices[0]
    k = np.linspace(-1, 1, 21)
    d = surface.variance_derivatives(k, 0.2)
    np.testing.assert_allclose(d.total_variance, 0.4 * first.total_variance(k), atol=1e-16)
    np.testing.assert_allclose(d.time_slope, first.total_variance(k) / 0.5, atol=1e-15)
    np.testing.assert_allclose(d.slope, 0.4 * first.slope(k), atol=1e-16)


def test_a_term_structure_only_surface_hand_example_4() -> None:
    flat = [SviSlice(time=t, a=theta, b=0.0, m=0.0, rho=0.0, sigma=0.1)
            for t, theta in ((0.5, 0.02), (1.0, 0.04))]  # fmt: skip
    d = VolSurface(tuple(flat)).variance_derivatives(np.linspace(-1, 1, 5), 0.8)
    np.testing.assert_allclose(d.time_slope / d.density_factor, 0.04, atol=1e-16)


@pytest.mark.parametrize("time", [0.0, -0.1, 1.0 + 1e-9, math.nan])
def test_a_surface_refuses_a_time_outside_its_expiries(time: float) -> None:
    with pytest.raises(ValidationError, match="time"):
        _two_slices().total_variance(np.array([0.0]), time)


def test_a_surface_names_its_last_expiry_when_asked_beyond_it() -> None:
    with pytest.raises(ValidationError, match="last expiry, 1"):
        _two_slices().implied_volatility(np.array([0.0]), 1.5)


@pytest.mark.parametrize(
    "times",
    [(), (1.0, 0.5), (0.5, 0.5)],
)
def test_a_surface_refuses_slices_that_are_not_in_order(times: tuple[float, ...]) -> None:
    with pytest.raises(ValidationError, match="slice"):
        VolSurface(tuple(ssvi_slice(t, 0.04 * t, SSVI) for t in times))


def test_the_surface_check_gathers_each_slice_and_each_pair() -> None:
    surface = VolSurface((ssvi_slice(0.5, 0.02, SSVI), ssvi_slice(1.0, 0.04, SSVI),
                          SviSlice(time=2.0, a=VOGT.a + 0.06, b=VOGT.b, m=VOGT.m,
                                   rho=VOGT.rho, sigma=VOGT.sigma)))  # fmt: skip
    check = check_surface(surface, GRID)
    assert [c.time for c in check.butterflies] == [0.5, 1.0, 2.0]
    assert [c.passed for c in check.butterflies][:2] == [True, True]
    assert [(c.earlier, c.later) for c in check.calendars] == [(0.5, 1.0), (1.0, 2.0)]
    assert check.calendars[0].passed
    assert not check.passed


def test_an_ssvi_surface_is_free_of_static_arbitrage_on_the_grid() -> None:
    surface = VolSurface(tuple(ssvi_slice(t, 0.04 * t, SSVI) for t in (0.1, 0.25, 0.5, 1, 2)))
    check = check_surface(surface, GRID)
    assert check.passed
    assert all(c.passed for c in check.butterflies)
    assert all(c.passed for c in check.calendars)


# --- Black-76's implied volatility -------------------------------------------------------------


@pytest.mark.parametrize("kind", [CALL, PUT])
@pytest.mark.parametrize("strike", [70.0, 100.0, 135.0])
def test_black76_implied_volatility_inverts_black76(kind: OptionType, strike: float) -> None:
    price = black76_value(kind, forward=102.0, strike=strike, time=0.75, rate=0.03,
                          volatility=0.237).price  # fmt: skip
    got = black76_implied_volatility(price, kind, forward=102.0, strike=strike, time=0.75,
                                     discount=math.exp(-0.03 * 0.75))  # fmt: skip
    assert got == pytest.approx(0.237, abs=1e-10)


def test_black76_implied_volatility_refuses_a_price_outside_its_bounds() -> None:
    discount = math.exp(-0.03)
    with pytest.raises(ValidationError, match="forward"):
        black76_implied_volatility(discount * 102.0, CALL, forward=102.0, strike=90.0, time=1.0,
                                   discount=discount)  # fmt: skip
    with pytest.raises(ValidationError, match="forward"):
        black76_implied_volatility(discount * 12.0 - 1e-9, CALL, forward=102.0, strike=90.0,
                                   time=1.0, discount=discount)  # fmt: skip
    with pytest.raises(ValidationError, match="discount"):
        black76_implied_volatility(5.0, PUT, forward=102.0, strike=90.0, time=1.0, discount=0.0)


# --- forwards by parity ------------------------------------------------------------------------


def test_parity_recovers_the_forward_and_the_discount_hand_example_6() -> None:
    discount, forward = math.exp(-0.03), 100 * math.exp(0.02)
    strikes = np.array([90.0, 100.0, 110.0])
    calls = np.array([black76_value(CALL, forward=forward, strike=k, time=1.0, rate=0.03,
                                    volatility=v).price
                      for k, v in zip(strikes, (0.25, 0.2, 0.18), strict=True)])  # fmt: skip
    puts = calls - discount * (forward - strikes)
    got = parity_forward(strikes, calls, puts, time=1.0, nearest=3)
    assert got.discount == pytest.approx(discount, abs=1e-12)
    assert got.forward == pytest.approx(forward, abs=1e-10)
    assert got.strikes == (90.0, 100.0, 110.0)
    np.testing.assert_allclose(got.residuals, 0.0, atol=1e-12)
    assert got.rate == pytest.approx(0.03, abs=1e-12)


def test_parity_uses_the_strikes_nearest_the_forward(rng: np.random.Generator) -> None:
    discount, forward = math.exp(-0.01), 101.0
    strikes = np.arange(50.0, 155.0, 5.0)
    puts = np.full(strikes.size, 3.0)
    calls = puts + discount * (forward - strikes)
    calls[[0, -1]] += 0.5  # stale quotes far from the money, which nearest = 5 leaves out
    got = parity_forward(strikes, calls, puts, time=1.0, nearest=5)
    assert got.strikes == (90.0, 95.0, 100.0, 105.0, 110.0)
    assert got.forward == pytest.approx(forward, abs=1e-10)
    noisy = calls + rng.normal(0, 1e-3, strikes.size)
    assert parity_forward(strikes, noisy, puts, time=1.0, nearest=21).forward == pytest.approx(
        forward, abs=0.1
    )


@pytest.mark.parametrize(
    ("strikes", "calls", "puts", "nearest", "word"),
    [
        ([100.0], [5.0], [4.0], 1, "two strikes"),
        ([90.0, 100.0], [12.0, 5.0], [2.0], 2, "length"),
        ([90.0, 100.0], [12.0, 5.0], [2.0, 4.0], 3, "nearest"),
        ([90.0, 90.0], [12.0, 5.0], [2.0, 4.0], 2, "distinct"),
        ([90.0, 100.0], [12.0, math.nan], [2.0, 4.0], 2, "finite"),
        ([90.0, 100.0], [2.0, 4.0], [12.0, 5.0], 2, "discount"),
        ([90.0, 100.0], [-89.0, -98.0], [2.0, 2.0], 2, "forward"),
    ],
)
def test_parity_refuses_what_it_cannot_fit(
    strikes: list[float], calls: list[float], puts: list[float], nearest: int, word: str
) -> None:
    with pytest.raises(ValidationError, match=word):
        parity_forward(np.array(strikes), np.array(calls), np.array(puts), time=1.0,
                       nearest=nearest)  # fmt: skip


# --- the fits ---------------------------------------------------------------------------------


def test_the_svi_fit_recovers_its_slice_hand_example_7() -> None:
    piece = ssvi_slice(1.0, 0.04, SSVI)
    k = np.linspace(-0.6, 0.4, 11)
    fit = fit_svi(k, piece.total_variance(k), time=1.0)
    np.testing.assert_allclose(fit.slice.implied_volatility(k), piece.implied_volatility(k),
                               rtol=0, atol=1e-8)  # fmt: skip
    assert fit.rmse_volatility < 1e-8
    for name in ("a", "b", "m", "rho", "sigma"):
        assert getattr(fit.slice, name) == pytest.approx(getattr(piece, name), abs=1e-5)


def test_the_svi_fit_meets_its_constraints_when_the_data_do_not(rng: np.random.Generator) -> None:
    k = np.linspace(-0.5, 0.5, 15)
    w = 0.04 + 3.0 * np.abs(k) + rng.normal(0, 1e-3, k.size)  # wings far steeper than 2
    fit = fit_svi(k, w, time=1.0)
    piece = fit.slice
    assert piece.b * (1 + abs(piece.rho)) <= 2 + 1e-12
    assert piece.minimum_variance >= -1e-15
    assert fit.rmse_variance > 0.01  # it cannot follow them


def test_the_svi_fit_of_a_flat_smile_is_flat() -> None:
    """Regression (17.5c): on a flat smile the inner solve left c at -1.6e-17, so b < 0."""
    k = [0.03534571972498755, 0.09988424086255865, 0.1688771123495101, 0.24891982002304652,
         0.3581191119880385]  # fmt: skip
    w = [0.02688888888888885, 0.026888888888888872, 0.0268888888888889, 0.02688888888888888,
         0.0268888888888889]  # fmt: skip
    fit = fit_svi(k, w, time=242 / 360)
    assert fit.slice.b >= 0.0
    assert abs(fit.slice.rho) < 1.0
    np.testing.assert_allclose(fit.slice.implied_volatility(np.array(k)), 0.2, atol=1e-12)


def test_the_inner_problem_survives_a_degenerate_sigma() -> None:
    """Regression (CI, 2026-12-02): a singular KKT system made the batched solve raise.

    At sigma = 1e12 every y is below 1e-12, so sqrt(y^2 + 1) is exactly 1: the design's
    first and third columns are equal and the Gram matrix is singular. The model is then the
    constant a + c (d y is below 1e-12), and the best constant is the quotes' mean.
    """
    k = np.linspace(-0.4, 0.4, 7)
    w = 0.04 + 0.1 * k * k  # mean 0.04 + 0.1 * 0.4978 / 7 = 0.0471111
    beta, sse = _inner(k, w, 0.0, 1e12)
    assert np.all(beta @ _CONSTRAINTS.T <= _bounds(1e12) + 1e-12)
    assert beta[0] + beta[2] == pytest.approx(0.04 + 0.1 * 0.4977777777777778 / 7, abs=1e-12)
    assert sse == pytest.approx(float(np.sum((w - w.mean()) ** 2)), rel=1e-9)


def test_a_singular_system_is_left_out_and_the_others_are_solved_as_in_a_batch() -> None:
    systems = np.array(
        [[[2.0, 1.0], [1.0, 3.0]], [[1.0, 2.0], [2.0, 4.0]], [[4.0, 0.0], [1.0, 1.0]]]
    )
    rhs = np.array([[[1.0], [2.0]], [[1.0], [1.0]], [[2.0], [3.0]]])
    kept = _solved(systems, rhs)
    assert kept.shape == (2, 2, 1)
    np.testing.assert_array_equal(kept, np.linalg.solve(systems[[0, 2]], rhs[[0, 2]]))
    np.testing.assert_allclose(kept[:, :, 0], [[0.2, 0.6], [0.5, 2.5]])  # by hand
    assert _solved(systems[[1]], rhs[[1]]).shape == (0, 2, 1)


def test_the_svi_fit_is_deterministic_and_reports_its_errors(rng: np.random.Generator) -> None:
    piece = ssvi_slice(0.5, 0.02, SSVI)
    k = np.linspace(-0.5, 0.3, 9)
    w = piece.total_variance(k) + rng.normal(0, 2e-4, k.size)
    first, second = fit_svi(k, w, time=0.5), fit_svi(k, w, time=0.5)
    assert first == second
    np.testing.assert_allclose(first.residuals, first.slice.total_variance(k) - w)
    assert first.rmse_variance == pytest.approx(math.sqrt(np.mean(np.square(first.residuals))))
    fitted = first.slice.implied_volatility(k)
    quoted = np.sqrt(w / 0.5)
    assert first.rmse_volatility == pytest.approx(math.sqrt(np.mean((fitted - quoted) ** 2)))


@pytest.mark.parametrize(
    ("k", "w", "word"),
    [
        ([0.0, 0.1, 0.2, 0.3], [0.04, 0.041, 0.043, 0.046], "five"),
        ([0.0, 0.1, 0.1, 0.1, 0.1, 0.2], [0.04] * 6, "five"),
        ([0.0, 0.1, 0.2, 0.3, 0.4], [0.04] * 4, "length"),
        ([0.0, 0.1, 0.2, 0.3, math.nan], [0.04] * 5, "finite"),
        ([0.0, 0.1, 0.2, 0.3, 0.4], [0.04, 0.04, 0.0, 0.04, 0.04], "positive"),
    ],
)
def test_the_svi_fit_refuses_what_it_cannot_fit(k: list[float], w: list[float], word: str) -> None:
    with pytest.raises(ValidationError, match=word):
        fit_svi(np.array(k), np.array(w), time=1.0)


def _ssvi_quotes(
    times: tuple[float, ...], thetas: tuple[float, ...], parameters: SsviParameters
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    ks, ws = [], []
    for t, theta in zip(times, thetas, strict=True):
        k = np.linspace(-0.4, 0.4, 9) * math.sqrt(t)
        ks.append(k)
        ws.append(ssvi_slice(t, theta, parameters).total_variance(k))
    return ks, ws


def test_the_ssvi_fit_recovers_its_parameters() -> None:
    times, thetas = (0.25, 0.5, 1.0, 2.0), (0.012, 0.022, 0.04, 0.078)
    truth = SsviParameters(rho=-0.55, eta=0.9, gamma=0.35)
    ks, ws = _ssvi_quotes(times, thetas, truth)
    fit = fit_ssvi(times, ks, ws)
    assert fit.thetas == pytest.approx(thetas, abs=1e-15)
    assert fit.parameters.rho == pytest.approx(-0.55, abs=1e-5)
    assert fit.parameters.eta == pytest.approx(0.9, abs=1e-5)
    assert fit.parameters.gamma == pytest.approx(0.35, abs=1e-5)
    assert fit.rmse_volatility < 1e-7
    assert [s.time for s in fit.slices] == list(times)
    assert check_surface(VolSurface(fit.slices), GRID).passed


def test_the_ssvi_fit_takes_theta_between_the_quotes_either_side_of_the_money() -> None:
    piece = ssvi_slice(1.0, 0.04, SSVI)
    k = np.array([-0.3, -0.15, -0.05, 0.05, 0.2])
    w = piece.total_variance(k)
    fit = fit_ssvi((1.0,), [k], [w])
    assert fit.thetas[0] == pytest.approx((w[2] + w[3]) / 2, abs=1e-16)


@pytest.mark.parametrize(
    ("times", "ks", "ws", "word"),
    [
        ((1.0,), [[0.1, 0.2, 0.3]], [[0.04, 0.05, 0.06]], "both sides"),
        ((1.0, 0.5), [[-0.1, 0.1]] * 2, [[0.04, 0.04]] * 2, "order"),
        ((0.5, 1.0), [[-0.1, 0.1]] * 2, [[0.04, 0.04], [0.03, 0.03]], "at-the-money"),
        ((0.5,), [[-0.1, 0.1]] * 2, [[0.04, 0.04]] * 2, "length"),
        ((0.5,), [[-0.1, 0.1]], [[0.04, -0.04]], "positive"),
        ((), [], [], "at least one expiry"),
    ],
)
def test_the_ssvi_fit_refuses_what_it_cannot_fit(
    times: tuple[float, ...], ks: list[list[float]], ws: list[list[float]], word: str
) -> None:
    with pytest.raises(ValidationError, match=word):
        fit_ssvi(times, [np.array(k) for k in ks], [np.array(w) for w in ws])


# --- synthetic quotes -------------------------------------------------------------------------


def _synthetic(rng: np.random.Generator, **changes: object) -> tuple:  # type: ignore[type-arg]
    settings: dict[str, object] = {
        "spot": 100.0, "rate": 0.03, "dividend_yield": 0.01, "times": (0.25, 1.0),
        "atm_volatility": (0.22, 0.20), "parameters": SSVI,
        "moneyness": (-0.3, -0.1, 0.0, 0.1, 0.3), "noise": 0.002, "spread": 0.01, "rng": rng,
    } | changes  # fmt: skip
    return synthetic_quotes(**settings)  # type: ignore[arg-type]


def test_synthetic_quotes_are_black76_on_an_ssvi_surface(rng: np.random.Generator) -> None:
    quotes = _synthetic(rng, noise=0.0)
    assert len(quotes) == 2 * 5 * 2
    for quote in quotes:
        forward = 100.0 * math.exp(0.02 * quote.time)
        theta = {0.25: 0.22**2 * 0.25, 1.0: 0.04}[quote.time]
        k = math.log(quote.strike / forward)
        truth = float(ssvi_slice(quote.time, theta, SSVI).implied_volatility(k))
        assert quote.volatility == pytest.approx(truth, abs=1e-15)
        assert quote.quoted_volatility == quote.volatility
        for price, vol in ((quote.bid, truth - 0.005), (quote.ask, truth + 0.005)):
            assert price == pytest.approx(black76_value(
                quote.option_type, forward=forward, strike=quote.strike, time=quote.time,
                rate=0.03, volatility=vol).price, abs=1e-12)  # fmt: skip


def test_synthetic_quotes_keep_parity_and_one_noise_per_strike(rng: np.random.Generator) -> None:
    quotes = _synthetic(rng)
    by_strike: dict[tuple[float, float], dict[OptionType, object]] = {}
    for quote in quotes:
        by_strike.setdefault((quote.time, quote.strike), {})[quote.option_type] = quote
    for (time, strike), pair in by_strike.items():
        call, put = pair[CALL], pair[PUT]
        assert call.quoted_volatility == put.quoted_volatility  # type: ignore[attr-defined]
        mid = (call.bid + call.ask) / 2 - (put.bid + put.ask) / 2  # type: ignore[attr-defined]
        forward = 100.0 * math.exp(0.02 * time)
        assert mid == pytest.approx(math.exp(-0.03 * time) * (forward - strike), abs=1e-12)


def test_synthetic_quotes_are_reproducible_from_their_seed() -> None:
    first = _synthetic(np.random.default_rng(7))
    assert first == _synthetic(np.random.default_rng(7))
    assert first != _synthetic(np.random.default_rng(8))


@pytest.mark.parametrize(
    ("changes", "word"),
    [
        ({"atm_volatility": (0.22,)}, "length"),
        ({"times": (1.0, 0.25), "atm_volatility": (0.2, 0.22)}, "order"),
        ({"atm_volatility": (0.22, 0.10)}, "at-the-money"),
        ({"atm_volatility": (0.22, -0.2)}, "volatility"),
        ({"noise": -0.1}, "noise"),
        ({"spread": -0.1}, "spread"),
        ({"spread": 0.5}, "bid"),
        ({"moneyness": ()}, "moneyness"),
        ({"spot": 0.0}, "spot"),
    ],
)
def test_synthetic_quotes_refuse_what_they_cannot_make(
    rng: np.random.Generator, changes: dict[str, object], word: str
) -> None:
    with pytest.raises(ValidationError, match=word):
        _synthetic(rng, **changes)
