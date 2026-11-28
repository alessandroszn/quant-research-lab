"""Heston calibrated to quotes (design note 17.6, step 17.6c).

The expected values are the note's hand examples, computed on 2026-11-27 by an independent
script (our formulas written directly, beside QuantLib):

- 6, the identity: quotes made by Heston itself at the SSVI example's 40 points are fitted
  back to the parameters that made them, from two different starts;
- 7, Heston against the SSVI example's surface with no noise: the best fit, its errors by
  expiry, its condition number and its Feller gap, the same from every start.

The model's volatility is checked against :func:`heston_smile` and, at sigma = 0, against the
average variance in closed form. QuantLib's implied volatilities at the same quotes are in
``test_against_quantlib.py``.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from qrlab.core.errors import ValidationError
from qrlab.derivatives import (
    CALIBRATION_LOWER,
    CALIBRATION_UPPER,
    MIN_CALIBRATION_QUOTES,
    HestonCalibration,
    HestonParameters,
    HestonQuotes,
    calibrate_heston,
    heston_model_volatility,
    heston_smile,
    heston_starts,
)

TIMES = (31 / 365, 90 / 365, 181 / 365, 365 / 365, 731 / 365)
ATM = (0.22, 0.21, 0.205, 0.20, 0.20)
MONEYNESS = (-0.4, -0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3)  # k / sqrt(T)
SSVI = (-0.6, 1.0, 0.4)  # rho, eta, gamma of the 17.5 example
TRUE = HestonParameters(v0=0.045, kappa=2.0, theta=0.05, sigma=0.7, rho=-0.65)
"""Example 6's parameters."""
NAMES = ("v0", "kappa", "theta", "sigma", "rho")


def _quotes(**columns: object) -> HestonQuotes:
    return HestonQuotes(**{name: np.asarray(value, dtype=float) for name, value in columns.items()})


def _ssvi_volatility(k: float, t: float, atm: float) -> float:
    rho, eta, gamma = SSVI
    theta = atm * atm * t
    phi = eta * theta**-gamma * (1 + theta) ** (gamma - 1)
    w = theta / 2 * (1 + rho * phi * k + math.sqrt((phi * k + rho) ** 2 + 1 - rho * rho))
    return math.sqrt(w / t)


def _ssvi_quotes(forward: float = 100.0, discount: float = 1.0) -> HestonQuotes:
    """Return example 7's quotes: the SSVI example's surface at its 40 points, no noise."""
    rows = [(t, m * math.sqrt(t), atm) for t, atm in zip(TIMES, ATM, strict=True)
            for m in MONEYNESS]  # fmt: skip
    n = len(rows)
    return HestonQuotes(
        time=np.array([t for t, _, _ in rows]),
        forward=np.full(n, forward),
        discount=np.full(n, discount),
        strike=np.array([forward * math.exp(k) for _, k, _ in rows]),
        volatility=np.array([_ssvi_volatility(k, t, a) for t, k, a in rows]),
    )


@pytest.fixture(scope="module")
def ssvi_fit() -> HestonCalibration:
    quotes = _ssvi_quotes()
    return calibrate_heston(quotes, heston_starts(4, float(np.mean(quotes.volatility**2))))


def _largest_gap(a: HestonParameters, b: HestonParameters) -> float:
    return max(abs(float(getattr(a, name)) - float(getattr(b, name))) for name in NAMES)


# --- the model's volatility ------------------------------------------------------------------


def test_the_models_volatility_is_its_smile() -> None:
    quotes = _ssvi_quotes(forward=104.0, discount=0.97)
    found = heston_model_volatility(quotes, TRUE)
    for t in TIMES:
        at = quotes.time == t
        smile = heston_smile(forward=104.0, strikes=quotes.strike[at], time=t, discount=0.97,
                             parameters=TRUE)  # fmt: skip
        np.testing.assert_allclose(found[at], smile, rtol=0, atol=1e-10)


def test_at_zero_volatility_of_variance_it_is_the_average_variance() -> None:
    p = HestonParameters(v0=0.04, kappa=2.0, theta=0.09, sigma=0.0, rho=-0.5)
    quotes = _quotes(time=[1.0] * 3 + [0.5] * 2, forward=[100.0] * 5,
                          discount=[0.95] * 5,
                          strike=[80.0, 100.0, 125.0, 95.0, 105.0],
                          volatility=[0.2] * 5)  # fmt: skip
    # v-bar = theta + (v0 - theta)(1 - e^{-kappa T}) / (kappa T): 0.0683833821 at one year
    one = 0.09 - 0.05 * (1 - math.exp(-2.0)) / 2.0
    half = 0.09 - 0.05 * (1 - math.exp(-1.0)) / 1.0
    assert one == pytest.approx(0.0683833821, abs=1e-10)
    expected = [math.sqrt(one)] * 3 + [math.sqrt(half)] * 2
    np.testing.assert_allclose(heston_model_volatility(quotes, p), expected, rtol=0, atol=1e-8)


def test_a_value_at_blacks_bound_has_the_volatility_zero() -> None:
    quotes = _quotes(time=[0.01, 0.01, 1.0, 1.0, 1.0], forward=[100.0] * 5,
                          discount=[1.0] * 5, strike=[100.0, 100 * math.exp(4.0), 90.0, 100.0,
                                                      110.0],
                          volatility=[0.2] * 5)  # fmt: skip
    found = heston_model_volatility(quotes, TRUE)
    assert found[1] == 0.0  # 4 log-points above the money at a few days: no value left
    assert np.all(found[[0, 2, 3, 4]] > 0.1)


# --- example 6: the identity ------------------------------------------------------------------


def test_quotes_made_by_heston_give_back_its_parameters() -> None:
    base = _ssvi_quotes()
    made = replace(base, volatility=heston_model_volatility(base, TRUE))
    starts = heston_starts(2, float(np.mean(made.volatility**2)))
    assert _largest_gap(starts[0], starts[1]) > 1.0  # two different starts
    result = calibrate_heston(made, starts)
    for fit in result.fits:
        assert _largest_gap(fit.parameters, TRUE) < 1e-9
        assert fit.rmse < 1e-12
    assert result.rmse < 1e-12
    assert result.largest_error < 1e-12


# --- example 7: Heston against the SSVI surface ----------------------------------------------


def test_the_best_fit_to_the_ssvi_surface(ssvi_fit: HestonCalibration) -> None:
    p = ssvi_fit.parameters
    assert p.v0 == pytest.approx(0.05337, abs=1e-5)
    assert p.kappa == pytest.approx(3.088, abs=1e-3)
    assert p.theta == pytest.approx(0.04889, abs=1e-5)
    assert p.sigma == pytest.approx(0.7845, abs=1e-4)
    assert p.rho == pytest.approx(-0.6482, abs=1e-4)
    assert p.feller_gap == pytest.approx(-0.31, abs=0.005)


def test_its_errors_in_points(ssvi_fit: HestonCalibration) -> None:
    errors = 100 * ssvi_fit.errors
    assert 100 * ssvi_fit.rmse == pytest.approx(0.43, abs=0.005)
    assert 100 * ssvi_fit.largest_error == pytest.approx(1.12, abs=0.005)
    by_expiry = np.sqrt(np.mean(errors.reshape(5, 8) ** 2, axis=1))
    np.testing.assert_allclose(by_expiry, [0.53, 0.37, 0.47, 0.19, 0.52], atol=0.005)
    quotes = _ssvi_quotes()
    np.testing.assert_allclose(ssvi_fit.model_volatility - quotes.volatility,
                               ssvi_fit.errors, rtol=0, atol=1e-15)  # fmt: skip


def test_every_start_reaches_the_same_fit(ssvi_fit: HestonCalibration) -> None:
    fits = ssvi_fit.fits
    assert len(fits) == 4
    best = ssvi_fit.rmse
    for fit in fits:
        assert fit.rmse == pytest.approx(best, abs=1e-10)
        assert _largest_gap(fit.parameters, ssvi_fit.parameters) < 1e-4
        assert fit.evaluations > 0
        assert fit.message
    assert ssvi_fit.rmse == min(fit.rmse for fit in fits)


def test_the_condition_number_shows_a_weak_direction(ssvi_fit: HestonCalibration) -> None:
    assert 3e5 < ssvi_fit.condition_number < 5e5  # 3.9e5


def test_the_fit_does_not_depend_on_the_forward_or_the_discount() -> None:
    """In log-moneyness the smile is the same on any carry, and so is the fit."""
    quotes = _ssvi_quotes(forward=103.0, discount=0.94)
    result = calibrate_heston(quotes, (HestonParameters(0.0534, 3.09, 0.0489, 0.785, -0.648),))
    assert 100 * result.rmse == pytest.approx(0.434136, abs=1e-5)


# --- the starts and the refusals -------------------------------------------------------------


def test_the_starts_are_a_fixed_grid_scaled_by_the_variance() -> None:
    starts = heston_starts(8, 0.04)
    assert starts[0] == HestonParameters(v0=0.04, kappa=1.0, theta=0.04, sigma=0.5, rho=-0.5)
    assert starts[2] == HestonParameters(v0=0.02, kappa=0.5, theta=0.08, sigma=0.3, rho=-0.2)
    assert heston_starts(3, 0.04) == starts[:3]
    assert len(set(starts)) == 8


def test_the_starts_stay_within_the_bounds() -> None:
    high = heston_starts(8, 0.9)
    assert max(s.v0 for s in high) == CALIBRATION_UPPER.v0
    assert max(s.theta for s in high) == CALIBRATION_UPPER.theta
    low = heston_starts(8, 1e-5)
    assert min(s.v0 for s in low) == CALIBRATION_LOWER.v0


@pytest.mark.parametrize("count", [0, 9, True, 2.0])
def test_a_number_of_starts_off_the_grid_is_refused(count: object) -> None:
    with pytest.raises(ValidationError, match="starts must be a whole number from 1 to 8"):
        heston_starts(count, 0.04)  # type: ignore[arg-type]


def test_a_start_outside_the_bounds_is_refused() -> None:
    quotes = _ssvi_quotes()
    with pytest.raises(ValidationError, match=r"a start's kappa of 25 is outside"):
        calibrate_heston(quotes, (replace(TRUE, kappa=25.0),))
    with pytest.raises(ValidationError, match="give at least one start"):
        calibrate_heston(quotes, ())


def test_fewer_than_five_quotes_are_refused() -> None:
    assert MIN_CALIBRATION_QUOTES == 5
    with pytest.raises(ValidationError, match=r"at least 5 quotes .* got 4"):
        _quotes(time=[0.5, 0.5, 1.0, 1.0], forward=[100.0] * 4, discount=[1.0] * 4,
                     strike=[90.0, 110.0, 90.0, 110.0], volatility=[0.2] * 4)  # fmt: skip


def test_one_expiry_is_refused() -> None:
    with pytest.raises(ValidationError, match="two expiries at least"):
        _quotes(time=[1.0] * 5, forward=[100.0] * 5, discount=[1.0] * 5,
                     strike=[80.0, 90.0, 100.0, 110.0, 120.0], volatility=[0.2] * 5)  # fmt: skip


@pytest.mark.parametrize(
    ("change", "words"),
    [
        ({"strike": [80.0, 90.0, 100.0, 110.0, -1.0]}, "every strike must be above zero"),
        ({"volatility": [0.2, 0.2, math.nan, 0.2, 0.2]}, "every volatility must be above zero"),
        ({"discount": [1.0] * 4}, "one time, forward, discount, strike and volatility"),
        ({"forward": [[100.0] * 5]}, "forward must be a flat list"),
    ],
)
def test_bad_quotes_are_refused(change: dict[str, object], words: str) -> None:
    base: dict[str, object] = {"time": [0.5, 0.5, 1.0, 1.0, 1.0], "forward": [100.0] * 5,
                               "discount": [1.0] * 5, "strike": [80.0, 90.0, 100.0, 110.0, 120.0],
                               "volatility": [0.2] * 5}  # fmt: skip
    with pytest.raises(ValidationError, match=words):
        _quotes(**{**base, **change})


def test_quotes_know_their_number() -> None:
    assert len(_ssvi_quotes()) == 40
