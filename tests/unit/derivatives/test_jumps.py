"""Jumps on Heston, the model of Bates, by its characteristic function (design note 21.3).

The expected values are the note's:

- section G's hand examples: the sizes, Merton's series, the martingale, no jumps;
- the published prices of section D: Briani, Caramellino, Terenzi and Zanette
  (arXiv:1603.07225v4), Tables 1 and 6, column CF; Broadie and Kaya (Winter Simulation
  Conference 2004), Table 2, model SVJ, with its delta and gamma.

QuantLib's Bates engine is in ``test_against_quantlib.py``, the paths in
``test_jumps_on_paths.py``.
"""

from __future__ import annotations

import math
from datetime import date

import numpy as np
import pytest
from scipy.stats import norm

from qrlab.core.errors import ValidationError
from qrlab.derivatives import (
    COS_WIDTH,
    CosValues,
    DayCount,
    DividendYield,
    ExerciseStyle,
    FlatRate,
    HestonParameters,
    Market,
    OptionContract,
    OptionType,
    PriceJumps,
    heston,
    heston_characteristic_function,
    heston_cos,
    heston_cumulants,
    heston_lewis,
    heston_sensitivities,
    heston_smile,
)

CALL, PUT = OptionType.CALL, OptionType.PUT
BK = HestonParameters(v0=0.094**2, kappa=3.99, theta=0.014, sigma=0.27, rho=-0.79)
BK_JUMPS = PriceJumps(intensity=0.11, average=-0.12, volatility=0.15)
"""Broadie and Kaya's SVJ parameters, Duffie, Pan and Singleton's for the S&P 500."""


def _merton(kind: OptionType, strike: float, time: float, variance: float,
            jumps: PriceJumps) -> float:  # fmt: skip
    """Merton's (1976) series on a forward of 100, undiscounted; ``variance`` is the total."""
    sign = 1.0 if kind is CALL else -1.0
    total, weight = 0.0, math.exp(-jumps.intensity * time)
    for n in range(80):
        forward = 100.0 * math.exp(-jumps.intensity * jumps.average * time) \
            * (1.0 + jumps.average) ** n  # fmt: skip
        sd = math.sqrt(variance + n * jumps.volatility**2)
        d1 = math.log(forward / strike) / sd + sd / 2
        total += weight * sign * float(forward * norm.cdf(sign * d1)
                                       - strike * norm.cdf(sign * (d1 - sd)))  # fmt: skip
        weight *= jumps.intensity * time / (n + 1)
    return total


# --- the note's hand examples --------------------------------------------------------------------


def test_the_sizes_of_the_note() -> None:
    assert BK_JUMPS.log_mean == pytest.approx(math.log(0.88) - 0.01125, abs=1e-15)
    assert BK_JUMPS.log_mean == pytest.approx(-0.139083, abs=1e-6)
    assert BK_JUMPS.yearly_variance == pytest.approx(0.004603, abs=1e-6)
    assert BK_JUMPS.no_jump(1.0) == pytest.approx(0.8958, abs=1e-4)


def test_mertons_series_is_the_limit_of_a_constant_variance() -> None:
    average = math.exp(-0.1 + 0.15**2 / 2) - 1
    jumps = PriceJumps(intensity=1.0, average=average, volatility=0.15)
    constant = HestonParameters(v0=0.04, kappa=2.0, theta=0.04, sigma=0.0, rho=0.0)
    assert _merton(CALL, 100.0, 0.5, 0.02, jumps) == pytest.approx(7.1604, abs=5e-5)
    strikes = [80.0, 100.0, 120.0]
    for kind in (CALL, PUT):
        found = heston_cos(kind, forward=100.0, strikes=strikes, time=0.5, discount=1.0,
                           parameters=constant, jumps=jumps)  # fmt: skip
        expected = [_merton(kind, k, 0.5, 0.02, jumps) for k in strikes]
        np.testing.assert_allclose(found.price, expected, rtol=0, atol=1e-12)
        assert found.terms > 0  # the series, not Black's closed form


def test_the_forward_is_a_martingale_and_the_factor_is_one_at_zero() -> None:
    for jumps in (BK_JUMPS, PriceJumps(20.0, 0.3, 0.4), PriceJumps(3.0, -0.5, 0.0)):
        assert jumps.factor(np.array([0.0, -1j]), 2.0) == pytest.approx(1.0, abs=1e-13)
        phi = heston_characteristic_function(np.array([0.0, -1j]), 2.0, BK, jumps)
        assert phi == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("nothing", [PriceJumps(0.0, -0.12, 0.15), PriceJumps(3.0, 0.0, 0.0)])
def test_jumps_that_move_nothing_give_hestons_value(nothing: PriceJumps) -> None:
    inputs = {"forward": 100.0, "strikes": [90.0, 110.0], "time": 1.0, "discount": 0.97}
    plain = heston_cos(PUT, parameters=BK, **inputs)  # type: ignore[arg-type]
    same = heston_cos(PUT, parameters=BK, jumps=nothing, **inputs)  # type: ignore[arg-type]
    np.testing.assert_array_equal(same.price, plain.price)


# --- published prices ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("time", "sigma", "rho", "printed"),
    [
        (0.5, 0.4, -0.5, [1.1293, 3.3284, 7.5210, 13.6923, 21.3174]),
        (0.5, 0.4, 0.5, [1.4760, 3.6862, 7.6223, 13.4791, 20.9616]),
        (5.0, 0.7, -0.5, [8.9262, 12.6257, 16.8855, 21.6364, 26.8121]),
    ],
)
def test_briani_and_others_calls(
    time: float, sigma: float, rho: float, printed: list[float]
) -> None:
    parameters = HestonParameters(v0=0.04, kappa=2.0, theta=0.04, sigma=sigma, rho=rho)
    jumps = PriceJumps(intensity=5.0, average=0.0, volatility=0.1)
    discount = math.exp(-0.03 * time)
    for spot, expected in zip((80.0, 90.0, 100.0, 110.0, 120.0), printed, strict=True):
        found = heston_cos(CALL, forward=spot * math.exp(-0.02 * time), strikes=[100.0],
                           time=time, discount=discount, parameters=parameters,
                           jumps=jumps)  # fmt: skip
        assert found.price[0] == pytest.approx(expected, abs=5.1e-5)


def _market(days: int = 365, rate: float = 0.0319, q: float = 0.0) -> tuple[Market, date]:
    today = date(2026, 1, 2)
    market = Market(spot=100.0, valuation_date=today, volatility=0.2, rates=FlatRate(rate),
                    dividends=DividendYield(q), day_count=DayCount.ACT_365F)  # fmt: skip
    return market, date.fromordinal(today.toordinal() + days)


def _option(kind: OptionType, strike: float, expiry: date) -> OptionContract:
    return OptionContract(option_type=kind, style=ExerciseStyle.EUROPEAN, strike=strike,
                          expiry=expiry, underlying="Index", currency="USD")  # fmt: skip


def test_broadie_and_kayas_call() -> None:
    market, expiry = _market()
    contract = _option(CALL, 100.0, expiry)
    value = heston(contract, market, BK, BK_JUMPS)
    assert value.price == pytest.approx(6.7578, abs=5e-5)
    assert value.delta == pytest.approx(0.6976, abs=5e-5)
    assert value.gamma == pytest.approx(0.0264, abs=5e-5)
    assert value.difference == pytest.approx(0.0, abs=1e-9)


# --- the range -----------------------------------------------------------------------------------


def test_rare_wide_jumps_need_the_wider_range(monkeypatch: pytest.MonkeyPatch) -> None:
    """Eight days to expiry: without the margin the tail of a jump falls outside the range."""
    parameters = HestonParameters(v0=0.0086, kappa=2.75, theta=0.13, sigma=0.96, rho=-0.12)
    jumps = PriceJumps(intensity=0.03, average=0.16, volatility=0.385)
    time = 8 / 365
    exact = heston_lewis(PUT, forward=100.0, strike=115.0, time=time, discount=1.0,
                         parameters=parameters, jumps=jumps).price  # fmt: skip

    def cos() -> CosValues:
        return heston_cos(PUT, forward=100.0, strikes=[115.0], time=time, discount=1.0,
                          parameters=parameters, jumps=jumps)  # fmt: skip

    wide = cos()
    c = heston_cumulants(time, parameters, jumps)
    bare = COS_WIDTH * math.sqrt(c.c2 + math.sqrt(c.c4))
    assert wide.half_width == pytest.approx(bare + abs(jumps.log_mean) + 6 * 0.385, rel=1e-12)
    assert abs(wide.price[0] - exact) < 1e-9
    monkeypatch.setattr(PriceJumps, "margin", 0.0)
    narrow = cos()
    gap = abs(narrow.price[0] - exact)
    assert gap > 1e-6
    assert narrow.range_error[0] == pytest.approx(gap, rel=0.05)  # reported, never hidden


def test_the_cumulants_add() -> None:
    plain, both = heston_cumulants(0.7, BK), heston_cumulants(0.7, BK, BK_JUMPS)
    m, v, n = BK_JUMPS.log_mean, 0.15**2, 0.11 * 0.7
    assert both.c1 - plain.c1 == pytest.approx(n * (m + 0.12), abs=1e-15)
    assert both.c2 - plain.c2 == pytest.approx(n * (m * m + v), abs=1e-15)
    assert both.c4 - plain.c4 == pytest.approx(n * (m**4 + 6 * m * m * v + 3 * v * v), abs=1e-15)


# --- values, sensitivities and the smile ---------------------------------------------------------


def test_put_call_parity_and_many_strikes() -> None:
    strikes = np.array([70.0, 95.0, 100.0, 130.0])
    inputs = {"forward": 101.0, "strikes": strikes, "time": 0.25, "discount": 0.99,
              "parameters": BK, "jumps": BK_JUMPS}  # fmt: skip
    call = heston_cos(CALL, **inputs)  # type: ignore[arg-type]
    put = heston_cos(PUT, **inputs)  # type: ignore[arg-type]
    np.testing.assert_allclose(call.price - put.price, 0.99 * (101.0 - strikes), atol=1e-11)


def test_the_sensitivities_are_the_values_differences() -> None:
    market, expiry = _market(days=91)
    contract = _option(PUT, 95.0, expiry)
    found = heston_sensitivities(contract, market, BK, BK_JUMPS)
    assert list(found)[-3:] == ["jump_intensity", "jump_average", "jump_volatility"]
    h = 1e-4

    def price(intensity: float = 0.11, average: float = -0.12, volatility: float = 0.15) -> float:
        return heston(contract, market, BK, PriceJumps(intensity, average, volatility)).lewis

    assert found["jump_intensity"] == pytest.approx(
        (price(intensity=0.11 + h) - price(intensity=0.11 - h)) / (2 * h), rel=1e-6
    )
    assert found["jump_average"] == pytest.approx(
        (price(average=-0.12 + h) - price(average=-0.12 - h)) / (2 * h), rel=1e-6
    )
    assert found["jump_volatility"] == pytest.approx(
        (price(volatility=0.15 + h) - price(volatility=0.15 - h)) / (2 * h), rel=1e-6
    )


def test_the_sensitivities_at_a_bound_are_one_sided_and_an_average_above_one_is_free() -> None:
    market, expiry = _market(days=91)
    contract = _option(PUT, 95.0, expiry)
    at_zero = heston_sensitivities(contract, market, BK, PriceJumps(0.0, -0.12, 0.15))
    assert at_zero["jump_intensity"] > 0  # a jump makes the put dearer
    assert at_zero["jump_average"] == pytest.approx(0.0, abs=1e-9)
    large = heston_sensitivities(contract, market, BK, PriceJumps(0.1, 1.0, 0.0))
    up, down = (heston(contract, market, BK, PriceJumps(0.1, 1.0 + e, 0.0)).lewis
                for e in (1e-4, -1e-4))  # fmt: skip
    assert large["jump_average"] == pytest.approx((up - down) / 2e-4, rel=1e-5)


def test_without_jumps_the_sensitivities_have_no_new_entry() -> None:
    market, expiry = _market()
    contract = _option(PUT, 95.0, expiry)
    assert set(heston_sensitivities(contract, market, BK)) == {"v0", "kappa", "theta", "sigma",
                                                               "rho", "rate"}  # fmt: skip


def test_a_fall_steepens_the_short_smile_of_the_note() -> None:
    strikes = 100 * np.exp([-0.10, 0.0])
    inputs = {"forward": 100.0, "strikes": strikes, "time": 1 / 12, "discount": 1.0}
    plain = heston_smile(parameters=BK, **inputs)  # type: ignore[arg-type]
    jumps = heston_smile(parameters=BK, jumps=BK_JUMPS, **inputs)  # type: ignore[arg-type]
    np.testing.assert_allclose(100 * plain, [13.45, 9.60], atol=0.006)
    np.testing.assert_allclose(100 * jumps, [18.84, 10.18], atol=0.006)


# --- refusals ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("values", "words"),
    [
        ((-0.1, 0.0, 0.1), "intensity must be at least zero"),
        ((math.nan, 0.0, 0.1), "intensity must be a finite number"),
        ((1.0, -1.0, 0.1), "average must be above -1"),
        ((1.0, math.inf, 0.1), "average must be a finite number"),
        ((1.0, 0.0, -0.1), "volatility must be at least zero"),
    ],
)
def test_impossible_jumps_are_refused(values: tuple[float, float, float], words: str) -> None:
    with pytest.raises(ValidationError, match=words):
        PriceJumps(*values)


def test_a_time_must_be_positive() -> None:
    for call in (BK_JUMPS.no_jump, BK_JUMPS.cumulants, lambda t: BK_JUMPS.factor([1.0], t)):
        with pytest.raises(ValidationError, match="time must be above zero"):
            call(0.0)


def test_a_volatility_that_would_be_rounding_is_left_out() -> None:
    """Regression (21.3): a value of 1e-15 gave 7.9 %, where the smile was at 7.2 %.

    Without jumps, a month out. The rule leaves the smile smooth: no step between two strikes
    is far from its neighbours.
    """
    strikes = 100.0 * np.exp(np.linspace(0.0, 0.6, 25) * math.sqrt(31 / 365))
    for discount in (1.0, 0.5):
        smile = heston_smile(forward=100.0, strikes=strikes, time=31 / 365, discount=discount,
                             parameters=BK)  # fmt: skip
        read = np.isfinite(smile)
        assert 15 <= read.sum() < 25
        assert not np.any(np.diff(read.astype(int)) > 0)  # empty only beyond the last strike read
        assert (
            np.abs(np.diff(smile[read], 2)).max() < 7e-4
        )  # its own bend: 6.3e-4; with rounding: 8.5e-4
        values = heston_cos(CALL, forward=100.0, strikes=strikes, time=31 / 365, discount=1.0,
                            parameters=BK).price  # fmt: skip
        np.testing.assert_array_equal(read, values >= 1e-8)
