"""Option positions at expiry: payoffs, bounds and break-evens (design note 17.7c).

The expected values are the note's hand examples, computed by an independent script (the
standard library's ``math`` only), not with qrlab: S = 100, sigma = 20 %, r = 2 %, q = 0,
T = 1, so the costs below are the legs' Black-Scholes values summed by hand. Profit is at face
value: the payoff at expiry less the cost today.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from qrlab.core.errors import ValidationError
from qrlab.derivatives import ExpiryProfile, Leg, OptionType, expiry_profile, payoff_at_expiry

CALL, PUT = OptionType.CALL, OptionType.PUT

BULL = (Leg(CALL, 95.0, 1.0), Leg(CALL, 105.0, -1.0))
BULL_COST = 4.908995  # 11.613770 - 6.704775
COLLAR = (Leg(PUT, 90.0, 1.0), Leg(CALL, 110.0, -1.0))
COLLAR_COST = 98.080521  # 100 + 3.024388 - 4.943867
STRADDLE = (Leg(CALL, 100.0, 1.0), Leg(PUT, 100.0, 1.0))
STRADDLE_COST = 15.851942  # 8.916037 + 6.935905
FORWARD = (Leg(CALL, 100.0, 1.0), Leg(PUT, 100.0, -1.0))
FORWARD_COST = 1.980133  # S - K e^{-rT}


def test_the_payoff_at_expiry_sums_the_legs_and_the_underlying() -> None:
    spots = np.array([0.0, 80.0, 90.0, 95.0, 100.0, 105.0, 110.0, 120.0])
    np.testing.assert_array_equal(payoff_at_expiry(BULL, 0.0, spots), [0, 0, 0, 0, 5, 10, 10, 10])
    np.testing.assert_array_equal(
        payoff_at_expiry(COLLAR, 1.0, spots), [90, 90, 90, 95, 100, 105, 110, 110]
    )
    np.testing.assert_array_equal(
        payoff_at_expiry(STRADDLE, 0.0, spots), [100, 20, 10, 5, 0, 5, 10, 20]
    )
    np.testing.assert_array_equal(
        payoff_at_expiry(FORWARD, 0.0, spots), [-100, -20, -10, -5, 0, 5, 10, 20]
    )


def test_example_1_a_bull_call_spread_is_bounded_both_ways() -> None:
    profile = expiry_profile(BULL, 0.0, BULL_COST)
    assert profile.max_gain == pytest.approx(5.091005, abs=1e-12)
    assert profile.max_loss == pytest.approx(-4.908995, abs=1e-12)
    assert profile.break_evens == pytest.approx((99.908995,), abs=1e-12)
    assert profile.zero_pieces == ()


def test_example_2_a_collar_on_the_underlying_breaks_even_at_its_cost() -> None:
    profile = expiry_profile(COLLAR, 1.0, COLLAR_COST)
    assert profile.max_gain == pytest.approx(11.919479, abs=1e-12)
    assert profile.max_loss == pytest.approx(-8.080521, abs=1e-12)
    assert profile.break_evens == pytest.approx((98.080521,), abs=1e-12)


def test_example_3_a_straddle_gains_without_limit_and_breaks_even_twice() -> None:
    profile = expiry_profile(STRADDLE, 0.0, STRADDLE_COST)
    assert profile.max_gain is None  # slope +1 beyond the last strike
    assert profile.max_loss == pytest.approx(-15.851942, abs=1e-12)
    assert profile.break_evens == pytest.approx((84.148058, 115.851942), abs=1e-12)


def test_example_4_a_synthetic_forward_is_open_on_both_sides_of_its_risk() -> None:
    profile = expiry_profile(FORWARD, 0.0, FORWARD_COST)
    assert profile.max_gain is None
    assert profile.max_loss == pytest.approx(-101.980133, abs=1e-12)  # at S_T = 0
    assert profile.break_evens == pytest.approx((101.980133,), abs=1e-12)


def test_a_sold_straddle_loses_without_limit() -> None:
    sold = tuple(Leg(leg.option_type, leg.strike, -leg.quantity) for leg in STRADDLE)
    profile = expiry_profile(sold, 0.0, -STRADDLE_COST)
    assert profile.max_loss is None
    assert profile.max_gain == pytest.approx(15.851942, abs=1e-12)
    assert profile.break_evens == pytest.approx((84.148058, 115.851942), abs=1e-12)


def test_a_butterfly_on_the_grid_of_strikes() -> None:
    # +1, -2, +1 calls at 90, 100, 110, bought for 2: payoff 0, 10, 0 at the strikes
    legs = (Leg(CALL, 90.0, 1.0), Leg(CALL, 100.0, -2.0), Leg(CALL, 110.0, 1.0))
    profile = expiry_profile(legs, 0.0, 2.0)
    assert profile.max_gain == 8.0
    assert profile.max_loss == -2.0
    assert profile.break_evens == (92.0, 108.0)


def test_a_profit_of_zero_over_a_piece_gives_its_two_ends() -> None:
    # bull spread bought for nothing: profit 0 up to 95, then up to 10 from 105
    profile = expiry_profile(BULL, 0.0, 0.0)
    assert profile.zero_pieces == ((0.0, 95.0),)
    assert profile.break_evens == (0.0, 95.0)
    assert profile.max_loss == 0.0  # it never loses


def test_a_profit_of_zero_to_infinity_is_open_at_its_end() -> None:
    # bull spread "bought" for its full width: zero from 105 on, a loss below
    profile = expiry_profile(BULL, 0.0, 10.0)
    assert profile.zero_pieces == ((105.0, math.inf),)
    assert profile.break_evens == (105.0,)
    assert profile.max_gain == 0.0


def test_a_root_beyond_the_last_strike() -> None:
    profile = expiry_profile((Leg(CALL, 100.0, 1.0),), 0.0, 8.916037)
    assert profile.break_evens == pytest.approx((108.916037,), abs=1e-12)
    assert profile.max_gain is None
    assert profile.max_loss == pytest.approx(-8.916037, abs=1e-12)


def test_a_root_at_zero_and_at_a_strike_is_kept_once() -> None:
    # a put bought for its strike: profit 0 at S_T = 0, then a loss
    profile = expiry_profile((Leg(PUT, 100.0, 1.0),), 0.0, 100.0)
    assert profile.break_evens == (0.0,)
    # two puts at the same strike, merged
    merged = expiry_profile((Leg(PUT, 100.0, 1.0), Leg(PUT, 100.0, 1.0)), 0.0, 0.0)
    assert merged.break_evens == (100.0,)
    assert merged.zero_pieces == ((100.0, math.inf),)


def test_the_underlying_alone_has_no_legs_to_value() -> None:
    with pytest.raises(ValidationError, match="at least one leg"):
        expiry_profile((), 1.0, 100.0)


@pytest.mark.parametrize(
    ("strike", "quantity", "message"),
    [
        (0.0, 1.0, "strike must be above 0"),
        (math.inf, 1.0, "strike must be above 0"),
        (100.0, 0.0, "quantity must be a non-zero number"),
        (100.0, math.nan, "quantity must be a non-zero number"),
    ],
)
def test_a_leg_is_checked(strike: float, quantity: float, message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        Leg(CALL, strike, quantity)


def test_the_underlying_and_the_cost_must_be_finite() -> None:
    with pytest.raises(ValidationError, match="underlying"):
        expiry_profile(BULL, math.nan, 1.0)
    with pytest.raises(ValidationError, match="cost"):
        expiry_profile(BULL, 0.0, math.inf)


def test_the_profile_is_a_frozen_record() -> None:
    profile = expiry_profile(BULL, 0.0, BULL_COST)
    assert isinstance(profile, ExpiryProfile)
    with pytest.raises(AttributeError):
        profile.max_gain = 0.0  # type: ignore[misc]


def test_zero_pieces_that_touch_are_one() -> None:
    # put 80 and call 120 bought, a call at 100 bought and sold: the payoff is zero from 80 to
    # 120, over two linear pieces (80 to 100, 100 to 120), bought for nothing
    legs = (
        Leg(PUT, 80.0, 1.0),
        Leg(CALL, 100.0, 1.0),
        Leg(CALL, 100.0, -1.0),
        Leg(CALL, 120.0, 1.0),
    )
    profile = expiry_profile(legs, 0.0, 0.0)
    assert profile.zero_pieces == ((80.0, 120.0),)
    assert profile.break_evens == (80.0, 100.0, 120.0)
    assert profile.max_gain is None
    assert profile.max_loss == 0.0


def test_a_zero_at_the_last_strike_with_a_slope_beyond() -> None:
    # a call bought for nothing: zero up to its strike, then rising
    profile = expiry_profile((Leg(CALL, 100.0, 1.0),), 0.0, 0.0)
    assert profile.zero_pieces == ((0.0, 100.0),)
    assert profile.break_evens == (0.0, 100.0)
    assert profile.max_gain is None
