"""Option strategies on any expiries (design note 22.10c).

The expected values are the note's hand examples, computed by an independent script (SciPy's
normal distribution only, not qrlab): S = 100, r = 5 %, no dividends, volatility 20 %, 365 and
730 days. Profit is at face value: the value at the horizon less the cost today.
"""

from __future__ import annotations

import math
from dataclasses import replace
from datetime import date, timedelta

import pytest
from scipy.stats import norm

from qrlab.core.errors import ValidationError
from qrlab.derivatives import (
    CashDividends,
    ClosedForm,
    DayCount,
    DividendYield,
    ExerciseStyle,
    FlatRate,
    HestonForm,
    HestonParameters,
    Market,
    OptionContract,
    OptionStrategy,
    OptionType,
    StrategyLeg,
    ZeroCurve,
    call_line,
    expiry_profile,
    heston,
    horizon_profile,
    strategy_measures,
    strategy_simulation,
    strategy_value,
    strike_for_delta,
    tree_value,
)
from qrlab.derivatives.positions import Leg

CALL, PUT = OptionType.CALL, OptionType.PUT
TODAY = date(2026, 1, 1)
MARKET = Market(TODAY, 100.0, 0.20, FlatRate(0.05), None, DayCount.ACT_365F)
BSM = ClosedForm(futures=False)


def _leg(kind: OptionType, strike: float, quantity: float = 1.0, days: int = 365,
         volatility: float = 0.20, style: ExerciseStyle = ExerciseStyle.EUROPEAN,
         ) -> StrategyLeg:  # fmt: skip
    contract = OptionContract(kind, style, strike, TODAY + timedelta(days=days), "X", "EUR")
    return StrategyLeg(contract, quantity, volatility)


COLLAR = OptionStrategy((_leg(PUT, 90.0), _leg(CALL, 110.0, -1.0)), 1.0)
BULL = OptionStrategy((_leg(CALL, 100.0), _leg(CALL, 110.0, -1.0)), 0.0)
STRADDLE = OptionStrategy((_leg(CALL, 100.0), _leg(PUT, 100.0)), 0.0)
BUTTERFLY = OptionStrategy((_leg(CALL, 90.0), _leg(CALL, 100.0, -2.0), _leg(CALL, 110.0)), 0.0)
CALENDAR = OptionStrategy((_leg(CALL, 100.0, -1.0), _leg(CALL, 100.0, 1.0, 730)), 0.0)


@pytest.mark.parametrize(
    ("strategy", "cost", "gain", "loss", "roots"),
    [
        (COLLAR, 96.2700, 13.7300, -6.2700, (96.2700,)),
        (BULL, 4.4105, 5.5895, -4.4105, (104.4105,)),
        (STRADDLE, 16.0241, None, -16.0241, (83.9759, 116.0241)),
        (BUTTERFLY, 1.8384, 8.1616, -1.8384, (91.8384, 108.1616)),
    ],
)
def test_the_hand_examples_with_one_expiry(
    strategy: OptionStrategy, cost: float, gain: float | None, loss: float,
    roots: tuple[float, ...],
) -> None:  # fmt: skip
    value = strategy_value(strategy, MARKET, BSM)
    found = horizon_profile(strategy, MARKET, BSM, value)
    assert value == pytest.approx(cost, abs=1e-4)
    assert found.exact
    assert found.max_loss == pytest.approx(loss, abs=1e-4)
    assert found.break_evens == pytest.approx(roots, abs=1e-4)
    if gain is None:
        assert found.max_gain is None
    else:
        assert found.max_gain == pytest.approx(gain, abs=1e-4)


def test_the_calendar_spread_by_hand() -> None:
    cost = strategy_value(CALENDAR, MARKET, BSM)
    assert cost == pytest.approx(5.6762, abs=1e-4)
    found = horizon_profile(CALENDAR, MARKET, BSM, cost)
    assert not found.exact
    assert found.max_gain == pytest.approx(4.7744, abs=1e-4)
    assert found.gain_at == pytest.approx(100.0)
    assert found.max_loss == pytest.approx(-5.6762, abs=1e-4)
    assert found.loss_at == 0.0
    assert len(found.break_evens) == 2
    for root in found.break_evens:
        there = strategy_value(CALENDAR, MARKET, BSM, on=CALENDAR.horizon, spot=root)
        assert there == pytest.approx(cost, abs=1e-9)
    far = strategy_value(CALENDAR, MARKET, BSM, on=CALENDAR.horizon, spot=1e6) - cost
    assert far == pytest.approx(100 - 100 * math.exp(-0.05) - 5.6762, abs=1e-4)


def test_a_reversed_calendar_reaches_its_best_only_in_the_limits() -> None:
    sold = CALENDAR.scaled(-1.0)
    cost = strategy_value(sold, MARKET, BSM)
    found = horizon_profile(sold, MARKET, BSM, cost)
    assert found.max_gain == pytest.approx(5.6762, abs=1e-4)
    assert found.max_loss == pytest.approx(-4.7744, abs=1e-4)


def test_a_loss_only_approached_at_very_high_spots_has_no_spot() -> None:
    # A far put bought and a lower near put sold: worth something everywhere, nothing at infinity.
    strategy = OptionStrategy((_leg(PUT, 90.0, -1.0), _leg(PUT, 110.0, 1.0, 730)), 0.0)
    cost = strategy_value(strategy, MARKET, BSM)
    found = horizon_profile(strategy, MARKET, BSM, cost)
    assert found.max_loss == pytest.approx(-cost, abs=1e-12)
    assert found.loss_at is None
    assert found.max_gain is not None
    assert found.gain_at is not None


def test_units_held_make_the_gain_unbounded() -> None:
    strategy = OptionStrategy((_leg(PUT, 100.0, -1.0), _leg(PUT, 100.0, 1.0, 730)), 1.0)
    found = horizon_profile(strategy, MARKET, BSM, strategy_value(strategy, MARKET, BSM))
    assert found.max_gain is None
    assert found.gain_at is None


@pytest.mark.parametrize("strategy", [COLLAR, BULL, STRADDLE, BUTTERFLY])
def test_the_search_finds_the_exact_answer_where_there_is_one(strategy: OptionStrategy) -> None:
    cost = strategy_value(strategy, MARKET, BSM)
    exact = horizon_profile(strategy, MARKET, BSM, cost)
    searched = horizon_profile(strategy, MARKET, BSM, cost, search=True)
    assert not searched.exact
    assert (searched.max_gain is None) == (exact.max_gain is None)
    if exact.max_gain is not None:
        assert searched.max_gain == pytest.approx(exact.max_gain, abs=1e-9)
    assert searched.max_loss == pytest.approx(exact.max_loss, abs=1e-9)
    assert searched.break_evens == pytest.approx(exact.break_evens, abs=1e-9)


def test_a_break_even_beyond_the_grid_is_found() -> None:
    # A far call bought for almost nothing against a large cost: the root is at 100 + 900.
    strategy = OptionStrategy((_leg(CALL, 100.0), _leg(PUT, 1.0, 1.0, 730)), 0.0)
    found = horizon_profile(strategy, MARKET, BSM, 900.0)
    assert found.break_evens == pytest.approx((1000.0,), abs=1e-6)


def test_one_expiry_equals_the_positions_of_the_older_module() -> None:
    cost = strategy_value(COLLAR, MARKET, BSM)
    other = expiry_profile([Leg(PUT, 90.0, 1.0), Leg(CALL, 110.0, -1.0)], 1.0, cost)
    found = horizon_profile(COLLAR, MARKET, BSM, cost)
    assert (found.max_gain, found.max_loss, found.break_evens, found.zero_pieces) == (
        other.max_gain, other.max_loss, other.break_evens, other.zero_pieces,
    )  # fmt: skip


def test_a_position_worth_nothing_everywhere() -> None:
    strategy = OptionStrategy((_leg(CALL, 100.0), _leg(CALL, 100.0, -1.0)), 0.0)
    found = horizon_profile(strategy, MARKET, BSM, strategy_value(strategy, MARKET, BSM))
    assert (found.max_gain, found.max_loss) == (0.0, 0.0)
    assert found.zero_pieces == ((0.0, math.inf),)


# ------------------------------------------------------------------------------ Greeks
TWO_DIVIDENDS = CashDividends(((date(2026, 6, 1), 2.0), (date(2027, 6, 1), 2.0)))


@pytest.mark.parametrize(
    "market",
    [
        MARKET,
        replace(MARKET, dividends=DividendYield(0.03)),
        replace(MARKET, dividends=TWO_DIVIDENDS),
        replace(MARKET, rates=ZeroCurve((0.5, 1.0, 3.0), (0.02, 0.03, 0.04), below_first="flat")),
    ],
    ids=["flat", "yield", "cash", "curve"],
)  # fmt: skip
def test_the_greeks_are_the_values_own_differences(market: Market) -> None:
    strategy = OptionStrategy((_leg(CALL, 105.0, -2.0, 365, 0.18), _leg(PUT, 95.0, 1.5, 730, 0.25),
                               _leg(CALL, 100.0, 1.0, 400)), 0.7)  # fmt: skip
    found = strategy_measures(strategy, market, BSM)

    def value(*, spot: float = 100.0, shift: float = 0.0, rate: float = 0.0) -> float:
        moved = replace(market, rates=market.rates.shifted(rate))
        return strategy_value(strategy.shifted(shift), moved, BSM, spot=spot)

    assert found.price == value()
    assert found.delta == pytest.approx((value(spot=100.01) - value(spot=99.99)) / 0.02, abs=1e-6)
    gamma = (value(spot=100.1) - 2 * value() + value(spot=99.9)) / 0.01
    assert found.gamma == pytest.approx(gamma, abs=1e-6)
    vega = (value(shift=1e-4) - value(shift=-1e-4)) / 2e-4
    assert found.vega == pytest.approx(vega, abs=1e-4)
    rho = (value(rate=1e-4) - value(rate=-1e-4)) / 2e-4
    assert found.rho == pytest.approx(rho, abs=1e-4)


def test_a_searched_profit_of_zero_along_a_stretch_is_one_stretch() -> None:
    # Two later options that cancel make the profit a curve to search, worth nothing anywhere.
    cancel = (_leg(CALL, 100.0, days=730), _leg(CALL, 100.0, -1.0, days=730))
    nothing = OptionStrategy((_leg(CALL, 100.0), _leg(CALL, 100.0, -1.0), *cancel), 0.0)
    found = horizon_profile(nothing, MARKET, BSM, 0.0)
    assert (found.max_gain, found.max_loss) == (0.0, 0.0)
    assert (found.break_evens, found.zero_pieces) == ((0.0,), ((0.0, math.inf),))
    # Nothing paid for a spread: zero up to its first strike, then a gain.
    free = OptionStrategy((*BULL.legs, *cancel), 0.0)
    found = horizon_profile(free, MARKET, BSM, 0.0)
    assert (found.break_evens, found.zero_pieces) == ((0.0, 100.0), ((0.0, 100.0),))
    # The same stretch in the middle, between two losses: a butterfly's wings the other way.
    middle = OptionStrategy((_leg(PUT, 90.0, -1.0), _leg(CALL, 110.0, -1.0), *cancel), 0.0)
    found = horizon_profile(middle, MARKET, BSM, 0.0)
    assert (found.break_evens, found.zero_pieces) == ((90.0, 110.0), ((90.0, 110.0),))
    exact = horizon_profile(OptionStrategy(middle.legs[:2], 0.0), MARKET, BSM, 0.0)
    assert (exact.break_evens, exact.zero_pieces) == (found.break_evens, found.zero_pieces)


def test_every_number_scales_and_reverses_with_the_strategy() -> None:
    one, many = (strategy_measures(s, MARKET, BSM) for s in (BULL, BULL.scaled(-200.0)))
    for name in ("price", "delta", "gamma", "vega", "theta", "rho"):
        assert getattr(many, name) == pytest.approx(-200 * getattr(one, name), rel=1e-12)
    assert strategy_value(BULL.scaled(200.0), MARKET, BSM) == pytest.approx(882.10, abs=1e-2)


def test_a_futures_strategy_uses_black_76() -> None:
    market = replace(MARKET, rates=FlatRate(0.05))
    futures = ClosedForm(futures=True)
    d = 0.1
    by_hand = math.exp(-0.05) * 100 * (norm.cdf(d) - norm.cdf(-d))
    strategy = OptionStrategy((_leg(CALL, 100.0),), 0.0)
    assert strategy_value(strategy, market, futures) == pytest.approx(by_hand, abs=1e-10)
    with pytest.raises(ValidationError, match="futures"):
        strategy_value(COLLAR, market, futures)


# ------------------------------------------------------------------------------ on a later day
def test_on_the_horizon_the_expired_legs_are_worth_their_payoff() -> None:
    horizon = BULL.horizon
    assert horizon == TODAY + timedelta(days=365)
    for spot, payoff in ((0.0, 0.0), (100.0, 0.0), (105.0, 5.0), (130.0, 10.0)):
        assert strategy_value(BULL, MARKET, BSM, on=horizon, spot=spot) == payoff


def test_a_later_day_shortens_the_time_left() -> None:
    day = TODAY + timedelta(days=100)
    contract = replace(_leg(CALL, 100.0).contract, expiry=TODAY + timedelta(days=265))
    short = OptionStrategy((StrategyLeg(contract, 1.0, 0.2),), 0.0)
    long = OptionStrategy((_leg(CALL, 100.0),), 0.0)
    assert strategy_value(long, MARKET, BSM, on=day) == strategy_value(short, MARKET, BSM)


def test_days_outside_the_strategys_life_are_refused() -> None:
    for day in (TODAY - timedelta(days=1), CALENDAR.horizon + timedelta(days=1)):
        with pytest.raises(ValidationError, match="between"):
            strategy_value(CALENDAR, MARKET, BSM, on=day)


def test_a_dividend_already_paid_or_after_a_leg_does_not_touch_it() -> None:
    paid = replace(MARKET, dividends=CashDividends(((date(2026, 2, 1), 5.0),)))
    day = date(2026, 3, 1)
    assert strategy_value(BULL, paid, BSM, on=day) == strategy_value(BULL, MARKET, BSM, on=day)
    after = replace(MARKET, dividends=CashDividends(((date(2028, 2, 1), 5.0),)))
    assert strategy_value(BULL, after, BSM) == strategy_value(BULL, MARKET, BSM)


def test_a_spot_below_the_dividends_still_to_come_takes_the_limit() -> None:
    market = replace(MARKET, dividends=CashDividends(((date(2027, 6, 1), 5.0),)))
    strategy = OptionStrategy((_leg(CALL, 100.0, -1.0), _leg(PUT, 100.0, 1.0, 730)), 0.0)
    worth = strategy_value(strategy, market, BSM, on=strategy.horizon, spot=0.0)
    assert worth == pytest.approx(100 * math.exp(-0.05))


# ------------------------------------------------------------------------------ strikes by delta
def test_the_strike_of_a_delta_by_hand() -> None:
    expiry = TODAY + timedelta(days=365)
    call = strike_for_delta(CALL, 0.25, MARKET, expiry, 0.2, futures=False)
    put = strike_for_delta(PUT, 0.25, MARKET, expiry, 0.2, futures=False)
    assert call == pytest.approx(122.7400, abs=1e-4)
    assert put == pytest.approx(93.7163, abs=1e-4)


@pytest.mark.parametrize("futures", [False, True])
@pytest.mark.parametrize("kind", [CALL, PUT])
@pytest.mark.parametrize("delta", [0.05, 0.5, 0.9])
def test_the_strikes_option_has_the_delta_asked(
    delta: float, kind: OptionType, futures: bool
) -> None:
    market = MARKET if futures else replace(MARKET, dividends=DividendYield(0.03))
    expiry = TODAY + timedelta(days=200)
    strike = strike_for_delta(kind, delta, market, expiry, 0.3, futures=futures)
    leg = OptionStrategy((_leg(kind, strike, 1.0, 200, 0.3),), 0.0)
    found = strategy_measures(leg, market, ClosedForm(futures=futures)).delta
    assert abs(found) == pytest.approx(delta, abs=1e-12)


def test_a_delta_no_strike_gives_is_refused() -> None:
    expiry = TODAY + timedelta(days=3650)
    market = replace(MARKET, dividends=DividendYield(0.05))
    with pytest.raises(ValidationError, match="no strike"):
        strike_for_delta(CALL, 0.7, market, expiry, 0.2, futures=False)
    for delta in (0.0, 1.0, -0.3):
        with pytest.raises(ValidationError, match="between 0 and 1"):
            strike_for_delta(CALL, delta, MARKET, expiry, 0.2, futures=False)


# ------------------------------------------------------------------------------ Heston
PARAMETERS = HestonParameters(v0=0.04, kappa=1.5, theta=0.05, sigma=0.4, rho=-0.6)


def test_heston_sums_its_contracts_and_moves_both_volatilities() -> None:
    form = HestonForm(PARAMETERS)
    strategy = OptionStrategy((_leg(CALL, 100.0, -1.0), _leg(CALL, 105.0, 2.0, 730)), 0.0)
    by_hand = sum(
        leg.quantity * heston(leg.contract, MARKET, PARAMETERS).price for leg in strategy.legs
    )
    assert strategy_value(strategy, MARKET, form) == pytest.approx(by_hand, abs=1e-12)
    moved = form.shifted(0.05).parameters
    assert math.sqrt(moved.v0) == pytest.approx(0.25)
    assert math.sqrt(moved.theta) == pytest.approx(math.sqrt(0.05) + 0.05)
    measures = strategy_measures(strategy, MARKET, form)
    assert math.isnan(measures.vega)
    day = (strategy_value(strategy, MARKET, form, on=TODAY + timedelta(days=1))
           - measures.price) * 365  # fmt: skip
    assert measures.theta == pytest.approx(day, rel=1e-9)
    with pytest.raises(ValidationError, match="no volatility"):
        form.shifted(-0.2)


def test_heston_at_a_spot_of_zero_and_far_away() -> None:
    form = HestonForm(PARAMETERS)
    cost = strategy_value(CALENDAR, MARKET, form)
    found = horizon_profile(CALENDAR, MARKET, form, cost)
    assert found.max_loss == pytest.approx(-cost)
    assert len(found.break_evens) == 2


# ------------------------------------------------------------------------------ simulation
def test_the_simulation_covers_the_formula_and_repeats_with_its_seed() -> None:
    strategy = OptionStrategy((*CALENDAR.legs, _leg(PUT, 90.0, 1.0, 500, 0.3)), 0.5)
    market = replace(MARKET, dividends=CashDividends(((date(2026, 6, 1), 2.0),)))
    exact = strategy_value(strategy, market, BSM)
    for antithetic in (False, True):
        first, again = (
            strategy_simulation(strategy, market, futures=False, paths=65_536,
                                antithetic=antithetic, seed=7)
            for _ in range(2)
        )  # fmt: skip
        assert first == again
        assert first.covers(exact, 0.9999)
        assert first.standard_error > 0


def test_mirrored_paths_help_a_spread_and_say_by_how_much() -> None:
    found = [
        strategy_simulation(BULL, MARKET, futures=False, paths=65_536, antithetic=on, seed=3)
        for on in (False, True)
    ]
    assert found[0].variance_ratio == pytest.approx(1.0)
    assert found[1].variance_ratio > 1.5


def test_the_simulation_moves_the_legs_together() -> None:
    # A call bought and the same sold cancel path by path, not only on average.
    strategy = OptionStrategy((_leg(CALL, 100.0), _leg(CALL, 100.0, -1.0)), 0.0)
    found = strategy_simulation(strategy, MARKET, futures=False, paths=1024, antithetic=False,
                                seed=1)  # fmt: skip
    assert (found.value, found.standard_error) == (0.0, 0.0)


def test_the_simulation_refuses_american_legs() -> None:
    early = OptionStrategy((_leg(PUT, 100.0, style=ExerciseStyle.AMERICAN),), 0.0)
    with pytest.raises(ValidationError, match="European"):
        strategy_simulation(early, MARKET, futures=False, paths=1024, antithetic=False, seed=1)


# ------------------------------------------------------------------------------ refusals
def test_what_is_not_a_strategy_is_refused() -> None:
    with pytest.raises(ValidationError, match="at least one option"):
        OptionStrategy((), 1.0)
    with pytest.raises(ValidationError, match="non-zero"):
        _leg(CALL, 100.0, 0.0)
    with pytest.raises(ValidationError, match="no volatility"):
        BULL.shifted(-0.2)
    with pytest.raises(ValidationError, match="finite"):
        OptionStrategy(BULL.legs, math.nan)


def test_inputs_are_not_changed() -> None:
    before = (COLLAR, MARKET)
    horizon_profile(COLLAR, MARKET, BSM, 1.0)
    COLLAR.shifted(0.1)
    assert before == (COLLAR, MARKET)


# ------------------------------------------------------------------------------ American limits
def _american(kind: OptionType, strike: float = 100.0) -> OptionContract:
    return _leg(kind, strike, 1.0, 365, 0.2, ExerciseStyle.AMERICAN).contract


def test_the_line_of_a_deep_call_by_hand() -> None:
    european = _leg(CALL, 100.0).contract
    assert call_line(european, MARKET) == pytest.approx((1.0, -95.1229), abs=1e-4)
    assert call_line(_leg(PUT, 100.0).contract, MARKET) == (0.0, 0.0)
    # An American call waits when rates are positive, and not when they are negative.
    assert call_line(_american(CALL), MARKET) == pytest.approx((1.0, -95.1229), abs=1e-4)
    negative = replace(MARKET, rates=FlatRate(-0.02))
    assert call_line(_american(CALL), negative) == pytest.approx((1.0, -100.0))
    # With a yield of 3 % it is exercised now; the European one loses the yield.
    paying = replace(MARKET, dividends=DividendYield(0.03))
    assert call_line(_american(CALL), paying) == pytest.approx((1.0, -100.0))
    assert call_line(european, paying) == pytest.approx((0.9704, -95.1229), abs=1e-4)
    # A dividend of 2 on day 73 (0.2 years): exercised just before it, K e^-0.01 = 99.0050,
    # or at expiry for K e^-0.05 and the dividend's 2 e^-0.01 = 1.9801: -97.1030. The latter.
    cash = replace(MARKET, dividends=CashDividends(((TODAY + timedelta(days=73), 2.0),)))
    assert call_line(_american(CALL), cash) == pytest.approx((1.0, -97.1030), abs=1e-4)
    large = replace(MARKET, dividends=CashDividends(((TODAY + timedelta(days=73), 9.0),)))
    assert call_line(_american(CALL), large) == pytest.approx((1.0, -99.0050), abs=1e-4)


NINE = CashDividends(((TODAY + timedelta(days=73), 9.0),))


@pytest.mark.parametrize("dividends", [None, DividendYield(0.03), NINE])
def test_the_line_is_what_a_tree_gives_far_away(
    dividends: DividendYield | CashDividends | None,
) -> None:
    market = replace(MARKET, dividends=dividends)
    for contract in (_american(CALL), _leg(CALL, 100.0).contract):
        slope, level = call_line(contract, market)
        tree = tree_value(contract, replace(market, spot=5000.0), method="binomial", steps=200)
        assert tree.price == pytest.approx(slope * 5000 + level, abs=0.03)  # one step's interest


def test_an_american_put_on_a_worthless_share_is_worth_its_strike() -> None:
    far = _leg(PUT, 100.0, 1.0, 730, style=ExerciseStyle.AMERICAN)
    strategy = OptionStrategy((_leg(CALL, 100.0), far), 0.0)
    day = strategy.horizon
    assert strategy_value(strategy, MARKET, BSM, on=day, spot=0.0) == 100.0
    # A dividend of 5 on day 438 (0.2 years later): its present value is 4.9502. At a spot of
    # 4, exercise now gives 96; just after the dividend 100 e^-0.01 = 99.0050, and no share.
    market = replace(MARKET, dividends=CashDividends(((TODAY + timedelta(days=438), 5.0),)))
    worth = strategy_value(strategy, market, BSM, on=day, spot=4.0)
    assert worth == pytest.approx(99.0050, abs=1e-4)
