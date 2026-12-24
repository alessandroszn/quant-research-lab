"""Hedging with costs, and with a better model (design note 21.5).

The expected values are the note's hand examples, computed by an independent script (plain
Python, and the direct formula for Heston), not with the functions tested:

- example 1, Leland's volatility for a seller and a buyer;
- example 2, Whalley and Wilmott's half-width at three risk aversions;
- example 3, a path of three periods with a band, by hand;
- example 4, the minimum-variance delta;
- example 5, a second option that takes away the delta and the variance's slope.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from qrlab.core.errors import ValidationError
from qrlab.derivatives import (
    GbmWorld,
    Hedge,
    HedgeOutcome,
    HestonGreeks,
    HestonParameters,
    HestonWorld,
    OptionType,
    SecondOption,
    bs_delta,
    bs_gamma,
    bsm_value,
    delta_hedge,
    hedge_paths,
    hedge_times,
    heston_cos,
    heston_surface,
    leland_volatility,
    minimum_variance_delta,
    simulate_world,
    vega_neutral_hedge,
    whalley_wilmott_band,
    world_paths,
)

CALL, PUT = OptionType.CALL, OptionType.PUT
HESTON = HestonParameters(v0=0.04, kappa=2.0, theta=0.04, sigma=0.5, rho=-0.7)
WEEK, DAY = 5 / 252, 1 / 252
Array = np.ndarray


def _hedge(premium: float, *, volatility: float = 0.2, every: int = 1, cost: float = 0.0,
           rate: float = 0.02, q: float = 0.0, position: str = "short",
           option_type: OptionType = CALL) -> Hedge:  # fmt: skip
    return Hedge(option_type, 100.0, rate=rate, dividend_yield=q, premium=premium,
                 volatility=volatility, every=every, cost=cost, position=position)  # type: ignore[arg-type]  # fmt: skip


def _error(values: Array) -> float:
    return float(values.std(ddof=1)) / math.sqrt(values.size)


# Example 1: Leland's volatility --------------------------------------------------------------


@pytest.mark.parametrize(
    ("cost", "interval", "position", "expected"),
    [
        (0.0005, WEEK, "short", 0.20281243475847124),
        (0.0005, WEEK, "long", 0.19714744813803917),
        (0.01, DAY, "short", 0.30110479728449535),
        (0.0, DAY, "long", 0.2),
    ],
)
def test_example_1_lelands_volatility(cost: float, interval: float, position: str,
                                      expected: float) -> None:  # fmt: skip
    got = leland_volatility(0.2, cost=cost, interval=interval, position=position)  # type: ignore[arg-type]
    assert got == pytest.approx(expected, abs=1e-12)


def test_example_1_a_buyer_with_high_costs_is_refused() -> None:
    with pytest.raises(ValidationError, match="below zero"):
        leland_volatility(0.2, cost=0.01, interval=DAY, position="long")


# Example 2: the band -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("risk_aversion", "expected"),
    [(1.0, 0.03040333640823932), (0.1, 0.06550200265062016), (10.0, 0.01411197867770565)],
)
def test_example_2_the_bands_half_width(risk_aversion: float, expected: float) -> None:
    spot = np.array([100.0])
    gamma = bs_gamma(spot, strike=100.0, time=1.0, rate=0.02, dividend_yield=0.0, volatility=0.2)
    assert gamma[0] == pytest.approx(0.019552134698772795, abs=1e-15)
    band = whalley_wilmott_band(spot, gamma, cost=0.0005, risk_aversion=risk_aversion, time=1.0,
                                rate=0.02)  # fmt: skip
    assert band[0] == pytest.approx(expected, abs=1e-14)


def test_the_vectorised_gamma_is_black_scholes() -> None:
    spots = np.array([60.0, 95.0, 100.0, 130.0])
    got = bs_gamma(spots, strike=100.0, time=0.7, rate=0.03, dividend_yield=0.01, volatility=0.25)
    for spot, value in zip(spots, got, strict=True):
        exact = bsm_value(PUT, spot=float(spot), strike=100.0, time=0.7, rate=0.03,
                          dividend_yield=0.01, volatility=0.25).gamma  # fmt: skip
        assert value == pytest.approx(exact, abs=1e-15)


# Example 3: a path by hand -------------------------------------------------------------------

PATH = np.array([[100.0, 101.0, 106.0, 104.0]])
TIMES = np.array([0.0, 0.25, 0.5, 0.75])
PREMIUM = 7.6198915130507885


def _delta(day: int) -> Array:
    return bs_delta(CALL, PATH[:, day], strike=100.0, time=0.75 - float(TIMES[day]), rate=0.02,
                    dividend_yield=0.0, volatility=0.2)  # fmt: skip


@pytest.mark.parametrize(
    ("position", "pnl"), [("short", 4.597165410116481), ("long", -4.882973570069276)]
)
def test_example_3_inside_the_band_then_to_its_edge(position: str, pnl: float) -> None:
    """The deltas are 0.5688, 0.5839 and 0.7526, and the band 0.05.

    The second date is inside (no trade); the third is outside, so the hedge moves to the edge,
    0.7026, not to the delta.
    """
    out = hedge_paths(PATH, TIMES, _hedge(PREMIUM, cost=0.001, position=position), _delta,
                      band=lambda _: np.array([0.05]))  # fmt: skip
    assert out.pnl[0] == pytest.approx(pnl, abs=1e-12)
    assert out.costs[0] == pytest.approx(0.14290407997640397, abs=1e-14)
    assert out.turnover[0] == pytest.approx(144.13312097141528, abs=1e-11)
    assert out.trades[0] == 2
    assert out.rebalances == 3  # the dates the hedge is looked at


def test_example_3_a_wide_band_trades_only_at_the_start_and_at_expiry() -> None:
    out = hedge_paths(PATH, TIMES, _hedge(PREMIUM, cost=0.001), _delta,
                      band=lambda _: np.array([9.0]))  # fmt: skip
    assert out.pnl[0] == pytest.approx(4.9586815980728565, abs=1e-12)
    assert out.costs[0] == pytest.approx(0.11514536019003217, abs=1e-14)
    assert out.trades[0] == 1


def test_a_band_of_zero_is_todays_hedge() -> None:
    hedge = _hedge(PREMIUM, cost=0.001)
    today = delta_hedge(PATH, TIMES, hedge)
    out = hedge_paths(PATH, TIMES, hedge, _delta, band=lambda _: np.zeros(1))
    assert out.pnl[0] == pytest.approx(4.529388104674726, abs=1e-12)
    assert out.pnl[0] == pytest.approx(today.pnl[0], abs=1e-13)
    assert today.trades[0] == 3


def test_a_second_option_by_hand() -> None:
    """Two periods at a zero rate, made-up values: every flow can be added up by hand.

    Sold for 5. At the start buy 2 units at 3 and 0.1 shares at 100; then 1 unit at 4 (sell
    one) and 0.3 shares at 110 (buy 0.2); at the end sell the unit at 6 and the shares at 120,
    and pay 20. Costs of 1 % on shares and 10 % on the option.
    """
    spots, times = np.array([[100.0, 110.0, 120.0]]), np.array([0.0, 1.0, 2.0])
    value, units, shares = (3.0, 4.0, 6.0), (2.0, 1.0), (0.1, 0.3)
    second = SecondOption(value=lambda i: np.array([value[i]]),
                          units=lambda i: np.array([units[i]]), cost=0.1)  # fmt: skip
    out = hedge_paths(spots, times, _hedge(5.0, cost=0.01, rate=0.0),
                      lambda i: np.array([shares[i]]), second=second)  # fmt: skip
    costs = 0.1 * (2 * 3 + 1 * 4 + 1 * 6) + 0.01 * (0.1 * 100 + 0.2 * 110 + 0.3 * 120)
    gains = 5 - 2 * 3 + 1 * 4 + 1 * 6 - 0.1 * 100 - 0.2 * 110 + 0.3 * 120 - 20
    assert out.costs[0] == pytest.approx(costs, abs=1e-14)
    assert out.pnl[0] == pytest.approx(gains - costs, abs=1e-13)
    assert out.turnover[0] == pytest.approx(16 + 68, abs=1e-13)
    assert out.trades[0] == 4  # two of the option, two of the shares


# Examples 4 and 5: Heston's hedges -----------------------------------------------------------


def _greeks(strike: float, time: float) -> HestonGreeks:
    return heston_surface(CALL, np.array([100.0]), np.array([0.04]), strike=strike, time=time,
                          rate=0.02, dividend_yield=0.0, parameters=HESTON)  # fmt: skip


def test_example_4_the_minimum_variance_delta() -> None:
    greeks = _greeks(100.0, 1.0)
    assert greeks.value[0] == pytest.approx(8.33579149375891, abs=1e-6)
    assert greeks.delta[0] == pytest.approx(0.670054025658926, abs=1e-6)
    assert greeks.variance_slope[0] == pytest.approx(40.41078581808577, abs=1e-4)
    delta = minimum_variance_delta(greeks, np.array([100.0]), HESTON)
    assert delta[0] == pytest.approx(0.5286162752956258, abs=1e-6)


@pytest.mark.parametrize(
    ("strike", "time", "units", "shares"),
    [
        (110.0, 1.25, 1.049892493631734, 0.17741397162696432),
        (100.0, 2.0, 1.2960674629697173, -0.22600535991152937),
    ],
)
def test_example_5_a_second_option(strike: float, time: float, units: float,
                                   shares: float) -> None:  # fmt: skip
    first, second = _greeks(100.0, 1.0), _greeks(strike, time)
    hedge = vega_neutral_hedge(first, second, max_units=3.0)
    assert hedge.units[0] == pytest.approx(units, abs=1e-6)
    assert hedge.shares[0] == pytest.approx(shares, abs=1e-6)
    assert not hedge.limited[0]
    # the whole position has no delta and no slope in the variance
    assert first.delta[0] - hedge.units[0] * second.delta[0] - hedge.shares[0] == pytest.approx(
        0.0, abs=1e-14
    )
    assert first.variance_slope[0] - hedge.units[0] * second.variance_slope[0] == pytest.approx(
        0.0, abs=1e-12
    )


def test_the_units_are_limited_and_the_delta_still_covered() -> None:
    first = HestonGreeks(np.zeros(4), np.full(4, 0.6), np.array([40.0, 40.0, 0.0, 1.0]))
    second = HestonGreeks(np.ones(4), np.full(4, 0.5), np.array([10.0, 0.0, 0.0, -0.1]))
    hedge = vega_neutral_hedge(first, second, max_units=3.0)
    np.testing.assert_allclose(hedge.units, [3.0, 3.0, 0.0, -3.0], atol=0)
    np.testing.assert_allclose(hedge.shares, [-0.9, -0.9, 0.6, 2.1], atol=1e-15)
    assert hedge.limited.tolist() == [True, True, False, True]
    with pytest.raises(ValidationError, match="max_units"):
        vega_neutral_hedge(first, second, max_units=0.0)


# Heston's surface against the direct formula -------------------------------------------------


def _direct(option_type: OptionType, spot: float, variance: float, time: float,
            p: HestonParameters, q: float) -> tuple[float, float, float]:  # fmt: skip
    def at(v: float) -> tuple[float, float]:
        moved = HestonParameters(v, p.kappa, p.theta, p.sigma, p.rho)
        out = heston_cos(option_type, forward=spot * math.exp((0.02 - q) * time), strikes=[100.0],
                         time=time, discount=math.exp(-0.02 * time),
                         parameters=moved)  # fmt: skip
        return float(out.price[0]), float(out.delta[0]) * math.exp((0.02 - q) * time)

    price, delta = at(variance)
    h = 1e-3 * variance
    return price, delta, (at(variance + h)[0] - at(variance - h)[0]) / (2 * h)


@pytest.mark.parametrize("option_type", [CALL, PUT])
@pytest.mark.parametrize(
    ("days", "price", "delta", "slope"),
    [(252, 1e-4, 1e-5, 1e-2), (20, 1e-3, 5e-4, 0.1), (1, 1e-2, 1e-2, 1.0)],
)
def test_the_surface_against_the_direct_formula(option_type: OptionType, days: int, price: float,
                                                delta: float, slope: float,
                                                rng: np.random.Generator) -> None:  # fmt: skip
    spot = np.concatenate([rng.uniform(50, 180, 15), rng.uniform(97, 103, 15)])
    variance = np.concatenate([rng.uniform(0.001, 0.4, 15), rng.uniform(0.01, 0.1, 15)])
    got = heston_surface(option_type, spot, variance, strike=100.0, time=days / 252, rate=0.02,
                         dividend_yield=0.01, parameters=HESTON)  # fmt: skip
    for i in range(spot.size):
        exact = _direct(option_type, float(spot[i]), float(variance[i]), days / 252, HESTON, 0.01)
        assert got.value[i] == pytest.approx(exact[0], abs=price)
        assert got.delta[i] == pytest.approx(exact[1], abs=delta)
        assert got.variance_slope[i] == pytest.approx(exact[2], abs=slope)


def test_the_surface_at_no_volatility_of_variance_is_black_scholes() -> None:
    still = HestonParameters(v0=0.04, kappa=2.0, theta=0.04, sigma=0.0, rho=0.0)
    spot = np.array([80.0, 100.0, 125.0])
    got = heston_surface(CALL, spot, np.full(3, 0.04), strike=100.0, time=0.5, rate=0.02,
                         dividend_yield=0.01, parameters=still)  # fmt: skip
    exact = bs_delta(CALL, spot, strike=100.0, time=0.5, rate=0.02, dividend_yield=0.01,
                     volatility=0.2)  # fmt: skip
    np.testing.assert_allclose(got.delta, exact, atol=1e-5)


def test_without_correlation_the_two_heston_deltas_agree() -> None:
    p = HestonParameters(v0=0.04, kappa=2.0, theta=0.04, sigma=0.5, rho=0.0)
    spot = np.array([80.0, 100.0, 125.0])
    greeks = heston_surface(PUT, spot, np.array([0.02, 0.04, 0.09]), strike=100.0, time=0.5,
                            rate=0.02, dividend_yield=0.0, parameters=p)  # fmt: skip
    np.testing.assert_array_equal(minimum_variance_delta(greeks, spot, p), greeks.delta)


# Today's results, path by path ---------------------------------------------------------------


def _gbm(rng: np.random.Generator, paths: int, days: int = 252, q: float = 0.0,
         volatility: float = 0.2) -> tuple[Array, Array]:  # fmt: skip
    times = hedge_times(1.0, days)
    return times, world_paths(GbmWorld(0.02, volatility), spot=100.0, times=times,
                              dividend_yield=q, paths=paths, rng=rng)  # fmt: skip


def _bs(option_type: OptionType, spots: Array, times: Array, q: float = 0.0,
        volatility: float = 0.2) -> tuple[list[Array], list[Array]]:  # fmt: skip
    """Return the Black-Scholes delta and gamma at every date."""
    left = [(spots[:, i], 1.0 - float(times[i])) for i in range(times.size - 1)]
    deltas = [bs_delta(option_type, s, strike=100.0, time=t, rate=0.02, dividend_yield=q,
                       volatility=volatility) for s, t in left]  # fmt: skip
    gammas = [bs_gamma(s, strike=100.0, time=t, rate=0.02, dividend_yield=q, volatility=volatility)
              for s, t in left]  # fmt: skip
    return deltas, gammas


@pytest.mark.parametrize("position", ["short", "long"])
@pytest.mark.parametrize(("option_type", "every"), [(CALL, 21), (PUT, 1)])
def test_the_new_bookkeeping_gives_the_old_hedge(position: str, option_type: OptionType, every: int,
                                                 rng: np.random.Generator) -> None:  # fmt: skip
    """The loop of 17.7a, written again here, against both functions."""
    times, spots = _gbm(rng, 500, q=0.01)
    hedge = _hedge(9.0, every=every, cost=0.002, q=0.01, position=position,
                   option_type=option_type)  # fmt: skip
    deltas, _ = _bs(option_type, spots, times, q=0.01)
    sign = 1.0 if position == "short" else -1.0
    cash, held, costs = np.full(500, sign * 9.0), np.zeros(500), np.zeros(500)
    for day in range(252):
        if day % every == 0:
            target = sign * deltas[day]
            paid = 0.002 * np.abs(target - held) * spots[:, day]
            cash -= (target - held) * spots[:, day] + paid
            costs += paid * math.exp(-0.02 * float(times[day]))
            held = target
        step = float(times[day + 1] - times[day])
        cash = cash * math.exp(0.02 * step) + held * spots[:, day + 1] * math.expm1(0.01 * step)
    end = spots[:, -1]
    paid = 0.002 * np.abs(held) * end
    cash += held * end - paid
    costs += paid * math.exp(-0.02)
    payoff = np.maximum(end - 100.0 if option_type is CALL else 100.0 - end, 0.0)
    pnl = (cash - sign * payoff) * math.exp(-0.02)
    for out in (delta_hedge(spots, times, hedge),
                hedge_paths(spots, times, hedge, lambda i: deltas[i])):  # fmt: skip
        np.testing.assert_allclose(out.pnl, pnl, rtol=0, atol=1e-12)
        np.testing.assert_allclose(out.costs, costs, rtol=0, atol=1e-13)


def test_the_world_with_its_variance_has_the_same_spots() -> None:
    times = hedge_times(0.5, 52)
    for world in (
        GbmWorld(0.02, 0.2),
        HestonWorld(0.02, HESTON),
        HestonWorld(0.0, HESTON, "euler"),
    ):
        spots = world_paths(world, spot=100.0, times=times, dividend_yield=0.0, paths=200,
                            rng=np.random.default_rng(7))  # fmt: skip
        both = simulate_world(world, spot=100.0, times=times, dividend_yield=0.0, paths=200,
                              rng=np.random.default_rng(7))  # fmt: skip
        np.testing.assert_array_equal(both.spot, spots)
        if isinstance(world, GbmWorld):
            assert both.variance is None
        else:
            assert both.variance is not None
            assert both.variance.shape == spots.shape
            assert np.all(both.variance[:, 0] == HESTON.v0)
            assert np.all(both.variance >= 0.0)


# The means and the costs, for every hedger ---------------------------------------------------


@pytest.mark.parametrize("position", ["short", "long"])
def test_the_mean_is_the_identity_and_the_costs_are_the_gap(
    position: str, rng: np.random.Generator
) -> None:
    times, spots = _gbm(rng, 8_000, days=52)
    premium = bsm_value(CALL, spot=100.0, strike=100.0, time=1.0, rate=0.02, dividend_yield=0.0,
                        volatility=0.2).price  # fmt: skip
    deltas, gammas = _bs(CALL, spots, times)
    bands = [
        whalley_wilmott_band(spots[:, i], gammas[i], cost=0.002, risk_aversion=1.0,
                             time=1.0 - float(times[i]), rate=0.02)
        for i in range(52)
    ]  # fmt: skip
    free = hedge_paths(spots, times, _hedge(premium, position=position), lambda i: deltas[i],
                       band=lambda i: bands[i])  # fmt: skip
    paid = hedge_paths(spots, times, _hedge(premium, position=position, cost=0.002),
                       lambda i: deltas[i], band=lambda i: bands[i])  # fmt: skip
    assert abs(free.pnl.mean()) < 4 * _error(free.pnl)
    np.testing.assert_allclose(free.pnl - paid.pnl, paid.costs, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(free.trades, paid.trades)
    assert paid.trades.mean() < 52


# The order found by the note -----------------------------------------------------------------


def test_the_band_beats_fixed_dates_at_the_same_cost(rng: np.random.Generator) -> None:
    """Note 21.5, table B: at 0.05 % and a risk aversion of 1 the ratio of the widths is 0.57."""
    times, spots = _gbm(rng, 6_000)
    deltas, gammas = _bs(CALL, spots, times)

    def fixed(every: int) -> HedgeOutcome:
        return hedge_paths(spots, times, _hedge(8.916, cost=0.0005, every=every),
                           lambda i: deltas[i])  # fmt: skip

    band = hedge_paths(
        spots, times, _hedge(8.916, cost=0.0005), lambda i: deltas[i],
        band=lambda i: whalley_wilmott_band(spots[:, i], gammas[i], cost=0.0005, risk_aversion=1.0,
                                            time=1.0 - float(times[i]), rate=0.02),
    )  # fmt: skip
    weekly = fixed(5)
    assert band.costs.mean() < weekly.costs.mean()
    assert band.pnl.std(ddof=1) < 0.8 * weekly.pnl.std(ddof=1)
    assert band.costs.mean() == pytest.approx(0.150, rel=0.03)  # the prototype's
    assert band.pnl.std(ddof=1) == pytest.approx(0.66, rel=0.06)


def test_lelands_delta_helps_when_costs_are_high(rng: np.random.Generator) -> None:
    """Table B, 1 % every day: the width falls from 1.95 to 0.80, the cost from 6.08 to 5.10."""
    times, spots = _gbm(rng, 6_000)
    volatility = leland_volatility(0.2, cost=0.01, interval=DAY, position="short")
    usual = delta_hedge(spots, times, _hedge(8.916, cost=0.01))
    leland = delta_hedge(spots, times, _hedge(8.916, cost=0.01, volatility=volatility))
    assert leland.pnl.std(ddof=1) < 0.6 * usual.pnl.std(ddof=1)
    assert leland.costs.mean() == pytest.approx(5.098, rel=0.03)
    assert usual.costs.mean() == pytest.approx(6.077, rel=0.03)


def test_in_a_heston_world_the_order_of_the_note(rng: np.random.Generator) -> None:
    """Table C, every 5 days: 3.00 the model's delta, 2.51 Black-Scholes, 2.20 minimum variance,
    0.55 with a second option. Every mean meets the identity.
    """  # noqa: D205
    times = hedge_times(1.0, 252)
    world = simulate_world(HestonWorld(0.02, HESTON), spot=100.0, times=times, dividend_yield=0.0,
                           paths=6_000, rng=rng)  # fmt: skip
    spots, variance = world.spot, world.variance
    assert variance is not None
    dates = [*range(0, 252, 5), 252]

    def surface(strike: float, expiry: float, day: int) -> HestonGreeks:
        return heston_surface(CALL, spots[:, day], variance[:, day], strike=strike,
                              time=expiry - float(times[day]), rate=0.02, dividend_yield=0.0,
                              parameters=HESTON)  # fmt: skip

    first = {i: surface(100.0, 1.0, i) for i in dates[:-1]}
    second = {i: surface(100.0, 2.0, i) for i in dates}
    pair = {i: vega_neutral_hedge(first[i], second[i], max_units=3.0) for i in dates[:-1]}
    hedge = _hedge(8.33579149375891, volatility=0.185161, every=5)
    out = {
        "black_scholes": delta_hedge(spots, times, hedge),
        "model": hedge_paths(spots, times, hedge, lambda i: first[i].delta),
        "minimum_variance": hedge_paths(
            spots, times, hedge, lambda i: minimum_variance_delta(first[i], spots[:, i], HESTON)
        ),
        "second": hedge_paths(
            spots, times, hedge, lambda i: pair[i].shares,
            second=SecondOption(lambda i: second[i].value, lambda i: pair[i].units, 0.0),
        ),
    }  # fmt: skip
    for name, one in out.items():
        assert abs(one.pnl.mean()) < 4 * _error(one.pnl), name
    width = {name: float(one.pnl.std(ddof=1)) for name, one in out.items()}
    assert width["model"] > 1.1 * width["black_scholes"]
    assert width["minimum_variance"] < 0.95 * width["black_scholes"]
    assert width["second"] < 0.35 * width["minimum_variance"]
    assert width["second"] == pytest.approx(0.55, rel=0.1)


# Refusals ------------------------------------------------------------------------------------


def test_refusals() -> None:
    spot, gamma = np.array([100.0]), np.array([0.02])
    with pytest.raises(ValidationError, match="cost"):
        leland_volatility(0.2, cost=-0.1, interval=DAY, position="short")
    with pytest.raises(ValidationError, match="interval"):
        leland_volatility(0.2, cost=0.01, interval=0.0, position="short")
    with pytest.raises(ValidationError, match="volatility"):
        leland_volatility(0.0, cost=0.01, interval=DAY, position="short")
    with pytest.raises(ValidationError, match="position"):
        leland_volatility(0.2, cost=0.01, interval=DAY, position="flat")  # type: ignore[arg-type]
    with pytest.raises(ValidationError, match="risk_aversion"):
        whalley_wilmott_band(spot, gamma, cost=0.01, risk_aversion=0.0, time=1.0, rate=0.0)
    with pytest.raises(ValidationError, match="cost"):
        whalley_wilmott_band(spot, gamma, cost=1.0, risk_aversion=1.0, time=1.0, rate=0.0)
    with pytest.raises(ValidationError, match="cost"):
        SecondOption(value=lambda _: spot, units=lambda _: spot, cost=1.0)
    with pytest.raises(ValidationError, match="band"):
        hedge_paths(PATH, TIMES, _hedge(1.0), _delta, band=lambda _: np.array([-0.1]))
    with pytest.raises(ValidationError, match="above the 3 days"):
        hedge_paths(PATH, TIMES, _hedge(1.0, every=4), _delta)
    with pytest.raises(ValidationError, match="same shape"):
        heston_surface(CALL, spot, np.array([0.04, 0.05]), strike=100.0, time=1.0, rate=0.0,
                       dividend_yield=0.0, parameters=HESTON)  # fmt: skip
    with pytest.raises(ValidationError, match="spot"):
        heston_surface(CALL, np.array([-1.0]), np.array([0.04]), strike=100.0, time=1.0, rate=0.0,
                       dividend_yield=0.0, parameters=HESTON)  # fmt: skip
    with pytest.raises(ValidationError, match="variance"):
        heston_surface(CALL, spot, np.array([-0.04]), strike=100.0, time=1.0, rate=0.0,
                       dividend_yield=0.0, parameters=HESTON)  # fmt: skip
    with pytest.raises(ValidationError, match="time"):
        heston_surface(CALL, spot, np.array([0.04]), strike=100.0, time=0.0, rate=0.0,
                       dividend_yield=0.0, parameters=HESTON)  # fmt: skip
