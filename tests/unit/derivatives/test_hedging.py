"""Delta hedging simulated (design note 17.7, step 17.7a).

The expected values are the note's hand examples, computed by an independent script (plain
NumPy and SciPy, QuantLib for the Heston value), not with qrlab:

- example 1, the bookkeeping along one path, by hand, with and without costs and dividends;
- example 2, the width with no costs, against the leading order and Derman and Kamal;
- the leading order's cost in closed form: with r = q = 0 and the drift at the rate,
  the integral of E[Gamma S^2] over time is vega / sigma;
- example 3, the wrong volatility, whose mean P&L is the price gap since the drift is the rate;
- example 4, the costs against their leading order;
- example 5, a Black-Scholes hedger in a Heston world, whose width stops falling.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from qrlab.core.errors import ValidationError
from qrlab.derivatives import (
    GbmWorld,
    Hedge,
    HestonParameters,
    HestonWorld,
    OptionType,
    bs_delta,
    bsm_value,
    delta_hedge,
    hedge_times,
    hedging,
    leading_cost,
    leading_width,
    world_paths,
)

CALL, PUT = OptionType.CALL, OptionType.PUT
HESTON = HestonParameters(v0=0.04, kappa=2.0, theta=0.04, sigma=0.5, rho=-0.7)
HESTON_VALUE = 7.1925520804  # note 17.7, example 5: QuantLib's AnalyticHestonEngine
HESTON_IMPLIED = 0.1805354196


def _premium(volatility: float, time: float = 1.0, rate: float = 0.0, q: float = 0.0) -> float:
    return bsm_value(CALL, spot=100.0, strike=100.0, time=time, rate=rate, dividend_yield=q,
                     volatility=volatility).price  # fmt: skip


def _hedge(volatility: float, premium: float, *, every: int = 1, cost: float = 0.0,
           rate: float = 0.0, q: float = 0.0, position: str = "short") -> Hedge:  # fmt: skip
    return Hedge(CALL, 100.0, rate=rate, dividend_yield=q, premium=premium,
                 volatility=volatility, every=every, cost=cost, position=position)  # type: ignore[arg-type]  # fmt: skip


def _gbm(volatility: float, rng: np.random.Generator, paths: int, days: int,
         time: float = 1.0) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    times = hedge_times(time, days)
    spots = world_paths(GbmWorld(drift=0.0, volatility=volatility), spot=100.0, times=times,
                        dividend_yield=0.0, paths=paths, rng=rng)  # fmt: skip
    return times, spots


# Example 1: the bookkeeping ------------------------------------------------------------------

PATH = np.array([[100.0, 104.0, 98.0]])
TIMES = np.array([0.0, 0.25, 0.5])


def test_example_1_the_bookkeeping_by_hand() -> None:
    premium = _premium(0.20, 0.5, 0.02)
    assert premium == pytest.approx(6.1206541135, abs=1e-9)
    out = delta_hedge(PATH, TIMES, _hedge(0.20, premium, cost=0.001, rate=0.02))
    assert out.pnl[0] == pytest.approx(3.4742867512, abs=1e-9)
    assert out.costs[0] == pytest.approx(0.1361549144, abs=1e-9)
    assert out.turnover[0] == pytest.approx(136.8952088976, abs=1e-9)
    assert out.rebalances == 2
    free = delta_hedge(PATH, TIMES, _hedge(0.20, premium, rate=0.02))
    assert free.pnl[0] == pytest.approx(3.6104416655, abs=1e-9)
    assert free.costs[0] == 0.0


def test_example_1_the_buyer_mirrors_the_seller_and_pays_the_same_costs() -> None:
    premium = _premium(0.20, 0.5, 0.02)
    out = delta_hedge(PATH, TIMES, _hedge(0.20, premium, cost=0.001, rate=0.02,
                                          position="long"))  # fmt: skip
    assert out.pnl[0] == pytest.approx(-3.7465965799, abs=1e-9)
    assert out.costs[0] == pytest.approx(0.1361549144, abs=1e-9)


def test_example_1_with_a_dividend_yield_paid_into_cash() -> None:
    premium = _premium(0.20, 0.5, 0.02, 0.03)
    assert premium == pytest.approx(5.3237674012, abs=1e-9)
    out = delta_hedge(PATH, TIMES, _hedge(0.20, premium, cost=0.001, rate=0.02, q=0.03))
    assert out.pnl[0] == pytest.approx(3.5906859558, abs=1e-9)
    assert out.costs[0] == pytest.approx(0.1299277776, abs=1e-9)


def test_rebalancing_every_k_days_leaves_a_shorter_last_interval() -> None:
    times = hedge_times(1.0, 10)
    spots = np.linspace(100.0, 110.0, 11)[None, :]
    premium = _premium(0.2)
    assert delta_hedge(spots, times, _hedge(0.2, premium, every=3)).rebalances == 4  # 0,3,6,9
    assert delta_hedge(spots, times, _hedge(0.2, premium, every=10)).rebalances == 1
    held = delta_hedge(spots, times, _hedge(0.2, premium, every=10))
    # one delta set at the start and held: the P&L is the premium, the delta's gain and the payoff
    d0 = bsm_value(CALL, spot=100.0, strike=100.0, time=1.0, rate=0.0, dividend_yield=0.0,
                   volatility=0.2).delta  # fmt: skip
    assert held.pnl[0] == pytest.approx(premium + d0 * 10.0 - 10.0, abs=1e-12)


def test_the_costs_are_the_gap_between_two_runs_on_the_same_paths(
    rng: np.random.Generator,
) -> None:
    times, spots = _gbm(0.2, rng, 2_000, 52)
    premium = _premium(0.2, rate=0.03)
    free = delta_hedge(spots, times, _hedge(0.2, premium, rate=0.03, q=0.01))
    paid = delta_hedge(spots, times, _hedge(0.2, premium, cost=0.002, rate=0.03, q=0.01))
    np.testing.assert_allclose(free.pnl - paid.pnl, paid.costs, rtol=0, atol=1e-12)
    np.testing.assert_allclose(free.turnover, paid.turnover, rtol=0, atol=0)


# Example 2: the width -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("steps", "expected"), [(12, 2.0347552817), (52, 0.9774648201), (252, 0.4440200047)]
)
def test_example_2_the_leading_order_width(steps: int, expected: float) -> None:
    width = leading_width(CALL, spot=100.0, strike=100.0, time=1.0, rate=0.0, dividend_yield=0.0,
                          volatility=0.2, drift=0.0, step=1.0 / steps)  # fmt: skip
    assert width == pytest.approx(expected, rel=1e-6)


def test_example_2_derman_and_kamal_at_the_money() -> None:
    vega = bsm_value(CALL, spot=100.0, strike=100.0, time=1.0, rate=0.0, dividend_yield=0.0,
                     volatility=0.2).vega  # fmt: skip
    assert vega == pytest.approx(39.695255, abs=1e-6)
    width = leading_width(CALL, spot=100.0, strike=100.0, time=1.0, rate=0.0, dividend_yield=0.0,
                          volatility=0.2, drift=0.0, step=1.0 / 252)  # fmt: skip
    assert width == pytest.approx(math.sqrt(math.pi / 4) * vega * 0.2 / math.sqrt(252), rel=3e-3)


def test_example_2_the_simulated_width_falls_as_one_over_root_n(
    rng: np.random.Generator,
) -> None:
    times, spots = _gbm(0.2, rng, 20_000, 252)
    premium = _premium(0.2)
    assert premium == pytest.approx(7.965567, abs=1e-6)
    daily = delta_hedge(spots, times, _hedge(0.2, premium, every=1))
    monthly = delta_hedge(spots, times, _hedge(0.2, premium, every=21))
    assert daily.rebalances == 252
    assert monthly.rebalances == 12
    for out in (daily, monthly):
        se = out.pnl.std(ddof=1) / math.sqrt(out.pnl.size)
        assert abs(out.pnl.mean()) < 4 * se  # the identity: premium = the world's value
    assert daily.pnl.std(ddof=1) == pytest.approx(0.4410, rel=0.04)  # the note's simulation
    assert monthly.pnl.std(ddof=1) == pytest.approx(1.9331, rel=0.04)


# Example 3: the wrong volatility --------------------------------------------------------------


def test_example_3_the_mean_loss_is_the_price_gap_whatever_the_hedge(
    rng: np.random.Generator,
) -> None:
    times, spots = _gbm(0.25, rng, 20_000, 252)
    premium = _premium(0.20)
    gap = premium - _premium(0.25)
    assert gap == pytest.approx(-1.982078, abs=1e-6)
    at_implied = delta_hedge(spots, times, _hedge(0.20, premium))
    at_real = delta_hedge(spots, times, _hedge(0.25, premium))
    for out in (at_implied, at_real):
        se = out.pnl.std(ddof=1) / math.sqrt(out.pnl.size)
        assert abs(out.pnl.mean() - gap) < 4 * se
    assert at_implied.pnl.std(ddof=1) == pytest.approx(1.0018, rel=0.05)
    assert at_real.pnl.std(ddof=1) == pytest.approx(0.5464, rel=0.05)


# Example 4: costs ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("steps", "expected"), [(12, 0.4353627873), (52, 0.6727145450), (252, 1.2214932921)]
)
def test_example_4_the_leading_order_cost(steps: int, expected: float) -> None:
    cost = leading_cost(CALL, spot=100.0, strike=100.0, time=1.0, rate=0.0, dividend_yield=0.0,
                        volatility=0.2, drift=0.0, step=1.0 / steps, cost=0.002)  # fmt: skip
    assert cost == pytest.approx(expected, rel=1e-6)


def test_the_leading_cost_in_closed_form_at_zero_rates() -> None:
    """With r = q = 0 at the rate's drift, the leading cost has a closed form.

    The integral of E[Gamma S^2] is vega / sigma, and the set-up and the unwinding are each
    c S N(d1).
    """
    value = bsm_value(CALL, spot=100.0, strike=100.0, time=1.0, rate=0.0, dividend_yield=0.0,
                      volatility=0.2)  # fmt: skip
    step = 1.0 / 52
    exact = 0.002 * math.sqrt(2 / math.pi) * value.vega / math.sqrt(step) + 2 * 0.002 * 100.0 * (
        value.delta
    )
    cost = leading_cost(CALL, spot=100.0, strike=100.0, time=1.0, rate=0.0, dividend_yield=0.0,
                        volatility=0.2, drift=0.0, step=step, cost=0.002)  # fmt: skip
    assert cost == pytest.approx(exact, rel=1e-10)


def test_example_4_the_simulated_cost(rng: np.random.Generator) -> None:
    times, spots = _gbm(0.2, rng, 20_000, 252)
    out = delta_hedge(spots, times, _hedge(0.2, _premium(0.2), cost=0.002))
    se = out.costs.std(ddof=1) / math.sqrt(out.costs.size)
    assert out.costs.mean() == pytest.approx(1.2178, abs=4 * se + 1e-3)  # the note's simulation
    assert out.pnl.mean() == pytest.approx(-out.costs.mean(), abs=0.05)


# Example 5: a Heston world -------------------------------------------------------------------


def test_example_5_the_width_stops_falling_in_a_heston_world(
    rng: np.random.Generator,
) -> None:
    times = hedge_times(1.0, 252)
    spots = world_paths(HestonWorld(drift=0.0, parameters=HESTON), spot=100.0, times=times,
                        dividend_yield=0.0, paths=20_000, rng=rng)  # fmt: skip
    premium = _premium(HESTON_IMPLIED)
    assert premium == pytest.approx(HESTON_VALUE, abs=1e-8)
    daily = delta_hedge(spots, times, _hedge(HESTON_IMPLIED, premium))
    se = daily.pnl.std(ddof=1) / math.sqrt(daily.pnl.size)
    assert abs(daily.pnl.mean() - (premium - HESTON_VALUE)) < 4 * se
    assert daily.pnl.std(ddof=1) == pytest.approx(2.357, rel=0.05)
    monthly = delta_hedge(spots, times, _hedge(HESTON_IMPLIED, premium, every=21))
    assert monthly.pnl.std(ddof=1) == pytest.approx(3.118, rel=0.05)


# The pieces ---------------------------------------------------------------------------------


def test_a_put_and_a_call_hedged_together_are_a_forward(rng: np.random.Generator) -> None:
    """With q = 0 and no costs, a call's and a put's deltas differ by one share at every date.

    Holding the difference is a forward, which the premiums' difference pays for exactly (put-
    call parity), so the two hedges' P&Ls agree path by path, at any frequency.
    """
    times, spots = _gbm(0.3, rng, 500, 52)
    for every in (1, 4, 13):
        out = {}
        for kind in (CALL, PUT):
            premium = bsm_value(kind, spot=100.0, strike=95.0, time=1.0, rate=0.03,
                                dividend_yield=0.0, volatility=0.2).price  # fmt: skip
            hedge = Hedge(kind, 95.0, rate=0.03, dividend_yield=0.0, premium=premium,
                          volatility=0.2, every=every, cost=0.0)  # fmt: skip
            out[kind] = delta_hedge(spots, times, hedge).pnl
        np.testing.assert_allclose(out[CALL], out[PUT], rtol=0, atol=1e-10)


@pytest.mark.parametrize("tau", [0.5, 1e-4, 1e-8])
def test_the_gamma_spike_near_expiry_is_found(tau: float) -> None:
    """Regression: near expiry, Gamma S^2 is a spike the quadrature's first nodes missed.

    With r = q = 0 at no drift, E[(Gamma S^2)^2] is a Gaussian integral in x = ln S, done here
    in closed form: (Gamma S^2)^2 = e^{2x} phi(d1)^2 / (sigma^2 tau), d1 = a x + b.
    """
    t, sigma = 1.0 - tau, 0.2
    m, v = math.log(100.0) - 0.5 * sigma**2 * t, sigma**2 * t
    a = 1.0 / (sigma * math.sqrt(tau))
    b = (-math.log(100.0) + 0.5 * sigma**2 * tau) * a
    big_a, big_b, big_c = (
        a * a + 1.0 / (2.0 * v),
        2.0 - 2.0 * a * b + m / v,
        -b * b - m * m / (2.0 * v),
    )
    exact = (math.exp(big_c + big_b**2 / (4.0 * big_a)) * math.sqrt(math.pi / big_a)
             / math.sqrt(2.0 * math.pi * v) / (2.0 * math.pi) / (sigma**2 * tau))  # fmt: skip

    def f(s: float) -> float:
        return hedging._gamma_s2(s, strike=100.0, tau=tau, rate=0.0, dividend_yield=0.0,
                                 volatility=sigma) ** 2  # fmt: skip

    got = hedging._expect(f, t, 100.0, 0.0, 0.0, sigma, breaks=hedging._peak(100.0, tau, sigma))
    assert got == pytest.approx(exact, rel=1e-4)


def test_the_leading_cost_of_an_option_far_out_of_the_money_is_tiny() -> None:
    cost = leading_cost(PUT, spot=100.0, strike=20.0, time=0.5, rate=0.01, dividend_yield=0.0,
                        volatility=0.2, drift=0.01, step=1.0 / 52, cost=0.002)  # fmt: skip
    assert 0.0 <= cost < 1e-12


@pytest.mark.parametrize("option_type", [CALL, PUT])
def test_the_vectorised_delta_is_black_scholes(option_type: OptionType) -> None:
    spots = np.array([60.0, 95.0, 100.0, 130.0])
    got = bs_delta(option_type, spots, strike=100.0, time=0.7, rate=0.03, dividend_yield=0.01,
                   volatility=0.25)  # fmt: skip
    for spot, value in zip(spots, got, strict=True):
        exact = bsm_value(option_type, spot=float(spot), strike=100.0, time=0.7, rate=0.03,
                          dividend_yield=0.01, volatility=0.25).delta  # fmt: skip
        assert value == pytest.approx(exact, abs=1e-14)


def test_hedge_times_are_equal_days() -> None:
    np.testing.assert_allclose(hedge_times(0.5, 12), np.linspace(0.0, 0.5, 7), atol=1e-15)
    assert hedge_times(0.001, 252).size == 2  # at least one day
    with pytest.raises(ValidationError, match="days_per_year"):
        hedge_times(1.0, 0)
    with pytest.raises(ValidationError, match="time"):
        hedge_times(0.0, 252)


def test_world_paths_drift_at_the_stated_drift(rng: np.random.Generator) -> None:
    times = hedge_times(1.0, 4)
    spots = world_paths(GbmWorld(drift=0.08, volatility=0.2), spot=100.0, times=times,
                        dividend_yield=0.02, paths=40_000, rng=rng)  # fmt: skip
    assert spots.shape == (40_000, 5)
    assert np.all(spots[:, 0] == 100.0)
    end = spots[:, -1]
    se = end.std(ddof=1) / math.sqrt(end.size)
    assert abs(end.mean() - 100.0 * math.exp(0.06)) < 4 * se


def test_heston_world_paths_start_at_the_spot(rng: np.random.Generator) -> None:
    times = hedge_times(0.5, 12)
    spots = world_paths(HestonWorld(drift=0.05, parameters=HESTON, scheme="euler"), spot=50.0,
                        times=times, dividend_yield=0.0, paths=1_000, rng=rng)  # fmt: skip
    assert spots.shape == (1_000, 7)
    assert np.all(spots[:, 0] == 50.0)


def test_refusals() -> None:
    premium = _premium(0.2)
    with pytest.raises(ValidationError, match="every"):
        delta_hedge(PATH, TIMES, _hedge(0.2, premium, every=0))
    with pytest.raises(ValidationError, match="every"):
        delta_hedge(PATH, TIMES, _hedge(0.2, premium, every=3))
    with pytest.raises(ValidationError, match="volatility"):
        _hedge(0.0, premium)
    with pytest.raises(ValidationError, match="cost"):
        _hedge(0.2, premium, cost=-0.001)
    with pytest.raises(ValidationError, match="position"):
        _hedge(0.2, premium, position="flat")
    with pytest.raises(ValidationError, match="strike"):
        Hedge(CALL, 0.0, rate=0.0, dividend_yield=0.0, premium=premium, volatility=0.2, every=1,
              cost=0.0)  # fmt: skip
    with pytest.raises(ValidationError, match="one spot per time"):
        delta_hedge(PATH, np.array([0.0, 0.5]), _hedge(0.2, premium))
    with pytest.raises(ValidationError, match="start at 0"):
        delta_hedge(PATH, np.array([0.1, 0.25, 0.5]), _hedge(0.2, premium))
    with pytest.raises(ValidationError, match="increasing"):
        delta_hedge(PATH, np.array([0.0, 0.5, 0.5]), _hedge(0.2, premium))
    with pytest.raises(ValidationError, match="above zero"):
        delta_hedge(np.array([[100.0, -1.0, 98.0]]), TIMES, _hedge(0.2, premium))
    with pytest.raises(ValidationError, match="start at 0"):
        world_paths(GbmWorld(drift=0.0, volatility=0.2), spot=100.0, times=np.array([0.5, 1.0]),
                    dividend_yield=0.0, paths=10, rng=np.random.default_rng(1))  # fmt: skip
    with pytest.raises(ValidationError, match="volatility"):
        GbmWorld(drift=0.0, volatility=0.0)
    with pytest.raises(ValidationError, match="scheme"):
        HestonWorld(drift=0.0, parameters=HESTON, scheme="milstein")  # type: ignore[arg-type]
    with pytest.raises(ValidationError, match="step"):
        leading_width(CALL, spot=100.0, strike=100.0, time=1.0, rate=0.0, dividend_yield=0.0,
                      volatility=0.2, drift=0.0, step=0.0)  # fmt: skip
