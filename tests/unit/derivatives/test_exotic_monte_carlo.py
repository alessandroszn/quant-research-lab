"""Monte Carlo for exotic payoffs (design note 17.4, step 17.4b).

The expected values are the note's hand examples (8, the Brownian bridge; 7, the arithmetic
Asian and its control; 9, a barrier watched on dates; 10, a digital's delta), the closed
forms of 17.4a, which each estimate must cover within 17.3's fixed 99.99 % band, and the
identities that hold path by path on the same numbers (in + out = vanilla, the compound
parity).
"""

from __future__ import annotations

import math
from datetime import date
from typing import Any

import numpy as np
import pytest

from qrlab.core.errors import ValidationError
from qrlab.derivatives import (
    Asian,
    Average,
    Barrier,
    BarrierKind,
    CashDividends,
    Compound,
    DayCount,
    Digital,
    DigitalKind,
    DividendYield,
    ExerciseStyle,
    FlatRate,
    Lookback,
    LookbackStrike,
    Market,
    OptionContract,
    OptionType,
    ZeroCurve,
    asset_or_nothing_value,
    black_scholes,
    bridge_extreme,
    bridge_survival,
    cash_or_nothing_value,
    contract_seed,
    exotic_monte_carlo_value,
    exotic_value,
    geometric_asian_value,
    monte_carlo_value,
)
from qrlab.derivatives.monte_carlo import MAX_CELLS

CALL, PUT = OptionType.CALL, OptionType.PUT
TODAY = date(2026, 1, 2)
EXPIRY = date(2027, 1, 2)  # one year under ACT/365F
LEVEL = 0.9999  # 17.3's fixed band


def _market(**changes: Any) -> Market:
    args: dict[str, Any] = {"valuation_date": TODAY, "spot": 100.0, "volatility": 0.20,
                            "rates": FlatRate(0.05), "dividends": None,
                            "day_count": DayCount.ACT_365F}  # fmt: skip
    args.update(changes)
    return Market(**args)


def _contract(kind: OptionType = CALL, strike: float = 100.0, **changes: Any) -> OptionContract:
    args: dict[str, Any] = {"option_type": kind, "style": ExerciseStyle.EUROPEAN,
                            "strike": strike, "expiry": EXPIRY, "underlying": "x",
                            "currency": "USD"}  # fmt: skip
    args.update(changes)
    return OptionContract(**args)


def _mc(contract: OptionContract, market: Market, **changes: Any) -> Any:
    args: dict[str, Any] = {"paths": 65_536, "generator": "pseudo", "antithetic": True,
                            "control_variate": True, "replications": None, "seed": 17}  # fmt: skip
    args.update(changes)
    return exotic_monte_carlo_value(contract, market, **args)


# Hand example 8: the Brownian bridge ---------------------------------------------------------


def test_the_bridge_crossing_by_hand() -> None:
    variance = 0.09 / 250
    survival = bridge_survival(np.log([90.0]), np.log([88.0]), math.log(85.0), variance,
                               down=True)  # fmt: skip
    assert 1.0 - survival[0] == pytest.approx(1.6465e-5, rel=1e-4)
    # an up barrier is the mirror image: 1/90 and 1/88 against 1/85
    up = bridge_survival(np.log([1 / 90]), np.log([1 / 88]), math.log(1 / 85), variance,
                         down=False)  # fmt: skip
    assert up[0] == pytest.approx(survival[0], abs=1e-15)
    # an end at or beyond the barrier has crossed for sure
    crossed = bridge_survival(np.log([90.0, 85.0, 84.0]), np.log([85.0, 90.0, 90.0]),
                              math.log(85.0), variance, down=True)  # fmt: skip
    assert crossed.tolist() == [0.0, 0.0, 0.0]


def test_the_bridge_extreme_by_hand() -> None:
    variance = 0.09 / 250
    top = bridge_extreme(np.log([100.0]), np.log([102.0]), variance, np.array([0.5]),
                         maximum=True)  # fmt: skip
    assert top[0] == pytest.approx(102.513866, abs=1e-6)
    bottom = bridge_extreme(np.log([100.0]), np.log([102.0]), variance, np.array([0.5]),
                            maximum=False)  # fmt: skip
    assert bottom[0] == pytest.approx(100 * 102 / top[0], rel=1e-12)  # the mirror
    # U = 1 is the larger end; the extreme is beyond both ends
    edge = bridge_extreme(np.log([100.0]), np.log([102.0]), variance, np.array([1.0]),
                          maximum=True)  # fmt: skip
    assert edge[0] == pytest.approx(102.0, rel=1e-14)


def test_the_bridge_maximum_has_its_distribution() -> None:
    # From 0 to 0 the maximum m has P(M > m) = exp(-2 m^2 / v): U = exp(-2 m^2 / v) gives m.
    v = 0.04
    levels = np.array([0.01, 0.1, 0.3])
    u = np.exp(-2 * levels**2 / v)
    top = bridge_extreme(np.zeros(3), np.zeros(3), v, u, maximum=True)
    assert np.log(top) == pytest.approx(levels, rel=1e-12)


# Digitals and hand example 10 ----------------------------------------------------------------


@pytest.mark.parametrize("kind", [DigitalKind.CASH, DigitalKind.ASSET])
@pytest.mark.parametrize("option", [CALL, PUT])
def test_a_digital_covers_its_closed_form(kind: DigitalKind, option: OptionType) -> None:
    payoff = Digital(kind, 10.0 if kind is DigitalKind.CASH else None)
    contract = _contract(option, 105.0, payoff=payoff)
    market = _market(dividends=DividendYield(0.02))
    exact = exotic_value(contract, market)
    value = _mc(contract, market)
    assert value.price.covers(exact.price, LEVEL)
    assert value.delta.estimator == value.vega.estimator == "likelihood_ratio"
    assert value.delta.covers(exact.delta, LEVEL)
    assert value.vega.covers(exact.vega, LEVEL)
    assert value.control == "terminal"


def test_the_pathwise_delta_of_a_digital_is_zero() -> None:
    # Hand example 10: d/dS of A e^{-rT} 1{S_T > K} is 0 on every path, so the pathwise
    # estimator is 0 while the delta is not; the likelihood ratio covers it.
    contract = _contract(strike=105.0, payoff=Digital(DigitalKind.CASH, 10.0))
    market = _market()
    exact = exotic_value(contract, market)
    z = np.random.default_rng(3).standard_normal(100_000)
    terminal = 100 * np.exp((0.05 - 0.02) + 0.2 * z)
    pathwise = np.zeros_like(terminal)  # the derivative of the indicator, path by path
    assert float(np.mean(pathwise)) == 0.0
    assert exact.delta > 0.15
    value = _mc(contract, market)
    assert value.delta.covers(exact.delta, LEVEL)


def test_a_digital_takes_cash_dividends_escrowed() -> None:
    contract = _contract(strike=95.0, payoff=Digital(DigitalKind.CASH, 1.0))
    market = _market(dividends=CashDividends(((date(2026, 7, 2), 2.0),)))
    assert _mc(contract, market).price.covers(exotic_value(contract, market).price, LEVEL)


def test_a_digital_follows_the_curve() -> None:
    curve = ZeroCurve((0.5, 2.0), (0.02, 0.06), below_first="flat")
    contract = _contract(payoff=Digital(DigitalKind.ASSET))
    market = _market(rates=curve)
    assert _mc(contract, market).price.covers(exotic_value(contract, market).price, LEVEL)


# Asian options and hand example 7 ------------------------------------------------------------


def test_the_arithmetic_asian_and_its_geometric_control() -> None:
    contract = _contract(payoff=Asian(Average.ARITHMETIC, 12))
    market = _market()
    plain = _mc(contract, market, paths=400_000, antithetic=False, control_variate=False)
    controlled = _mc(contract, market, paths=400_000, antithetic=False)
    assert controlled.control == "geometric"
    assert plain.price.standard_error == pytest.approx(0.0135, rel=0.05)
    assert controlled.price.standard_error == pytest.approx(0.00038, rel=0.1)
    joint = math.hypot(controlled.price.standard_error, 0.00038)
    assert abs(controlled.price.value - 6.15575) < 4 * joint
    assert 1_000 < controlled.price.variance_ratio < 1_700
    assert controlled.control_correlation == pytest.approx(0.99961, abs=1e-4)
    # the geometric average's call is the floor (5.940200), and the control's closed form
    assert controlled.price.value > 5.940200 + 0.2
    assert controlled.control_mean == pytest.approx(5.940200, abs=1e-6)
    assert controlled.diagnostics["control"].covers(5.940200, LEVEL)
    # the simulated average against its exact mean, 102.755971
    assert controlled.diagnostics["average"].covers(102.755971, LEVEL)


@pytest.mark.parametrize("option", [CALL, PUT])
def test_a_geometric_asian_covers_its_closed_form(option: OptionType) -> None:
    contract = _contract(option, payoff=Asian(Average.GEOMETRIC, 12))
    market = _market()
    exact = exotic_value(contract, market)
    value = _mc(contract, market)
    assert value.control == "terminal"
    assert value.delta.estimator == value.vega.estimator == "bump"
    assert value.price.covers(exact.price, LEVEL)
    assert value.delta.covers(exact.delta, LEVEL)
    assert value.vega.covers(exact.vega, LEVEL)


def test_an_asian_follows_the_curve() -> None:
    curve = ZeroCurve((0.25, 1.0), (0.02, 0.05), below_first="flat")
    contract = _contract(payoff=Asian(Average.GEOMETRIC, 4))
    market = _market(rates=curve)
    exact = geometric_asian_value(CALL, spot=100.0, strike=100.0,
                                  times=np.array([0.25, 0.5, 0.75, 1.0]), expiry=1.0,
                                  discount=curve.discount, dividend_yield=0.0,
                                  volatility=0.2)  # fmt: skip
    assert _mc(contract, market).price.covers(exact, LEVEL)
    arithmetic = _contract(payoff=Asian(Average.ARITHMETIC, 4))
    assert _mc(arithmetic, market).control_mean == pytest.approx(exact, abs=1e-12)


# Barriers and hand example 9 -----------------------------------------------------------------

_NINE = {"spot": 100.0, "volatility": 0.30, "rates": FlatRate(0.10)}
_NINE_EXPIRY = date(2026, 3, 16)  # 73 days: 0.2 years


@pytest.mark.parametrize(("kind", "option", "level", "strike"), [
    (BarrierKind.DOWN_AND_OUT, CALL, 85.0, 100.0),
    (BarrierKind.DOWN_AND_IN, CALL, 85.0, 100.0),
    (BarrierKind.UP_AND_OUT, PUT, 115.0, 100.0),
    (BarrierKind.UP_AND_IN, CALL, 115.0, 95.0),
    (BarrierKind.DOWN_AND_OUT, PUT, 90.0, 100.0),
])  # fmt: skip
def test_a_continuous_barrier_by_the_bridge(kind: BarrierKind, option: OptionType, level: float,
                                            strike: float) -> None:  # fmt: skip
    contract = _contract(option, strike, barrier=Barrier(kind, level))
    market = _market(**_NINE)
    exact = exotic_value(contract, market)
    value = _mc(contract, market)
    assert value.delta.estimator == "bump"
    assert value.price.covers(exact.price, LEVEL)
    assert value.delta.covers(exact.delta, LEVEL)
    assert value.vega.covers(exact.vega, LEVEL)


def test_in_plus_out_is_the_vanilla_on_the_same_numbers() -> None:
    market = _market(**_NINE)
    common: dict[str, Any] = {"antithetic": False, "control_variate": False}
    out = _mc(_contract(barrier=Barrier(BarrierKind.DOWN_AND_OUT, 85.0)), market, **common)
    knock_in = _mc(_contract(barrier=Barrier(BarrierKind.DOWN_AND_IN, 85.0)), market, **common)
    vanilla = monte_carlo_value(_contract(), market, paths=65_536, generator="pseudo",
                                replications=None, seed=17, **common)  # fmt: skip
    assert out.price.value + knock_in.price.value == pytest.approx(vanilla.price.value,
                                                                    rel=1e-12)  # fmt: skip


def test_a_knock_in_rebate_by_the_bridge() -> None:
    contract = _contract(barrier=Barrier(BarrierKind.DOWN_AND_IN, 85.0, rebate=3.0))
    market = _market(**_NINE)
    assert _mc(contract, market).price.covers(exotic_value(contract, market).price, LEVEL)


def test_a_barrier_on_one_date_is_a_pair_of_digitals() -> None:
    # Watched at expiry only, a down-and-out call struck below its barrier pays
    # (S_T - K) 1{S_T > H}: an asset digital at H less K cash digitals at H, exactly.
    market = _market(**_NINE)
    contract = _contract(
        strike=80.0,
        expiry=_NINE_EXPIRY,
        barrier=Barrier(BarrierKind.DOWN_AND_OUT, 85.0, monitoring=1),
    )
    t = market.time_to(_NINE_EXPIRY)
    args = {"spot": 100.0, "strike": 85.0, "time": t, "rate": 0.10, "dividend_yield": 0.0,
            "volatility": 0.30}  # fmt: skip
    exact = (asset_or_nothing_value(CALL, **args)
             - cash_or_nothing_value(CALL, amount=80.0, **args))  # fmt: skip
    value = _mc(contract, market)
    assert value.delta.estimator == value.vega.estimator == "likelihood_ratio"
    assert value.price.covers(exact, LEVEL)
    pair = [
        _contract(strike=85.0, expiry=_NINE_EXPIRY, payoff=Digital(DigitalKind.ASSET)),
        _contract(strike=85.0, expiry=_NINE_EXPIRY, payoff=Digital(DigitalKind.CASH, 80.0)),
    ]
    values = [exotic_value(p, market) for p in pair]
    assert value.delta.covers(values[0].delta - values[1].delta, LEVEL)
    assert value.vega.covers(values[0].vega - values[1].vega, LEVEL)
    # a rebate paid at the hit, here at expiry: a cash put struck at the barrier
    rebate = _contract(strike=80.0, expiry=_NINE_EXPIRY,
                       barrier=Barrier(BarrierKind.DOWN_AND_OUT, 85.0, rebate=5.0,
                                       monitoring=1))  # fmt: skip
    extra = cash_or_nothing_value(PUT, amount=5.0, **args)
    assert _mc(rebate, market).price.covers(exact + extra, LEVEL)


def test_hand_example_nine_watched_on_fifty_dates() -> None:
    market = _market(**_NINE)
    weekly = _contract(
        expiry=_NINE_EXPIRY, barrier=Barrier(BarrierKind.DOWN_AND_OUT, 85.0, monitoring=50)
    )
    continuous = exotic_value(_contract(expiry=_NINE_EXPIRY,
                                        barrier=Barrier(BarrierKind.DOWN_AND_OUT, 85.0)),
                              market).price  # fmt: skip
    bgk = exotic_value(weekly, market)
    vanilla = black_scholes(_contract(expiry=_NINE_EXPIRY), market).price
    value = _mc(weekly, market, paths=160_000)
    assert continuous == pytest.approx(6.307575, abs=1e-6)
    assert bgk.price == pytest.approx(6.322282, abs=1e-6)
    assert vanilla == pytest.approx(6.344113, abs=1e-6)
    assert bgk.approximation
    # The discrete knock-out is worth more than the continuous one, less than the vanilla
    # (the estimate, not its band: the gaps are 2 and 1.5 standard errors here).
    assert continuous < value.price.value < vanilla
    # BGK closes most of the gap: within the band of the exact estimate.
    assert value.price.covers(bgk.price, LEVEL)


def _brute_up_and_out(rebate: float, dates: int, paths: int) -> tuple[float, float]:
    """Value the up-and-out call of the test below step by step in time: a check apart."""
    rng = np.random.default_rng(3)
    dt = 1.0 / dates
    x = np.full(paths, math.log(100.0))
    alive = np.ones(paths, dtype=bool)
    paid = np.zeros(paths)
    for i in range(1, dates + 1):
        x = x + (0.10 - 0.045) * dt + 0.3 * math.sqrt(dt) * rng.standard_normal(paths)
        hit = alive & (x >= math.log(120.0))
        paid[hit] = rebate * math.exp(-0.10 * i * dt)
        alive &= ~hit
    paid[alive] = math.exp(-0.10) * np.maximum(np.exp(x[alive]) - 100.0, 0.0)
    return float(paid.mean()), float(paid.std() / math.sqrt(paths))


def test_a_discrete_knock_in_plus_out_and_its_rebate_at_the_hit() -> None:
    market = _market(**_NINE)
    out = _contract(barrier=Barrier(BarrierKind.UP_AND_OUT, 120.0, rebate=2.0, monitoring=12))
    value = _mc(out, market)
    brute, error = _brute_up_and_out(2.0, 12, 200_000)
    assert abs(value.price.value - brute) < 4 * math.hypot(value.price.standard_error, error)
    # BGK is an approximation, and a poor one here: an up-and-out call struck below its
    # barrier pays most next to it. At 12 dates it is 0.10 above the exact value, more than
    # ten standard errors; at 52 the gap is a third of that.
    gaps = []
    for dates in (12, 52):
        contract = _contract(barrier=Barrier(BarrierKind.UP_AND_OUT, 120.0, rebate=2.0,
                                             monitoring=dates))  # fmt: skip
        gaps.append(exotic_value(contract, market).price - _mc(contract, market).price.value)
    assert gaps[0] > 10 * value.price.standard_error
    assert 0 < gaps[1] < gaps[0] / 2
    knock_in = _contract(barrier=Barrier(BarrierKind.UP_AND_IN, 120.0, monitoring=12))
    plain = _contract(barrier=Barrier(BarrierKind.UP_AND_OUT, 120.0, monitoring=12))
    common: dict[str, Any] = {"antithetic": False, "control_variate": False}
    pair = [_mc(knock_in, market, **common).price, _mc(plain, market, **common).price]
    # On the same 12 dates the pair's sum is the vanilla payoff path by path; its error is
    # at most the sum of the two errors.
    total = pair[0].value + pair[1].value
    vanilla = black_scholes(_contract(), market).price
    assert abs(total - vanilla) < 4 * (pair[0].standard_error + pair[1].standard_error)


# Lookbacks ---------------------------------------------------------------------------------

_FLOATING = {"spot": 120.0, "volatility": 0.30, "rates": FlatRate(0.10),
             "dividends": DividendYield(0.04)}  # fmt: skip
_HALF = date(2026, 7, 3)  # 182 days


@pytest.mark.parametrize(("option", "strike", "payoff", "market"), [
    (CALL, 100.0, Lookback(LookbackStrike.FLOATING), _FLOATING),
    (PUT, 125.0, Lookback(LookbackStrike.FLOATING), _FLOATING),
    (CALL, 105.0, Lookback(LookbackStrike.FIXED, 100.0), {"volatility": 0.30,
                                                         "rates": FlatRate(0.10)}),
    (PUT, 95.0, Lookback(LookbackStrike.FIXED, 100.0), {"volatility": 0.30,
                                                       "rates": FlatRate(0.10)}),
])  # fmt: skip
def test_a_continuous_lookback_by_the_bridge(
    option: OptionType, strike: float, payoff: Lookback, market: dict[str, Any]
) -> None:
    contract = _contract(option, strike, expiry=_HALF, payoff=payoff)
    where = _market(**market)
    exact = exotic_value(contract, where)
    value = _mc(contract, where)
    assert value.delta.estimator == value.vega.estimator == "bump"
    assert value.price.covers(exact.price, LEVEL)
    assert value.delta.covers(exact.delta, LEVEL)
    assert value.vega.covers(exact.vega, LEVEL)


def test_a_lookback_watched_on_dates() -> None:
    market = _market(volatility=0.30, rates=FlatRate(0.10))
    fixed = Lookback(LookbackStrike.FIXED, 100.0, monitoring=26)
    contract = _contract(strike=105.0, expiry=_HALF, payoff=fixed)
    continuous = exotic_value(_contract(strike=105.0, expiry=_HALF,
                                        payoff=Lookback(LookbackStrike.FIXED, 100.0)),
                              market).price  # fmt: skip
    value = _mc(contract, market)
    assert value.delta.estimator == "bump"
    assert value.price.interval(LEVEL)[1] < continuous  # fewer dates, a lower maximum
    # watched at expiry only, with the extreme at today's spot, it is the vanilla call
    once = _contract(
        strike=105.0, expiry=_HALF, payoff=Lookback(LookbackStrike.FIXED, 100.0, monitoring=1)
    )
    vanilla = black_scholes(_contract(strike=105.0, expiry=_HALF), market)
    assert _mc(once, market).price.covers(vanilla.price, LEVEL)


# Compound options ------------------------------------------------------------------------------

_GESKE = {"spot": 500.0, "volatility": 0.35, "rates": FlatRate(0.08),
          "dividends": DividendYield(0.03)}  # fmt: skip
_T1, _T2 = date(2026, 4, 3), date(2026, 7, 3)  # 91 and 182 days


@pytest.mark.parametrize("option", [CALL, PUT])
@pytest.mark.parametrize("underlying", [CALL, PUT])
def test_a_compound_in_two_stages(option: OptionType, underlying: OptionType) -> None:
    payoff = Compound(underlying, 520.0 if underlying is CALL else 480.0, _T2)
    contract = _contract(option, 50.0, expiry=_T1, payoff=payoff)
    market = _market(**_GESKE)
    exact = exotic_value(contract, market)
    value = _mc(contract, market)
    assert value.delta.estimator == "bump"
    assert value.price.covers(exact.price, LEVEL)
    assert value.delta.covers(exact.delta, LEVEL)
    assert value.vega.covers(exact.vega, LEVEL)


def test_the_compound_parity_on_the_same_numbers() -> None:
    market = _market(**_GESKE)
    common: dict[str, Any] = {"antithetic": False, "control_variate": False}
    payoff = Compound(CALL, 520.0, _T2)
    calls = _mc(_contract(CALL, 50.0, expiry=_T1, payoff=payoff), market, **common)
    puts = _mc(_contract(PUT, 50.0, expiry=_T1, payoff=payoff), market, **common)
    underlying = black_scholes(_contract(strike=520.0, expiry=_T2), market).price
    parity = underlying - 50.0 * math.exp(-0.08 * market.time_to(_T1))
    difference = calls.price.value - puts.price.value
    error = math.hypot(calls.price.standard_error, puts.price.standard_error)
    assert abs(difference - parity) < 4 * error


# Generators, seeds and settings --------------------------------------------------------------


def test_sobol_points_and_their_scramblings() -> None:
    contract = _contract(payoff=Asian(Average.ARITHMETIC, 12))
    market = _market()
    value = _mc(contract, market, paths=4096, generator="sobol", replications=16,
                antithetic=False)  # fmt: skip
    assert value.price.degrees_of_freedom == 15
    reference = _mc(contract, market, paths=200_000, antithetic=False)
    joint = math.hypot(value.price.standard_error, reference.price.standard_error)
    assert abs(value.price.value - reference.price.value) < 5 * joint
    lookback = _contract(strike=105.0, expiry=_HALF, payoff=Lookback(LookbackStrike.FIXED,
                                                                     100.0))  # fmt: skip
    where = _market(volatility=0.30, rates=FlatRate(0.10))
    sobol = _mc(lookback, where, paths=4096, generator="sobol", replications=16)
    assert sobol.price.covers(exotic_value(lookback, where).price, LEVEL)


def test_the_same_seed_gives_the_same_value() -> None:
    contract = _contract(payoff=Asian(Average.ARITHMETIC, 4))
    market = _market()
    one = _mc(contract, market, paths=4096, seed=contract_seed(5, "a"))
    two = _mc(contract, market, paths=4096, seed=contract_seed(5, "a"))
    three = _mc(contract, market, paths=4096, seed=contract_seed(5, "b"))
    assert one == two
    assert one.price.value != three.price.value
    assert one.time == pytest.approx(1.0)
    assert one.days_per_year == 365


def test_a_barrier_holds_the_zero_rate_at_expiry_on_a_curve() -> None:
    curve = ZeroCurve((0.5, 2.0), (0.02, 0.06), below_first="flat")
    contract = _contract(barrier=Barrier(BarrierKind.DOWN_AND_OUT, 85.0))
    market = _market(rates=curve)
    assert _mc(contract, market).price.covers(exotic_value(contract, market).price, LEVEL)


def test_refusals() -> None:
    market = _market()
    cash = _market(dividends=CashDividends(((date(2026, 7, 2), 2.0),)))
    for contract, where, message in [
        (_contract(), market, "monte_carlo_value"),
        (_contract(barrier=Barrier(BarrierKind.DOWN_AND_OUT, 85.0, rebate=1.0)), market,
         "rebate paid at the hit"),
        (_contract(payoff=Asian(Average.ARITHMETIC, 4)), cash, "cash dividends"),
        (_contract(barrier=Barrier(BarrierKind.DOWN_AND_OUT, 120.0)), market, "already"),
        (_contract(payoff=Lookback(LookbackStrike.FIXED, 90.0)), market, "running maximum"),
        (_contract(PUT, payoff=Lookback(LookbackStrike.FIXED, 110.0)), market,
         "running minimum"),
        (_contract(expiry=TODAY, payoff=Digital(DigitalKind.ASSET)), market, "after"),
        (_contract(payoff=Asian(Average.ARITHMETIC, 600)), market, "above the limit"),
        (_contract(style=ExerciseStyle.AMERICAN, barrier=Barrier(BarrierKind.DOWN_AND_OUT,
                                                                 85.0)), market, "tree or a grid"),
        (_contract(payoff=Digital(DigitalKind.ASSET)),
         _market(spot=1.0, dividends=CashDividends(((date(2026, 7, 2), 2.0),))), "above zero"),
    ]:  # fmt: skip
        with pytest.raises(ValidationError, match=message):
            _mc(contract, where, paths=MAX_CELLS // 512)
    with pytest.raises(ValidationError, match="at least 1024 paths"):
        _mc(_contract(payoff=Digital(DigitalKind.ASSET)), market, paths=100)
    with pytest.raises(ValidationError, match="replications"):
        _mc(_contract(payoff=Digital(DigitalKind.ASSET)), market, generator="sobol")


def test_the_vanilla_methods_name_exotic_monte_carlo() -> None:
    market = _market()
    with pytest.raises(ValidationError, match="exotic_monte_carlo_value"):
        monte_carlo_value(_contract(payoff=Asian(Average.ARITHMETIC, 4)), market, paths=4096,
                          generator="pseudo", antithetic=False, control_variate=False,
                          replications=None, seed=1)  # fmt: skip
    with pytest.raises(ValidationError, match="exotic_monte_carlo_value"):
        monte_carlo_value(_contract(barrier=Barrier(BarrierKind.DOWN_AND_OUT, 85.0)), market,
                          paths=4096, generator="pseudo", antithetic=False,
                          control_variate=False, replications=None, seed=1)  # fmt: skip
