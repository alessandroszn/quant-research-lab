"""Exotic options in closed form (design note 17.4, step 17.4a).

The expected values are the note's hand examples: Haug's printed values where they were
matched to every printed digit, the analytic special cases of each formula (one fixing is a
vanilla option, M(0, 0; rho) = 1/4 + asin(rho)/(2 pi)), and each payoff's identities (the
digital parities, the Asian and compound parities, the lookback bounds). QuantLib's engines
are in ``test_against_quantlib.py``.
"""

from __future__ import annotations

import math
from datetime import date
from typing import Any

import numpy as np
import pytest
from scipy import integrate
from scipy.stats import norm

from qrlab.core.errors import ValidationError
from qrlab.derivatives import (
    BGK_BETA,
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
    barrier_value,
    bgk_level,
    bivariate_normal,
    black_scholes,
    bsm_value,
    cash_or_nothing_value,
    compound_critical_spot,
    compound_value,
    exotic_value,
    geometric_asian_value,
    kemna_vorst_value,
    lookback_value,
    monte_carlo_value,
    pde_value,
    tree_value,
)

CALL, PUT = OptionType.CALL, OptionType.PUT
TODAY = date(2026, 1, 2)
EXPIRY = date(2027, 1, 2)  # one year under ACT/365F
LATER = date(2027, 7, 3)  # 1.5 years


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


# The bivariate normal ------------------------------------------------------------------------


@pytest.mark.parametrize("rho", [-0.999, -0.9, -0.5, -0.1, 0.0, 0.2, 0.6, 0.8, 0.95, 0.9999])
def test_the_bivariate_normal_at_the_origin(rho: float) -> None:
    assert bivariate_normal(0.0, 0.0, rho) == pytest.approx(
        0.25 + math.asin(rho) / (2 * math.pi), abs=1e-15
    )


@pytest.mark.parametrize("rho", [-0.95, -0.4, 0.3, 0.7, 0.93])
@pytest.mark.parametrize(("a", "b"), [(0.3, -0.2), (-1.5, 2.0), (2.5, 2.5), (-3.0, -0.5)])
def test_the_bivariate_normal_identities(a: float, b: float, rho: float) -> None:
    assert bivariate_normal(a, b, rho) == pytest.approx(bivariate_normal(b, a, rho), abs=1e-15)
    total = bivariate_normal(a, b, rho) + bivariate_normal(a, -b, -rho)
    assert total == pytest.approx(norm.cdf(a), abs=1e-14)


def test_the_bivariate_normal_limits() -> None:
    assert bivariate_normal(0.4, -0.7, 0.0) == pytest.approx(norm.cdf(0.4) * norm.cdf(-0.7))
    assert bivariate_normal(0.4, -0.7, 1.0) == pytest.approx(norm.cdf(-0.7), abs=1e-15)
    assert bivariate_normal(0.4, -0.7, -1.0) == pytest.approx(0.0, abs=1e-15)
    assert bivariate_normal(0.4, 0.7, -1.0) == pytest.approx(norm.cdf(0.4) + norm.cdf(0.7) - 1)
    assert bivariate_normal(math.inf, 0.3, 0.5) == pytest.approx(norm.cdf(0.3))
    assert bivariate_normal(-math.inf, 0.3, 0.5) == 0.0
    with pytest.raises(ValidationError, match="correlation"):
        bivariate_normal(0.0, 0.0, 1.5)


# 1 and 2. Digital options ---------------------------------------------------------------------


def test_haugs_digitals() -> None:
    cash = cash_or_nothing_value(PUT, spot=100, strike=80, time=0.75, rate=0.06,
                                 dividend_yield=0.06, volatility=0.35, amount=10)  # fmt: skip
    assert cash == pytest.approx(2.671046, abs=5e-7)  # Haug 2.6710
    asset = asset_or_nothing_value(PUT, spot=70, strike=65, time=0.5, rate=0.07,
                                   dividend_yield=0.05, volatility=0.27)  # fmt: skip
    assert asset == pytest.approx(20.206947, abs=5e-7)  # Haug 20.2069


@pytest.mark.parametrize(("q", "sigma"), [(0.0, 0.2), (0.03, 0.45), (-0.01, 0.1)])
def test_the_digital_parities(q: float, sigma: float) -> None:
    args: dict[str, Any] = {"spot": 100.0, "strike": 95.0, "time": 0.8, "rate": 0.04,
                            "dividend_yield": q, "volatility": sigma}  # fmt: skip
    cash = [cash_or_nothing_value(k, **args, amount=7.0) for k in (CALL, PUT)]
    assert sum(cash) == pytest.approx(7.0 * math.exp(-0.032), abs=1e-14)
    asset = [asset_or_nothing_value(k, **args) for k in (CALL, PUT)]
    assert sum(asset) == pytest.approx(100.0 * math.exp(-q * 0.8), abs=1e-12)
    one = cash_or_nothing_value(CALL, **args, amount=1.0)
    assert asset[0] - 95.0 * one == pytest.approx(bsm_value(CALL, **args).price, abs=1e-12)
    assert asset[1] - 95.0 * cash_or_nothing_value(PUT, **args, amount=1.0) == pytest.approx(
        -bsm_value(PUT, **args).price, abs=1e-12
    )


# 3 and 4. Geometric Asian options ------------------------------------------------------------


def test_kemna_vorst() -> None:
    value = kemna_vorst_value(PUT, spot=80, strike=85, time=0.25, rate=0.05,
                              dividend_yield=-0.03, volatility=0.20)  # fmt: skip
    assert value == pytest.approx(4.692221, abs=5e-7)  # Haug 4.6922


def _monthly(n: int = 12, rate: float = 0.05) -> float:
    times = np.arange(1, n + 1) / n
    return geometric_asian_value(CALL, spot=100, strike=100, times=times, expiry=1.0,
                                 discount=FlatRate(rate).discount, dividend_yield=0.0,
                                 volatility=0.20)  # fmt: skip


def test_the_discrete_geometric_asian_by_hand() -> None:
    # mean time 6.5/12; variance of ln G = 0.04/144 * 650/12 = 0.0150463
    times = np.arange(1, 13) / 12
    mean = math.log(100) + (0.05 - 0.02) * times.mean()
    var = 0.04 / 144 * 650 / 12
    d1 = (mean - math.log(100) + var) / math.sqrt(var)
    by_hand = math.exp(-0.05) * (math.exp(mean + var / 2) * norm.cdf(d1)
                                 - 100 * norm.cdf(d1 - math.sqrt(var)))  # fmt: skip
    assert _monthly() == pytest.approx(by_hand, abs=1e-13)
    assert _monthly() == pytest.approx(5.940200, abs=5e-7)  # QuantLib 5.940200


def test_one_fixing_is_the_vanilla_option() -> None:
    for kind in (CALL, PUT):
        one = geometric_asian_value(kind, spot=100, strike=95, times=np.array([0.7]), expiry=0.7,
                                    discount=FlatRate(0.03).discount, dividend_yield=0.01,
                                    volatility=0.3)  # fmt: skip
        vanilla = bsm_value(kind, spot=100, strike=95, time=0.7, rate=0.03, dividend_yield=0.01,
                            volatility=0.3)  # fmt: skip
        assert one == pytest.approx(vanilla.price, abs=1e-12)


def test_many_fixings_tend_to_kemna_vorst() -> None:
    times = np.arange(1, 20_001) / 20_000
    discrete = geometric_asian_value(CALL, spot=100, strike=100, times=times, expiry=1.0,
                                     discount=FlatRate(0.05).discount, dividend_yield=0.0,
                                     volatility=0.2)  # fmt: skip
    continuous = kemna_vorst_value(CALL, spot=100, strike=100, time=1.0, rate=0.05,
                                   dividend_yield=0.0, volatility=0.2)  # fmt: skip
    assert discrete == pytest.approx(continuous, abs=1e-3)


def test_the_geometric_asian_parity_and_the_curve() -> None:
    curve = ZeroCurve((0.25, 1.0), (0.02, 0.05), below_first="flat")
    times = np.array([0.25, 0.5, 0.75, 1.0])
    args: dict[str, Any] = {"spot": 100.0, "strike": 98.0, "times": times, "expiry": 1.0,
                            "discount": curve.discount, "dividend_yield": 0.01,
                            "volatility": 0.25}  # fmt: skip
    call, put = (geometric_asian_value(k, **args) for k in (CALL, PUT))
    log_mean = math.log(100) + np.mean([-math.log(curve.discount(t)) - 0.01 * t - 0.03125 * t
                                        for t in times])  # fmt: skip
    var = 0.0625 / 16 * float(np.minimum.outer(times, times).sum())
    forward = math.exp(log_mean + var / 2)
    assert call - put == pytest.approx(curve.discount(1.0) * (forward - 98.0), abs=1e-12)


# 5. Lookbacks (QuantLib agrees to the sixth decimal; Haug's print is not confirmed) -----------


def test_the_lookbacks_on_the_recalled_inputs() -> None:
    floating = lookback_value(CALL, LookbackStrike.FLOATING, spot=120, extreme=100,
                              strike=None, time=0.5, rate=0.10, dividend_yield=0.04,
                              volatility=0.30)  # fmt: skip
    assert floating == pytest.approx(26.284160, abs=5e-7)
    fixed = lookback_value(CALL, LookbackStrike.FIXED, spot=100, extreme=100, strike=105,
                           time=0.5, rate=0.10, dividend_yield=0.0, volatility=0.30)  # fmt: skip
    assert fixed == pytest.approx(15.851199, abs=5e-7)


@pytest.mark.parametrize("q", [0.0, 0.03, 0.08])
def test_the_lookback_bounds(q: float) -> None:
    args: dict[str, Any] = {"spot": 100.0, "time": 0.6, "rate": 0.05, "dividend_yield": q,
                            "volatility": 0.25}  # fmt: skip
    plain = {"spot": 100.0, "time": 0.6, "rate": 0.05, "dividend_yield": q, "volatility": 0.25}
    # a floating call pays S_T - min >= (S_T - m0)+; a fixed call pays (M - K)+ >= (S_T - K)+
    assert lookback_value(CALL, LookbackStrike.FLOATING, extreme=95, strike=None, **args) >= (
        bsm_value(CALL, strike=95, **plain).price
    )
    assert lookback_value(PUT, LookbackStrike.FLOATING, extreme=104, strike=None, **args) >= (
        bsm_value(PUT, strike=104, **plain).price
    )
    for strike in (90.0, 110.0):
        assert lookback_value(CALL, LookbackStrike.FIXED, extreme=102, strike=strike,
                              **args) >= bsm_value(CALL, strike=strike, **plain).price  # fmt: skip
        assert lookback_value(PUT, LookbackStrike.FIXED, extreme=97, strike=strike,
                              **args) >= bsm_value(PUT, strike=strike, **plain).price  # fmt: skip


def test_a_fixed_lookback_is_continuous_across_its_extreme() -> None:
    def value(strike: float, kind: OptionType = CALL, extreme: float = 104.0) -> float:
        return lookback_value(kind, LookbackStrike.FIXED, spot=100, extreme=extreme,
                              strike=strike, time=0.5, rate=0.05, dividend_yield=0.02,
                              volatility=0.3)  # fmt: skip

    assert value(104.0 - 1e-9) == pytest.approx(value(104.0 + 1e-9), abs=1e-7)
    assert value(97.0 - 1e-9, PUT, 97.0) == pytest.approx(value(97.0 + 1e-9, PUT, 97.0), abs=1e-7)


@pytest.mark.parametrize("kind", [CALL, PUT])
@pytest.mark.parametrize("strike_kind", [LookbackStrike.FLOATING, LookbackStrike.FIXED])
def test_a_lookback_without_carry_is_the_limit(kind: OptionType,
                                               strike_kind: LookbackStrike) -> None:  # fmt: skip
    extreme = 96.0 if (kind is CALL) == (strike_kind is LookbackStrike.FLOATING) else 103.0
    strike = None if strike_kind is LookbackStrike.FLOATING else 100.0

    def value(q: float) -> float:
        return lookback_value(kind, strike_kind, spot=100, extreme=extreme, strike=strike,
                              time=0.5, rate=0.04, dividend_yield=q, volatility=0.3)  # fmt: skip

    at_zero = value(0.04)  # b = r - q = 0: the formula's 0/0, by its limit
    # the mean at b = +-e is biased by about 2.2e-9 at e = 1e-5 (measured: it falls as e^2)
    assert at_zero == pytest.approx((value(0.04 - 1e-5) + value(0.04 + 1e-5)) / 2, abs=1e-8)


# 6. Compound options --------------------------------------------------------------------------

GESKE: dict[str, Any] = {"spot": 500.0, "strike": 50.0, "underlying_strike": 520.0,
                         "time": 0.25, "underlying_time": 0.5, "rate": 0.08,
                         "dividend_yield": 0.03, "volatility": 0.35}  # fmt: skip


def test_haugs_compound_option() -> None:
    critical = compound_critical_spot(CALL, **{k: v for k, v in GESKE.items() if k != "spot"})
    assert critical == pytest.approx(538.3165, abs=5e-5)
    # A second route: e^{-r t1} times the integral of (50 - C(S_t1))+ over the normal, by
    # quadrature. It gives 21.19635039435, so Haug's 21.1965 (and QuantLib's 21.196483, whose
    # compound engine uses Drezner's 1978 bivariate normal) are off in the fourth decimal.
    s, v, t1, b = 500.0, 0.35, 0.25, 0.05

    def integrand(z: float) -> float:
        spot = s * math.exp((b - v * v / 2) * t1 + v * math.sqrt(t1) * z)
        inner = bsm_value(CALL, spot=spot, strike=520, time=0.25, rate=0.08,
                          dividend_yield=0.03, volatility=v).price  # fmt: skip
        return max(50.0 - inner, 0.0) * float(norm.pdf(z))

    assert critical is not None
    edge = (math.log(critical / s) - (b - v * v / 2) * t1) / (v * math.sqrt(t1))
    by_quadrature = math.exp(-0.08 * t1) * integrate.quad(integrand, -12, edge, epsabs=1e-13,
                                                          epsrel=1e-13, limit=500)[0]  # fmt: skip
    value = compound_value(PUT, CALL, **GESKE)
    assert value == pytest.approx(by_quadrature, abs=1e-10)
    assert value == pytest.approx(21.19635039, abs=5e-9)


@pytest.mark.parametrize("underlying", [CALL, PUT])
def test_the_compound_parity(underlying: OptionType) -> None:
    call = compound_value(CALL, underlying, **GESKE)
    put = compound_value(PUT, underlying, **GESKE)
    inner = bsm_value(underlying, spot=500, strike=520, time=0.5, rate=0.08,
                      dividend_yield=0.03, volatility=0.35).price  # fmt: skip
    assert call - put == pytest.approx(inner - 50 * math.exp(-0.08 * 0.25), abs=1e-10)
    if underlying is CALL:
        assert call - put == pytest.approx(-3.60182498, abs=5e-9)
    assert call <= inner


def test_a_free_compound_is_its_underlying() -> None:
    args = {**GESKE, "strike": 1e-9}
    inner = bsm_value(CALL, spot=500, strike=520, time=0.5, rate=0.08, dividend_yield=0.03,
                      volatility=0.35).price  # fmt: skip
    assert compound_value(CALL, CALL, **args) == pytest.approx(inner, abs=1e-8)


# 9. Barriers with discrete monitoring ---------------------------------------------------------


def test_bgk_by_hand() -> None:
    assert pytest.approx(0.5825971579390107, abs=1e-15) == BGK_BETA
    shift = math.exp(-BGK_BETA * 0.3 * math.sqrt(0.2 / 50))
    assert bgk_level(85.0, down=True, volatility=0.3, time=0.2, dates=50) == pytest.approx(
        85 * shift
    )
    assert bgk_level(115.0, down=False, volatility=0.3, time=0.2, dates=50) == pytest.approx(
        115 / shift
    )
    value = barrier_value(CALL, BarrierKind.DOWN_AND_OUT, spot=100, strike=100,
                          barrier=85 * shift, time=0.2, rate=0.10, dividend_yield=0.0,
                          volatility=0.3, rebate=0.0)  # fmt: skip
    assert value == pytest.approx(6.322282, abs=5e-7)


# The dated values -------------------------------------------------------------------------------


def test_a_dated_barrier_with_discrete_monitoring_and_a_rebate() -> None:
    market = _market(volatility=0.3, rates=FlatRate(0.10))
    expiry = date(2026, 3, 15)  # 72 days: 0.197 years
    t = 72 / 365
    weekly = _contract(expiry=expiry, barrier=Barrier(BarrierKind.DOWN_AND_OUT, 85.0, rebate=2.0,
                                                      monitoring=10))  # fmt: skip
    value = exotic_value(weekly, market)
    expected = barrier_value(CALL, BarrierKind.DOWN_AND_OUT, spot=100, strike=100,
                             barrier=bgk_level(85.0, down=True, volatility=0.3, time=t, dates=10),
                             time=t, rate=0.10, dividend_yield=0.0, volatility=0.3,
                             rebate=2.0)  # fmt: skip
    assert value.price == pytest.approx(expected, abs=1e-13)
    assert value.approximation
    plain = Barrier(BarrierKind.DOWN_AND_OUT, 85.0)
    continuous = exotic_value(_contract(expiry=expiry, barrier=plain), market)
    assert not continuous.approximation
    dated = Barrier(BarrierKind.DOWN_AND_OUT, 85.0, monitoring=10)
    weekly_plain = exotic_value(_contract(expiry=expiry, barrier=dated), market)
    assert continuous.price < weekly_plain.price  # fewer chances to be knocked out


def test_dated_values_and_their_greeks() -> None:
    market = _market(dividends=DividendYield(0.02))
    digital = _contract(payoff=Digital(DigitalKind.CASH, amount=10.0))
    value = exotic_value(digital, market)
    t, sq = 1.0, 0.2
    d2 = (math.log(1.0) + (0.05 - 0.02 - 0.02) * t) / sq
    assert value.price == pytest.approx(10 * math.exp(-0.05) * norm.cdf(d2), abs=1e-12)
    # the cash digital's delta in closed form: 10 e^{-rT} n(d2) / (S sigma sqrt T)
    assert value.delta == pytest.approx(10 * math.exp(-0.05) * norm.pdf(d2) / (100 * sq),
                                        rel=1e-7)  # fmt: skip
    assert value.vega_per_point == pytest.approx(value.vega / 100)
    assert value.theta_per_day == pytest.approx(value.theta / 365)
    assert value.days_per_year == 365
    asian = exotic_value(_contract(payoff=Asian(Average.GEOMETRIC, 12)), _market())
    assert asian.price == pytest.approx(_monthly(), abs=1e-12)
    assert math.isnan(asian.theta)  # the fixings move with the valuation date
    lookback = exotic_value(
        _contract(strike=95.0, payoff=Lookback(LookbackStrike.FLOATING)), _market()
    )
    assert lookback.price == pytest.approx(
        lookback_value(CALL, LookbackStrike.FLOATING, spot=100, extreme=95, strike=None, time=1.0,
                       rate=0.05, dividend_yield=0.0, volatility=0.2), abs=1e-13)  # fmt: skip
    compound = exotic_value(_contract(strike=5.0, payoff=Compound(CALL, 105.0, LATER)), _market())
    assert compound.price == pytest.approx(
        compound_value(CALL, CALL, spot=100, strike=5.0, underlying_strike=105.0, time=1.0,
                       underlying_time=547 / 365, rate=0.05, dividend_yield=0.0, volatility=0.2),
        abs=1e-12)  # fmt: skip
    vanilla = black_scholes(_contract(), _market())
    for value in (lookback, compound):
        assert value.delta > 0
        assert value.gamma > 0
        assert value.vega > 0
    assert compound.delta < vanilla.delta * 2  # sane: a compound call's delta is bounded


def test_a_digital_with_cash_dividends_is_escrowed() -> None:
    cash = CashDividends(((date(2026, 6, 1), 2.0),))
    value = exotic_value(_contract(payoff=Digital(DigitalKind.ASSET)), _market(dividends=cash))
    escrowed = 100 - 2 * math.exp(-0.05 * 150 / 365)
    expected = asset_or_nothing_value(CALL, spot=escrowed, strike=100, time=1.0, rate=0.05,
                                      dividend_yield=0.0, volatility=0.2)  # fmt: skip
    assert value.price == pytest.approx(expected, abs=1e-12)


def test_a_curve_holds_the_zero_rate_at_expiry_for_paths() -> None:
    curve = ZeroCurve((0.5, 2.0), (0.02, 0.06), below_first="flat")
    contract = _contract(barrier=Barrier(BarrierKind.UP_AND_OUT, 130.0))
    value = exotic_value(contract, _market(rates=curve))
    expected = barrier_value(CALL, BarrierKind.UP_AND_OUT, spot=100, strike=100, barrier=130,
                             time=1.0, rate=curve.zero_rate(1.0), dividend_yield=0.0,
                             volatility=0.2, rebate=0.0)  # fmt: skip
    assert value.price == pytest.approx(expected, abs=1e-13)


# 11. Refusals ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("build", "message"),
    [
        (lambda: Digital(DigitalKind.CASH), "amount"),
        (lambda: Digital(DigitalKind.CASH, amount=-1.0), "amount"),
        (lambda: Digital(DigitalKind.ASSET, amount=1.0), "no amount"),
        (lambda: Asian(Average.GEOMETRIC, 0), "fixing"),
        (lambda: Lookback(LookbackStrike.FIXED), "running extreme"),
        (lambda: Lookback(LookbackStrike.FLOATING, extreme=90.0), "its strike"),
        (lambda: Lookback(LookbackStrike.FIXED, extreme=90.0, monitoring=0), "monitoring"),
        (lambda: Barrier(BarrierKind.DOWN_AND_OUT, 80.0, rebate=-1.0), "rebate"),
        (
            lambda: Barrier(BarrierKind.DOWN_AND_OUT, 80.0, monitoring="daily"),  # type: ignore[arg-type]
            "monitoring",
        ),
        (lambda: Compound(CALL, -1.0, LATER), "strike"),
        (
            lambda: _contract(style=ExerciseStyle.AMERICAN, payoff=Digital(DigitalKind.ASSET)),
            "American",
        ),
        (
            lambda: _contract(
                payoff=Asian(Average.GEOMETRIC, 4), barrier=Barrier(BarrierKind.DOWN_AND_OUT, 80.0)
            ),
            "barrier",
        ),
        (lambda: _contract(payoff=Compound(CALL, 100.0, EXPIRY)), "after"),
    ],
)
def test_contract_refusals(build: Any, message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        build()


def test_value_refusals() -> None:
    market = _market()
    cash = _market(dividends=CashDividends(((date(2026, 6, 1), 1.0),)))
    for contract, where, message in [
        (_contract(), market, "black_scholes"),
        (_contract(payoff=Asian(Average.ARITHMETIC, 12)), market, "Monte Carlo"),
        (_contract(payoff=Lookback(LookbackStrike.FIXED, extreme=101.0, monitoring=52)), market,
         "Monte Carlo"),
        (_contract(payoff=Lookback(LookbackStrike.FIXED, extreme=99.0)), market,
         "running maximum"),
        (_contract(kind=PUT, payoff=Lookback(LookbackStrike.FIXED, extreme=101.0)), market,
         "running minimum"),
        (_contract(strike=101.0, payoff=Lookback(LookbackStrike.FLOATING)), market,
         "running minimum"),
        (_contract(payoff=Asian(Average.GEOMETRIC, 12)), cash, "cash dividends"),
        (_contract(barrier=Barrier(BarrierKind.DOWN_AND_OUT, 80.0)), cash, "cash dividends"),
        (_contract(barrier=Barrier(BarrierKind.DOWN_AND_OUT, 120.0)), market, "already"),
        (_contract(expiry=TODAY, payoff=Digital(DigitalKind.ASSET)), market, "after"),
    ]:  # fmt: skip
        with pytest.raises(ValidationError, match=message):
            exotic_value(contract, where)


def test_other_methods_refuse_what_they_cannot_value() -> None:
    market = _market()
    digital = _contract(payoff=Digital(DigitalKind.ASSET))
    with pytest.raises(ValidationError, match="exotic_value"):
        black_scholes(digital, market)
    with pytest.raises(ValidationError, match="exotic_value"):
        tree_value(digital, market, method="binomial", steps=50)
    with pytest.raises(ValidationError, match="exotic_value"):
        pde_value(_contract(payoff=Asian(Average.GEOMETRIC, 4)), market, spot_steps=50,
                  time_steps=50)  # fmt: skip
    with pytest.raises(ValidationError, match="exotic_value"):
        monte_carlo_value(digital, market, paths=4096, generator="pseudo", antithetic=False,
                          control_variate=False, replications=None, seed=1)  # fmt: skip
    rebate = _contract(barrier=Barrier(BarrierKind.DOWN_AND_OUT, 80.0, rebate=1.0))
    with pytest.raises(ValidationError, match="rebate"):
        pde_value(rebate, market, spot_steps=50, time_steps=50)
    weekly = _contract(barrier=Barrier(BarrierKind.DOWN_AND_OUT, 80.0, monitoring=52))
    with pytest.raises(ValidationError, match="continuous"):
        pde_value(weekly, market, spot_steps=50, time_steps=50)
    with pytest.raises(ValidationError, match="barrier"):
        bgk_level(85.0, down=True, volatility=0.3, time=0.2, dates=0)


def test_plain_refusals_and_edges() -> None:
    with pytest.raises(ValidationError, match="spot must be above zero"):
        cash_or_nothing_value(CALL, spot=0.0, strike=1.0, time=1.0, rate=0.0,
                              dividend_yield=0.0, volatility=0.2, amount=1.0)  # fmt: skip
    asian: dict[str, Any] = {"spot": 100.0, "strike": 100.0, "expiry": 1.0,
                             "discount": FlatRate(0.0).discount, "dividend_yield": 0.0,
                             "volatility": 0.2}  # fmt: skip
    with pytest.raises(ValidationError, match="one fixing or more"):
        geometric_asian_value(CALL, times=np.array([]), **asian)
    for times in ([0.5, 0.5], [0.0, 0.5], [0.5, 1.5]):
        with pytest.raises(ValidationError, match="increasing"):
            geometric_asian_value(CALL, times=np.array(times), **asian)
    with pytest.raises(ValidationError, match="needs a strike"):
        lookback_value(CALL, LookbackStrike.FIXED, spot=100, extreme=100, strike=None, time=1.0,
                       rate=0.05, dividend_yield=0.0, volatility=0.2)  # fmt: skip
    with pytest.raises(ValidationError, match="expire after"):
        compound_value(CALL, CALL, **{**GESKE, "underlying_time": 0.25})
    poor = _market(spot=1.0, dividends=CashDividends(((date(2026, 6, 1), 2.0),)))
    with pytest.raises(ValidationError, match="present value"):
        exotic_value(_contract(payoff=Digital(DigitalKind.ASSET)), poor)


@pytest.mark.parametrize("rho", [0.95, -0.99])
def test_the_bivariate_normal_far_in_the_tails(rho: float) -> None:
    assert bivariate_normal(12.0, -12.0, rho) == pytest.approx(
        norm.cdf(-12.0) if rho > 0 else 0.0, abs=1e-15
    )
    assert bivariate_normal(0.3, math.inf, 0.5) == pytest.approx(norm.cdf(0.3))


def test_a_put_that_is_never_worth_the_strike() -> None:
    # the underlying put is worth at most 520 e^{-0.08 x 0.25} < 600: never exercised
    args = {**GESKE, "strike": 600.0}
    critical = compound_critical_spot(PUT, **{k: v for k, v in args.items() if k != "spot"})
    assert critical is None
    assert compound_value(CALL, PUT, **args) == 0.0
    inner = bsm_value(PUT, spot=500, strike=520, time=0.5, rate=0.08, dividend_yield=0.03,
                      volatility=0.35).price  # fmt: skip
    assert compound_value(PUT, PUT, **args) == pytest.approx(600 * math.exp(-0.02) - inner)
