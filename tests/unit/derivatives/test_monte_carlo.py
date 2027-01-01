"""Monte Carlo done properly (design note 17.3, step 17.3a).

The expected values are the note's hand examples: four paths by hand, the closed forms of
17.1, the exact variances of the estimators (closed forms of the payoff's second moments and,
for antithetic variates, a quadrature), and the Brownian bridge's covariance by hand. The
variance reduction and the Sobol rate are measured, not assumed.
"""

from __future__ import annotations

import math
from datetime import date
from typing import Any

import numpy as np
import pytest
from scipy import integrate
from scipy.stats import norm

from qrlab.core.errors import QrlabError, ValidationError
from qrlab.derivatives import (
    Barrier,
    BarrierKind,
    CashDividends,
    DayCount,
    DividendYield,
    Estimate,
    ExerciseStyle,
    FlatRate,
    Market,
    MonteCarloValue,
    OptionContract,
    OptionType,
    ZeroCurve,
    black_scholes,
    brownian_paths,
    bsm_value,
    contract_seed,
    control_variate,
    european_estimators,
    gbm_paths,
    monte_carlo,
    monte_carlo_value,
    pseudo_normals,
    sample_estimate,
    sobol_normals,
)

CALL, PUT = OptionType.CALL, OptionType.PUT
TODAY = date(2026, 1, 2)
EXPIRY = date(2027, 1, 2)  # 365 days: one year under ACT/365F
TEXTBOOK: dict[str, Any] = {"spot": 100.0, "strike": 100.0, "time": 1.0, "rate": 0.05,
                            "dividend_yield": 0.0, "volatility": 0.20}  # fmt: skip
EXACT_SD = {CALL: 14.719404, PUT: 8.657580}  # the discounted payoff's standard deviation
Z_9999 = norm.ppf(1 - 5e-5)  # 3.8906


def _market(**changes: Any) -> Market:
    args: dict[str, Any] = {"valuation_date": TODAY, "spot": 100.0, "volatility": 0.20,
                            "rates": FlatRate(0.05), "dividends": None,
                            "day_count": DayCount.ACT_365F}  # fmt: skip
    args.update(changes)
    return Market(**args)


def _contract(kind: OptionType = CALL, strike: float = 100.0, **changes: Any) -> OptionContract:
    args: dict[str, Any] = {"option_type": kind, "style": ExerciseStyle.EUROPEAN,
                            "strike": strike, "expiry": EXPIRY, "underlying": "Textbook stock",
                            "currency": "USD"}  # fmt: skip
    args.update(changes)
    return OptionContract(**args)


def _value(kind: OptionType = CALL, *, market: Market | None = None, strike: float = 100.0,
           **options: Any) -> MonteCarloValue:  # fmt: skip
    args: dict[str, Any] = {"paths": 65_536, "generator": "pseudo", "antithetic": False,
                            "control_variate": False, "replications": None, "seed": 17}  # fmt: skip
    args.update(options)
    return monte_carlo_value(_contract(kind, strike), market or _market(), **args)


def _covers(estimate: Estimate, exact: float) -> bool:
    return estimate.covers(exact, 0.9999)


# 1. Four paths by hand ---------------------------------------------------------------------

Z4 = np.array([1.0, -1.0, 0.5, -0.5])


def test_four_paths_by_hand() -> None:
    paths = european_estimators(CALL, **TEXTBOOK, normals=Z4)
    assert paths["price"] == pytest.approx([24.598794, 0.0, 13.205764, 0.0], abs=1e-6)
    assert paths["delta"] == pytest.approx([1.197217, 0.0, 1.083287, 0.0], abs=1e-6)
    assert paths["delta_lr"] == pytest.approx([1.229940, 0.0, 0.330144, 0.0], abs=1e-6)
    assert paths["vega"] == pytest.approx([95.777389, 0.0, 32.498612, 0.0], abs=1e-6)
    assert paths["control"] == pytest.approx(math.exp(-0.05) * 100 * np.exp(0.03 + 0.2 * Z4))
    mean, error, _ = sample_estimate(paths["price"], antithetic=False)
    assert (mean, error) == pytest.approx((9.451140, 5.931531), abs=1e-6)
    pairs, pair_error, _ = sample_estimate(paths["price"][[0, 2, 1, 3]], antithetic=True)
    # the pairs are (1, -1) and (0.5, -0.5): the first half against the second
    assert pairs == pytest.approx(9.451140, abs=1e-6)
    assert pair_error == pytest.approx(2.848257, abs=1e-6)  # on the two pairs, not 5.93
    assert np.mean(paths["delta"]) == pytest.approx(0.570126, abs=1e-6)
    assert np.mean(paths["delta_lr"]) == pytest.approx(0.390021, abs=1e-6)
    assert np.mean(paths["vega"]) == pytest.approx(32.069000, abs=1e-6)


def test_a_put_by_hand() -> None:
    paths = european_estimators(PUT, **TEXTBOOK, normals=Z4)
    s_t = 100 * np.exp(0.03 + 0.2 * Z4)
    d = math.exp(-0.05)
    assert paths["price"] == pytest.approx(d * np.maximum(100 - s_t, 0))
    assert paths["delta"] == pytest.approx(-d * (s_t < 100) * s_t / 100)
    assert paths["rho"] == pytest.approx(-d * 100 * (s_t < 100))  # -K T D 1{S_T < K}


def test_the_control_variate_by_hand() -> None:
    values = np.array([1.0, 2.0, 4.0, 5.0])
    control = np.array([0.0, 1.0, 3.0, 4.0])  # values = control + 1: b = 1, a perfect control
    adjusted, b, correlation = control_variate(values, control, control_mean=2.5)
    assert b == pytest.approx(1.0)
    assert correlation == pytest.approx(1.0)
    assert adjusted == pytest.approx([3.5] * 4)
    mean, error, rho = sample_estimate(values, antithetic=False, control=control,
                                       control_mean=2.5)  # fmt: skip
    assert (mean, error, rho) == pytest.approx((3.5, 0.0, 1.0))
    flat, b0, r0 = control_variate(values, np.ones(4), control_mean=1.0)
    assert (b0, r0) == (0.0, 0.0)  # a control with no variance is not used
    assert flat == pytest.approx(values)


# 2. The exact standard error ---------------------------------------------------------------


@pytest.mark.parametrize("kind", [CALL, PUT])
def test_the_plain_standard_error_is_the_exact_one(kind: OptionType) -> None:
    exact = bsm_value(kind, **TEXTBOOK)
    value = _value(kind)
    assert value.price.standard_error == pytest.approx(EXACT_SD[kind] / 256, rel=0.02)
    assert value.price.estimator == "mean"
    assert value.price.degrees_of_freedom is None
    assert value.price.variance_ratio == pytest.approx(1.0)
    assert _covers(value.price, exact.price)
    quarter = _value(kind, paths=16_384)
    assert quarter.price.standard_error / value.price.standard_error == pytest.approx(2.0, rel=0.03)


def test_the_exact_variances_by_hand() -> None:
    # The note's closed forms: E[(S_T - K)+^2] and E[(S_T - K)+ S_T]
    s, k, r, v, t = 100.0, 100.0, 0.05, 0.20, 1.0
    f, d = s * math.exp(r * t), math.exp(-r * t)
    d1 = (math.log(f / k) + 0.5 * v * v * t) / (v * math.sqrt(t))
    second = f * f * math.exp(v * v * t)
    call = bsm_value(CALL, **TEXTBOOK).price
    m2 = second * norm.cdf(d1 + v) - 2 * k * f * norm.cdf(d1) + k * k * norm.cdf(d1 - v)
    assert math.sqrt(d * d * m2 - call**2) == pytest.approx(EXACT_SD[CALL], abs=1e-6)
    cov = d * d * (second * norm.cdf(d1 + v) - k * f * norm.cdf(d1)) - call * s
    var_s = d * d * f * f * (math.exp(v * v * t) - 1)
    rho2 = cov**2 / (var_s * EXACT_SD[CALL] ** 2)
    assert math.sqrt(rho2) == pytest.approx(0.924504, abs=1e-6)
    assert 1 / (1 - rho2) == pytest.approx(6.8827, abs=1e-4)


# 3 and 4. The variance reduction, against its exact value -----------------------------------


@pytest.mark.parametrize(("kind", "ratio"), [(CALL, 6.8827), (PUT, 2.3811)])
def test_the_control_variate_saves_what_its_correlation_says(kind: OptionType,
                                                             ratio: float) -> None:  # fmt: skip
    value = _value(kind, paths=1_048_576, control_variate=True)
    assert value.price.variance_ratio == pytest.approx(ratio, rel=0.03)
    assert value.control_correlation is not None
    assert abs(value.control_correlation) == pytest.approx(math.sqrt(1 - 1 / ratio), rel=0.01)
    assert _covers(value.price, bsm_value(kind, **TEXTBOOK).price)


def _antithetic_ratio(kind: OptionType) -> float:
    """Return the exact variance ratio of antithetic pairs at equal paths, by quadrature."""
    s, k, r, v, t = 100.0, 100.0, 0.05, 0.20, 1.0
    sign = 1.0 if kind is CALL else -1.0

    def payoff(z: float) -> float:
        s_t = s * math.exp((r - 0.5 * v * v) * t + v * math.sqrt(t) * z)
        return math.exp(-r * t) * max(sign * (s_t - k), 0.0)

    mean = bsm_value(kind, **TEXTBOOK).price
    cross = integrate.quad(lambda z: payoff(z) * payoff(-z) * norm.pdf(z), -12, 12,
                           points=[-0.35, 0.0, 0.35], limit=200)[0]  # fmt: skip
    var = EXACT_SD[kind] ** 2
    return var / (var + cross - mean * mean)


@pytest.mark.parametrize(("kind", "ratio"), [(CALL, 2.0040), (PUT, 1.7078)])
def test_antithetic_variates_save_what_the_quadrature_says(kind: OptionType,
                                                           ratio: float) -> None:  # fmt: skip
    assert _antithetic_ratio(kind) == pytest.approx(ratio, abs=1e-4)
    value = _value(kind, paths=1_048_576, antithetic=True)
    assert value.price.variance_ratio == pytest.approx(ratio, rel=0.03)
    assert value.control_correlation is None
    assert _covers(value.price, bsm_value(kind, **TEXTBOOK).price)


def test_both_techniques_together() -> None:
    both = _value(paths=262_144, antithetic=True, control_variate=True)
    control = _value(paths=262_144, control_variate=True)
    assert both.price.variance_ratio > control.price.variance_ratio > 1
    assert _covers(both.price, bsm_value(CALL, **TEXTBOOK).price)


# 5. The Greek estimators --------------------------------------------------------------------


@pytest.mark.parametrize("kind", [CALL, PUT])
@pytest.mark.parametrize(
    "market",
    [
        _market(),
        _market(dividends=DividendYield(0.03)),
        _market(dividends=CashDividends(((date(2026, 4, 1), 1.5), (date(2026, 10, 1), 1.5)))),
        _market(rates=ZeroCurve((0.5, 2.0), (0.03, 0.06), below_first="refuse")),
    ],
    ids=["plain", "yield", "cash", "curve"],
)
def test_every_estimate_covers_the_closed_form(kind: OptionType, market: Market) -> None:
    exact = black_scholes(_contract(kind, 105.0), market)
    value = _value(kind, market=market, strike=105.0, paths=262_144)
    for name in ("price", "delta", "gamma", "vega", "theta", "rho"):
        estimate = getattr(value, name)
        assert _covers(estimate, getattr(exact, name)), (name, estimate, getattr(exact, name))
    for name, estimate in value.likelihood_ratio.items():
        assert estimate.estimator == "likelihood_ratio"
        assert _covers(estimate, getattr(exact, name)), (name, estimate)
    assert set(value.likelihood_ratio) == {"delta", "gamma", "vega"}
    assert (value.delta.estimator, value.gamma.estimator) == ("pathwise", "mixed")
    assert value.days_per_year == 365
    assert value.time == pytest.approx(1.0)


def test_the_estimators_variance_per_path() -> None:
    value = _value(paths=1_048_576)
    per_path = math.sqrt(1_048_576)
    assert value.delta.standard_error * per_path == pytest.approx(0.576381, rel=0.02)
    assert value.rho.standard_error * per_path == pytest.approx(47.222168, rel=0.02)
    lr = value.likelihood_ratio
    # the likelihood ratio needs 6.5 (delta) and 13.3 (gamma, vega) times the paths
    assert (lr["delta"].standard_error / value.delta.standard_error) ** 2 == pytest.approx(
        6.5, rel=0.05
    )
    for name in ("gamma", "vega"):
        ratio = (lr[name].standard_error / getattr(value, name).standard_error) ** 2
        assert ratio == pytest.approx(13.3, rel=0.05), name


# 6. Sobol, measured ------------------------------------------------------------------------


def test_sobol_beats_one_over_root_n() -> None:
    exact = bsm_value(CALL, **TEXTBOOK).price
    sizes = (1_024, 4_096, 16_384, 65_536)
    errors = []
    for paths in sizes:
        value = _value(paths=paths, generator="sobol", replications=16)
        assert value.price.degrees_of_freedom == 15
        assert _covers(value.price, exact)
        errors.append(value.price.standard_error)
    slope = np.polyfit(np.log(sizes), np.log(errors), 1)[0]
    assert slope < -0.8  # pseudo-random numbers: -0.5; the note's sketch measured -1.07
    assert value.price.variance_ratio > 100
    assert value.price.quantile(0.9999) == pytest.approx(5.239088, abs=1e-6)  # Student-t, 15


def test_sobol_with_the_control_and_antithetic() -> None:
    exact = black_scholes(_contract(PUT), _market())
    value = _value(PUT, paths=16_384, generator="sobol", replications=8, antithetic=True,
                   control_variate=True)  # fmt: skip
    for name in ("price", "delta", "gamma", "vega", "theta", "rho"):
        assert _covers(getattr(value, name), getattr(exact, name)), name
    assert value.replications == 8


def test_sobol_normals() -> None:
    rng = np.random.default_rng(3)
    normals = sobol_normals(rng, 1_024, 3)
    assert normals.shape == (1_024, 3)
    assert np.all(np.isfinite(normals))
    # a scrambled Sobol set puts exactly one point in each of the 1024 strata of each axis
    strata = np.floor(norm.cdf(normals) * 1_024)
    for axis in range(3):
        assert sorted(strata[:, axis]) == list(range(1_024))
    again = sobol_normals(np.random.default_rng(3), 1_024, 3)
    assert np.array_equal(normals, again)
    assert pseudo_normals(np.random.default_rng(3), 5, 2).shape == (5, 2)


def test_the_first_sobol_points_by_hand() -> None:
    # Direction numbers of Joe and Kuo in eighths: (4, 2, 1), (4, 6, 5), and for the third axis
    # m = (1, 3, 2*3 ^ 4*1 ^ 1 = 3), so (4, 6, 3). Point n flips the number of n's Gray bit.
    for axis, numbers in enumerate(((4, 2, 1), (4, 6, 5), (4, 6, 3))):
        points, value = [0], 0
        for bit in (0, 1, 0, 2, 0, 1, 0):
            value ^= numbers[bit]
            points.append(value)
        assert monte_carlo._SOBOL_START[axis] == tuple(p / 8 for p in points)


def test_sobol_points_without_scipys_table_are_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    class AllZero:  # what SciPy returns when its file of direction numbers is missing
        def __init__(self, d: int, **_: Any) -> None:
            self.d = d

        def random_base2(self, m: int) -> np.ndarray:
            return np.zeros((2**m, self.d))

    monte_carlo._check_sobol_table.cache_clear()
    with monkeypatch.context() as patched:
        patched.setattr("scipy.stats.qmc.Sobol", AllZero)
        with pytest.raises(QrlabError, match="missing or damaged"):
            sobol_normals(np.random.default_rng(3), 1_024, 3)
    assert sobol_normals(np.random.default_rng(3), 1_024, 3).shape == (1_024, 3)


# 7. Paths and the Brownian bridge -----------------------------------------------------------


def test_the_bridge_on_two_steps_by_hand() -> None:
    w = brownian_paths(np.array([0.5, 1.0]), np.array([[0.4, -1.2]]), bridge=True)
    assert w[0] == pytest.approx([0.4 / 2 + 0.5 * -1.2, 0.4])  # W(T/2) = W(T)/2 + sqrt(T/4) Z2
    walk = brownian_paths(np.array([0.5, 1.0]), np.array([[0.4, -1.2]]), bridge=False)
    assert walk[0] == pytest.approx([math.sqrt(0.5) * 0.4, math.sqrt(0.5) * (0.4 - 1.2)])


@pytest.mark.parametrize("bridge", [True, False])
@pytest.mark.parametrize("steps", [1, 2, 5, 12])
def test_both_constructions_have_brownian_covariance(bridge: bool, steps: int) -> None:
    times = np.arange(1, steps + 1) / steps
    linear = brownian_paths(times, np.eye(steps), bridge=bridge)  # row i: the i-th normal's map
    covariance = linear.T @ linear
    assert covariance == pytest.approx(np.minimum.outer(times, times), abs=1e-12)


def test_gbm_paths_follow_the_curve() -> None:
    curve = ZeroCurve((0.5, 1.0), (0.02, 0.04), below_first="flat")
    times = np.array([0.25, 0.5, 1.0])
    still = gbm_paths(spot=100.0, times=times, discount=curve.discount, dividend_yield=0.01,
                      volatility=0.2, normals=np.zeros((1, 3)), bridge=False)  # fmt: skip
    expected = [100 * math.exp(curve.zero_rate(t) * t - 0.01 * t - 0.02 * t) for t in times]
    assert still[0] == pytest.approx(expected)


def test_gbm_paths_add_back_the_dividends_to_come() -> None:
    times = np.array([0.25, 0.5, 1.0])
    cash = ((0.5, 2.0), (0.75, 1.0))
    rate = FlatRate(0.05)
    paths = gbm_paths(spot=100.0, times=times, discount=rate.discount, dividend_yield=0.0,
                      volatility=0.2, normals=np.zeros((1, 3)), bridge=True,
                      cash=cash)  # fmt: skip
    escrowed = 100 - 2 * math.exp(-0.025) - math.exp(-0.0375)
    grow = [escrowed * math.exp(0.05 * t - 0.02 * t) for t in times]
    # at 0.25 both are still to come; at 0.5 the first has gone ex; at 1.0 neither is left
    assert paths[0] == pytest.approx([
        grow[0] + 2 * math.exp(-0.05 * 0.25) + math.exp(-0.05 * 0.5),
        grow[1] + math.exp(-0.05 * 0.25),
        grow[2],
    ])  # fmt: skip


def test_the_bridge_ends_where_one_step_does() -> None:
    normals = pseudo_normals(np.random.default_rng(5), 4_096, 12)
    times = np.arange(1, 13) / 12
    paths = gbm_paths(spot=100.0, times=times, discount=FlatRate(0.05).discount,
                      dividend_yield=0.0, volatility=0.2, normals=normals,
                      bridge=True)  # fmt: skip
    one = 100 * np.exp(0.05 - 0.02 + 0.2 * normals[:, 0])
    assert paths[:, -1] == pytest.approx(one)
    walk = gbm_paths(spot=100.0, times=times, discount=FlatRate(0.05).discount,
                     dividend_yield=0.0, volatility=0.2, normals=normals,
                     bridge=False)  # fmt: skip
    discounted = math.exp(-0.05) * np.maximum(walk[:, -1] - 100, 0)
    exact = bsm_value(CALL, **TEXTBOOK).price
    assert abs(discounted.mean() - exact) < Z_9999 * discounted.std(ddof=1) / 64


# 8. Reproducibility -----------------------------------------------------------------------


def test_the_same_seed_gives_the_same_value() -> None:
    first = _value(paths=4_096, generator="sobol", replications=8, control_variate=True)
    again = _value(paths=4_096, generator="sobol", replications=8, control_variate=True)
    assert first == again
    other = _value(paths=4_096, generator="sobol", replications=8, control_variate=True,
                   seed=18)  # fmt: skip
    assert other.price.value != first.price.value
    combined = math.hypot(first.price.standard_error, other.price.standard_error)
    assert abs(other.price.value - first.price.value) < 6 * combined


def test_a_contracts_numbers_depend_on_its_name_only() -> None:
    a = contract_seed(17, "call_100")
    assert a.entropy == contract_seed(17, "call_100").entropy
    assert a.entropy != contract_seed(17, "put_100").entropy
    assert a.entropy != contract_seed(18, "call_100").entropy
    by_name = _value(paths=4_096, seed=contract_seed(17, "call_100"))
    assert by_name == _value(paths=4_096, seed=contract_seed(17, "call_100"))
    assert by_name != _value(paths=4_096, seed=contract_seed(17, "put_100"))


def test_the_interval() -> None:
    estimate = Estimate(10.0, 0.5, "mean", None, 1.0)
    low, high = estimate.interval(0.95)
    assert (low, high) == pytest.approx((10 - 1.959964 * 0.5, 10 + 1.959964 * 0.5))
    assert estimate.covers(10.9, 0.95)
    assert not estimate.covers(11.0, 0.95)
    exact = Estimate(3.0, 0.0, "mean", None, math.nan)
    assert exact.covers(3.0, 0.9999)
    with pytest.raises(ValidationError, match="level"):
        estimate.interval(1.0)


def test_a_far_out_of_the_money_option_has_nothing_to_estimate() -> None:
    value = _value(strike=10_000.0, paths=1_024)
    assert value.price.value == 0.0
    assert value.price.standard_error == 0.0
    assert math.isnan(value.price.variance_ratio)


# 9. Refusals -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"paths": 1_000}, "at least 1024 paths"),
        ({"paths": 2_049, "antithetic": True}, "even number of paths"),
        ({"paths": 3_072, "generator": "sobol", "replications": 8}, "power of two"),
        ({"generator": "sobol", "replications": None}, "replications"),
        ({"generator": "sobol", "replications": 4}, "at least 8 replications"),
        ({"replications": 8}, "only with Sobol"),
        ({"generator": "halton"}, "pseudo"),
        ({"paths": 2**23, "generator": "sobol", "replications": 8}, "numbers"),
        ({"seed": -1}, "seed"),
    ],
)
def test_refusals(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        _value(**changes)


def test_contracts_monte_carlo_does_not_value() -> None:
    market = _market()
    american = _contract(style=ExerciseStyle.AMERICAN)
    with pytest.raises(ValidationError, match="tree or a grid"):
        monte_carlo_value(american, market, paths=4_096, generator="pseudo", antithetic=False,
                          control_variate=False, replications=None, seed=1)  # fmt: skip
    barrier = _contract(barrier=Barrier(BarrierKind.DOWN_AND_OUT, 80.0))
    with pytest.raises(ValidationError, match="exotic_monte_carlo_value"):
        monte_carlo_value(barrier, market, paths=4_096, generator="pseudo", antithetic=False,
                          control_variate=False, replications=None, seed=1)  # fmt: skip
    expired = _contract(expiry=TODAY)
    with pytest.raises(ValidationError, match="after the valuation date"):
        monte_carlo_value(expired, market, paths=4_096, generator="pseudo", antithetic=False,
                          control_variate=False, replications=None, seed=1)  # fmt: skip
    rich = _market(spot=1.0, dividends=CashDividends(((date(2026, 6, 1), 2.0),)))
    with pytest.raises(ValidationError, match="above zero"):
        monte_carlo_value(_contract(), rich, paths=4_096, generator="pseudo", antithetic=False,
                          control_variate=False, replications=None, seed=1)  # fmt: skip


def test_path_refusals() -> None:
    with pytest.raises(ValidationError, match="at least one time"):
        brownian_paths(np.array([]), np.zeros((1, 0)), bridge=False)
    with pytest.raises(ValidationError, match="increasing"):
        brownian_paths(np.array([0.5, 0.5]), np.zeros((1, 2)), bridge=False)
    with pytest.raises(ValidationError, match="after the valuation"):
        brownian_paths(np.array([0.0, 0.5]), np.zeros((1, 2)), bridge=False)
    with pytest.raises(ValidationError, match="one normal per time"):
        brownian_paths(np.array([0.5, 1.0]), np.zeros((1, 3)), bridge=False)
    with pytest.raises(ValidationError, match="above zero"):
        gbm_paths(spot=1.0, times=np.array([1.0]), discount=FlatRate(0.0).discount,
                  dividend_yield=0.0, volatility=0.2, normals=np.zeros((1, 1)), bridge=False,
                  cash=((0.5, 2.0),))  # fmt: skip
    with pytest.raises(ValidationError, match="after the last time"):
        gbm_paths(spot=100.0, times=np.array([1.0]), discount=FlatRate(0.0).discount,
                  dividend_yield=0.0, volatility=0.2, normals=np.zeros((1, 1)), bridge=False,
                  cash=((1.5, 2.0),))  # fmt: skip
    with pytest.raises(ValidationError, match="power of two"):
        sobol_normals(np.random.default_rng(1), 1_000, 1)
    with pytest.raises(ValidationError, match="numbers"):
        pseudo_normals(np.random.default_rng(1), monte_carlo.MAX_CELLS + 1, 1)
    with pytest.raises(ValidationError, match="even"):
        sample_estimate(np.ones(3), antithetic=True)
    with pytest.raises(ValidationError, match="control_mean"):
        sample_estimate(np.ones(4), antithetic=False, control=np.ones(4))
