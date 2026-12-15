"""Backtests of expected shortfall and the Basel zones (design note 19.1, step 19.1a)."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest
from scipy import integrate, stats

from qrlab.core.errors import ValidationError
from qrlab.metrics.errors import UndefinedMetricError
from qrlab.metrics.risk import historical_es, historical_var, parametric_es, parametric_var
from qrlab.reporting.messages import is_known
from qrlab.risk import (
    GarchFit,
    GarchSpec,
    TailLaw,
    cornish_fisher,
    cornish_fisher_tail_law,
    es_backtest,
    evt_tail_law,
    evt_var_es,
    filtered_evt,
    filtered_historical,
    filtered_historical_tail_law,
    fit_garch,
    garch_evt,
    garch_filtered_historical,
    garch_filtered_historical_tail_law,
    garch_forecasts,
    garch_tail_law,
    garch_tail_laws,
    garch_var_es,
    historical_tail_law,
    normal_tail_law,
    rolling_tail_laws,
    traffic_light,
    var_backtest,
    var_forecasts,
)

CONFIDENCE = 0.975
ALPHA = 1.0 - CONFIDENCE
EVT = {"threshold_quantile": 0.90, "min_exceedances": 25}


def _series(values: object) -> pd.Series:
    array = np.asarray(values, dtype=np.float64)
    return pd.Series(array, index=pd.date_range("2020-01-01", periods=len(array), freq="D"))


def _laws(law: TailLaw, index: pd.Index) -> pd.Series:
    return pd.Series([law] * len(index), index=index, dtype=object)


def _atom(*, confidence: float, var: float, es: float) -> TailLaw:
    """Return a law whose whole tail sits at ``-es``."""
    return TailLaw(confidence=confidence, var=var, es=es, quantile=lambda u: np.full(len(u), -es))


def _student(nu: float, confidence: float = CONFIDENCE) -> TailLaw:
    """Return a standard Student-t law (normal for ``nu = inf``)."""
    law = stats.norm if math.isinf(nu) else stats.t(nu)
    tail = 1.0 - confidence
    q = float(law.ppf(tail))
    spread = 1.0 if math.isinf(nu) else (nu + q * q) / (nu - 1.0)
    es = float(law.pdf(q)) / tail * spread
    return TailLaw(confidence=confidence, var=-q, es=es, quantile=law.ppf)


# ------------------------------------------------------------------ hand examples
HAND = _series([-0.05, 0.01, -0.035, 0.0, 0.02])


def test_hand_example_and_the_identity(rng: np.random.Generator) -> None:
    laws = _laws(_atom(confidence=0.8, var=0.03, es=0.04), HAND.index)
    result = es_backtest(HAND, laws, confidence=0.8, draws=999, rng=rng)
    assert (result.n, result.exceedances) == (5, 2)
    assert result.expected == pytest.approx(1.0)
    assert result.z1 == pytest.approx(-2.125 / 2 + 1)  # -0.0625
    assert result.z2 == pytest.approx(-2.125 / (5 * 0.2) + 1)  # -1.125
    assert result.z2 == pytest.approx(1 - (1 - result.z1) * 2 / 1.0)
    assert result.notes == ()


def test_the_simulated_pvalue_matches_the_exact_binomial(rng: np.random.Generator) -> None:
    """With every loss at the ES, a simulated Z2 is 1 - N with N binomial (5, 0.2)."""
    laws = _laws(_atom(confidence=0.8, var=0.03, es=0.04), HAND.index)
    draws = 40_000
    result = es_backtest(HAND, laws, confidence=0.8, draws=draws, rng=rng)
    exact = float(stats.binom.sf(2, 5, 0.2))  # Z2 <= -1.125 means N >= 3
    assert exact == pytest.approx(0.05792)
    assert abs(result.z2_pvalue - exact) < 4 * math.sqrt(exact * (1 - exact) / draws)
    none = 0.8**5  # paths with no hit, left out of Z1
    share = result.draws_without_exceedance / draws
    assert abs(share - none) < 4 * math.sqrt(none * (1 - none) / draws)
    # every simulated Z1 is 0, above the observed -0.0625
    assert result.z1_pvalue == 1 / (draws - result.draws_without_exceedance + 1)


def test_equal_statistics_count_as_extreme(rng: np.random.Generator) -> None:
    """Returns on the atom give Z1 = 0 in the data and in every draw: the p-value is 1."""
    returns = _series([-0.04, 0.01, -0.04, 0.0, 0.02])
    laws = _laws(_atom(confidence=0.8, var=0.03, es=0.04), returns.index)
    result = es_backtest(returns, laws, confidence=0.8, draws=20_000, rng=rng)
    assert result.z1 == pytest.approx(0.0)
    assert result.z1_pvalue == 1.0
    exact = float(stats.binom.sf(1, 5, 0.2))  # N >= 2
    assert abs(result.z2_pvalue - exact) < 4 * math.sqrt(exact * (1 - exact) / 20_000)


def test_the_historical_tail_by_hand() -> None:
    """Ten returns at 75 %: 2.5 in the tail, drawn with weights 0.4, 0.4 and 0.2."""
    window = _series([0.01, -0.06, 0.03, 0.0, -0.02, 0.02, -0.04, 0.01, 0.05, -0.01])
    law = historical_tail_law(window, confidence=0.75)
    assert law.var == pytest.approx(0.02)
    assert law.es == pytest.approx((0.06 + 0.04 + 0.5 * 0.02) / 2.5)  # 4.4 %
    drawn = law.quantile(np.array([0.0, 0.05, 0.1, 0.1001, 0.15, 0.2, 0.2001, 0.2499]))
    assert drawn.tolist() == [-0.06, -0.06, -0.06, -0.04, -0.04, -0.04, -0.02, -0.02]


# ------------------------------------------------------------ every method's tail
@pytest.fixture(scope="module")
def sample() -> pd.Series:
    generator = np.random.default_rng(20261215)
    return _series(0.0004 + 0.01 * generator.standard_t(5, 600))


@pytest.fixture(scope="module")
def fits(sample: pd.Series) -> dict[str, GarchFit]:
    return {
        name: fit_garch(sample, GarchSpec(model="garch", distribution=name, mean="constant"))
        for name in ("normal", "t")
    }


def _historical(r: pd.Series) -> tuple[TailLaw, tuple[float, float]]:
    return historical_tail_law(r, confidence=CONFIDENCE), (
        historical_var(r, confidence=CONFIDENCE),
        historical_es(r, confidence=CONFIDENCE),
    )


def _normal(r: pd.Series) -> tuple[TailLaw, tuple[float, float]]:
    return normal_tail_law(r, confidence=CONFIDENCE), (
        parametric_var(r, confidence=CONFIDENCE),
        parametric_es(r, confidence=CONFIDENCE),
    )


def _cornish_fisher(r: pd.Series) -> tuple[TailLaw, tuple[float, float]]:
    expected = cornish_fisher(r, confidence=CONFIDENCE)
    return cornish_fisher_tail_law(r, confidence=CONFIDENCE), (expected.var, expected.es)


def _filtered(r: pd.Series) -> tuple[TailLaw, tuple[float, float]]:
    settings = {"confidence": CONFIDENCE, "decay": 0.94, "warmup": 50}
    expected = filtered_historical(r, **settings)  # type: ignore[arg-type]
    return filtered_historical_tail_law(r, **settings), (  # type: ignore[arg-type]
        expected.var,
        expected.es,
    )


def _evt(r: pd.Series) -> tuple[TailLaw, tuple[float, float]]:
    fit = evt_var_es(r, confidence=CONFIDENCE, **EVT)  # type: ignore[arg-type]
    return evt_tail_law(fit, confidence=CONFIDENCE, location=0.0), (fit.var, fit.es)


def _filtered_evt(r: pd.Series) -> tuple[TailLaw, tuple[float, float]]:
    fit = filtered_evt(r, confidence=CONFIDENCE, decay=0.94, warmup=50, **EVT)  # type: ignore[arg-type]
    return evt_tail_law(fit, confidence=CONFIDENCE, location=0.0), (fit.var, fit.es)


SMOOTH = {
    "normal": _normal,
    "cornish_fisher": _cornish_fisher,
    "evt": _evt,
    "evt_filtered": _filtered_evt,
}
STEPS = {"historical": _historical, "filtered_historical": _filtered}


def _check_smooth(law: TailLaw, expected: tuple[float, float]) -> None:
    assert (law.var, law.es) == pytest.approx(expected, rel=1e-14)
    assert -law.quantile(np.array([ALPHA]))[0] == pytest.approx(law.var, rel=1e-9)
    area, _ = integrate.quad(
        lambda u: float(law.quantile(np.array([u]))[0]), 0.0, ALPHA, epsabs=1e-13, limit=500
    )
    assert -area / ALPHA == pytest.approx(law.es, rel=1e-6)


def _check_steps(law: TailLaw, expected: tuple[float, float]) -> None:
    assert (law.var, law.es) == pytest.approx(expected, rel=1e-14)
    assert -law.quantile(np.array([ALPHA]))[0] == pytest.approx(law.var, rel=1e-14)
    midpoints = ALPHA * (np.arange(400_000) + 0.5) / 400_000
    assert -float(np.mean(law.quantile(midpoints))) == pytest.approx(law.es, rel=1e-5)


@pytest.mark.parametrize("method", sorted(SMOOTH))
def test_a_smooth_tail_has_its_methods_var_and_es(method: str, sample: pd.Series) -> None:
    _check_smooth(*SMOOTH[method](sample))


@pytest.mark.parametrize("method", sorted(STEPS))
def test_a_stepped_tail_has_its_methods_var_and_es(method: str, sample: pd.Series) -> None:
    _check_steps(*STEPS[method](sample))


@pytest.mark.parametrize("distribution", ["normal", "t"])
def test_garch_tails_have_their_var_and_es(distribution: str, fits: dict[str, GarchFit]) -> None:
    fit = fits[distribution]
    _check_smooth(
        garch_tail_law(fit, confidence=CONFIDENCE), garch_var_es(fit, confidence=CONFIDENCE)
    )
    _check_steps(
        garch_filtered_historical_tail_law(fit, confidence=CONFIDENCE),
        garch_filtered_historical(fit, confidence=CONFIDENCE),
    )
    tail = garch_evt(fit, confidence=CONFIDENCE, **EVT)  # type: ignore[arg-type]
    law = evt_tail_law(tail, confidence=CONFIDENCE, location=fit.params["mu"])
    _check_smooth(law, (tail.var, tail.es))


def test_an_exponential_evt_tail(sample: pd.Series) -> None:
    """At a zero shape the GPD quantile is the exponential limit."""
    fit = evt_var_es(sample, confidence=CONFIDENCE, **EVT)  # type: ignore[arg-type]
    gpd = dataclasses.replace(fit.tail.fit, xi=0.0)
    tail = dataclasses.replace(fit.tail, fit=gpd)
    var = tail.threshold - gpd.beta * math.log(ALPHA * tail.n / tail.n_exceed)
    flat = dataclasses.replace(fit, tail=tail, var=var, es=var + gpd.beta)
    _check_smooth(evt_tail_law(flat, confidence=CONFIDENCE, location=0.0), (var, var + gpd.beta))


def test_an_evt_law_with_the_wrong_location_or_confidence_is_refused(
    fits: dict[str, GarchFit],
) -> None:
    fit = fits["normal"]
    tail = garch_evt(fit, confidence=CONFIDENCE, **EVT)  # type: ignore[arg-type]
    with pytest.raises(ValidationError, match="does not give the fit's VaR"):
        evt_tail_law(tail, confidence=CONFIDENCE, location=0.5)
    with pytest.raises(ValidationError, match="does not give the fit's VaR"):
        evt_tail_law(tail, confidence=0.99, location=fit.params["mu"])


# --------------------------------------------------------------- rolling forecasts
def test_rolling_laws_agree_with_the_var_forecasts(sample: pd.Series) -> None:
    laws = rolling_tail_laws(
        sample, window=250, model=lambda r: historical_tail_law(r, confidence=CONFIDENCE)
    )
    forecasts = var_forecasts(
        sample, window=250, model=lambda r: historical_var(r, confidence=CONFIDENCE)
    )
    pd.testing.assert_index_equal(laws.index, forecasts.index)
    assert [law.var for law in laws] == forecasts.tolist()


def test_a_return_never_moves_its_own_forecast(sample: pd.Series) -> None:
    def model(r: pd.Series) -> TailLaw:
        return normal_tail_law(r, confidence=CONFIDENCE)

    changed = sample.copy()
    changed.iloc[300] = -0.5
    before = rolling_tail_laws(sample, window=250, model=model)
    after = rolling_tail_laws(changed, window=250, model=model)
    day = sample.index[300]
    assert after[day].var == before[day].var
    assert after[day].es == before[day].es
    assert after.iloc[51].es > before.iloc[51].es  # the next day sees it


def test_garch_laws_agree_with_the_garch_forecasts(sample: pd.Series) -> None:
    short = sample.iloc[:310]
    spec = GarchSpec(model="garch", distribution="normal", mean="constant")
    laws = garch_tail_laws(
        short,
        window=300,
        refit_every=5,
        spec=spec,
        model=lambda f: garch_tail_law(f, confidence=CONFIDENCE),
    )
    forecasts = garch_forecasts(
        short,
        window=300,
        refit_every=5,
        spec=spec,
        model=lambda f: garch_var_es(f, confidence=CONFIDENCE)[0],
    )
    pd.testing.assert_index_equal(laws.index, forecasts.index)
    assert [law.var for law in laws] == forecasts.tolist()


def test_the_exceedances_are_those_of_the_var_backtest(
    sample: pd.Series, rng: np.random.Generator
) -> None:
    laws = rolling_tail_laws(
        sample, window=250, model=lambda r: normal_tail_law(r, confidence=CONFIDENCE)
    )
    realised = sample.loc[laws.index]
    result = es_backtest(realised, laws, confidence=CONFIDENCE, draws=999, rng=rng)
    var = pd.Series([law.var for law in laws], index=laws.index)
    test = var_backtest(realised, var, confidence=CONFIDENCE)
    assert (result.n, result.exceedances) == (test.n, test.exceedances)
    assert result.expected == pytest.approx(test.expected)


# ------------------------------------------------------------------ the paper
@pytest.mark.parametrize(
    ("nu", "critical"),
    [(3.0, -0.82), (5.0, -0.74), (10.0, -0.71), (100.0, -0.70), (math.inf, -0.70)],
)
def test_critical_values_of_acerbi_and_szekely_table_4(
    nu: float, critical: float, rng: np.random.Generator
) -> None:
    """At the published 5 % critical value of Z2 (250 dates, 2.5 %) the p-value is 5 %.

    One return sets Z2 to the published value. Its rounding (0.005) moves the p-value by
    about 0.0015, and 50,000 draws by 0.001 (one standard error).
    """
    law = _student(nu)
    returns = np.zeros(250)
    returns[0] = (critical - 1.0) * 250 * ALPHA * law.es
    series = _series(returns)
    result = es_backtest(
        series, _laws(law, series.index), confidence=CONFIDENCE, draws=50_000, rng=rng
    )
    assert result.z2 == pytest.approx(critical)
    assert result.z2_pvalue == pytest.approx(0.05, abs=0.0055)


def _rejections(
    draw: Callable[[], np.ndarray], law: TailLaw, *, level: float, rng: np.random.Generator
) -> tuple[float, float]:
    """Return how often Z1 and Z2 reject at ``level`` over 400 samples."""
    count = np.zeros(2)
    for _ in range(400):
        returns = _series(draw())
        result = es_backtest(
            returns, _laws(law, returns.index), confidence=CONFIDENCE, draws=999, rng=rng
        )
        count += np.array([result.z1_pvalue <= level, result.z2_pvalue <= level])
    return float(count[0]) / 400, float(count[1]) / 400


def test_the_tests_have_their_size_when_the_law_is_true(rng: np.random.Generator) -> None:
    law = _student(math.inf)
    z1, z2 = _rejections(lambda: rng.standard_normal(250), law, level=0.05, rng=rng)
    band = 4 * math.sqrt(0.05 * 0.95 / 400)
    assert abs(z1 - 0.05) < band
    assert abs(z2 - 0.05) < band


@pytest.mark.parametrize(("coverage", "power"), [(0.05, 0.471), (0.10, 0.974)])
def test_power_of_acerbi_and_szekely_table_1(
    coverage: float, power: float, rng: np.random.Generator
) -> None:
    """Z2's published power against a scaled Student-t (100 degrees), at the 4.0 % level."""
    law = _student(100.0)
    scale = law.es / _student(100.0, confidence=1.0 - coverage).es
    _, z2 = _rejections(lambda: scale * rng.standard_t(100.0, 250), law, level=0.040, rng=rng)
    assert abs(z2 - power) < 4 * math.sqrt(power * (1 - power) / 400)


# ------------------------------------------------------------------- edge cases
def test_no_exceedance_leaves_z1_empty(rng: np.random.Generator) -> None:
    series = _series([0.01, 0.0, 0.02])
    laws = _laws(_atom(confidence=0.8, var=0.03, es=0.04), series.index)
    result = es_backtest(series, laws, confidence=0.8, draws=999, rng=rng)
    assert math.isnan(result.z1)
    assert math.isnan(result.z1_pvalue)
    assert (result.z2, result.z2_pvalue) == (1.0, 1.0)
    assert result.notes == ("no exceedance: Z1 is not defined",)
    assert is_known(result.notes[0])  # has an Italian form


def test_a_return_equal_to_the_var_is_not_an_exceedance(rng: np.random.Generator) -> None:
    series = _series([-0.03, 0.01])
    laws = _laws(_atom(confidence=0.8, var=0.03, es=0.04), series.index)
    assert es_backtest(series, laws, confidence=0.8, draws=999, rng=rng).exceedances == 0


def test_z1_needs_a_simulated_path_with_an_exceedance(rng: np.random.Generator) -> None:
    confidence = 1.0 - 1e-9
    series = _series([-0.05, 0.01])
    laws = _laws(_atom(confidence=confidence, var=0.03, es=0.04), series.index)
    result = es_backtest(series, laws, confidence=confidence, draws=999, rng=rng)
    assert result.z1 == pytest.approx(-0.25)
    assert math.isnan(result.z1_pvalue)
    assert result.draws_without_exceedance == 999
    assert result.notes == ("no simulated path has an exceedance: Z1 has no p-value",)
    assert is_known(result.notes[0])  # has an Italian form


def test_an_es_that_does_not_exist_stops_the_tests(rng: np.random.Generator) -> None:
    good = _atom(confidence=0.8, var=0.03, es=0.04)
    series = _series([-0.05, 0.01, -0.035])
    laws = pd.Series([good, dataclasses.replace(good, es=math.nan), good], index=series.index)
    result = es_backtest(series, laws, confidence=0.8, draws=999, rng=rng)
    assert (result.n, result.exceedances) == (3, 2)
    for value in (result.z1, result.z1_pvalue, result.z2, result.z2_pvalue):
        assert math.isnan(value)
    assert result.notes == (
        "not run: the ES does not exist on 1 of 3 dates (the first is 2020-01-02)",
    )
    assert is_known(result.notes[0])  # has an Italian form


@pytest.mark.parametrize(("var", "es"), [(0.0, 0.04), (-0.01, 0.04), (-0.02, -0.01)])
def test_a_var_or_es_that_is_not_a_loss_stops_the_tests(
    var: float, es: float, rng: np.random.Generator
) -> None:
    series = _series([-0.05, 0.01])
    laws = _laws(_atom(confidence=0.8, var=var, es=es), series.index)
    result = es_backtest(series, laws, confidence=0.8, draws=999, rng=rng)
    assert math.isnan(result.z2)
    assert result.notes == (
        "not run: the VaR or ES is not a loss on 2 of 2 dates (the first is 2020-01-01)",
    )
    assert is_known(result.notes[0])  # has an Italian form


def test_the_same_seed_gives_the_same_result() -> None:
    laws = _laws(_student(5.0), HAND.index)
    first, second = (
        es_backtest(
            HAND * 100, laws, confidence=CONFIDENCE, draws=999, rng=np.random.default_rng(1)
        )
        for _ in range(2)
    )
    assert first == second


def test_invalid_inputs_are_refused(rng: np.random.Generator) -> None:
    law = _atom(confidence=0.8, var=0.03, es=0.04)
    laws = _laws(law, HAND.index)
    with pytest.raises(ValidationError, match="confidence"):
        es_backtest(HAND, laws, confidence=1.0, draws=999, rng=rng)
    with pytest.raises(ValidationError, match="draws must be a whole number >= 999"):
        es_backtest(HAND, laws, confidence=0.8, draws=998, rng=rng)
    with pytest.raises(ValidationError, match="at least two"):
        es_backtest(HAND.iloc[:1], laws.iloc[:1], confidence=0.8, draws=999, rng=rng)
    with pytest.raises(ValidationError, match="TailLaw"):
        es_backtest(HAND, HAND, confidence=0.8, draws=999, rng=rng)
    with pytest.raises(ValidationError, match="TailLaw"):
        es_backtest(HAND, [law] * 5, confidence=0.8, draws=999, rng=rng)  # type: ignore[arg-type]
    with pytest.raises(ValidationError, match="confidence of the laws"):
        es_backtest(HAND, laws, confidence=0.9, draws=999, rng=rng)
    with pytest.raises(ValidationError):
        es_backtest(HAND.iloc[1:], laws.iloc[:-1], confidence=0.8, draws=999, rng=rng)
    with pytest.raises(ValidationError, match="finite VaR"):
        _atom(confidence=0.8, var=math.nan, es=0.04)
    with pytest.raises(ValidationError, match="confidence"):
        _atom(confidence=0.0, var=0.03, es=0.04)


# -------------------------------------------------------------------- Basel zones
def test_basel_zones_at_250_days() -> None:
    """MAR99, Table 2: the cumulative probabilities and zones for 0 to 10 exceptions."""
    published = [8.11, 28.58, 54.32, 75.81, 89.22, 95.88, 98.63, 99.60, 99.89, 99.97, 99.99]
    results = [traffic_light(x, 250, confidence=0.99) for x in range(11)]
    assert [round(100 * r.cumulative_probability, 2) for r in results] == published
    assert [r.zone for r in results] == ["green"] * 5 + ["amber"] * 5 + ["red"]
    assert {(r.amber_from, r.red_from) for r in results} == {(5, 10)}
    assert all(r.basel for r in results)
    assert traffic_light(250, 250, confidence=0.99).zone == "red"


@pytest.mark.parametrize(
    ("n", "confidence", "amber", "red"),
    [(500, 0.99, 9, 15), (1000, 0.99, 15, 24), (250, 0.975, 11, 17), (60, 0.95, 6, 11)],
)
def test_zones_at_other_sizes_and_levels(n: int, confidence: float, amber: int, red: int) -> None:
    result = traffic_light(amber, n, confidence=confidence)
    assert (result.amber_from, result.red_from, result.zone) == (amber, red, "amber")
    assert result.basel is (confidence == 0.99)
    p = 1.0 - confidence
    by_hand = sum(math.comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(amber))
    assert by_hand < 0.95 <= result.cumulative_probability


def test_zones_need_enough_forecasts_for_a_green_one() -> None:
    """Five days at 99 %: no exceptions at all already has probability 0.951."""
    with pytest.raises(UndefinedMetricError, match="too few"):
        traffic_light(0, 5, confidence=0.99)
    assert traffic_light(0, 6, confidence=0.99).zone == "green"


@pytest.mark.parametrize(
    ("x", "n", "confidence"), [(-1, 250, 0.99), (251, 250, 0.99), (1.0, 250, 0.99), (0, 0, 0.99)]
)
def test_zones_refuse_impossible_counts(x: int, n: int, confidence: float) -> None:
    with pytest.raises(ValidationError, match="exceedances"):
        traffic_light(x, n, confidence=confidence)


def test_zones_refuse_a_wrong_confidence() -> None:
    with pytest.raises(ValidationError, match="confidence"):
        traffic_light(1, 250, confidence=1.0)
