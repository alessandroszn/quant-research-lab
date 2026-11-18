"""Extreme value theory for tail risk (note 16.1): by hand, against SciPy, on known models."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from scipy import optimize, stats

from qrlab.core.errors import ValidationError
from qrlab.metrics.errors import UndefinedMetricError
from qrlab.risk import (
    EvtTail,
    GpdFit,
    evt,
    evt_stability,
    evt_tail,
    evt_var_es,
    filtered_evt,
    fit_gpd,
    gpd_var_es,
    hill,
    mean_excess,
)


def _series(values: np.ndarray) -> pd.Series:
    return pd.Series(values, index=pd.date_range("2000-01-03", periods=len(values), freq="B"))


# ------------------------------------------------------------------ the tail formulas by hand
def test_var_and_es_by_hand() -> None:
    # u = 2 %, beta = 1 %, xi = 0.25, n = 1000, N_u = 100, alpha = 99 %:
    # t = (1000 / 100) * 0.01 = 0.1, t^(-xi) = 10^0.25 = 1.778279,
    # VaR = 0.02 + 0.01 / 0.25 * 0.778279 = 0.051131,
    # ES = (0.051131 + 0.01 - 0.25 * 0.02) / 0.75 = 0.074842.
    var, es = gpd_var_es(threshold=0.02, xi=0.25, beta=0.01, n=1000, n_exceed=100,
                         confidence=0.99)  # fmt: skip
    assert var == pytest.approx(0.02 + 0.04 * (10**0.25 - 1), abs=1e-12)
    assert var == pytest.approx(0.051131, abs=1e-6)
    assert es == pytest.approx(0.074842, abs=1e-6)
    # xi = 0, the exponential limit: VaR = u - beta ln t = 0.02 + 0.01 ln 10 = 0.043026,
    # ES = VaR + beta = 0.053026.
    var0, es0 = gpd_var_es(threshold=0.02, xi=0.0, beta=0.01, n=1000, n_exceed=100,
                           confidence=0.99)  # fmt: skip
    assert var0 == pytest.approx(0.02 + 0.01 * math.log(10), abs=1e-12)
    assert es0 == pytest.approx(var0 + 0.01, abs=1e-12)
    # The general formula tends to the limit as xi tends to 0.
    near, _ = gpd_var_es(threshold=0.02, xi=1e-5, beta=0.01, n=1000, n_exceed=100,
                         confidence=0.99)  # fmt: skip
    assert near == pytest.approx(var0, abs=1e-6)
    # With xi >= 1 the expected shortfall does not exist.
    var1, es1 = gpd_var_es(threshold=0.02, xi=1.2, beta=0.01, n=1000, n_exceed=100,
                           confidence=0.99)  # fmt: skip
    assert math.isfinite(var1)
    assert math.isnan(es1)


def test_the_confidence_must_lie_beyond_the_threshold() -> None:
    with pytest.raises(ValidationError, match="beyond the threshold"):
        gpd_var_es(threshold=0.02, xi=0.1, beta=0.01, n=1000, n_exceed=100, confidence=0.85)


# ----------------------------------------------------------------------------- the GPD fit
def test_fit_matches_scipy(rng: np.random.Generator) -> None:
    y = stats.genpareto.rvs(0.2, scale=0.01, size=400, random_state=rng)
    fit = fit_gpd(y)
    shape, _, scale = stats.genpareto.fit(y, floc=0.0)
    assert fit.xi == pytest.approx(shape, abs=2e-3)
    assert fit.beta == pytest.approx(scale, rel=2e-3)
    assert fit.n_exceed == 400
    assert fit.loglik == pytest.approx(
        float(np.sum(stats.genpareto.logpdf(y, fit.xi, scale=fit.beta))), rel=1e-9
    )


def test_estimates_recover_known_parameters(rng: np.random.Generator) -> None:
    # Within two standard errors on a large sample; the observed standard errors agree with
    # the asymptotic ones of Smith (1987): var(xi) = (1 + xi)^2 / N and
    # var(beta) = 2 beta^2 (1 + xi) / N.
    xi, beta, n = 0.25, 0.02, 4000
    y = stats.genpareto.rvs(xi, scale=beta, size=n, random_state=rng)
    fit = fit_gpd(y)
    assert abs(fit.xi - xi) < 2 * fit.se_xi
    assert abs(fit.beta - beta) < 2 * fit.se_beta
    assert fit.se_xi == pytest.approx(math.sqrt((1 + xi) ** 2 / n), rel=0.1)
    assert fit.se_beta == pytest.approx(math.sqrt(2 * beta**2 * (1 + xi) / n), rel=0.1)
    # Exponential exceedances: xi near 0, beta near the mean.
    expo = rng.exponential(0.03, size=3000)
    flat = fit_gpd(expo)
    assert abs(flat.xi) < 2 * flat.se_xi
    assert flat.beta == pytest.approx(0.03, rel=0.08)


def test_fit_refusals() -> None:
    with pytest.raises(ValidationError, match="at least 10 exceedances"):
        fit_gpd(np.array([0.1, 0.2, 0.3]))
    with pytest.raises(ValidationError, match="positive"):
        fit_gpd(np.array([0.1] * 9 + [-0.1, 0.2]))
    with pytest.raises(UndefinedMetricError, match="all equal"):
        fit_gpd(np.full(20, 0.01))


# --------------------------------------------------------------------- the Hill estimator
def test_hill_on_a_pareto_sample_by_hand() -> None:
    # Five losses above u = 1: ln(8), ln(4), ln(2), ln(2), ln(1) over ln(1) = 0;
    # Hill = (3 ln 2 + 2 ln 2 + ln 2 + ln 2 + 0) / 5 = 7 ln 2 / 5.
    losses = np.array([8.0, 4.0, 2.0, 2.0, 1.0, 1.0, 0.5])
    assert hill(losses, k=5) == pytest.approx(7 * math.log(2) / 5, abs=1e-12)
    assert hill(np.array([1.0, 0.5, -0.1]), k=2) is None  # u <= 0: undefined
    with pytest.raises(ValidationError, match="k must be between 1 and 6"):
        hill(losses, k=7)


def test_hill_on_a_known_tail(rng: np.random.Generator) -> None:
    # Pareto with tail index 4: xi = 0.25.
    losses = (1.0 / rng.uniform(size=20000)) ** 0.25
    assert hill(np.sort(losses)[::-1], k=2000) == pytest.approx(0.25, abs=0.02)


# ------------------------------------------------------------------------ from returns
def test_evt_tail_from_returns(rng: np.random.Generator) -> None:
    returns = _series(stats.t.rvs(4, scale=0.01, size=2000, random_state=rng))
    tail = evt_tail(returns, threshold_quantile=0.90, min_exceedances=50)
    losses = -returns.to_numpy()
    # N_u = floor(2000 * 0.10) = 200 losses above u, the 201st largest loss.
    assert tail.n == 2000
    assert tail.n_exceed == 200
    assert tail.threshold == pytest.approx(np.sort(losses)[::-1][200])
    # The fit equals SciPy's on the same exceedances (2000 draws are too few to recover the
    # Student-t's 0.25 at this threshold: see the large-sample test below).
    ordered = np.sort(losses)[::-1]
    shape, _, scale = stats.genpareto.fit(ordered[:200] - tail.threshold, floc=0.0)
    assert tail.fit.xi == pytest.approx(shape, abs=2e-3)
    assert tail.fit.beta == pytest.approx(scale, rel=2e-3)
    assert tail.hill_xi is not None


def test_a_large_student_t_sample_recovers_its_tail(rng: np.random.Generator) -> None:
    # Student-t with 4 degrees of freedom: xi = 1/4. With 100 000 draws and the 99 % threshold
    # (1000 exceedances), xi is within two standard errors and the 99.9 % VaR within two
    # standard errors of the true quantile.
    returns = pd.Series(
        stats.t.rvs(4, scale=0.01, size=100_000, random_state=rng),
        index=pd.date_range("1700-01-01", periods=100_000, freq="D"),
    )
    result = evt_var_es(returns, confidence=0.999, threshold_quantile=0.99, min_exceedances=500)
    assert abs(result.tail.fit.xi - 0.25) < 2 * result.tail.fit.se_xi
    truth = -stats.t.ppf(0.001, 4, scale=0.01)
    assert abs(result.var - truth) < 2 * result.se_var


def test_evt_var_es_and_its_standard_errors(rng: np.random.Generator) -> None:
    returns = _series(stats.t.rvs(4, scale=0.01, size=5000, random_state=rng))
    result = evt_var_es(returns, confidence=0.99, threshold_quantile=0.95, min_exceedances=50)
    true_var = -stats.t.ppf(0.01, 4, scale=0.01)
    assert result.var == pytest.approx(true_var, rel=0.1)
    assert result.es > result.var
    assert 0 < result.se_var < result.var
    assert result.se_es > 0
    # The delta-method standard error of VaR, checked against a finite difference.
    t = result.tail
    step = 1e-6
    up, _ = gpd_var_es(threshold=t.threshold, xi=t.fit.xi + step, beta=t.fit.beta, n=t.n,
                       n_exceed=t.n_exceed, confidence=0.99)  # fmt: skip
    down, _ = gpd_var_es(threshold=t.threshold, xi=t.fit.xi - step, beta=t.fit.beta, n=t.n,
                         n_exceed=t.n_exceed, confidence=0.99)  # fmt: skip
    d_xi = (up - down) / (2 * step)
    right, _ = gpd_var_es(threshold=t.threshold, xi=t.fit.xi, beta=t.fit.beta + step, n=t.n,
                          n_exceed=t.n_exceed, confidence=0.99)  # fmt: skip
    left, _ = gpd_var_es(threshold=t.threshold, xi=t.fit.xi, beta=t.fit.beta - step, n=t.n,
                         n_exceed=t.n_exceed, confidence=0.99)  # fmt: skip
    d_beta = (right - left) / (2 * step)
    gradient = np.array([d_xi, d_beta])
    cov = np.array([[t.fit.se_xi**2, t.fit.cov], [t.fit.cov, t.fit.se_beta**2]])
    assert result.se_var == pytest.approx(math.sqrt(gradient @ cov @ gradient), rel=1e-3)


def test_filtered_evt_scales_by_the_next_volatility(rng: np.random.Generator) -> None:
    returns = _series(stats.t.rvs(5, scale=0.01, size=3000, random_state=rng))
    result = filtered_evt(returns, confidence=0.99, decay=0.94, warmup=50,
                          threshold_quantile=0.90, min_exceedances=50)  # fmt: skip
    assert result.next_volatility is not None
    assert result.tail.n == 3000 - 50  # the standardised returns after the warm-up
    plain = evt_var_es(returns, confidence=0.99, threshold_quantile=0.90, min_exceedances=50)
    assert result.var > 0
    assert result.var != pytest.approx(plain.var, rel=1e-9)


def test_refusals_from_returns(rng: np.random.Generator) -> None:
    short = _series(rng.normal(0, 0.01, size=120))
    with pytest.raises(ValidationError, match=r"12 exceedances .* need 50"):
        evt_var_es(short, confidence=0.99, threshold_quantile=0.90, min_exceedances=50)
    returns = _series(rng.normal(0, 0.01, size=1000))
    with pytest.raises(ValidationError, match="threshold_quantile"):
        evt_var_es(returns, confidence=0.99, threshold_quantile=0.5, min_exceedances=50)
    with pytest.raises(ValidationError, match="min_exceedances"):
        evt_var_es(returns, confidence=0.99, threshold_quantile=0.9, min_exceedances=5)
    with pytest.raises(ValidationError, match="beyond the threshold"):
        evt_var_es(returns, confidence=0.85, threshold_quantile=0.9, min_exceedances=50)


def test_es_is_empty_when_the_tail_is_too_heavy() -> None:
    heavy = EvtTail(0.02, 1000, 100, GpdFit(1.2, 0.01, 0.1, 0.002, 0.0, 0.0, 100), None)
    var, es, se_var, se_es, note = evt._evt(heavy, 0.99)
    assert math.isfinite(var)
    assert se_var > 0
    assert math.isnan(es)
    assert math.isnan(se_es)
    assert note.startswith("ES does not exist: the fitted shape is 1.200 >= 1")


def test_a_loss_rarer_than_the_history_is_flagged(rng: np.random.Generator) -> None:
    returns = _series(stats.t.rvs(4, scale=0.01, size=5000, random_state=rng))
    result = evt_var_es(returns, confidence=0.9999, threshold_quantile=0.95, min_exceedances=50)
    assert "beyond the data: a loss this rare is 1 in 10000, the history has 5000" in result.note


def test_gradients_at_xi_zero_match_finite_differences() -> None:
    # The exponential limit: d VaR / d xi = beta (ln t)^2 / 2, d VaR / d beta = -ln t.
    args = {"threshold": 0.02, "beta": 0.01, "n": 1000, "n_exceed": 100, "confidence": 0.99}
    d_var, d_es = evt._gradients(0.02, 0.0, 0.01, 1000, 100, 0.99)
    step = 1e-4
    up, _ = gpd_var_es(xi=step, **args)  # type: ignore[arg-type]
    down, _ = gpd_var_es(xi=-step, **args)  # type: ignore[arg-type]
    assert d_var[0] == pytest.approx((up - down) / (2 * step), rel=1e-4)
    assert d_var[1] == pytest.approx(math.log(10), rel=1e-12)  # -ln(0.1)
    assert d_es[1] == pytest.approx(d_var[1] + 1.0)
    assert d_es[0] == pytest.approx(d_var[0])
    _, heavy = evt._gradients(0.02, 1.5, 0.01, 1000, 100, 0.99)
    assert np.isnan(heavy).all()


def test_a_simplex_outside_the_support_does_not_break_the_fit() -> None:
    # Regression (found in 16.2a): on these exceedances, several Nelder-Mead vertices fell
    # outside the GPD's support, where the likelihood is infinite, and inf - inf in SciPy's
    # stopping rule raised "invalid value encountered in subtract". Warnings are errors here.
    y = np.array([
        1.690287, 1.303687, 1.245173, 1.217633, 1.044881, 0.892684, 0.775481, 0.717288,
        0.705218, 0.702257, 0.687182, 0.682892, 0.681947, 0.640893, 0.613956, 0.607126,
        0.601728, 0.582593, 0.540642, 0.53887, 0.528281, 0.502381, 0.453954, 0.431025,
        0.426899, 0.422168, 0.415346, 0.397118, 0.345084, 0.329228, 0.327657, 0.316418,
        0.302689, 0.260305, 0.215804, 0.200716, 0.188425, 0.187325, 0.175875, 0.149643,
        0.149439, 0.145578, 0.131298, 0.127512, 0.124394, 0.040289, 0.036685, 0.022858,
        0.014749, 0.012303,
    ])  # fmt: skip
    fit = fit_gpd(y)
    shape, _, scale = stats.genpareto.fit(y, floc=0.0)
    assert fit.xi == pytest.approx(shape, abs=2e-3)
    assert fit.beta == pytest.approx(scale, rel=2e-3)


def test_the_likelihood_and_its_guards() -> None:
    y = np.array([0.01, 0.02, 0.05])
    assert evt._negloglik(0.1, -0.01, y) == math.inf  # scale must be positive
    assert evt._negloglik(0.0, 0.02, y) == pytest.approx(3 * math.log(0.02) + 0.08 / 0.02)
    assert evt._negloglik(-0.5, 0.02, y) == math.inf  # 1 - 0.5 * 0.05 / 0.02 < 0
    with pytest.raises(UndefinedMetricError, match="not positive definite"):
        evt._covariance(-0.45, 0.02, y)  # outside the support: no information


def test_fits_that_are_refused(rng: np.random.Generator, monkeypatch: pytest.MonkeyPatch) -> None:
    # Uniform exceedances have xi = -1: below -1/2 the standard errors do not hold.
    with pytest.raises(UndefinedMetricError, match="at or below -1/2"):
        fit_gpd(rng.uniform(0.0, 0.01, size=300))
    original = optimize.minimize

    def failing(*args: object, **kwargs: object) -> object:
        result = original(*args, **kwargs)  # type: ignore[call-overload]
        result.success, result.message = False, "made to fail"
        return result

    monkeypatch.setattr(optimize, "minimize", failing)
    with pytest.raises(UndefinedMetricError, match="did not converge: made to fail"):
        fit_gpd(rng.exponential(0.01, size=100))

    def outside(*args: object, **kwargs: object) -> object:
        result = original(*args, **kwargs)  # type: ignore[call-overload]
        result.fun = 1e300  # "converged", but where the likelihood is zero
        return result

    monkeypatch.setattr(optimize, "minimize", outside)
    with pytest.raises(UndefinedMetricError, match="did not converge: it ended outside the"):
        fit_gpd(rng.exponential(0.01, size=100))


# ----------------------------------------------------------------- stability and mean excess
def test_stability_and_mean_excess(rng: np.random.Generator) -> None:
    returns = _series(stats.t.rvs(4, scale=0.01, size=3000, random_state=rng))
    quantiles = (0.85, 0.90, 0.95)
    table = evt_stability(returns, confidence=0.99, quantiles=quantiles, min_exceedances=50)
    assert list(table["threshold_quantile"]) == list(quantiles)
    assert list(table.columns) == [
        "threshold_quantile", "threshold", "exceedances", "xi", "se_xi", "modified_scale",
        "var", "es", "note",
    ]  # fmt: skip
    one = evt_var_es(returns, confidence=0.99, threshold_quantile=0.90, min_exceedances=50)
    row = table[table["threshold_quantile"] == 0.90].iloc[0]
    assert row["var"] == pytest.approx(one.var)
    assert row["modified_scale"] == pytest.approx(one.tail.fit.beta - one.tail.fit.xi
                                                  * one.tail.threshold)  # fmt: skip
    # A threshold that leaves too few exceedances is listed with a note, not dropped.
    sparse = evt_stability(returns, confidence=0.999, quantiles=(0.90, 0.99), min_exceedances=50)
    assert sparse["note"].iloc[1] != ""
    assert math.isnan(sparse["xi"].iloc[1])
    excess = mean_excess(returns, quantiles=quantiles)
    losses = -returns.to_numpy()
    u = excess["threshold"].iloc[0]
    assert excess["mean_excess"].iloc[0] == pytest.approx(float(np.mean(losses[losses > u] - u)))
    beyond = mean_excess(returns, quantiles=(0.9999,))  # no loss above: an empty row
    assert beyond["exceedances"].iloc[0] == 0
    assert math.isnan(beyond["mean_excess"].iloc[0])
