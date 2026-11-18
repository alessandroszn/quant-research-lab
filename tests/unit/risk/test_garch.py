"""GARCH and GJR-GARCH volatility (design note 16.2, step 16.2a)."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
import pytest
from arch import arch_model
from scipy import integrate, optimize, stats
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch

from qrlab.core.errors import ValidationError
from qrlab.metrics.errors import UndefinedMetricError
from qrlab.metrics.risk import historical_var
from qrlab.risk import garch
from qrlab.risk.evt import evt_var_es, scaled_evt
from qrlab.risk.garch import (
    GarchSpec,
    fit_garch,
    garch_backcast,
    garch_diagnostics,
    garch_evt,
    garch_filter,
    garch_filtered_historical,
    garch_forecasts,
    garch_loglik,
    garch_var_es,
    garch_variance,
    parametric_var_es,
)
from qrlab.risk.var_backtest import var_backtest, var_forecasts

E = np.array([0.01, -0.02, 0.015])  # three residuals for the hand calculations


def _series(values: np.ndarray) -> pd.Series:
    return pd.Series(values, index=pd.date_range("2000-01-03", periods=len(values), freq="B"))


def _simulate(
    rng: np.random.Generator,
    n: int,
    *,
    omega: float,
    alpha: float,
    beta: float,
    gamma: float = 0.0,
    nu: float | None = None,
    mu: float = 0.0,
) -> pd.Series:
    """Return a GARCH or GJR path with unit-variance normal or Student-t innovations."""
    burn = 500
    if nu is None:
        z = rng.standard_normal(n + burn)
    else:
        z = rng.standard_t(nu, n + burn) * math.sqrt((nu - 2) / nu)
    variance = omega / (1 - alpha - gamma / 2 - beta)
    eps = np.empty(n + burn)
    for t in range(n + burn):
        eps[t] = math.sqrt(variance) * z[t]
        variance = omega + (alpha + gamma * (eps[t] < 0)) * eps[t] ** 2 + beta * variance
    return _series(mu + eps[burn:])


# ------------------------------------------------------------------------ by hand
def test_backcast_by_hand() -> None:
    # Weights 0.94^i normalised: (1, 0.94, 0.8836) / 2.8236.
    # (1e-4 + 0.94 * 4e-4 + 0.8836 * 2.25e-4) / 2.8236 = 6.7481e-4 / 2.8236 = 2.389892e-4
    assert garch_backcast(E) == pytest.approx(2.389892e-4, rel=1e-6)
    long = np.full(100, 0.01)
    assert garch_backcast(long) == pytest.approx(1e-4)  # at most 75 terms, weights sum to 1


def test_garch_variance_by_hand() -> None:
    # omega 1e-5, alpha 0.1, beta 0.8, backcast 1e-4:
    # s1 = 1e-5 + 0.1 * 1e-4 + 0.8 * 1e-4 = 1.0e-4
    # s2 = 1e-5 + 0.1 * 1e-4 (e1^2) + 0.8 * 1.0e-4 = 1.0e-4
    # s3 = 1e-5 + 0.1 * 4e-4 + 0.8 * 1.0e-4 = 1.3e-4
    # s4 = 1e-5 + 0.1 * 2.25e-4 + 0.8 * 1.3e-4 = 1.365e-4 (the next period's)
    variance = garch_variance(E, omega=1e-5, alpha=0.1, gamma=0.0, beta=0.8, backcast=1e-4)
    assert variance == pytest.approx([1.0e-4, 1.0e-4, 1.3e-4, 1.365e-4], rel=1e-12)


def test_gjr_variance_by_hand() -> None:
    # alpha 0.05, gamma 0.1, beta 0.8; the backcast counts half for gamma:
    # s1 = 1e-5 + 0.05e-4 + 0.1 * 0.5 * 1e-4 + 0.8e-4 = 1.0e-4
    # s2 (e1 = +0.01) = 1e-5 + 0.05 * 1e-4 + 0.8 * 1.0e-4 = 9.5e-5
    # s3 (e2 = -0.02) = 1e-5 + 0.15 * 4e-4 + 0.8 * 9.5e-5 = 1.46e-4
    # s4 (e3 = +0.015) = 1e-5 + 0.05 * 2.25e-4 + 0.8 * 1.46e-4 = 1.3805e-4
    variance = garch_variance(E, omega=1e-5, alpha=0.05, gamma=0.1, beta=0.8, backcast=1e-4)
    assert variance == pytest.approx([1.0e-4, 9.5e-5, 1.46e-4, 1.3805e-4], rel=1e-12)


def test_loglik_by_hand() -> None:
    variance = np.array([1.0e-4, 1.0e-4, 1.3e-4])  # e^2 / s^2 = 1, 4, 1.730769
    # Normal: -1/2 [3 ln(2 pi) + ln s^2 (sum -27.368656) + 6.730769] = 7.562128
    normal = garch_loglik(E, variance, distribution="normal", nu=None)
    assert normal.sum() == pytest.approx(7.562128, abs=1e-6)
    # Student-t, nu = 5, unit variance: c = ln G(3) - ln G(2.5) - ln(3 pi) / 2 = -0.713181;
    # 3c + 27.368656 / 2 - 3 [ln(4/3) + ln(7/3) + ln(1.576923)] = 6.773342
    t = garch_loglik(E, variance, distribution="t", nu=5.0)
    assert t.sum() == pytest.approx(6.773342, abs=1e-6)
    s = math.sqrt(3 / 5)  # the same through SciPy's Student-t density
    scipy = stats.t.logpdf(E / (np.sqrt(variance) * s), 5) - np.log(np.sqrt(variance) * s)
    assert t == pytest.approx(scipy, rel=1e-12)


def test_parametric_var_es_by_hand() -> None:
    # Normal, mu 0.0005, sigma 0.01, 99 %: z = 2.326348, phi(z) = 0.026652.
    var, es = parametric_var_es(mean=0.0005, volatility=0.01, confidence=0.99,
                                distribution="normal", nu=None)  # fmt: skip
    assert var == pytest.approx(-0.0005 + 0.02326348, abs=1e-8)
    assert es == pytest.approx(-0.0005 + 0.02665214, abs=1e-8)
    # Student-t, nu 5: t = 3.364930, s = sqrt(3/5) = 0.774597, f(t) = 0.010911;
    # VaR = -0.0005 + 0.01 * s * t = 0.025565;
    # ES = -0.0005 + 0.01 * s * f(t) / 0.01 * (5 + t^2) / 4 = 0.033988.
    var, es = parametric_var_es(mean=0.0005, volatility=0.01, confidence=0.99,
                                distribution="t", nu=5.0)  # fmt: skip
    assert var == pytest.approx(0.0255646, abs=1e-7)
    assert es == pytest.approx(0.0339884, abs=1e-7)
    # The ES is the mean of the quantiles beyond the VaR, by numerical integration.
    s = math.sqrt(3 / 5)
    tail = integrate.quad(lambda p: stats.t.ppf(p, 5) * s, 0.99, 1.0)[0] / 0.01
    assert es == pytest.approx(-0.0005 + 0.01 * tail, rel=1e-9)


def test_persistence_half_life_and_long_run_by_hand(rng: np.random.Generator) -> None:
    # alpha 0.05, gamma 0.1, beta 0.8: persistence 0.05 + 0.05 + 0.8 = 0.9;
    # half-life ln 0.5 / ln 0.9 = 6.578813; long-run variance 1e-5 / 0.1 = 1e-4.
    returns = _simulate(rng, 600, omega=1e-5, alpha=0.05, gamma=0.1, beta=0.8)
    spec = GarchSpec("gjr", "normal", "zero")
    fixed = garch_filter(returns, {"omega": 1e-5, "alpha": 0.05, "gamma": 0.1, "beta": 0.8},
                         spec)  # fmt: skip
    assert fixed.persistence == pytest.approx(0.9)
    assert fixed.half_life == pytest.approx(6.578813, rel=1e-6)
    assert fixed.long_run_volatility == pytest.approx(0.01)


# ------------------------------------------------------------- against arch
CASES = [
    ("garch", "normal", "constant"),
    ("garch", "t", "constant"),
    ("gjr", "normal", "zero"),
    ("gjr", "t", "constant"),
]


def _arch(returns: pd.Series, spec: GarchSpec) -> object:
    """Return the same model in the arch package, on returns in percent (arch's preferred scale)."""
    return arch_model(
        returns * 100.0,
        mean="constant" if spec.mean == "constant" else "zero",
        vol="garch",
        p=1,
        o=1 if spec.model == "gjr" else 0,
        q=1,
        dist="normal" if spec.distribution == "normal" else "t",
        rescale=False,
    )


def _to_percent(name: str, value: float) -> float:
    return {"mu": value * 100.0, "omega": value * 1e4}.get(name, value)


@pytest.mark.parametrize(("model", "distribution", "mean"), CASES)
def test_the_fit_agrees_with_arch(
    rng: np.random.Generator, model: str, distribution: str, mean: str
) -> None:
    returns = _simulate(rng, 2500, omega=2e-6, alpha=0.06, gamma=0.06 if model == "gjr" else 0.0,
                        beta=0.88, nu=6.0 if distribution == "t" else None,
                        mu=0.0004 if mean == "constant" else 0.0)  # fmt: skip
    spec = GarchSpec(model, distribution, mean)
    fit = fit_garch(returns, spec)
    reference = _arch(returns, spec).fit(disp="off")  # type: ignore[attr-defined]
    names = list(fit.params)
    theirs = dict(zip(names, reference.params.to_numpy(), strict=True))
    their_se = dict(zip(names, reference.std_err.to_numpy(), strict=True))
    n = len(returns)
    # The same likelihood: arch's is on returns times 100, so it is lower by n ln 100.
    assert fit.loglik == pytest.approx(reference.loglikelihood + n * math.log(100.0), abs=1e-3)
    for name in names:
        ours = _to_percent(name, fit.params[name])
        se = _to_percent(name, fit.std_errors[name])
        assert abs(ours - theirs[name]) <= max(0.01 * abs(theirs[name]), 0.1 * se), name
        assert se == pytest.approx(their_se[name], rel=0.05), name
    # At the same parameters, the same likelihood and volatility path to many digits.
    at_theirs = {k: v / 100.0 if k == "mu" else v / 1e4 if k == "omega" else v
                 for k, v in theirs.items()}  # fmt: skip
    fixed = garch_filter(returns, at_theirs, spec)
    held = _arch(returns, spec).fix(reference.params)  # type: ignore[attr-defined]
    assert fixed.loglik == pytest.approx(held.loglikelihood + n * math.log(100.0), rel=1e-8)
    assert fixed.volatility.to_numpy() == pytest.approx(
        held.conditional_volatility.to_numpy() / 100.0, rel=1e-10
    )


@pytest.mark.parametrize(("model", "distribution"), [("garch", "normal"), ("gjr", "t")])
def test_simulated_parameters_are_recovered(
    rng: np.random.Generator, model: str, distribution: str
) -> None:
    truth = {"mu": 0.0003, "omega": 2e-6, "alpha": 0.05, "beta": 0.9}
    if model == "gjr":
        truth |= {"gamma": 0.06, "beta": 0.87}
    if distribution == "t":
        truth["nu"] = 6.0
    returns = _simulate(rng, 4000, omega=truth["omega"], alpha=truth["alpha"],
                        gamma=truth.get("gamma", 0.0), beta=truth["beta"], nu=truth.get("nu"),
                        mu=truth["mu"])  # fmt: skip
    fit = fit_garch(returns, GarchSpec(model, distribution, "constant"))
    for name, value in truth.items():
        assert abs(fit.params[name] - value) < 2.5 * fit.std_errors[name], name
    assert fit.notes == ()


# -------------------------------------------------------------- what the fit gives
def test_the_fit_and_its_series(rng: np.random.Generator) -> None:
    returns = _simulate(rng, 1000, omega=1e-6, alpha=0.08, beta=0.9, mu=0.0005)
    fit = fit_garch(returns, GarchSpec("garch", "normal", "constant"))
    assert list(fit.params) == ["mu", "omega", "alpha", "beta"]
    assert fit.n == 1000
    assert fit.volatility.index.equals(returns.index)
    # z = (r - mu) / sigma, and the next volatility follows the recursion one step on.
    z = (returns - fit.params["mu"]) / fit.volatility
    assert fit.standardised.to_numpy() == pytest.approx(z.to_numpy())
    p = fit.params
    last = returns.iloc[-1] - p["mu"]
    expected = p["omega"] + p["alpha"] * last**2 + p["beta"] * fit.volatility.iloc[-1] ** 2
    assert fit.next_volatility == pytest.approx(math.sqrt(expected))
    # The backcast is taken from the residuals at the sample mean, as arch does.
    assert fit.backcast == pytest.approx(garch_backcast((returns - returns.mean()).to_numpy()))
    assert fit.persistence == pytest.approx(p["alpha"] + p["beta"])


def test_var_es_from_a_fit(rng: np.random.Generator) -> None:
    returns = _simulate(rng, 1500, omega=2e-6, alpha=0.08, beta=0.9, nu=5.0, mu=0.0003)
    fit = fit_garch(returns, GarchSpec("gjr", "t", "constant"))
    mu, sigma = fit.params["mu"], fit.next_volatility
    var, es = garch_var_es(fit, confidence=0.99)
    assert (var, es) == pytest.approx(parametric_var_es(
        mean=mu, volatility=sigma, confidence=0.99, distribution="t", nu=fit.params["nu"]
    ))  # fmt: skip
    # Filtered historical simulation: the empirical tail of z, scaled and shifted.
    fhs_var, fhs_es = garch_filtered_historical(fit, confidence=0.99)
    z = fit.standardised
    assert fhs_var == pytest.approx(-mu + sigma * historical_var(z, confidence=0.99))
    assert fhs_es > fhs_var
    # EVT on the GARCH residuals (McNeil and Frey 2000): the 16.1 fit on z, scaled and shifted.
    result = garch_evt(fit, confidence=0.99, threshold_quantile=0.9, min_exceedances=50)
    on_z = evt_var_es(z, confidence=0.99, threshold_quantile=0.9, min_exceedances=50)
    assert result.var == pytest.approx(-mu + sigma * on_z.var)
    assert result.es == pytest.approx(-mu + sigma * on_z.es)
    assert result.se_var == pytest.approx(sigma * on_z.se_var)
    assert result.next_volatility == pytest.approx(sigma)


def test_diagnostics_are_statsmodels_tests(rng: np.random.Generator) -> None:
    returns = _simulate(rng, 1200, omega=2e-6, alpha=0.1, beta=0.85, mu=0.0002)
    fit = fit_garch(returns, GarchSpec("garch", "normal", "constant"))
    table = garch_diagnostics(fit, lags=10)
    assert list(table.columns) == ["series", "test", "lags", "statistic", "pvalue"]
    eps = (returns - fit.params["mu"]).to_numpy()
    z = fit.standardised.to_numpy()
    expected = []
    for x in (eps, z):
        lb = acorr_ljungbox(x, lags=[10])
        lb2 = acorr_ljungbox(x**2, lags=[10])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            lm = het_arch(x, nlags=10)
        expected += [lb["lb_stat"].iloc[0], lb2["lb_stat"].iloc[0], lm[0]]
    assert table["statistic"].to_numpy() == pytest.approx(expected)
    assert table["series"].tolist() == ["returns"] * 3 + ["standardised residuals"] * 3
    # The model removes the clustering: ARCH-LM rejects on the returns, not on z.
    pvalues = table.set_index(["series", "test"])["pvalue"]
    assert pvalues[("returns", "ARCH-LM")] < 0.01
    assert pvalues[("standardised residuals", "ARCH-LM")] > 0.05


# ------------------------------------------------------------------- the backtest
def test_forecasts_refit_on_schedule(rng: np.random.Generator) -> None:
    returns = _simulate(rng, 700, omega=2e-6, alpha=0.08, beta=0.9)
    spec = GarchSpec("garch", "normal", "zero")
    forecasts = garch_forecasts(
        returns, window=300, refit_every=50, spec=spec,
        model=lambda f: garch_var_es(f, confidence=0.99)[0],
    )  # fmt: skip
    assert len(forecasts) == 400
    assert forecasts.index.equals(returns.index[300:])
    first = fit_garch(returns.iloc[:300], spec)
    assert forecasts.iloc[0] == pytest.approx(garch_var_es(first, confidence=0.99)[0])
    # Between refits the parameters stay, the window moves and the variance updates.
    held = garch_filter(returns.iloc[7:307], first.params, spec)
    assert forecasts.iloc[7] == pytest.approx(garch_var_es(held, confidence=0.99)[0])
    refit = fit_garch(returns.iloc[50:350], spec)
    assert forecasts.iloc[50] == pytest.approx(garch_var_es(refit, confidence=0.99)[0])


def test_garch_var_passes_where_historical_var_clusters(rng: np.random.Generator) -> None:
    returns = _simulate(rng, 3000, omega=2e-6, alpha=0.1, beta=0.88)
    spec = GarchSpec("garch", "normal", "zero")
    ours = garch_forecasts(returns, window=500, refit_every=100, spec=spec,
                           model=lambda f: garch_var_es(f, confidence=0.99)[0])  # fmt: skip
    test = var_backtest(returns.loc[ours.index], ours, confidence=0.99)
    assert test.kupiec_pvalue > 0.05
    assert test.independence_pvalue > 0.05
    history = var_forecasts(returns, window=500,
                            model=lambda r: historical_var(r, confidence=0.99))  # fmt: skip
    plain = var_backtest(returns.loc[history.index], history, confidence=0.99)
    assert plain.independence_pvalue < 0.05  # its exceedances come in clusters


# ------------------------------------------------------------- refusals and notes
def test_the_spec_is_checked() -> None:
    with pytest.raises(ValidationError, match="model must be one of"):
        GarchSpec("egarch", "normal", "zero")
    with pytest.raises(ValidationError, match="distribution must be one of"):
        GarchSpec("garch", "skewt", "zero")
    with pytest.raises(ValidationError, match="mean must be one of"):
        GarchSpec("garch", "normal", "arma")


def test_short_or_flat_histories_are_refused(rng: np.random.Generator) -> None:
    spec = GarchSpec("garch", "normal", "constant")
    with pytest.raises(ValidationError, match="120 returns; a GARCH fit needs at least 250"):
        fit_garch(_series(rng.normal(0, 0.01, 120)), spec)
    with pytest.raises(UndefinedMetricError, match="zero variance"):
        fit_garch(_series(np.full(300, 0.001)), spec)
    with pytest.raises(ValidationError, match="lags must be"):
        garch_diagnostics(fit_garch(_series(rng.normal(0, 0.01, 300)), spec), lags=0)
    with pytest.raises(ValidationError, match="refit_every must be"):
        garch_forecasts(_series(rng.normal(0, 0.01, 300)), window=260, refit_every=0,
                        spec=spec, model=lambda f: 0.0)  # fmt: skip
    with pytest.raises(ValidationError, match="missing parameters: mu, beta"):
        garch_filter(_series(rng.normal(0, 0.01, 300)), {"omega": 1e-6, "alpha": 0.1}, spec)


def test_a_fit_that_does_not_converge_is_refused(
    rng: np.random.Generator, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = optimize.minimize

    def failing(*args: object, **kwargs: object) -> object:
        result = original(*args, **kwargs)  # type: ignore[call-overload]
        result.success, result.message = False, "made to fail"
        return result

    monkeypatch.setattr(optimize, "minimize", failing)
    returns = _simulate(rng, 400, omega=2e-6, alpha=0.08, beta=0.9)
    with pytest.raises(UndefinedMetricError, match="the GARCH fit did not converge: made to fail"):
        fit_garch(returns, GarchSpec("garch", "normal", "zero"))


def test_notes_at_the_bounds(rng: np.random.Generator) -> None:
    # Independent normal returns: no clustering, so alpha goes to its bound at 0.
    returns = _series(rng.normal(0.0, 0.01, 1500))
    fit = fit_garch(returns, GarchSpec("garch", "t", "zero"))
    assert "alpha is at its bound" in " ".join(fit.notes)
    assert math.isnan(fit.std_errors["alpha"])
    # A Student-t with very many degrees is effectively normal.
    wide = garch_filter(returns, {"omega": 1e-6, "alpha": 0.05, "beta": 0.9, "nu": 200.0},
                        GarchSpec("garch", "t", "zero"))  # fmt: skip
    assert "the Student-t is close to normal (nu 200 > 100)" in wide.notes
    # Persistence near 1: volatility close to integrated.
    near = garch_filter(returns, {"omega": 1e-9, "alpha": 0.05, "beta": 0.9495},
                        GarchSpec("garch", "normal", "zero"))  # fmt: skip
    assert "close to integrated" in " ".join(near.notes)


def test_the_limits_of_persistence(rng: np.random.Generator) -> None:
    returns = _series(rng.normal(0.0, 0.01, 300))
    spec = GarchSpec("garch", "normal", "zero")
    flat = garch_filter(returns, {"omega": 1e-4, "alpha": 0.0, "beta": 0.0}, spec)
    assert flat.half_life == 0.0  # no memory: a shock is gone the next period
    assert flat.long_run_volatility == pytest.approx(0.01)
    integrated = garch_filter(returns, {"omega": 1e-6, "alpha": 0.1, "beta": 0.9}, spec)
    assert integrated.half_life == math.inf
    assert math.isnan(integrated.long_run_volatility)


def test_standard_errors_that_cannot_be_computed(
    rng: np.random.Generator, monkeypatch: pytest.MonkeyPatch
) -> None:
    def singular(*args: object) -> np.ndarray:
        raise np.linalg.LinAlgError("singular")

    monkeypatch.setattr(garch, "_robust_covariance", singular)
    returns = _simulate(rng, 400, omega=2e-6, alpha=0.08, beta=0.9)
    fit = fit_garch(returns, GarchSpec("garch", "normal", "zero"))
    assert all(math.isnan(v) for v in fit.std_errors.values())
    assert "some standard errors could not be computed" in " ".join(fit.notes)


def test_inputs_of_the_risk_functions_are_checked(rng: np.random.Generator) -> None:
    with pytest.raises(ValidationError, match="confidence must be a float"):
        parametric_var_es(mean=0.0, volatility=0.01, confidence=1.5, distribution="normal", nu=None)
    with pytest.raises(ValidationError, match="a Student-t needs nu > 2"):
        parametric_var_es(mean=0.0, volatility=0.01, confidence=0.99, distribution="t", nu=None)
    returns = _series(rng.normal(0.0, 0.01, 300))
    with pytest.raises(ValidationError, match="window must be an int >= 2"):
        garch_forecasts(returns, window=1, refit_every=1, spec=GarchSpec("garch", "normal", "zero"),
                        model=lambda f: 0.0)  # fmt: skip
    with pytest.raises(ValidationError, match="scale must be positive"):
        scaled_evt(returns, scale=0.0, location=0.0, confidence=0.99, threshold_quantile=0.9,
                   min_exceedances=25)  # fmt: skip


def test_module_constants() -> None:
    assert garch.MIN_OBSERVATIONS == 250
    assert garch.MODELS == ("garch", "gjr")
    assert garch.DISTRIBUTIONS == ("normal", "t")
    assert garch.MEANS == ("constant", "zero")
