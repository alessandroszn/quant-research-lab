"""Stress tests run backwards, and shocks that spread (design note 16.5).

The linear cases are worked out by hand; the betas are checked against statsmodels' OLS and
the probabilities against a seeded Monte Carlo of the same normal model.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy import stats

from qrlab.core.errors import ValidationError
from qrlab.lab import MIN_PERIODS, PROBABILITY_FLOOR, propagate, reverse_stress


def _window(rng: np.random.Generator, n: int = 240) -> pd.DataFrame:
    """Monthly simple returns of equity, bonds and cash; bonds lean on equity."""
    equity = rng.normal(0.006, 0.045, n)
    bonds = 0.002 + 0.15 * (equity - 0.006) + rng.normal(0.0, 0.012, n)
    cash = rng.normal(0.001, 0.001, n)
    index = pd.date_range("2000-01-31", periods=n, freq="ME", name="date")
    return pd.DataFrame({"equity": equity, "bonds": bonds, "cash": cash}, index=index)


# ------------------------------------------------------------------------------ by hand
def test_one_propagation_by_hand() -> None:
    # Two blocks with correlation 0.5 and volatilities 20 % and 10 % (log returns): the beta of
    # the second on the first is 0.5 * 0.10 / 0.20 = 0.25, so a log move of -30 % on the first
    # gives -7.5 % on the second, a simple return of exp(-0.075) - 1 = -7.2257 %.
    z = np.random.default_rng(0).standard_normal((20000, 2))
    z = (z - z.mean(axis=0)) / z.std(axis=0, ddof=1)
    z[:, 1] -= float(np.asarray(np.corrcoef(z.T))[0, 1]) * z[:, 0]  # exactly uncorrelated ...
    z[:, 1] /= z[:, 1].std(ddof=1)
    first = 0.20 * z[:, 0]
    second = 0.10 * (0.5 * z[:, 0] + math.sqrt(0.75) * z[:, 1])  # ... then correlation 0.5
    logs = pd.DataFrame({"a": first, "b": second})
    window = logs.apply(np.expm1)
    table = propagate(window, {"a": math.expm1(-0.30)}, ["b"])
    assert table.loc["b", "beta_from"] == "a"
    assert table.loc["b", "log_move"] == pytest.approx(-0.075, abs=1e-12)
    assert table.loc["b", "move"] == pytest.approx(math.expm1(-0.075), abs=1e-12)
    assert table.loc["b", "r_squared"] == pytest.approx(0.25, abs=1e-12)  # rho squared
    # the residual volatility: 0.10 * sqrt(1 - 0.25)
    assert table.loc["b", "residual_volatility"] == pytest.approx(0.10 * math.sqrt(0.75), rel=1e-3)


def test_the_linear_design_point_by_hand() -> None:
    # Two blocks, zero means, volatilities 20 % and 10 %, independent, weights one half each:
    # w'Sigma w = 0.25 * 0.04 + 0.25 * 0.01 = 0.0125 (volatility 0.1118). For a linear loss of
    # c = 2 * 0.1118 = 0.2236, d = 2 and x* = -c Sigma w / 0.0125 = (-0.3578, -0.0894).
    from qrlab.lab.stress import design_point

    mean = np.zeros(2)
    cov = np.diag([0.04, 0.01])
    w = np.array([0.5, 0.5])
    c = 2 * math.sqrt(0.0125)
    x, d = design_point(mean, cov, w, target=-c, linear=True)
    np.testing.assert_allclose(x, [-0.35777, -0.08944], atol=1e-5)
    assert d == pytest.approx(2.0, abs=1e-12)
    assert stats.norm.cdf(-d) == pytest.approx(0.02275, abs=1e-5)
    # The exact (simple-return) problem from the same start finds a point on its own surface.
    exact, distance = design_point(mean, cov, w, target=-0.20, linear=False)
    assert float(w @ np.expm1(exact)) == pytest.approx(-0.20, abs=1e-10)
    assert distance > 0


# ------------------------------------------------------------------------------ statsmodels
def test_the_betas_against_statsmodels(rng: np.random.Generator) -> None:
    window = _window(rng)
    shock = {"equity": -0.30, "cash": 0.0}
    table = propagate(window, shock, ["bonds"])
    logs = np.log1p(window)
    fit = sm.OLS(logs["bonds"], sm.add_constant(logs[["equity", "cash"]])).fit()
    s = np.log1p(np.array([-0.30, 0.0]))
    move = float(fit.params[["equity", "cash"]].to_numpy() @ s)
    variance = float(
        s @ fit.cov_params().loc[["equity", "cash"], ["equity", "cash"]].to_numpy() @ s
    )
    assert table.loc["bonds", "log_move"] == pytest.approx(move, abs=1e-12)
    assert table.loc["bonds", "log_std_error"] == pytest.approx(math.sqrt(variance), rel=1e-10)
    assert table.loc["bonds", "r_squared"] == pytest.approx(fit.rsquared, abs=1e-12)
    assert table.loc["bonds", "residual_volatility"] == pytest.approx(
        math.sqrt(fit.mse_resid), rel=1e-10
    )
    # the simple move's error by the delta method: exp(m) times the log one
    assert table.loc["bonds", "std_error"] == pytest.approx(
        math.exp(move) * math.sqrt(variance), rel=1e-10
    )
    assert table.loc["bonds", "beta_from"] == "equity, cash"


def test_the_probability_against_monte_carlo(rng: np.random.Generator) -> None:
    window = _window(rng)
    weights = pd.Series({"equity": 0.6, "bonds": 0.4})
    result = reverse_stress(window, weights, loss=0.15, horizon=12)
    logs = window.apply(np.log1p)
    mean = 12 * logs.mean().to_numpy()
    cov = 12 * logs.cov().to_numpy()
    draws = np.random.default_rng(1).multivariate_normal(mean, cov, size=400_000)
    full = weights.reindex(window.columns, fill_value=0.0).to_numpy()
    simulated = float((np.expm1(draws) @ full <= -0.15).mean())
    # FORM is exact for a linear loss; the simple-return loss is mildly curved, so the two
    # agree to within a tenth here (the Monte Carlo's own error is about 1 % of it).
    assert result.probability == pytest.approx(simulated, rel=0.10)
    assert result.probability == pytest.approx(stats.norm.cdf(-result.distance))


# ------------------------------------------------------------------------------ the reverse test
def test_the_reverse_stress(rng: np.random.Generator) -> None:
    window = _window(rng)
    weights = pd.Series({"equity": 0.6, "bonds": 0.3, "cash": 0.1})
    result = reverse_stress(window, weights, loss=0.25, horizon=12)
    assert result.loss == 0.25
    assert result.horizon == 12
    # The contributions add up to the loss, and the move is the most likely one: a constrained
    # optimiser from another start finds the same point.
    assert float(result.contributions.sum()) == pytest.approx(-0.25, abs=1e-10)
    assert list(result.moves.index) == ["equity", "bonds", "cash"]
    assert result.moves["equity"] < result.moves["bonds"] < 0  # equity does most of it
    logs = window.apply(np.log1p)
    mean, cov = 12 * logs.mean().to_numpy(), 12 * logs.cov().to_numpy()
    inverse = np.linalg.inv(cov)
    w = weights.to_numpy()

    def distance(x: np.ndarray) -> float:
        return float((x - mean) @ inverse @ (x - mean))

    from scipy import optimize

    def loss_of(x: np.ndarray) -> np.ndarray:
        return np.array([float(w @ np.expm1(x))])

    def slope(x: np.ndarray) -> np.ndarray:
        return np.asarray((w * np.exp(x))[None, :])

    def curvature(x: np.ndarray, v: np.ndarray) -> np.ndarray:
        return np.asarray(np.diag(v[0] * w * np.exp(x)))

    def gradient(x: np.ndarray) -> np.ndarray:
        return np.asarray(2 * inverse @ (x - mean))

    def hessian(x: np.ndarray) -> np.ndarray:
        return np.asarray(2 * inverse)

    # SciPy calls a constraint's hess(x, v), as documented; its stubs say hess(x).
    surface = optimize.NonlinearConstraint(
        loss_of,
        -0.25,
        -0.25,
        jac=slope,
        hess=curvature,  # type: ignore[arg-type]
    )
    other = optimize.minimize(
        distance, np.full(3, -0.5), method="trust-constr", constraints=[surface],
        jac=gradient, hess=hessian, options={"gtol": 1e-12, "xtol": 1e-12},
    )  # fmt: skip
    np.testing.assert_allclose(np.log1p(result.moves.to_numpy()), other.x, atol=1e-4)
    assert result.distance == pytest.approx(math.sqrt(distance(other.x)), rel=1e-5)
    # The count in the window: 12-month stretches with the weights held.
    growth = (1 + window).rolling(12).apply(np.prod, raw=True).dropna() - 1
    path = growth @ weights.reindex(window.columns)
    assert result.stretches == 240 - 12 + 1
    assert result.worst == pytest.approx(float(path.min()))
    assert result.stretches_lost == int((path <= -0.25).sum())


def test_a_tiny_probability_is_floored(rng: np.random.Generator) -> None:
    window = _window(rng)
    result = reverse_stress(window, pd.Series({"cash": 1.0}), loss=0.5, horizon=1)
    assert result.probability == PROBABILITY_FLOOR  # cash losing half in a month: no sense
    assert result.distance > 7


def test_what_is_refused(rng: np.random.Generator) -> None:
    window = _window(rng)
    weights = pd.Series({"equity": 0.6, "bonds": 0.4})
    assert MIN_PERIODS == 36
    with pytest.raises(ValidationError, match="35 periods; at least 36"):
        reverse_stress(window.iloc[:35], weights, loss=0.2, horizon=1)
    with pytest.raises(ValidationError, match="loss must be"):
        reverse_stress(window, weights, loss=1.0, horizon=1)
    with pytest.raises(ValidationError, match="horizon"):
        reverse_stress(window, weights, loss=0.2, horizon=0)
    with pytest.raises(ValidationError, match="horizon"):
        reverse_stress(window, weights, loss=0.2, horizon=241)
    with pytest.raises(ValidationError, match="not in the window"):
        reverse_stress(window, pd.Series({"gold": 1.0}), loss=0.2, horizon=1)
    with pytest.raises(ValidationError, match="not in the window"):
        propagate(window, {"gold": -0.3}, ["bonds"])
    gap = window.copy()
    gap.iloc[3, 0] = np.nan
    with pytest.raises(ValidationError, match="no value for 2000-04-30"):
        reverse_stress(gap, weights, loss=0.2, horizon=1)
    with pytest.raises(ValidationError, match="nothing to propagate"):
        propagate(window, {}, ["bonds"])
    twins = window.assign(copy=window["equity"])
    table = propagate(twins, {"equity": -0.3, "copy": -0.3}, ["bonds"])
    assert "move together almost exactly" in str(table.loc["bonds", "note"])


def test_the_reverse_stress_refuses_blocks_that_move_together_exactly(
    rng: np.random.Generator,
) -> None:
    # Regression (note 22.5): an own series equal to a block made the covariance singular and
    # the distance overflowed; the normal model has no density off that line, so it refuses.
    window = _window(rng)
    window["twin"] = window["equity"]
    weights = pd.Series({"equity": 0.3, "twin": 0.3, "bonds": 0.4})
    with pytest.raises(ValidationError, match=r"\['equity', 'twin'\] .*move together exactly"):
        reverse_stress(window, weights, loss=0.25, horizon=12)
