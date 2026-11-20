"""DCC correlations (design note 16.2, step 16.2b).

The recursion step and the likelihood are worked out by hand on a 2x2 case; the estimator is
checked on simulated data with known parameters (``arch`` has no DCC to compare with).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from qrlab.core.errors import ValidationError
from qrlab.risk.dcc import _notes as dcc_notes
from qrlab.risk.dcc import (
    correlation_from,
    dcc_loglik,
    dcc_recursion,
    fit_dcc,
    fit_dcc_residuals,
)
from qrlab.risk.garch import GarchSpec

TARGET = np.array([[1.0, 0.5], [0.5, 1.0]])


# ------------------------------------------------------------------------------ by hand
def test_one_recursion_step_by_hand() -> None:
    # Q_1 = (1 - a - b) Qbar + a z_0 z_0' + b Q_0, with Q_0 = Qbar:
    #     = 0.9 Qbar + 0.1 [[1, 2], [2, 4]] = [[1.0, 0.65], [0.65, 1.3]]
    q = dcc_recursion(np.array([[1.0, 2.0]]), a=0.1, b=0.8, target=TARGET)
    assert q.shape == (2, 2, 2)  # Q_0, and Q_1 for the period after the data
    np.testing.assert_allclose(q[0], TARGET)
    np.testing.assert_allclose(q[1], [[1.0, 0.65], [0.65, 1.3]], rtol=0, atol=1e-15)
    r = correlation_from(q)
    np.testing.assert_allclose(r[1], [[1.0, 0.65 / math.sqrt(1.3)], [0.65 / math.sqrt(1.3), 1.0]])
    assert r[1][0, 1] == pytest.approx(0.5700877, abs=1e-7)


def test_the_likelihood_of_one_period_by_hand() -> None:
    # det R = 0.75; z'R^-1 z = (1 - 2*0.5*1*2 + 4) / 0.75 = 4; z'z = 5
    # l = -0.5 (ln 0.75 + 4 - 5) = 0.6438410
    value = dcc_loglik(np.array([[1.0, 2.0]]), TARGET[None, :, :])
    assert value.shape == (1,)
    assert value[0] == pytest.approx(-0.5 * (math.log(0.75) + 4.0 - 5.0), abs=1e-12)
    assert value[0] == pytest.approx(0.6438410, abs=1e-7)


def test_notes_at_the_bounds() -> None:
    assert dcc_notes(0.05, 0.9) == []
    assert dcc_notes(0.0, 0.0)[0].startswith("a is at its bound")
    assert any("b is at its bound" in n for n in dcc_notes(0.05, 0.0))
    near = dcc_notes(0.03, 0.9695)
    assert near == [
        "a + b is 0.9995: correlations are close to integrated, their long-run level is "
        "barely pulled back"
    ]


# ------------------------------------------------------------------------------ simulated
def _simulate(rng: np.random.Generator, n: int, a: float, b: float, rho: float) -> pd.DataFrame:
    """Gaussian innovations whose correlation follows a DCC with the given parameters."""
    target = np.array([[1.0, rho], [rho, 1.0]])
    q = target.copy()
    rows = []
    for _ in range(n):
        d = np.sqrt(np.diag(q))
        r = q / np.outer(d, d)
        z = np.linalg.cholesky(r) @ rng.standard_normal(2)
        rows.append(z)
        q = (1 - a - b) * target + a * np.outer(z, z) + b * q
    index = pd.bdate_range("2010-01-01", periods=n, name="date")
    return pd.DataFrame(rows, index=index, columns=["equity", "bonds"])


def test_known_parameters_are_recovered(rng: np.random.Generator) -> None:
    z = _simulate(rng, 4000, a=0.05, b=0.90, rho=0.4)
    fit = fit_dcc_residuals(z)
    assert fit.gain > 10  # dynamic correlations fit these data far better than constant ones
    r = fit.correlations
    assert r.shape == (4001, 2, 2)  # every period, and the next one
    np.testing.assert_allclose(np.diagonal(r, axis1=1, axis2=2), 1.0)
    assert np.all(np.linalg.eigvalsh(r) > 0)  # positive definite throughout
    pairs = fit.pair_correlations()
    assert list(pairs.columns) == ["equity / bonds"]
    assert len(pairs) == 4000  # the periods of the data, dated
    assert pairs.index.equals(z.index)
    assert fit.next_correlation.loc["equity", "bonds"] == pytest.approx(r[-1][0, 1])


def test_the_estimates_centre_on_the_truth(rng: np.random.Generator) -> None:
    # One fit can fall 2.5 standard errors away by chance (it does for some seeds), so the
    # check is over ten: the deviations, in standard errors, must centre on zero and none may
    # be wild. Twenty seeds by hand gave means 0.21 (a) and -0.10 (b), spreads 1.07 and 1.21.
    deviations: dict[str, list[float]] = {"a": [], "b": []}
    for _ in range(10):
        fit = fit_dcc_residuals(_simulate(rng, 4000, a=0.05, b=0.90, rho=0.4))
        deviations["a"].append((fit.a - 0.05) / fit.std_errors["a"])
        deviations["b"].append((fit.b - 0.90) / fit.std_errors["b"])
    for name, values in deviations.items():
        assert abs(float(np.mean(values))) < 1.0, (name, values)  # the mean's s.e. is ~0.35
        assert max(abs(v) for v in values) < 4.0, (name, values)


def test_constant_correlations_give_a_small_a_and_a_small_gain(rng: np.random.Generator) -> None:
    z = _simulate(rng, 3000, a=0.0, b=0.0, rho=0.4)
    fit = fit_dcc_residuals(z)
    assert fit.a < 0.02
    assert 0 <= fit.gain < 5  # half a likelihood-ratio statistic on the boundary: small
    assert fit.loglik_constant == pytest.approx(fit.loglik - fit.gain)


def test_a_full_fit_from_returns(rng: np.random.Generator) -> None:
    n = 1500
    z = _simulate(rng, n, a=0.04, b=0.92, rho=0.3)
    # GARCH(1,1) volatilities on each asset, driven by the correlated innovations above.
    returns = {}
    for column, omega in (("equity", 2e-6), ("bonds", 5e-7)):
        variance = omega / (1 - 0.08 - 0.90)
        values = []
        for shock in z[column].to_numpy():
            r = math.sqrt(variance) * shock
            values.append(r)
            variance = omega + 0.08 * r * r + 0.90 * variance
        returns[column] = values
    frame = pd.DataFrame(returns, index=z.index)
    spec = GarchSpec("garch", "normal", "zero")
    fit = fit_dcc(frame, spec)
    assert list(fit.fits) == ["equity", "bonds"]
    sigma = np.array([fit.fits[a].next_volatility for a in ("equity", "bonds")])
    rho = fit.next_correlation.to_numpy()
    cov = fit.next_covariance()
    np.testing.assert_allclose(cov.to_numpy(), np.outer(sigma, sigma) * rho)  # D R D
    weights = {"equity": 0.6, "bonds": 0.4}
    w = np.array([0.6, 0.4])
    assert fit.portfolio_volatility(weights) == pytest.approx(math.sqrt(w @ cov.to_numpy() @ w))


def test_what_is_refused(rng: np.random.Generator) -> None:
    z = _simulate(rng, 300, a=0.05, b=0.9, rho=0.3)
    with pytest.raises(ValidationError, match="at least two"):
        fit_dcc_residuals(z[["equity"]])
    with pytest.raises(ValidationError, match="at least 250"):
        fit_dcc_residuals(z.iloc[:100])
    broken = z.copy()
    broken.iloc[5, 0] = math.nan
    with pytest.raises(ValidationError, match="finite"):
        fit_dcc_residuals(broken)
    with pytest.raises(ValidationError, match="at least two"):
        fit_dcc(z[["equity"]], GarchSpec("garch", "normal", "zero"))
    fit = fit_dcc_residuals(z)
    with pytest.raises(ValidationError, match="weights"):
        fit.portfolio_volatility({"equity": 1.0})


def test_edges(rng: np.random.Generator, monkeypatch: pytest.MonkeyPatch) -> None:
    from scipy import optimize

    empty = dcc_recursion(np.empty((0, 2)), a=0.1, b=0.8, target=TARGET)
    assert empty.shape == (1, 2, 2)  # only the next period's, the target
    z = _simulate(rng, 400, a=0.05, b=0.9, rho=0.3)
    fit = fit_dcc_residuals(z)
    assert fit.persistence == pytest.approx(fit.a + fit.b)
    with pytest.raises(ValidationError, match="each asset's GARCH fit"):
        fit.next_covariance()  # the second step alone has no volatilities

    # The information matrix cannot be inverted: no standard errors, and a note says why.
    def singular(matrix: np.ndarray) -> np.ndarray:
        raise np.linalg.LinAlgError("singular")

    monkeypatch.setattr("numpy.linalg.inv", singular)
    broken = fit_dcc_residuals(z)
    assert math.isnan(broken.std_errors["a"])
    assert broken.notes[-1].startswith("the standard errors could not be computed")
    monkeypatch.undo()
    # A Hessian that gives negative variances: no standard errors either.
    monkeypatch.setattr("qrlab.risk.dcc.approx_hess", lambda theta, f: -np.eye(2))
    monkeypatch.setattr("qrlab.risk.dcc.approx_fprime", lambda theta, f: np.ones((len(z), 2)))
    negative = fit_dcc_residuals(z)
    assert math.isnan(negative.std_errors["a"])
    assert math.isnan(negative.std_errors["b"])
    monkeypatch.undo()
    # The optimiser fails from every start.
    failed = optimize.OptimizeResult()
    failed.update({"success": False, "fun": math.inf, "message": "iteration limit"})
    monkeypatch.setattr("scipy.optimize.minimize", lambda *args, **kwargs: failed)
    with pytest.raises(ValidationError, match="did not converge: iteration limit"):
        fit_dcc_residuals(z)


def test_the_example_data_s_true_correlations_are_tracked() -> None:
    """Track the true correlations of the example's synthetic returns.

    The returns share a GARCH factor plus noise of constant variance, so their true correlation
    moves with the factor's volatility (scripts/make_example_daily_returns.py): for world and EM
    equities it is 1.1 s / sqrt(1.21 s^2 + 0.008^2). DCC is not that model, yet it should follow
    it. Measured: 0.72 and 0.74 correlation with the truth, mean errors 0.05 and 0.07; the
    bounds leave room without letting a broken fit pass.
    """
    from pathlib import Path

    root = Path(__file__).parents[3]
    returns = pd.read_csv(root / "examples" / "data" / "daily_returns.csv", index_col="date",
                          parse_dates=True)  # fmt: skip
    fit = fit_dcc(returns, GarchSpec("gjr", "t", "constant"))
    shock = (returns["equity_world"] - 0.0003).to_numpy()
    variance, sigma = 2e-6 / (1 - 0.08 - 0.90), []
    for value in shock:  # the generator's variance, rebuilt from its own shocks
        sigma.append(math.sqrt(variance))
        variance = 2e-6 + 0.08 * value * value + 0.90 * variance
    s = np.array(sigma)
    truths = {
        "equity_world / equity_em": 1.1 * s / np.sqrt(1.21 * s**2 + 0.008**2),
        "equity_world / bonds": -0.15 * s / np.sqrt(0.0225 * s**2 + 0.003**2),
    }
    pairs = fit.pair_correlations()
    for name, truth in truths.items():
        estimate = pairs[name].to_numpy()
        assert np.corrcoef(estimate, truth)[0, 1] > 0.6, name
        assert float(np.mean(np.abs(estimate - truth))) < 0.1, name
