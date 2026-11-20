"""Copulas: how assets fall together (design note 16.3, step 16.3a).

The closed forms are worked out by hand; the densities and CDFs are checked against
statsmodels' copulas (an independent implementation); the fits are checked on draws from
known copulas over several seeds, as for DCC.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from statsmodels.distributions.copula.api import ClaytonCopula, GaussianCopula, StudentTCopula
from statsmodels.tools.numdiff import approx_hess

import qrlab.risk.copula as copula_module
from qrlab.core.errors import ValidationError
from qrlab.risk.copula import (
    FAMILIES,
    MIN_OBSERVATIONS,
    NU_BOUNDS,
    CopulaFit,
    clayton_joint_crash,
    clayton_logpdf,
    clayton_tail_dependence,
    clayton_tau,
    copula_uniforms,
    elliptical_tau,
    empirical_joint_crash,
    fit_copula,
    gaussian_joint_crash,
    gaussian_logpdf,
    kendall_tau,
    nearest_correlation,
    pseudo_observations,
    t_joint_crash,
    t_logpdf,
    t_tail_dependence,
)

U = np.array([[0.2, 0.3], [0.7, 0.6], [0.05, 0.1]])
P = np.array([[1.0, 0.5], [0.5, 1.0]])


# ------------------------------------------------------------------------------ by hand
def test_pseudo_observations_with_ties_by_hand() -> None:
    # [3, 1, 4, 1, 5]: the two 1s share ranks 1 and 2, so both get 1.5; the rest 3, 4, 5.
    # Divided by n + 1 = 6: [3, 1.5, 4, 1.5, 5] / 6.
    data = pd.DataFrame({"x": [3.0, 1.0, 4.0, 1.0, 5.0], "y": [5.0, 4.0, 3.0, 2.0, 1.0]})
    u = pseudo_observations(data)
    np.testing.assert_allclose(u["x"], [0.5, 0.25, 4 / 6, 0.25, 5 / 6], rtol=0, atol=1e-15)
    np.testing.assert_allclose(u["y"], [5 / 6, 4 / 6, 0.5, 2 / 6, 1 / 6], rtol=0, atol=1e-15)
    assert u.index.equals(data.index)
    assert list(u.columns) == ["x", "y"]
    assert data["x"].tolist() == [3.0, 1.0, 4.0, 1.0, 5.0]  # the input is untouched


def test_kendall_s_tau_of_each_family_by_hand() -> None:
    # (2/pi) arcsin(0.5) = (2/pi)(pi/6) = 1/3; theta / (theta + 2) at theta = 2 is 1/2.
    assert elliptical_tau(0.5) == pytest.approx(1 / 3, abs=1e-15)
    assert elliptical_tau(0.0) == 0.0
    assert clayton_tau(2.0) == pytest.approx(0.5, abs=1e-15)
    # statsmodels agrees
    assert GaussianCopula(corr=0.5, k_dim=2).tau() == pytest.approx(elliptical_tau(0.5))
    assert StudentTCopula(corr=0.5, df=4, k_dim=2).tau() == pytest.approx(elliptical_tau(0.5))
    assert ClaytonCopula(theta=2.0, k_dim=2).tau() == pytest.approx(clayton_tau(2.0))


def test_tail_dependence_limits_by_hand() -> None:
    # t, nu = 4, rho = 0.5: the argument is -sqrt(5 * 0.5 / 1.5) = -sqrt(5/3) = -1.290994,
    # and lambda = 2 t_5(-1.290994) = 0.253170.
    assert t_tail_dependence(0.5, 4.0) == pytest.approx(2 * stats.t.cdf(-math.sqrt(5 / 3), 5))
    assert t_tail_dependence(0.5, 4.0) == pytest.approx(0.253170, abs=1e-6)
    # Clayton theta = 2: 2^(-1/2) = 0.707107
    assert clayton_tail_dependence(2.0) == pytest.approx(0.707107, abs=1e-6)
    # more degrees of freedom, thinner joint tails
    assert t_tail_dependence(0.5, 4.0) > t_tail_dependence(0.5, 30.0) > 0.0


def test_joint_crash_probabilities_by_hand() -> None:
    # Clayton theta = 2, q = 0.05: C = (2 * 0.05^-2 - 1)^(-1/2) = 799^(-1/2) = 0.0353775,
    # and C / q = 0.707549.
    assert clayton_joint_crash(2.0, 0.05) == pytest.approx(799**-0.5 / 0.05, abs=1e-15)
    assert clayton_joint_crash(2.0, 0.05) == pytest.approx(0.707549, abs=1e-6)
    # Gaussian rho = 0.5, q = 0.05: 0.243789 (Owen's T; statsmodels below)
    assert gaussian_joint_crash(0.5, 0.05) == pytest.approx(0.243789, abs=1e-6)
    # At q = 1/2 every elliptical copula gives the orthant probability
    # 1/4 + arcsin(rho) / (2 pi) = 1/4 + 1/12 = 1/3, so C / q = 2/3, whatever nu.
    assert gaussian_joint_crash(0.5, 0.5) == pytest.approx(2 / 3, abs=1e-12)
    for nu in (2.5, 4.0, 30.0):
        assert t_joint_crash(0.5, nu, 0.5) == pytest.approx(2 / 3, abs=1e-9)
    # independence: C(q, q) = q^2, so C / q = q
    assert gaussian_joint_crash(0.0, 0.05) == pytest.approx(0.05, abs=1e-12)
    assert t_joint_crash(0.5, 4.0, 0.05) > gaussian_joint_crash(0.5, 0.05)


def test_the_t_joint_crash_against_scipy_s_multivariate_t() -> None:
    # scipy's CDF is a seeded quasi-Monte Carlo; ours is a deterministic quadrature.
    x = stats.t.ppf(0.05, 4)
    mvt = stats.multivariate_t(shape=P, df=4, seed=1)
    reference = mvt.cdf([x, x], maxpts=2_000_000) / 0.05
    assert t_joint_crash(0.5, 4.0, 0.05) == pytest.approx(reference, abs=1e-5)
    assert t_joint_crash(0.5, 4.0, 0.05) == pytest.approx(0.338739, abs=1e-6)
    # a large nu is almost Gaussian
    assert t_joint_crash(0.5, 1e6, 0.05) == pytest.approx(gaussian_joint_crash(0.5, 0.05), abs=1e-5)


def test_the_counted_joint_crash_by_hand() -> None:
    # Ten pairs; q = 0.3. Below 0.3 in the first: rows 0, 1, 2. Of these, the second is
    # below 0.3 in rows 0 and 2: two events of three, 2/3.
    first = np.array([0.1, 0.2, 0.25, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95])
    second = np.array([0.15, 0.6, 0.05, 0.1, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95])
    count = empirical_joint_crash(first, second, 0.3)
    assert count.probability == pytest.approx(2 / 3)
    assert count.events == 2
    assert count.below == 3
    none = empirical_joint_crash(first, second[::-1], 0.3)
    assert none.probability == 0.0  # no joint exceedance: 0, with the events behind it
    assert none.events == 0
    assert none.below == 3
    empty = empirical_joint_crash(first, second, 0.05)
    assert math.isnan(empty.probability)  # nothing below q: nothing to count
    assert empty.below == 0


def test_the_bivariate_gaussian_likelihood_s_root_by_hand(rng: np.random.Generator) -> None:
    # With unit-variance normal scores x, y, the Gaussian copula's ML rho solves
    #   -n rho^3 + Sxy rho^2 + (n - Sxx - Syy) rho + Sxy = 0.
    n = 200
    z = rng.multivariate_normal([0.0, 0.0], [[1.0, 0.6], [0.6, 1.0]], size=n)
    u = pd.DataFrame(stats.norm.cdf(z), columns=["a", "b"])
    sxx, syy, sxy = (z[:, 0] ** 2).sum(), (z[:, 1] ** 2).sum(), (z[:, 0] * z[:, 1]).sum()
    roots = np.roots([-n, sxy, n - sxx - syy, sxy])
    real = [r.real for r in roots if abs(r.imag) < 1e-12 and -1 < r.real < 1]
    assert len(real) == 1
    fit = fit_copula(u, "gaussian")
    assert fit.rho("a", "b") == pytest.approx(real[0], abs=1e-7)


# ------------------------------------------------------------------------------ statsmodels
def test_the_densities_against_statsmodels() -> None:
    np.testing.assert_allclose(
        gaussian_logpdf(U, P), GaussianCopula(corr=0.5, k_dim=2).logpdf(U), rtol=0, atol=1e-10
    )
    np.testing.assert_allclose(
        t_logpdf(U, P, 4.0), StudentTCopula(corr=0.5, df=4, k_dim=2).logpdf(U), atol=1e-10
    )
    np.testing.assert_allclose(
        clayton_logpdf(U, 2.0), ClaytonCopula(theta=2.0, k_dim=2).logpdf(U), atol=1e-10
    )
    # three assets
    u3 = np.array([[0.2, 0.3, 0.4], [0.9, 0.5, 0.7]])
    p3 = np.array([[1.0, 0.3, 0.2], [0.3, 1.0, -0.1], [0.2, -0.1, 1.0]])
    np.testing.assert_allclose(
        clayton_logpdf(u3, 2.0), ClaytonCopula(theta=2.0, k_dim=3).logpdf(u3), atol=1e-10
    )
    np.testing.assert_allclose(
        gaussian_logpdf(u3, p3), GaussianCopula(corr=p3, k_dim=3).logpdf(u3), atol=1e-10
    )
    np.testing.assert_allclose(
        t_logpdf(u3, p3, 6.0), StudentTCopula(corr=p3, df=6, k_dim=3).logpdf(u3), atol=1e-10
    )
    # a tiny theta is (almost) independence, and stays finite
    assert np.all(np.abs(clayton_logpdf(U, 1e-9)) < 1e-6)


def test_the_cdfs_against_statsmodels() -> None:
    for q in (0.01, 0.05, 0.1, 0.25, 0.5):
        for rho in (-0.4, 0.0, 0.5, 0.9):
            cdf = GaussianCopula(corr=rho, k_dim=2).cdf(np.array([[q, q]])).ravel()[0]
            assert gaussian_joint_crash(rho, q) * q == pytest.approx(cdf, abs=1e-10)
        for theta in (0.5, 2.0, 8.0):
            cdf = ClaytonCopula(theta=theta, k_dim=2).cdf(np.array([[q, q]])).ravel()[0]
            assert clayton_joint_crash(theta, q) * q == pytest.approx(cdf, abs=1e-10)


# ------------------------------------------------------------------------------ simulated
def _gaussian(rng: np.random.Generator, n: int, p: np.ndarray) -> np.ndarray:
    return np.asarray(stats.norm.cdf(rng.multivariate_normal(np.zeros(len(p)), p, size=n)))


def _student(rng: np.random.Generator, n: int, p: np.ndarray, nu: float) -> np.ndarray:
    z = rng.multivariate_normal(np.zeros(len(p)), p, size=n)
    w = np.sqrt(rng.chisquare(nu, size=n) / nu)
    return np.asarray(stats.t.cdf(z / w[:, None], nu))


def _clayton(rng: np.random.Generator, n: int, d: int, theta: float) -> np.ndarray:
    # Marshall-Olkin: V ~ Gamma(1/theta), E_i ~ Exp(1), U_i = (1 + E_i / V)^(-1/theta)
    v = rng.gamma(1.0 / theta, 1.0, size=n)
    e = rng.exponential(1.0, size=(n, d))
    return np.asarray((1.0 + e / v[:, None]) ** (-1.0 / theta))


def _ranks(values: np.ndarray, names: str = "abcd") -> pd.DataFrame:
    frame = pd.DataFrame(values, columns=list(names[: values.shape[1]]))
    return pseudo_observations(frame)


def test_the_gaussian_fit_and_its_standard_error(rng: np.random.Generator) -> None:
    n = 5000
    fit = fit_copula(_ranks(_gaussian(rng, n, P)), "gaussian")
    assert fit.family == "gaussian"
    assert fit.assets == ("a", "b")
    assert fit.n == n
    assert fit.parameters == 1
    assert fit.nu is None
    assert fit.theta is None
    assert fit.correlation is not None
    np.testing.assert_allclose(np.diag(fit.correlation), 1.0)
    assert fit.rho("a", "b") == fit.rho("b", "a")
    # the observed information is close to the expected one, n (1 + rho^2) / (1 - rho^2)^2
    expected = (1 - 0.25) / math.sqrt(n * 1.25)
    assert fit.std_errors["a / b"] == pytest.approx(expected, rel=0.05)
    assert abs(fit.rho("a", "b") - 0.5) < 3 * fit.std_errors["a / b"]
    assert fit.aic == pytest.approx(2 * 1 - 2 * fit.loglik)
    # the reported log-likelihood is statsmodels' at the fitted matrix
    u = _ranks(_gaussian(rng, 80, P))
    small = fit_copula(u, "gaussian")
    assert small.correlation is not None
    reference = GaussianCopula(corr=small.correlation, k_dim=2).logpdf(u.to_numpy()).sum()
    assert small.loglik == pytest.approx(reference, abs=1e-9)


def test_the_estimates_centre_on_the_truth(rng: np.random.Generator) -> None:
    # Over eight seeds, the deviations from the truth, in standard errors, centre on zero and
    # none is wild. The standard errors treat the ranks as known, so the spread is above one:
    # twenty seeds by hand gave 1.31 for both (for the Gaussian at rho = 0.5 the theory says
    # sqrt(1 + rho^2) = 1.12).
    p3 = np.array([[1.0, 0.5, 0.3], [0.5, 1.0, 0.4], [0.3, 0.4, 1.0]])
    deviations: dict[str, list[float]] = {"gaussian": [], "nu": []}
    for _ in range(8):
        g = fit_copula(_ranks(_gaussian(rng, 1000, p3)), "gaussian")
        deviations["gaussian"].append((g.rho("a", "b") - 0.5) / g.std_errors["a / b"])
        t = fit_copula(_ranks(_student(rng, 2000, P, 5.0)), "t")
        assert t.nu is not None
        deviations["nu"].append((t.nu - 5.0) / t.std_errors["nu"])
    for name, values in deviations.items():
        assert abs(float(np.mean(values))) < 1.2, (name, values)
        assert max(abs(v) for v in values) < 4.0, (name, values)


def test_clayton_s_standard_error_is_right_on_uniforms_and_too_small_on_ranks(
    rng: np.random.Generator,
) -> None:
    # On the true uniforms the observed information is the right one: the deviations centre on
    # zero with a spread near one. On the ranks the estimate is still unbiased, but it varies
    # about twice as much as its standard error says (40 seeds by hand: spread 0.121, reported
    # 0.060), because the ranks are estimated too (Genest, Ghoudi and Rivest 1995).
    uniform: list[float] = []
    ranked: list[float] = []
    reported: list[float] = []
    for _ in range(12):
        raw = _clayton(rng, 1000, 3, 2.0)
        known = fit_copula(pd.DataFrame(raw, columns=list("abc")), "clayton")
        assert known.theta is not None
        uniform.append((known.theta - 2.0) / known.std_errors["theta"])
        fit = fit_copula(_ranks(raw), "clayton")
        assert fit.theta is not None
        ranked.append(fit.theta)
        reported.append(fit.std_errors["theta"])
    assert abs(float(np.mean(uniform))) < 1.0, uniform
    assert 0.6 < float(np.std(uniform, ddof=1)) < 1.6, uniform
    assert abs(float(np.mean(ranked)) - 2.0) < 0.1, ranked  # the mean's s.e. is about 0.035
    assert float(np.std(ranked, ddof=1)) > float(np.mean(reported)), (ranked, reported)


def test_on_t_data_the_t_wins_and_the_gaussian_misses_the_joint_crashes(
    rng: np.random.Generator,
) -> None:
    u = _ranks(_student(rng, 3000, P, 4.0))
    gaussian = fit_copula(u, "gaussian")
    t = fit_copula(u, "t")
    assert t.aic < gaussian.aic - 20
    counted = empirical_joint_crash(u["a"].to_numpy(), u["b"].to_numpy(), 0.05)
    # truth 0.339; the Gaussian says about 0.24, the t about the truth
    assert gaussian.joint_crash("a", "b", 0.05) < 0.27
    assert t.joint_crash("a", "b", 0.05) == pytest.approx(0.339, abs=0.04)
    assert counted.probability > gaussian.joint_crash("a", "b", 0.05)
    assert gaussian.tail_dependence("a", "b") == 0.0
    assert t.tail_dependence("a", "b") == pytest.approx(0.253, abs=0.06)
    # the t's matrix is Kendall's: sin(pi tau / 2)
    tau = stats.kendalltau(u["a"], u["b"]).statistic
    assert t.rho("a", "b") == pytest.approx(math.sin(math.pi * tau / 2), abs=1e-12)
    assert t.tau("a", "b") == pytest.approx(tau, abs=1e-12)
    assert t.parameters == 2  # one correlation and nu
    assert "a / b" not in t.std_errors  # the t's matrix comes from tau: no likelihood s.e.


def test_on_gaussian_data_the_t_adds_little(rng: np.random.Generator) -> None:
    u = _ranks(_gaussian(rng, 3000, P))
    gaussian = fit_copula(u, "gaussian")
    t = fit_copula(u, "t")
    assert t.nu is not None
    assert t.nu > 20
    assert t.loglik - gaussian.loglik < 5


def test_the_clayton_fit(rng: np.random.Generator) -> None:
    u = _ranks(_clayton(rng, 2000, 3, 2.0))
    fit = fit_copula(u, "clayton")
    assert fit.correlation is None
    assert fit.parameters == 1
    assert fit.theta is not None
    assert abs(fit.theta - 2.0) < 4 * fit.std_errors["theta"]
    assert fit.tau("a", "c") == pytest.approx(clayton_tau(fit.theta))
    assert fit.tail_dependence("b", "c") == pytest.approx(clayton_tail_dependence(fit.theta))
    assert fit.joint_crash("a", "b", 0.05) == pytest.approx(clayton_joint_crash(fit.theta, 0.05))
    reference = ClaytonCopula(theta=fit.theta, k_dim=3).logpdf(u.to_numpy()).sum()
    assert fit.loglik == pytest.approx(reference, abs=1e-8)


def test_kendall_s_tau_matrix(rng: np.random.Generator) -> None:
    u = _ranks(_gaussian(rng, 300, np.array([[1.0, 0.5, 0.3], [0.5, 1.0, 0.4], [0.3, 0.4, 1.0]])))
    tau = kendall_tau(u)
    assert list(tau.index) == ["a", "b", "c"]
    assert list(tau.columns) == ["a", "b", "c"]
    np.testing.assert_allclose(np.diag(tau), 1.0)
    values = tau.to_numpy()
    assert values[0, 2] == values[2, 0]
    assert values[1, 2] == pytest.approx(stats.kendalltau(u["b"], u["c"]).statistic)


# ------------------------------------------------------------------------------ edges
def test_the_nearest_correlation_matrix(rng: np.random.Generator) -> None:
    # Three pairs that cannot all hold: +0.95, +0.6 and -0.4.
    bad = np.array([[1.0, 0.95, 0.6], [0.95, 1.0, -0.4], [0.6, -0.4, 1.0]])
    assert np.linalg.eigvalsh(bad).min() < 0
    mended = nearest_correlation(bad)
    np.testing.assert_allclose(np.diag(mended), 1.0, atol=1e-12)
    np.testing.assert_allclose(mended, mended.T, atol=1e-15)
    floor = np.linalg.eigvalsh(mended).min()
    assert floor > 0
    # The set of correlation matrices with eigenvalues above a floor is convex, so the nearest
    # one is the only local minimum: no valid matrix close by is nearer.
    distance = np.linalg.norm(mended - bad)
    tried = 0
    for _ in range(2000):
        step = rng.normal(scale=1e-3, size=(3, 3))
        step = (step + step.T) / 2
        np.fill_diagonal(step, 0.0)
        other = mended + step
        if float(np.min(np.linalg.eigvalsh(other))) < floor:
            continue
        tried += 1
        assert np.linalg.norm(other - bad) >= distance - 1e-12
    assert tried > 100
    # nearer than simply clipping the eigenvalues and rescaling
    w, v = np.linalg.eigh(bad)
    clipped = v @ np.diag(np.maximum(w, floor)) @ v.T
    d = np.sqrt(np.diag(clipped))
    clipped = clipped / np.outer(d, d)
    assert distance < np.linalg.norm(clipped - bad)
    # a valid matrix is left as it is
    np.testing.assert_allclose(nearest_correlation(P), P, atol=1e-15)


def test_notes(rng: np.random.Generator, monkeypatch: pytest.MonkeyPatch) -> None:
    few = fit_copula(_ranks(_student(rng, 120, P, 5.0)), "t")
    assert any("hard to pin down below about 250" in note for note in few.notes)
    # nu above 100: effectively Gaussian, still with a standard error
    monkeypatch.setattr(copula_module, "_best_nu", lambda *_: 150.0)
    large = fit_copula(_ranks(_gaussian(rng, 300, P)), "t")
    assert large.notes[-1] == "nu is 150: the t copula is then effectively Gaussian"
    assert not any("at its bound" in note for note in large.notes)
    monkeypatch.undo()
    # nu at its bound: no standard error
    monkeypatch.setattr(copula_module, "_best_nu", lambda *_: NU_BOUNDS[1])
    bound = fit_copula(_ranks(_gaussian(rng, 300, P)), "t")
    assert bound.nu == NU_BOUNDS[1]
    assert math.isnan(bound.std_errors["nu"])
    assert any("nu is at its bound" in note for note in bound.notes)
    monkeypatch.undo()
    # a matrix from Kendall's tau that is not positive definite is mended, with a note
    bad = pd.DataFrame(
        [[1.0, 0.85, 0.85], [0.85, 1.0, -0.85], [0.85, -0.85, 1.0]],
        index=list("abc"),
        columns=list("abc"),
    )
    monkeypatch.setattr(copula_module, "kendall_tau", lambda _u: bad)
    mended = fit_copula(_ranks(_gaussian(rng, 300, np.eye(3))), "t")
    assert mended.correlation is not None
    assert np.linalg.eigvalsh(mended.correlation).min() > 0
    assert any("mended to the nearest positive definite" in note for note in mended.notes)
    monkeypatch.undo()
    # many ties flatten the ranks
    cash = np.round(rng.standard_normal(200), 1)  # one decimal: many repeats
    tied = pseudo_observations(pd.DataFrame({"cash": cash, "b": rng.standard_normal(200)}))
    notes = fit_copula(tied, "gaussian").notes
    assert any("cash" in note and "ties" in note for note in notes)


def test_what_is_refused(rng: np.random.Generator) -> None:
    assert FAMILIES == ("gaussian", "t", "clayton")
    good = _ranks(_gaussian(rng, 100, P))
    with pytest.raises(ValidationError, match="family"):
        fit_copula(good, "gumbel")
    with pytest.raises(ValidationError, match="two assets"):
        fit_copula(good[["a"]], "gaussian")
    with pytest.raises(ValidationError, match=f"59 observations.*at least {MIN_OBSERVATIONS}"):
        fit_copula(good.iloc[:59], "gaussian")
    outside = good.copy()
    outside.iloc[0, 0] = 1.0
    with pytest.raises(ValidationError, match=r"strictly between 0 and 1"):
        fit_copula(outside, "gaussian")
    missing = good.copy()
    missing.iloc[0, 0] = np.nan
    with pytest.raises(ValidationError, match=r"strictly between 0 and 1"):
        fit_copula(missing, "gaussian")
    # Clayton describes positive dependence only: a negative pair is named and refused
    negative = _ranks(_gaussian(rng, 300, np.array([[1.0, -0.4], [-0.4, 1.0]])))
    with pytest.raises(ValidationError, match=r"a / b.*negative"):
        fit_copula(negative, "clayton")
    with pytest.raises(ValidationError, match="q must be"):
        gaussian_joint_crash(0.5, 0.0)
    with pytest.raises(ValidationError, match="q must be"):
        empirical_joint_crash(np.array([0.5]), np.array([0.5]), 1.0)
    fit = fit_copula(good, "gaussian")
    with pytest.raises(ValidationError, match="unknown asset"):
        fit.rho("a", "z")
    with pytest.raises(ValidationError, match="finite"):
        pseudo_observations(pd.DataFrame({"a": [1.0, np.nan, 2.0]}))
    # Regression: an asset that never moves (cash at exactly zero) crashed the t fit with a
    # LinAlgError and gave the Gaussian NaNs; it is now refused, named.
    still = pseudo_observations(
        pd.DataFrame({"cash": np.zeros(100), "b": rng.standard_normal(100)})
    )
    for family in FAMILIES:
        with pytest.raises(ValidationError, match="cash does not move: all its ranks are tied"):
            fit_copula(still, family)
    # two assets with the same ranks: a copula between them says nothing
    twins = pseudo_observations(pd.DataFrame({"a": rng.standard_normal(100)}))
    twins["b"] = twins["a"]
    for family in FAMILIES:
        with pytest.raises(ValidationError, match="a / b have the same ranks"):
            fit_copula(twins, family)
    clayton = fit_copula(_ranks(_clayton(rng, 100, 2, 2.0)), "clayton")
    with pytest.raises(ValidationError, match="clayton copula has no correlation matrix"):
        clayton.rho("a", "b")


def test_the_delta_method_matches_the_direct_information(rng: np.random.Generator) -> None:
    # Away from the boundary, the information over the correlations themselves is valid, and
    # the delta method from the unconstrained factor must give the same standard errors.
    p4 = np.array(
        [[1.0, 0.6, -0.2, 0.1], [0.6, 1.0, 0.3, 0.0], [-0.2, 0.3, 1.0, 0.4], [0.1, 0.0, 0.4, 1.0]]
    )
    u = _ranks(_gaussian(rng, 800, p4), "abcd")
    fit = fit_copula(u, "gaussian")
    assert fit.correlation is not None
    rows, columns = np.triu_indices(4, 1)

    def total(r: np.ndarray) -> float:
        m = np.eye(4)
        m[rows, columns] = r
        m[columns, rows] = r
        return float(gaussian_logpdf(u.to_numpy(), m).sum())

    hessian = approx_hess(fit.correlation[rows, columns], total)
    direct = np.sqrt(np.diag(np.linalg.inv(-hessian)))
    names = [f"{'abcd'[i]} / {'abcd'[j]}" for i, j in zip(rows, columns, strict=True)]
    np.testing.assert_allclose([fit.std_errors[n] for n in names], direct, rtol=1e-4)


def test_near_identical_assets(rng: np.random.Generator) -> None:
    # Regression: the Gaussian's standard error was taken over the correlations themselves and
    # its numerical steps left the positive definite matrices near rho = 1 (it gave 2e-9 at
    # rho = 0.9999). Now it is the analytic one, (1 - rho^2) / sqrt(n (1 + rho^2)).
    x = rng.standard_normal(300)
    u = pseudo_observations(pd.DataFrame({"a": x, "b": x + 0.01 * rng.standard_normal(300)}))
    g = fit_copula(u, "gaussian")
    rho = g.rho("a", "b")
    assert rho > 0.999
    assert g.std_errors["a / b"] == pytest.approx(
        (1 - rho**2) / math.sqrt(300 * (1 + rho**2)), rel=0.02
    )
    c = fit_copula(u, "clayton")
    assert c.theta == pytest.approx(100.0)  # at its bound: no standard error
    assert math.isnan(c.std_errors["theta"])
    assert c.notes == ("theta is at its bound (100): no standard error",)


def test_edges_of_the_formulas(monkeypatch: pytest.MonkeyPatch, rng: np.random.Generator) -> None:
    assert t_tail_dependence(1.0, 4.0) == 1.0
    indefinite = np.array([[1.0, 2.0], [2.0, 1.0]])
    assert np.all(np.isnan(gaussian_logpdf(U, indefinite)))
    # an information matrix that cannot be inverted leaves the standard errors empty, noted
    monkeypatch.setattr(copula_module, "approx_hess", lambda *_a, **_k: np.zeros((1, 1)))
    fit = fit_copula(_ranks(_gaussian(rng, 100, P)), "gaussian")
    assert math.isnan(fit.std_errors["a / b"])
    assert "the information matrix is not invertible" in fit.notes[0]


# ------------------------------------------------------------------------------ sampling
def _known(family: str, **values: object) -> CopulaFit:
    return CopulaFit(
        family=family,
        assets=("a", "b"),
        correlation=values.get("correlation"),  # type: ignore[arg-type]
        nu=values.get("nu"),  # type: ignore[arg-type]
        theta=values.get("theta"),  # type: ignore[arg-type]
        std_errors={},
        loglik=0.0,
        parameters=1,
        n=100,
    )


@pytest.mark.parametrize(
    ("fit", "tau", "crash"),
    [
        (_known("gaussian", correlation=P), 1 / 3, 0.243789),
        (_known("t", correlation=P, nu=4.0), 1 / 3, 0.338739),
        (_known("clayton", theta=2.0), 0.5, 0.707549),
    ],
    ids=["gaussian", "t", "clayton"],
)
def test_draws_reproduce_the_copula(
    rng: np.random.Generator, fit: CopulaFit, tau: float, crash: float
) -> None:
    # 40 000 draws: uniform margins, the family's Kendall's tau and its joint crash at 5 %
    # (about 2000 periods below 5 %, so the share has a standard error near 0.01).
    u = copula_uniforms(fit, shape=(200, 200), rng=rng)
    assert u.shape == (200, 200, 2)
    flat = u.reshape(-1, 2)
    assert np.all((flat >= 0.0) & (flat <= 1.0))
    for column in range(2):
        assert stats.kstest(flat[:, column], "uniform").pvalue > 0.001
    assert stats.kendalltau(flat[:10000, 0], flat[:10000, 1]).statistic == pytest.approx(
        tau, abs=0.02
    )
    count = empirical_joint_crash(flat[:, 0], flat[:, 1], 0.05)
    assert count.probability == pytest.approx(crash, abs=0.035)


def test_draws_are_reproducible_and_checked() -> None:
    fit = _known("t", correlation=P, nu=4.0)
    first = copula_uniforms(fit, shape=(3, 4), rng=np.random.default_rng(1))
    again = copula_uniforms(fit, shape=(3, 4), rng=np.random.default_rng(1))
    np.testing.assert_array_equal(first, again)
    with pytest.raises(ValidationError, match="shape"):
        copula_uniforms(fit, shape=(0, 4), rng=np.random.default_rng(1))
