"""Regimes: a Markov-switching model of returns (design note 16.4, step 16.4a).

The filter, the smoother and the chain's formulas are worked out by hand; the likelihood and
the probabilities are checked against statsmodels' MarkovRegression (one series, an
independent implementation); the fit is checked on draws from known regime models over
several seeds, as for DCC and the copulas.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from statsmodels.tools.numdiff import approx_hess
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

import qrlab.risk.regimes as regimes_module
from qrlab.core.errors import ValidationError
from qrlab.risk.regimes import (
    MIN_PER_PARAMETER,
    REGIMES,
    expected_durations,
    fit_regimes,
    hamilton_filter,
    kim_smoother,
    parameter_count,
    stationary_distribution,
)

P = np.array([[0.9, 0.1], [0.2, 0.8]])
MEANS = np.array([[0.0], [0.0]])
COVS = np.array([[[1.0]], [[4.0]]])


# ------------------------------------------------------------------------------ by hand
def test_the_chain_by_hand() -> None:
    # pi_1 = (1 - p22) / (2 - p11 - p22) = 0.2 / 0.3 = 2/3; durations 1 / (1 - p_kk) = 10 and 5.
    np.testing.assert_allclose(stationary_distribution(P), [2 / 3, 1 / 3], atol=1e-15)
    np.testing.assert_allclose(expected_durations(P), [10.0, 5.0], atol=1e-12)
    three = np.array([[0.8, 0.1, 0.1], [0.2, 0.7, 0.1], [0.1, 0.2, 0.7]])
    pi = stationary_distribution(three)
    np.testing.assert_allclose(pi @ three, pi, atol=1e-14)  # it does not move
    assert pi.sum() == pytest.approx(1.0)


def test_the_parameter_count_by_hand() -> None:
    # K d means + K d(d+1)/2 covariances + K(K-1) transitions
    assert parameter_count(2, 1) == 2 + 2 + 2
    assert parameter_count(2, 3) == 6 + 12 + 2
    assert parameter_count(3, 3) == 9 + 18 + 6
    assert parameter_count(1, 3) == 3 + 6  # one regime: no transitions


def test_one_step_of_the_filter_by_hand() -> None:
    # y_1 = 1, both means 0, volatilities 1 and 2, starting from the stationary (2/3, 1/3):
    # f = (phi(1), phi(1/2)/2) = (0.2419707, 0.1760327); the period's likelihood is
    # 2/3 * 0.2419707 + 1/3 * 0.1760327 = 0.2199914, log -1.5141670;
    # filtered (0.7332734, 0.2667266); next period's prior, filtered @ P, (0.7132914, 0.2867086).
    result = hamilton_filter(np.array([[1.0]]), P, MEANS, COVS)
    assert result.loglik == pytest.approx(-1.5141669570, abs=1e-10)
    np.testing.assert_allclose(result.predicted[0], [2 / 3, 1 / 3], atol=1e-15)
    np.testing.assert_allclose(result.filtered[0], [0.73327338, 0.26672662], atol=1e-8)
    np.testing.assert_allclose(result.next, [0.71329137, 0.28670863], atol=1e-8)


def test_three_periods_and_the_smoother_by_hand() -> None:
    # Log-likelihoods -1.5141670, -1.1823558 and -4.0118296: total -6.7083524. Smoothing the
    # middle period: ratio = smoothed_3 / predicted_3 = (0.1893740, 0.8106261) / (0.7734280,
    # 0.2265720) = (0.244852, 3.577768); P @ ratio = (0.578144, 2.911185); times the filtered
    # (0.8191828, 0.1808172): (0.473605, 0.526395).
    y = np.array([[1.0], [-0.5], [3.0]])
    result = hamilton_filter(y, P, MEANS, COVS)
    assert result.loglik == pytest.approx(-6.708352378908, abs=1e-10)
    smoothed = kim_smoother(result, P)
    np.testing.assert_allclose(smoothed[1], [0.47360532, 0.52639468], atol=1e-8)
    np.testing.assert_allclose(smoothed[-1], result.filtered[-1], atol=1e-15)  # the last agree
    np.testing.assert_allclose(smoothed.sum(axis=1), 1.0, atol=1e-14)


# ------------------------------------------------------------------------------ statsmodels
def _two_regime(rng: np.random.Generator, n: int) -> np.ndarray:
    """One series: calm (mean 0.01, vol 0.02) and turbulent (-0.02, 0.06), persistent."""
    state, values = 0, []
    for _ in range(n):
        values.append(rng.normal(*((0.01, 0.02) if state == 0 else (-0.02, 0.06))))
        stay = 0.97 if state == 0 else 0.90
        state = state if rng.random() < stay else 1 - state
    return np.array(values)


def test_the_likelihood_and_probabilities_against_statsmodels(rng: np.random.Generator) -> None:
    y = _two_regime(rng, 300)
    model = MarkovRegression(y, k_regimes=2, trend="c", switching_variance=True)
    # statsmodels' order: p[0->0], p[1->0], const[0], const[1], sigma2[0], sigma2[1]
    params = np.array([0.95, 0.15, 0.008, -0.015, 0.02**2, 0.05**2])
    transition = np.array([[0.95, 0.05], [0.15, 0.85]])
    means = np.array([[0.008], [-0.015]])
    covs = np.array([[[0.02**2]], [[0.05**2]]])
    result = hamilton_filter(y[:, None], transition, means, covs)
    assert result.loglik == pytest.approx(model.loglike(params), abs=1e-8)
    reference = model.smooth(params)
    np.testing.assert_allclose(
        result.filtered, reference.filtered_marginal_probabilities, atol=1e-8
    )
    np.testing.assert_allclose(
        kim_smoother(result, transition), reference.smoothed_marginal_probabilities, atol=1e-8
    )


def test_the_fit_against_statsmodels(rng: np.random.Generator) -> None:
    y = _two_regime(rng, 600)
    fit = fit_regimes(pd.DataFrame({"y": y}), regimes=2, starts=5, rng=rng)
    model = MarkovRegression(y, k_regimes=2, trend="c", switching_variance=True)
    # A deterministic start of statsmodels' own (no random search: its random starts come from
    # NumPy's global, unseeded generator), independent of our fit.
    var = float(np.var(y))
    start = np.array([0.95, 0.10, float(np.mean(y)), float(np.mean(y)), var / 3, var * 3])
    reference = model.fit(start_params=start, disp=False)
    assert fit.loglik == pytest.approx(reference.llf, abs=1e-6)
    p = np.asarray(reference.params)
    calm = 0 if p[4] < p[5] else 1  # statsmodels' regimes in its own order
    turbulent = 1 - calm
    stay = (p[0], 1 - p[1])  # p[0->0], p[1->1]
    assert fit.means[0, 0] == pytest.approx(p[2 + calm], abs=1e-4)
    assert fit.means[1, 0] == pytest.approx(p[2 + turbulent], abs=1e-4)
    assert fit.covariances[0, 0, 0] == pytest.approx(p[4 + calm], rel=1e-3)
    assert fit.covariances[1, 0, 0] == pytest.approx(p[4 + turbulent], rel=1e-3)
    assert fit.transition[0, 0] == pytest.approx(stay[calm], abs=1e-4)
    assert fit.transition[1, 1] == pytest.approx(stay[turbulent], abs=1e-4)


# ------------------------------------------------------------------------------ simulated
def _bivariate(
    rng: np.random.Generator, n: int, transition: np.ndarray
) -> tuple[pd.DataFrame, np.ndarray]:
    """Two series; calm: low volatility, correlation 0.3; turbulent: high volatility, 0.8."""
    means = np.array([[0.008, 0.003], [-0.02, 0.0]])
    covs = np.array(
        [
            [[0.03**2, 0.3 * 0.03 * 0.01], [0.3 * 0.03 * 0.01, 0.01**2]],
            [[0.08**2, 0.8 * 0.08 * 0.03], [0.8 * 0.08 * 0.03, 0.03**2]],
        ]
    )
    states = np.empty(n, dtype=int)
    states[0] = 0
    for t in range(1, n):
        states[t] = rng.choice(2, p=transition[states[t - 1]])
    draws = np.array([rng.multivariate_normal(means[s], covs[s]) for s in states])
    index = pd.date_range("1990-01-31", periods=n, freq="ME", name="date")
    return pd.DataFrame(draws, index=index, columns=["equity", "bonds"]), states


TRUE_P = np.array([[0.97, 0.03], [0.10, 0.90]])


def test_a_known_model_is_recovered(rng: np.random.Generator) -> None:
    data, states = _bivariate(rng, 1500, TRUE_P)
    fit = fit_regimes(data, regimes=2, starts=4, rng=rng)
    assert fit.series == ("equity", "bonds")
    assert fit.regimes == 2
    assert fit.n == 1500
    assert fit.parameters == parameter_count(2, 2) == 12
    # Regime 1 is the calm one: the lower volatility of the equal-weight mix.
    mix = np.array([0.5, 0.5])
    assert mix @ fit.covariances[0] @ mix < mix @ fit.covariances[1] @ mix
    # Most periods are classified right by the smoothed probabilities.
    guessed = fit.smoothed.to_numpy().argmax(axis=1)
    assert (guessed == states).mean() > 0.95
    assert list(fit.smoothed.columns) == ["regime 1", "regime 2"]
    assert fit.smoothed.index.equals(data.index)
    assert fit.filtered.index.equals(data.index)
    np.testing.assert_allclose(fit.shares, stationary_distribution(fit.transition))
    np.testing.assert_allclose(fit.durations, expected_durations(fit.transition))
    assert fit.loglik > fit.loglik_one + 100  # the states are real here
    assert fit.bic < fit.bic_one
    assert fit.aic == pytest.approx(2 * 12 - 2 * fit.loglik)
    assert fit.aic_one == pytest.approx(2 * 5 - 2 * fit.loglik_one)  # 2 means, 3 covariances
    np.testing.assert_allclose(fit.next_probabilities, fit.filtered.iloc[-1] @ fit.transition)
    assert fit.next_probabilities.sum() == pytest.approx(1.0)
    assert fit.reached >= 1
    assert fit.starts == 4 + 2  # the random starts and the two deterministic ones


def test_the_estimates_centre_on_the_truth(rng: np.random.Generator) -> None:
    # Over six seeds the deviations of p11, p22 and the turbulent equity mean, measured in
    # their standard errors, centre on zero and none is wild.
    deviations: dict[str, list[float]] = {"p[1->1]": [], "p[2->2]": [], "mean[2] equity": []}
    truth = {"p[1->1]": 0.97, "p[2->2]": 0.90, "mean[2] equity": -0.02}
    for _ in range(6):
        fit = fit_regimes(_bivariate(rng, 1500, TRUE_P)[0], regimes=2, starts=2, rng=rng)
        values = {
            "p[1->1]": fit.transition[0, 0],
            "p[2->2]": fit.transition[1, 1],
            "mean[2] equity": fit.means[1, 0],
        }
        for name, value in values.items():
            deviations[name].append((value - truth[name]) / fit.std_errors[name])
    for name, found in deviations.items():
        assert abs(float(np.mean(found))) < 1.3, (name, found)
        assert max(abs(v) for v in found) < 4.0, (name, found)


def test_the_standard_errors(rng: np.random.Generator) -> None:
    data, _ = _bivariate(rng, 1500, TRUE_P)
    fit = fit_regimes(data, regimes=2, starts=2, rng=rng)
    # With well-separated regimes, a mean's error is close to sigma_k / sqrt(n_k).
    for k in range(2):
        n_k = float(fit.smoothed.iloc[:, k].sum())
        sigma = math.sqrt(fit.covariances[k, 0, 0])
        assert fit.std_errors[f"mean[{k + 1}] equity"] == pytest.approx(
            sigma / math.sqrt(n_k), rel=0.15
        )
    # Any smooth quantity has one, by the delta method; the duration's is the reported one.
    duration = fit.std_error(lambda transition, means, covs: 1 / (1 - transition[0, 0]))
    assert duration == pytest.approx(fit.std_errors["duration[1]"], rel=1e-6)
    assert fit.std_errors["vol[1] bonds"] > 0
    assert fit.std_errors["share[2]"] > 0


def test_one_regime_data_gives_little(rng: np.random.Generator) -> None:
    data = pd.DataFrame(
        {"a": rng.normal(0.005, 0.03, 800), "b": rng.normal(0.002, 0.01, 800)},
        index=pd.date_range("1990-01-31", periods=800, freq="ME"),
    )
    fit = fit_regimes(data, regimes=2, starts=3, rng=rng)
    assert fit.loglik - fit.loglik_one < 10
    assert fit.bic > fit.bic_one  # the BIC prefers one regime


def test_the_same_seed_gives_the_same_fit(rng: np.random.Generator) -> None:
    data = _bivariate(rng, 400, TRUE_P)[0]
    first = fit_regimes(data, regimes=2, starts=3, rng=np.random.default_rng(5))
    again = fit_regimes(data, regimes=2, starts=3, rng=np.random.default_rng(5))
    assert first.loglik == again.loglik
    np.testing.assert_array_equal(first.transition, again.transition)


def test_three_regimes(rng: np.random.Generator) -> None:
    y = np.concatenate(
        [rng.normal(0.01, 0.01, 300), rng.normal(0.0, 0.04, 300), rng.normal(-0.03, 0.1, 300)]
    )
    fit = fit_regimes(pd.DataFrame({"y": y}), regimes=3, starts=3, rng=rng)
    vols = np.sqrt(fit.covariances[:, 0, 0])
    assert list(vols) == sorted(vols)  # ordered calmest first
    assert vols == pytest.approx([0.01, 0.04, 0.1], rel=0.2)
    assert list(fit.smoothed.columns) == ["regime 1", "regime 2", "regime 3"]


# ------------------------------------------------------------------------------ edges
def test_notes(rng: np.random.Generator, monkeypatch: pytest.MonkeyPatch) -> None:
    # A regime the data barely visit: a few wild periods in a long calm series.
    y = rng.normal(0.0, 0.01, 400)
    y[200:205] = rng.normal(0.0, 0.2, 5)
    fit = fit_regimes(pd.DataFrame({"y": y}), regimes=2, starts=2, rng=rng)
    assert any("regime 2 is visited about" in note for note in fit.notes)
    # The covariance floor: a regime that would sit on a handful of identical values.
    flat = rng.normal(0.0, 0.02, 300)
    flat[:150] = 0.0
    floored = fit_regimes(pd.DataFrame({"y": flat}), regimes=2, starts=2, rng=rng)
    assert any("floor" in note for note in floored.notes)
    # An information matrix that cannot be inverted: no standard errors, noted.
    monkeypatch.setattr(regimes_module, "_hessian", lambda *_a, **_k: np.zeros((6, 6)))
    blind = fit_regimes(pd.DataFrame({"y": _two_regime(rng, 300)}), regimes=2, starts=1, rng=rng)
    assert all(math.isnan(v) for v in blind.std_errors.values())
    assert math.isnan(blind.std_error(lambda p, m, c: float(p[0, 0])))
    assert any("not invertible" in note for note in blind.notes)


def test_what_is_refused(rng: np.random.Generator) -> None:
    assert REGIMES == (2, 3)
    assert MIN_PER_PARAMETER == 10
    good = pd.DataFrame({"y": _two_regime(rng, 100)})
    with pytest.raises(ValidationError, match="2 or 3"):
        fit_regimes(good, regimes=4, starts=1, rng=rng)
    with pytest.raises(ValidationError, match="starts"):
        fit_regimes(good, regimes=2, starts=-1, rng=rng)
    with pytest.raises(ValidationError, match="59 periods; 2 regimes on 1 series have 6"):
        fit_regimes(good.iloc[:59], regimes=2, starts=1, rng=rng)
    two = pd.DataFrame({"a": good["y"], "b": good["y"] * 0.5 + rng.normal(0, 0.01, 100)})
    with pytest.raises(ValidationError, match="needs at least 200"):
        fit_regimes(two.assign(c=rng.normal(size=100)), regimes=2, starts=1, rng=rng)
    gap = good.copy()
    gap.iloc[3, 0] = np.nan
    with pytest.raises(ValidationError, match="finite"):
        fit_regimes(gap, regimes=2, starts=1, rng=rng)
    with pytest.raises(ValidationError, match="at least one series"):
        fit_regimes(good[[]], regimes=2, starts=1, rng=rng)


def test_the_batched_hessian_against_statsmodels(rng: np.random.Generator) -> None:
    # The fit's Hessian evaluates every point of the central differences in one batched pass of
    # the filter; statsmodels' approx_hess evaluates them one by one. Same answer.
    data = pd.DataFrame({"y": _two_regime(rng, 200)})
    fit = fit_regimes(data, regimes=2, starts=1, rng=rng)
    x = (data.to_numpy() - fit.centre) / fit.scale  # the fit's own, standardised units
    theta = fit.theta

    def one(t: np.ndarray) -> float:
        return float(regimes_module._batch_loglik(x, t[None, :], 2, 1, fit.floor)[0])

    ours = regimes_module._hessian(x, theta, 2, 1, fit.floor)
    np.testing.assert_allclose(ours, approx_hess(theta, one), rtol=1e-3, atol=1e-2)


def test_more_edges(rng: np.random.Generator, monkeypatch: pytest.MonkeyPatch) -> None:
    y = pd.DataFrame({"y": _two_regime(rng, 300)})
    # An information matrix that is not negative definite: no standard errors either.
    monkeypatch.setattr(regimes_module, "_hessian", lambda *_a, **_k: np.eye(6))
    assert any("not invertible" in n for n in fit_regimes(y, regimes=2, starts=1, rng=rng).notes)
    monkeypatch.undo()
    # Starts that do not converge are left out, and said so; with none, there is no fit.
    real = regimes_module._em

    def one_fails(*args: object) -> tuple[np.ndarray, ...]:
        *found, done = real(*args)  # type: ignore[arg-type]
        return (*found, np.r_[done[:-1], False])

    monkeypatch.setattr(regimes_module, "_em", one_fails)
    fit = fit_regimes(y, regimes=2, starts=1, rng=rng)
    assert "1 of 3 starts did not converge in 1000 EM iterations" in fit.notes[0]
    monkeypatch.setattr(regimes_module, "MAX_ITERATIONS", 1)
    monkeypatch.setattr(regimes_module, "_em", real)
    with pytest.raises(ValidationError, match="no start converged in 1 EM iterations"):
        fit_regimes(y, regimes=2, starts=1, rng=rng)
    monkeypatch.undo()
    # A series that never moves, and one that almost never does (its starting groups are thin).
    with pytest.raises(ValidationError, match="flat does not move"):
        fit_regimes(pd.DataFrame({"flat": np.zeros(100)}), regimes=2, starts=1, rng=rng)
    almost = np.zeros(100)
    almost[50], almost[51] = 0.1, -0.1
    still = fit_regimes(pd.DataFrame({"almost": almost}), regimes=2, starts=1, rng=rng)
    assert any("floor" in note for note in still.notes)


def test_a_chain_on_its_boundary_is_packed() -> None:
    # Regression: EM can end on a regime the chain never stays in (p_kk = 0) or a transition of
    # zero; the unconstrained parameters took the log of zero and the model check failed
    # ("math domain error"). Probabilities are now bounded at 1e-8 before the logarithm.
    transition = np.array([[0.0, 1.0], [0.4, 0.6]])
    theta = regimes_module._pack(transition, MEANS, COVS, 1e-6)
    assert np.all(np.isfinite(theta))
    back, _, _ = regimes_module._unpack(theta[None], 2, 1, 1e-6)
    np.testing.assert_allclose(back[0], transition, atol=1e-7)


def test_noise_drives_no_division_by_zero() -> None:
    # Regression: on data with no regimes, EM can push a regime to zero probability; the
    # smoother then divided 0 by 0 (a RuntimeWarning and NaNs) in four fits out of five.
    rng = np.random.default_rng(0)
    x = pd.DataFrame(rng.normal(0, 0.04, (120, 2)), columns=["a", "b"])
    for _ in range(5):
        fit = fit_regimes(x, regimes=2, starts=2, rng=rng)
        assert np.all(np.isfinite(fit.transition))
        assert np.all(np.isfinite(fit.smoothed.to_numpy()))
        assert math.isfinite(fit.loglik)
