"""Joint tests of the pricing errors: GRS and the Fama-MacBeth chi-squared (design note 19.2).

Hand values, in exact fractions (examples A and B of the note):

A. T = 6, N = 2, K = 1: alphas (64/105, -3/35), betas (39/35, 41/35), mu^2/Omega = 3/35,
   alpha' Sigma^-1 alpha = 1847/910, GRS = 5541/1976 on F(2, 3).
B. T = 4, N = 3, K = 1, with an intercept: betas (7/5, 3/5, 9/5), premia (15/56, 25/56),
   pricing errors (3/28, -1/28, -1/14), chi2 FM = 3/5, c = 125/784, chi2 Shanken = 3136/4545.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy import stats as sps

from qrlab.core.errors import AlignmentError, ValidationError
from qrlab.stats import (
    GRSResult,
    PricingErrorTests,
    fama_macbeth,
    grs_test,
    pricing_error_tests,
)

A_DATES = pd.date_range("2020-01-31", periods=6, freq="ME")
A_FACTORS = pd.DataFrame({"f": [3.0, -1.0, 2.0, 0.0, 1.0, -2.0]}, index=A_DATES)
A_RETURNS = pd.DataFrame(
    {"R1": [4.0, 0.0, 3.0, 1.0, 1.0, -2.0], "R2": [2.0, -2.0, 3.0, 1.0, 2.0, -3.0]},
    index=A_DATES,
)
B_DATES = pd.date_range("2020-01-31", periods=4, freq="ME")
B_FACTORS = pd.DataFrame({"f": [2.0, -1.0, 1.0, 0.0]}, index=B_DATES)
B_RETURNS = pd.DataFrame(
    {
        "R1": [3.0, -1.0, 2.0, 0.0],
        "R2": [1.0, 0.0, 2.0, -1.0],
        "R3": [4.0, -2.0, 1.0, 1.0],
    },
    index=B_DATES,
)


def _panel(
    rng: np.random.Generator, *, n_periods: int, n_assets: int, n_factors: int, alpha: float = 0.0
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return normal iid excess returns that a traded-factor model prices (plus ``alpha``)."""
    dates = pd.date_range("1990-01-31", periods=n_periods, freq="ME")
    factors = rng.normal(0.005, 0.04, size=(n_periods, n_factors))
    betas = rng.uniform(0.2, 1.8, size=(n_factors, n_assets))
    noise = rng.normal(0.0, 0.02, size=(n_periods, n_assets))
    returns = alpha + factors @ betas + noise
    return (
        pd.DataFrame(returns, index=dates, columns=[f"p{i:02d}" for i in range(n_assets)]),
        pd.DataFrame(factors, index=dates, columns=[f"f{k}" for k in range(n_factors)]),
    )


# ---------------------------------------------------------------------------- GRS by hand
def test_grs_example_a() -> None:
    result = grs_test(A_RETURNS, A_FACTORS)
    assert isinstance(result, GRSResult)
    assert result.statistic == pytest.approx(5541 / 1976, abs=1e-12)
    assert (result.df_num, result.df_den) == (2, 3)
    assert result.pvalue == pytest.approx(sps.f.sf(5541 / 1976, 2, 3), abs=1e-12)
    assert result.pvalue == pytest.approx(0.2057, abs=1e-4)
    assert result.alphas.tolist() == pytest.approx([64 / 105, -3 / 35], abs=1e-12)
    assert result.alphas.index.tolist() == ["R1", "R2"]
    assert result.sharpe_factors == pytest.approx(math.sqrt(3 / 35), abs=1e-12)
    # The Wald form: T a'S^-1 a / (1 + theta^2), on chi2(N).
    wald = 6 * (1847 / 910) / (1 + 3 / 35)
    assert result.wald == pytest.approx(wald, abs=1e-12)
    assert result.wald_pvalue == pytest.approx(sps.chi2.sf(wald, 2), abs=1e-12)
    assert result.residual_covariance.to_numpy() == pytest.approx(
        np.array([[58 / 315, -2 / 35], [-2 / 35, 32 / 35]]), abs=1e-12
    )
    assert (result.n_periods, result.n_assets, result.n_factors) == (6, 2, 1)


def test_grs_reads_as_sharpe_ratios() -> None:
    """(1 + theta*^2) / (1 + theta^2) - 1 = a' S^-1 a / (1 + theta^2) (GRS 1989)."""
    result = grs_test(A_RETURNS, A_FACTORS)
    ratio = (1 + result.sharpe_all**2) / (1 + result.sharpe_factors**2) - 1
    assert ratio == pytest.approx((1847 / 910) / (1 + 3 / 35), abs=1e-12)
    # theta* from the MLE covariance of the factor and the assets together
    every = pd.concat([A_FACTORS, A_RETURNS], axis=1).to_numpy()
    mean = every.mean(axis=0)
    cov = np.cov(every, rowvar=False, bias=True)
    assert result.sharpe_all**2 == pytest.approx(float(mean @ np.linalg.solve(cov, mean)))


def test_grs_alphas_and_tvalues_match_statsmodels(rng: np.random.Generator) -> None:
    returns, factors = _panel(rng, n_periods=120, n_assets=6, n_factors=3, alpha=0.002)
    result = grs_test(returns, factors)
    design = sm.add_constant(factors.to_numpy())
    for asset in returns.columns:
        fit = sm.OLS(returns[asset].to_numpy(), design).fit()
        assert result.alphas[asset] == pytest.approx(fit.params[0], abs=1e-12)
        assert result.alpha_tvalues[asset] == pytest.approx(fit.tvalues[0], rel=1e-9)


def test_grs_is_free_of_units_and_of_the_assets_order(rng: np.random.Generator) -> None:
    returns, factors = _panel(rng, n_periods=80, n_assets=5, n_factors=2, alpha=0.001)
    base = grs_test(returns, factors)
    scaled = grs_test(returns * 100, factors * 100)
    assert scaled.statistic == pytest.approx(base.statistic, rel=1e-10)
    shuffled = grs_test(returns[returns.columns[::-1]], factors)
    assert shuffled.statistic == pytest.approx(base.statistic, rel=1e-10)


def test_grs_has_its_size_under_normal_iid_errors(rng: np.random.Generator) -> None:
    """2,000 seeded draws, T = 60, N = 10, K = 2: the exact F rejects 5 % of the time."""
    draws = 2000
    rejected = 0
    for _ in range(draws):
        returns, factors = _panel(rng, n_periods=60, n_assets=10, n_factors=2)
        rejected += grs_test(returns, factors).pvalue < 0.05
    band = 3 * math.sqrt(0.05 * 0.95 / draws)
    assert abs(rejected / draws - 0.05) < band


def test_grs_rejects_large_alphas(rng: np.random.Generator) -> None:
    returns, factors = _panel(rng, n_periods=240, n_assets=10, n_factors=2, alpha=0.01)
    assert grs_test(returns, factors).pvalue < 1e-6


# ------------------------------------------------------------- the chi-squared by hand
def test_chi2_example_b() -> None:
    result = pricing_error_tests(B_RETURNS, B_FACTORS, intercept=True, hac_lags=0)
    assert isinstance(result, PricingErrorTests)
    assert result.df == 1
    assert result.pricing_errors.tolist() == pytest.approx([3 / 28, -1 / 28, -1 / 14], abs=1e-12)
    assert result.chi2 == pytest.approx(3 / 5, abs=1e-12)
    assert result.pvalue == pytest.approx(sps.chi2.sf(0.6, 1), abs=1e-12)
    assert result.shanken_c == pytest.approx(125 / 784, abs=1e-12)
    assert result.chi2_shanken == pytest.approx(3136 / 4545, abs=1e-12)
    assert result.pvalue_shanken == pytest.approx(sps.chi2.sf(3136 / 4545, 1), abs=1e-12)
    assert result.hac_lags == 0


def test_chi2_uses_the_same_premia_as_fama_macbeth(rng: np.random.Generator) -> None:
    returns, factors = _panel(rng, n_periods=120, n_assets=8, n_factors=2)
    tests = pricing_error_tests(returns, factors, intercept=True, hac_lags=3)
    fm = fama_macbeth(returns, factors, intercept=True, hac_lags=3)
    pd.testing.assert_series_equal(
        tests.pricing_errors, fm.cross_section.pricing_errors, rtol=0, atol=1e-15
    )
    assert tests.shanken_c == fm.shanken_c


@pytest.mark.parametrize("intercept", [True, False])
def test_chi2_against_a_pseudo_inverse(rng: np.random.Generator, intercept: bool) -> None:
    returns, factors = _panel(rng, n_periods=150, n_assets=7, n_factors=2, alpha=0.001)
    result = pricing_error_tests(returns, factors, intercept=intercept, hac_lags=0)
    fm = fama_macbeth(returns, factors, intercept=intercept, hac_lags=0)
    x = fm.betas.to_numpy()
    x = np.column_stack([np.ones(len(x)), x]) if intercept else x
    errors = returns.to_numpy() - fm.cross_section.gammas.to_numpy() @ x.T  # T x N
    mean = errors.mean(axis=0)
    cov = np.cov(errors, rowvar=False, bias=True) / (len(errors) - 1)
    assert result.chi2 == pytest.approx(float(mean @ np.linalg.pinv(cov) @ mean), rel=1e-8)
    assert result.df == 7 - x.shape[1]


@pytest.mark.parametrize("intercept", [True, False])
def test_shanken_differs_by_a_scalar_without_lags(
    rng: np.random.Generator, intercept: bool
) -> None:
    returns, factors = _panel(rng, n_periods=90, n_assets=6, n_factors=2, alpha=0.001)
    result = pricing_error_tests(returns, factors, intercept=intercept, hac_lags=0)
    t = 90
    expected = result.chi2 * t / ((t - 1) * (1 + result.shanken_c))
    assert result.chi2_shanken == pytest.approx(expected, rel=1e-10)


def test_lags_change_the_fama_macbeth_chi2_only(rng: np.random.Generator) -> None:
    returns, factors = _panel(rng, n_periods=120, n_assets=6, n_factors=1)
    none = pricing_error_tests(returns, factors, intercept=True, hac_lags=0)
    lagged = pricing_error_tests(returns, factors, intercept=True, hac_lags=4)
    assert lagged.chi2 != pytest.approx(none.chi2, rel=1e-6)
    assert lagged.chi2_shanken == pytest.approx(none.chi2_shanken, rel=1e-12)
    assert lagged.hac_lags == 4


def test_chi2_is_free_of_units_and_of_the_assets_order(rng: np.random.Generator) -> None:
    returns, factors = _panel(rng, n_periods=100, n_assets=6, n_factors=2, alpha=0.001)
    base = pricing_error_tests(returns, factors, intercept=True, hac_lags=2)
    scaled = pricing_error_tests(returns * 100, factors * 100, intercept=True, hac_lags=2)
    assert scaled.chi2 == pytest.approx(base.chi2, rel=1e-9)
    assert scaled.chi2_shanken == pytest.approx(base.chi2_shanken, rel=1e-9)
    shuffled = pricing_error_tests(
        returns[returns.columns[::-1]], factors, intercept=True, hac_lags=2
    )
    assert shuffled.chi2 == pytest.approx(base.chi2, rel=1e-9)


def test_shankens_chi2_has_its_size_in_long_samples(rng: np.random.Generator) -> None:
    """500 seeded draws, T = 600, N = 8, K = 1: within a binomial band of 5 %."""
    draws = 500
    rejected = 0
    for _ in range(draws):
        returns, factors = _panel(rng, n_periods=600, n_assets=8, n_factors=1)
        test = pricing_error_tests(returns, factors, intercept=True, hac_lags=0)
        rejected += test.pvalue_shanken < 0.05
    band = 3 * math.sqrt(0.05 * 0.95 / draws)
    assert abs(rejected / draws - 0.05) < band


# ------------------------------------------------------------------------- refusals
def test_grs_needs_more_periods_than_assets_and_factors(rng: np.random.Generator) -> None:
    returns, factors = _panel(rng, n_periods=12, n_assets=10, n_factors=2)
    with pytest.raises(ValidationError, match=r"12 periods for 10 assets and 2 factors"):
        grs_test(returns, factors)
    grs_test(*_panel(rng, n_periods=13, n_assets=10, n_factors=2))  # T = N + K + 1 works


def test_an_asset_equal_to_a_factor_is_refused_by_grs(rng: np.random.Generator) -> None:
    returns, factors = _panel(rng, n_periods=60, n_assets=4, n_factors=2)
    with pytest.raises(ValidationError, match="residual covariance is singular"):
        grs_test(returns.assign(copy=factors["f0"]), factors)


def test_two_assets_with_the_same_returns_are_refused(rng: np.random.Generator) -> None:
    returns, factors = _panel(rng, n_periods=60, n_assets=4, n_factors=1)
    twins = returns.assign(twin=returns["p00"])
    with pytest.raises(ValidationError, match="singular"):
        grs_test(twins, factors)
    with pytest.raises(ValidationError, match=r"covariance \(Fama-MacBeth\) is singular"):
        pricing_error_tests(twins, factors, intercept=True, hac_lags=0)


def test_missing_and_misaligned_data_are_refused() -> None:
    with pytest.raises(ValidationError, match=r"NaN|missing"):
        grs_test(A_RETURNS.mask(A_RETURNS > 3.5), A_FACTORS)
    with pytest.raises(AlignmentError):
        grs_test(A_RETURNS.iloc[1:], A_FACTORS.iloc[:-1])
    with pytest.raises(ValidationError, match="zero variance"):
        grs_test(A_RETURNS, A_FACTORS * 0.0 + 1.0)
    with pytest.raises(ValidationError, match="at least one factor"):
        grs_test(A_RETURNS, A_FACTORS.iloc[:, :0])
    with pytest.raises(AlignmentError):
        pricing_error_tests(B_RETURNS.iloc[1:], B_FACTORS.iloc[:-1], intercept=True, hac_lags=0)
