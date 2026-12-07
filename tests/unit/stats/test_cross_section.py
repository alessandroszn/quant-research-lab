"""Fama-MacBeth regressions and the Shanken correction (design note 13.2, step 13.2a).

Hand values (examples 1-7 of the note): T = 4, N = 3, K = 1, f = (1, -1, 2, 0), with
R1 = 0.5 f, R2 = 0.5 + f + e, R3 = 1.5 f and e = 0.5 (1, -1, -1, 1), orthogonal to f.

1. Betas (0.5, 1, 1.5).
2. Gammas: slope (1, -1, 2, 0), intercept (1/3, 0, 0, 1/3); premia 1/6 and 0.5.
3. Pricing errors (-1/6, 1/3, -1/6).
4. Cross-sectional R^2 3/7 = 0.428571.
5. FM errors, no lags: intercept sqrt(1/108) = 0.096225, slope sqrt(5/12) = 0.645497 (t 0.774597).
6. Newey-West, one lag: 0.083333 and 0.322749.
7. Shanken: c = 0.2; errors 0.091287 and 0.559017.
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
    CovType,
    CrossSectionResult,
    FactorSet,
    FamaMacBethResult,
    cross_sectional_premia,
    factor_exposures,
    fama_macbeth,
)

DATES = pd.date_range("2020-01-31", periods=4, freq="ME")
F = np.array([1.0, -1.0, 2.0, 0.0])
E = 0.5 * np.array([1.0, -1.0, -1.0, 1.0])
RETURNS = pd.DataFrame({"A": 0.5 * F, "B": 0.5 + F + E, "C": 1.5 * F}, index=DATES)
FACTORS = pd.DataFrame({"F": F}, index=DATES)


def _example(*, hac_lags: int = 0, intercept: bool = True) -> FamaMacBethResult:
    return fama_macbeth(RETURNS, FACTORS, intercept=intercept, hac_lags=hac_lags)


def _panel(
    rng: np.random.Generator, *, n_periods: int, n_assets: int, n_factors: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return a random linear factor panel with noise (excess returns, factors)."""
    dates = pd.date_range("2000-01-31", periods=n_periods, freq="ME")
    factors = rng.normal(0.005, 0.04, size=(n_periods, n_factors))
    betas = rng.uniform(0.2, 1.8, size=(n_factors, n_assets))
    noise = rng.normal(0.0, 0.02, size=(n_periods, n_assets))
    returns = 0.001 + factors @ betas + noise
    names = [f"f{k}" for k in range(n_factors)]
    assets = [f"p{i:02d}" for i in range(n_assets)]
    return (
        pd.DataFrame(returns, index=dates, columns=assets),
        pd.DataFrame(factors, index=dates, columns=names),
    )


# --- the hand examples -------------------------------------------------------------------


def test_example_1_first_pass_betas() -> None:
    betas = _example().betas
    assert list(betas.index) == ["A", "B", "C"]
    assert list(betas.columns) == ["F"]
    np.testing.assert_allclose(betas["F"].to_numpy(), [0.5, 1.0, 1.5], atol=1e-12)


def test_example_2_gammas_and_premia() -> None:
    result = _example()
    gammas = result.cross_section.gammas
    assert list(gammas.columns) == ["const", "F"]
    assert gammas.index.equals(DATES)
    np.testing.assert_allclose(gammas["F"].to_numpy(), F, atol=1e-12)
    np.testing.assert_allclose(gammas["const"].to_numpy(), [1 / 3, 0.0, 0.0, 1 / 3], atol=1e-12)
    assert list(result.table.index) == ["const", "F"]
    assert result.table.loc["const", "premium"] == pytest.approx(1 / 6)
    assert result.table.loc["F", "premium"] == pytest.approx(0.5)


def test_example_3_pricing_errors() -> None:
    errors = _example().cross_section.pricing_errors
    assert list(errors.index) == ["A", "B", "C"]
    np.testing.assert_allclose(errors.to_numpy(), [-1 / 6, 1 / 3, -1 / 6], atol=1e-12)
    assert errors.sum() == pytest.approx(0.0, abs=1e-12)


def test_example_4_cross_sectional_r_squared() -> None:
    assert _example().cross_section.r_squared == pytest.approx(3 / 7)


def test_example_5_fama_macbeth_errors_without_lags() -> None:
    table = _example().table
    assert table.loc["const", "std_error"] == pytest.approx(math.sqrt(1 / 108))
    assert table.loc["F", "std_error"] == pytest.approx(math.sqrt(5 / 12))
    assert table.loc["F", "std_error"] == pytest.approx(0.645497, abs=1e-6)
    assert table.loc["F", "tvalue"] == pytest.approx(0.774597, abs=1e-6)
    assert table.loc["F", "pvalue"] == pytest.approx(2 * sps.t.sf(0.5 / math.sqrt(5 / 12), 3))
    assert table.loc["const", "tvalue"] == pytest.approx((1 / 6) / math.sqrt(1 / 108))


def test_example_6_newey_west_with_one_lag() -> None:
    table = _example(hac_lags=1).table
    assert table.loc["const", "std_error"] == pytest.approx(0.083333, abs=1e-6)
    assert table.loc["F", "std_error"] == pytest.approx(0.322749, abs=1e-6)
    assert table["std_error"]["F"] ** 2 == pytest.approx(0.3125 / 4 * 4 / 3)


def test_example_7_shanken() -> None:
    result = _example()
    assert result.shanken_c == pytest.approx(0.2)
    table = result.table
    assert table.loc["const", "std_error_shanken"] == pytest.approx(math.sqrt(1.2 / 36 / 4))
    assert table.loc["const", "std_error_shanken"] == pytest.approx(0.091287, abs=1e-6)
    assert table.loc["F", "std_error_shanken"] == pytest.approx(math.sqrt(0.3125))
    assert table.loc["F", "std_error_shanken"] == pytest.approx(0.559017, abs=1e-6)
    assert table.loc["F", "tvalue_shanken"] == pytest.approx(0.5 / math.sqrt(0.3125))
    assert table.loc["F", "pvalue_shanken"] == pytest.approx(
        2 * sps.t.sf(0.5 / math.sqrt(0.3125), 3)
    )
    assert table.loc["F", "factor_mean"] == pytest.approx(0.5)
    assert bool(table["factor_mean"].isna()["const"])


def test_table_columns_and_result_fields() -> None:
    result = _example(hac_lags=1)
    assert list(result.table.columns) == [
        "premium",
        "std_error",
        "tvalue",
        "pvalue",
        "std_error_shanken",
        "tvalue_shanken",
        "pvalue_shanken",
        "factor_mean",
    ]
    section = result.cross_section
    assert isinstance(section, CrossSectionResult)
    assert list(section.table.columns) == ["premium", "std_error", "tvalue", "pvalue"]
    assert (section.intercept, section.hac_lags) == (True, 1)
    assert (section.n_periods, section.n_assets) == (4, 3)
    pd.testing.assert_frame_equal(result.table[list(section.table.columns)], section.table)


def test_cross_sectional_premia_on_the_estimated_betas_is_the_second_pass() -> None:
    result = _example(hac_lags=1)
    direct = cross_sectional_premia(RETURNS, result.betas, intercept=True, hac_lags=1)
    pd.testing.assert_frame_equal(direct.table, result.cross_section.table)
    pd.testing.assert_frame_equal(direct.gammas, result.cross_section.gammas)
    pd.testing.assert_series_equal(direct.pricing_errors, result.cross_section.pricing_errors)


def test_inputs_are_not_modified() -> None:
    returns, factors = RETURNS.copy(), FACTORS.copy()
    _example(hac_lags=1)
    pd.testing.assert_frame_equal(RETURNS, returns)
    pd.testing.assert_frame_equal(FACTORS, factors)


# --- independent routes ------------------------------------------------------------------


def test_every_regression_equals_statsmodels(rng: np.random.Generator) -> None:
    returns, factors = _panel(rng, n_periods=120, n_assets=25, n_factors=3)
    result = fama_macbeth(returns, factors, intercept=True, hac_lags=0)
    design = sm.add_constant(factors)
    for asset in returns.columns:
        fit = sm.OLS(returns[asset], design).fit()
        np.testing.assert_allclose(
            result.betas.loc[asset].to_numpy(), fit.params.to_numpy()[1:], rtol=1e-10
        )
    cross = sm.add_constant(result.betas)
    for date in returns.index[:12]:
        fit = sm.OLS(returns.loc[date], cross).fit()
        np.testing.assert_allclose(
            result.cross_section.gammas.loc[date].to_numpy(), fit.params.to_numpy(), rtol=1e-9
        )


@pytest.mark.parametrize("lags", [0, 1, 3, 6])
def test_errors_equal_statsmodels_on_the_gamma_series(rng: np.random.Generator, lags: int) -> None:
    returns, factors = _panel(rng, n_periods=120, n_assets=25, n_factors=3)
    result = fama_macbeth(returns, factors, intercept=True, hac_lags=lags)
    for name in result.cross_section.gammas.columns:
        series = result.cross_section.gammas[name]
        constant = np.ones(len(series))
        if lags == 0:
            fit = sm.OLS(series.to_numpy(), constant).fit()
        else:
            fit = sm.OLS(series.to_numpy(), constant).fit(
                cov_type="HAC", cov_kwds={"maxlags": lags, "use_correction": True}
            )
        assert result.table.loc[name, "std_error"] == pytest.approx(float(fit.bse[0]), rel=1e-10)


def test_without_intercept_equals_statsmodels(rng: np.random.Generator) -> None:
    returns, factors = _panel(rng, n_periods=60, n_assets=10, n_factors=2)
    result = fama_macbeth(returns, factors, intercept=False, hac_lags=0)
    assert list(result.table.index) == ["f0", "f1"]
    for date in returns.index[:6]:
        fit = sm.OLS(returns.loc[date], result.betas).fit()
        np.testing.assert_allclose(
            result.cross_section.gammas.loc[date].to_numpy(), fit.params.to_numpy(), rtol=1e-9
        )
    means = returns.mean()
    fitted = result.betas.to_numpy() @ result.table["premium"].to_numpy()
    residual = means.to_numpy() - fitted
    np.testing.assert_allclose(result.cross_section.pricing_errors.to_numpy(), residual)
    expected = 1 - (residual**2).sum() / ((means - means.mean()) ** 2).sum()
    assert result.cross_section.r_squared == pytest.approx(expected)


def test_first_pass_equals_factor_exposures(rng: np.random.Generator) -> None:
    returns, factors = _panel(rng, n_periods=120, n_assets=5, n_factors=3)
    factors.columns = ["Mkt-RF", "SMB", "HML"]
    result = fama_macbeth(returns, factors, intercept=True, hac_lags=0)
    for asset in returns.columns:
        single = factor_exposures(
            returns[asset],
            factors,
            model=FactorSet.FF3,
            periods_per_year=12,
            cov_type=CovType.NONROBUST,
            hac_lags=None,
            momentum_column=None,
        )
        np.testing.assert_allclose(
            result.betas.loc[asset].to_numpy(), single.betas.to_numpy(), rtol=1e-10
        )


def test_shanken_equals_its_fama_macbeth_form(rng: np.random.Generator) -> None:
    """Shanken's errors equal their Fama-MacBeth form exactly, without lags.

    In sample, (T - 1)/T times the gammas' covariance is A Sigma A' plus the bordered factor
    covariance, so V_Sh = (1 + c)(T - 1)/T V_FM - c Sigma_f* / T.
    """
    returns, factors = _panel(rng, n_periods=90, n_assets=20, n_factors=2)
    result = fama_macbeth(returns, factors, intercept=True, hac_lags=0)
    n, c = len(returns), result.shanken_c
    sigma_f = np.diag(np.cov(factors.to_numpy().T, ddof=0))
    bordered = np.concatenate([[0.0], sigma_f])
    fm = result.table["std_error"].to_numpy() ** 2
    expected = (1 + c) * (n - 1) / n * fm - c * bordered / n
    np.testing.assert_allclose(result.table["std_error_shanken"].to_numpy() ** 2, expected)


# --- simulations (seeded) ----------------------------------------------------------------


def _simulated(
    rng: np.random.Generator,
    *,
    n_periods: int,
    premium: float,
    factor_sd: float,
    noise_sd: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One non-traded factor with zero mean, betas 0.2 to 1.8, E[R_i] = beta_i * premium."""
    betas = np.linspace(0.2, 1.8, 25)
    dates = pd.date_range("1900-01-31", periods=n_periods, freq="ME")
    factor = rng.normal(0.0, factor_sd, size=(n_periods, 1))
    noise = rng.normal(0.0, noise_sd, size=(n_periods, 25))
    returns = betas * premium + factor @ betas[None, :] + noise
    return pd.DataFrame(returns, index=dates), pd.DataFrame(factor, index=dates, columns=["g"])


def test_known_exposures_recover_the_premium(rng: np.random.Generator) -> None:
    betas = pd.DataFrame({"g": np.linspace(0.2, 1.8, 25)})
    estimates, covered = [], 0
    for _ in range(1000):
        returns, _factor = _simulated(rng, n_periods=240, premium=0.5, factor_sd=1.0, noise_sd=2.0)
        row = cross_sectional_premia(returns, betas, intercept=True, hac_lags=0).table.loc["g"]
        estimates.append(row["premium"])
        covered += abs(row["premium"] - 0.5) <= sps.t.ppf(0.975, 239) * row["std_error"]
    values = np.array(estimates)
    standard_error = values.std(ddof=1) / math.sqrt(len(values))
    assert abs(values.mean() - 0.5) <= 3 * standard_error
    assert 0.93 <= covered / 1000 <= 0.97


def _two_pass(rng: np.random.Generator, *, n_periods: int, runs: int) -> pd.DataFrame:
    rows = []
    for _ in range(runs):
        returns, factor = _simulated(
            rng, n_periods=n_periods, premium=1.0, factor_sd=0.5, noise_sd=1.0
        )
        rows.append(fama_macbeth(returns, factor, intercept=True, hac_lags=0).table.loc["g"])
    return pd.DataFrame(rows)


def test_shanken_matches_the_simulated_spread(rng: np.random.Generator) -> None:
    """With c = 4, the FM error understates the spread of the premium; Shanken's does not.

    The probe for the design note gave Shanken 1.01 and FM 0.65 times the spread.
    """
    runs = _two_pass(rng, n_periods=240, runs=1000)
    spread = runs["premium"].std(ddof=1)
    shanken = runs["std_error_shanken"].mean() / spread
    fm = runs["std_error"].mean() / spread
    assert 0.90 <= shanken <= 1.15
    assert fm < shanken


def test_the_attenuation_bias_shrinks_with_the_sample(rng: np.random.Generator) -> None:
    short = _two_pass(rng, n_periods=240, runs=1000)["premium"].mean() - 1.0
    long = _two_pass(rng, n_periods=2400, runs=300)["premium"].mean() - 1.0
    assert short < 0
    assert abs(long) < abs(short) / 3


# --- edge cases --------------------------------------------------------------------------


def test_r_squared_is_nan_when_every_average_return_is_equal() -> None:
    factor = np.array([1.0, -1.0, 1.0, -1.0])
    noise = np.array([1.0, -1.0, -1.0, 1.0])
    returns = pd.DataFrame({"A": 0.5 * factor, "B": factor + noise, "C": 1.5 * factor}, index=DATES)
    result = fama_macbeth(
        returns, pd.DataFrame({"F": factor}, index=DATES), intercept=True, hac_lags=0
    )
    assert math.isnan(result.cross_section.r_squared)


def test_flag_must_be_a_bool() -> None:
    with pytest.raises(ValidationError, match="intercept must be a bool"):
        fama_macbeth(RETURNS, FACTORS, intercept=1, hac_lags=0)  # type: ignore[arg-type]


@pytest.mark.parametrize("lags", [-1, 4, 1.0, True])
def test_bad_lags_are_refused(lags: object) -> None:
    with pytest.raises(ValidationError, match="hac_lags"):
        fama_macbeth(RETURNS, FACTORS, intercept=True, hac_lags=lags)  # type: ignore[arg-type]


def test_too_few_assets_for_the_coefficients() -> None:
    factors = pd.DataFrame({"F": F, "G": [0.0, 1.0, 0.0, 2.0]}, index=DATES)
    with pytest.raises(ValidationError, match="3 assets for 3 coefficients"):
        fama_macbeth(RETURNS, factors, intercept=True, hac_lags=0)


def test_too_few_periods_for_the_first_pass() -> None:
    returns = pd.concat([RETURNS, RETURNS + 1.0], axis=1)
    returns.columns = ["A", "B", "C", "D", "E", "G"]
    factors = pd.DataFrame(
        {"F": F, "H": [0.0, 1.0, 0.0, 2.0], "J": [1.0, 0.0, 0.0, 3.0]}, index=DATES
    )
    with pytest.raises(ValidationError, match="4 periods for 3 factors"):
        fama_macbeth(returns, factors, intercept=True, hac_lags=0)


def test_too_few_periods_for_the_second_pass() -> None:
    betas = pd.DataFrame({"F": [0.5, 1.0, 1.5]}, index=["A", "B", "C"])
    with pytest.raises(ValidationError, match="at least 3 periods"):
        cross_sectional_premia(RETURNS.iloc[:2], betas, intercept=True, hac_lags=0)


def test_missing_values_are_refused() -> None:
    returns = RETURNS.copy()
    returns.iloc[1, 1] = np.nan
    with pytest.raises(ValidationError, match="NaN"):
        fama_macbeth(returns, FACTORS, intercept=True, hac_lags=0)


def test_unsorted_index_is_refused() -> None:
    with pytest.raises(ValidationError):
        fama_macbeth(RETURNS.iloc[::-1], FACTORS.iloc[::-1], intercept=True, hac_lags=0)


def test_misaligned_factors_are_refused() -> None:
    shifted = FACTORS.copy()
    shifted.index = pd.date_range("2020-02-29", periods=4, freq="ME")
    with pytest.raises(AlignmentError):
        fama_macbeth(RETURNS, shifted, intercept=True, hac_lags=0)


def test_empty_frames_are_refused() -> None:
    with pytest.raises(ValidationError, match="at least one asset"):
        fama_macbeth(RETURNS.iloc[:, :0], FACTORS, intercept=True, hac_lags=0)
    with pytest.raises(ValidationError, match="at least one factor"):
        fama_macbeth(RETURNS, FACTORS.iloc[:, :0], intercept=True, hac_lags=0)


def test_a_constant_factor_is_refused() -> None:
    factors = pd.DataFrame({"F": F, "Z": 1.0}, index=DATES)
    returns = pd.concat([RETURNS, RETURNS * 2.0 + 1.0], axis=1)
    returns.columns = ["A", "B", "C", "D", "E", "G"]
    with pytest.raises(ValidationError, match="factor 'Z' has zero variance"):
        fama_macbeth(returns, factors, intercept=True, hac_lags=0)


def test_collinear_factors_are_refused() -> None:
    factors = pd.DataFrame({"F": F, "G": 2.0 * F}, index=DATES)
    returns = pd.concat([RETURNS, RETURNS * 2.0 + 1.0], axis=1)
    returns.columns = ["A", "B", "C", "D", "E", "G"]
    with pytest.raises(ValidationError, match="factors are collinear"):
        fama_macbeth(returns, factors, intercept=True, hac_lags=0)


def test_equal_betas_are_refused() -> None:
    returns = pd.DataFrame({"A": F, "B": F + 1.0, "C": F - E}, index=DATES)
    with pytest.raises(ValidationError, match="betas are collinear"):
        fama_macbeth(returns, FACTORS, intercept=True, hac_lags=0)


def test_a_coefficient_without_variation_is_refused() -> None:
    returns = pd.DataFrame({"A": 0.5 * F, "B": F, "C": 1.5 * F}, index=DATES)
    with pytest.raises(ValidationError, match="'const' does not vary"):
        fama_macbeth(returns, FACTORS, intercept=True, hac_lags=0)


def test_a_factor_named_const_clashes_with_the_intercept() -> None:
    with pytest.raises(ValidationError, match="'const'"):
        fama_macbeth(RETURNS, FACTORS.rename(columns={"F": "const"}), intercept=True, hac_lags=0)
    result = fama_macbeth(
        RETURNS, FACTORS.rename(columns={"F": "const"}), intercept=False, hac_lags=0
    )
    assert list(result.table.index) == ["const"]


def test_exposures_must_match_the_assets() -> None:
    betas = pd.DataFrame({"F": [0.5, 1.0, 1.5]}, index=["A", "B", "C"])
    with pytest.raises(ValidationError, match="DataFrame"):
        cross_sectional_premia(RETURNS, betas["F"], intercept=True, hac_lags=0)  # type: ignore[arg-type]
    with pytest.raises(ValidationError, match="indexed by the return columns"):
        cross_sectional_premia(RETURNS, betas.iloc[::-1], intercept=True, hac_lags=0)
    with pytest.raises(ValidationError, match="at least one column"):
        cross_sectional_premia(RETURNS, betas.iloc[:, :0], intercept=True, hac_lags=0)
    duplicated = pd.concat([betas, betas], axis=1)
    with pytest.raises(ValidationError, match="duplicated"):
        cross_sectional_premia(RETURNS, duplicated, intercept=False, hac_lags=0)
    missing = betas.copy()
    missing.iloc[0, 0] = np.nan
    with pytest.raises(ValidationError, match="finite"):
        cross_sectional_premia(RETURNS, missing, intercept=True, hac_lags=0)
    text = betas.astype(str)
    with pytest.raises(ValidationError, match="numbers"):
        cross_sectional_premia(RETURNS, text, intercept=True, hac_lags=0)
