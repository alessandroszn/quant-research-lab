r"""Joint tests of the pricing errors: GRS and the Fama-MacBeth χ² (design note 19.2).

Both test that every test asset's pricing error is zero, with N assets, K factors and T periods.
They measure the errors in different ways.

- **GRS** (Gibbons, Ross and Shanken, 1989), :func:`grs_test`: the intercepts of the time-series
  regressions :math:`R_{it}=\alpha_i+\beta_i^\top f_t+\varepsilon_{it}` on **traded** factors,

  .. math:: J=\frac{T-N-K}{N}\,\frac{\hat\alpha^\top\hat\Sigma^{-1}\hat\alpha}
            {1+\hat\mu^\top\hat\Omega^{-1}\hat\mu}\sim F(N,\,T-N-K),

  with :math:`\hat\Sigma` and :math:`\hat\Omega` the residuals' and factors' covariances
  (divisor T) and :math:`\hat\mu` the factors' mean. It is exact when the errors are normal and
  iid given the factors, and needs T > N + K. With :math:`\hat\theta` the largest Sharpe ratio
  of the factors and :math:`\hat\theta^*` that of the factors and assets together (per period),
  the quadratic form over :math:`1+\hat\theta^2` equals
  :math:`(1+\hat\theta^{*2})/(1+\hat\theta^2)-1`.
- **The Fama-MacBeth χ²** (Cochrane, 2005, §12.2; Shanken, 1992),
  :func:`pricing_error_tests`: the mean of the second pass's errors
  :math:`\hat\alpha_t=R_t-X\hat\gamma_t`,
  :math:`\chi^2=\hat\alpha^\top\widehat{\mathrm{cov}}(\hat\alpha)^+\hat\alpha\sim\chi^2(N-k)`,
  with k the cross-sectional coefficients. Fama-MacBeth's covariance is
  :math:`\hat\Psi_\alpha/(T-1)`, the Bartlett long-run covariance with explicit lags, as for
  the premia; Shanken's is :math:`(1+c)M\hat\Sigma M/T` with
  :math:`M=I-X(X^\top X)^{-1}X^\top`, iid and without lags. Both are singular, of rank N - k;
  the errors are projected on an orthonormal basis Q of the space orthogonal to X, which is the
  Moore-Penrose form exactly, with no tolerance to choose.

Everything is in sample and per period. The inputs must be **excess** returns in the factors'
currency, as for :func:`~qrlab.stats.fama_macbeth`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy

from qrlab.core.errors import ValidationError
from qrlab.core.series import NanPolicy, require_same_index, validate_frame
from qrlab.stats._long_run import bartlett_covariance
from qrlab.stats.cross_section import fama_macbeth

__all__ = ["GRSResult", "PricingErrorTests", "grs_test", "pricing_error_tests"]


@dataclass(frozen=True)
class GRSResult:
    r"""Gibbons, Ross and Shanken's test of the time-series intercepts.

    Attributes
    ----------
    statistic, df_num, df_den, pvalue
        :math:`J` on :math:`F(N, T-N-K)`.
    wald, wald_pvalue
        The asymptotic form :math:`T\hat\alpha^\top\hat\Sigma^{-1}\hat\alpha/(1+\hat\theta^2)`
        on :math:`\chi^2(N)`, for comparison only.
    alphas, alpha_tvalues
        Each asset's intercept and its OLS t-value (residual variance with the divisor
        T - K - 1).
    sharpe_factors, sharpe_all
        :math:`\hat\theta` and :math:`\hat\theta^*`, the largest Sharpe ratios of the factors
        alone and of the factors with the assets, per period.
    residual_covariance
        :math:`\hat\Sigma` (N x N, divisor T).
    n_periods, n_assets, n_factors
        T, N and K.
    """

    statistic: float
    df_num: int
    df_den: int
    pvalue: float
    wald: float
    wald_pvalue: float
    alphas: pd.Series
    alpha_tvalues: pd.Series
    sharpe_factors: float
    sharpe_all: float
    residual_covariance: pd.DataFrame
    n_periods: int
    n_assets: int
    n_factors: int


@dataclass(frozen=True)
class PricingErrorTests:
    r"""The χ² of the cross-sectional pricing errors, with Fama-MacBeth's and Shanken's covariance.

    Attributes
    ----------
    pricing_errors
        Each asset's mean second-pass error (N), as in :func:`~qrlab.stats.fama_macbeth`.
    chi2, pvalue
        With Fama-MacBeth's covariance and ``hac_lags`` Newey-West lags.
    chi2_shanken, pvalue_shanken
        With Shanken's covariance (iid errors, no lags).
    df
        N - k, the degrees of freedom of both.
    hac_lags
        The lags of the Fama-MacBeth covariance.
    shanken_c
        :math:`c=\hat\lambda_f^\top\hat\Sigma_f^{-1}\hat\lambda_f`.
    """

    pricing_errors: pd.Series
    chi2: float
    pvalue: float
    chi2_shanken: float
    pvalue_shanken: float
    df: int
    hac_lags: int
    shanken_c: float


def grs_test(excess_returns: pd.DataFrame, factors: pd.DataFrame) -> GRSResult:
    """Return Gibbons, Ross and Shanken's F test that every time-series intercept is zero.

    Parameters
    ----------
    excess_returns
        T x N excess returns of the test assets, without NaN (a balanced panel).
    factors
        T x K **traded** factor returns on the same index, in the same currency.

    Raises
    ------
    ValidationError
        For missing data, T <= N + K, a factor with zero variance, collinear factors, or a
        singular residual covariance (an asset that is a combination of the factors or of
        other assets).
    AlignmentError
        If the returns and the factors have different indexes.
    """
    returns, drivers = _frames(excess_returns, factors)
    t, n = returns.shape
    k = drivers.shape[1]
    if t <= n + k:
        raise ValidationError(
            f"{t} periods for {n} assets and {k} factors: GRS needs more periods than assets "
            "plus factors"
        )
    f = drivers.to_numpy()
    design, coefficients, residuals = _first_pass(returns.to_numpy(), f, drivers.columns)
    sigma = residuals.T @ residuals / t
    if int(np.linalg.matrix_rank(sigma)) < n:
        raise ValidationError(
            "the residual covariance is singular: an asset is a combination of the factors or "
            "of other assets"
        )
    alphas = coefficients[0]
    form = float(alphas @ np.linalg.solve(sigma, alphas))
    mean = f.mean(axis=0)
    centred = f - mean
    theta2 = float(mean @ np.linalg.solve(centred.T @ centred / t, mean))
    statistic = (t - n - k) / n * form / (1.0 + theta2)
    wald = t * form / (1.0 + theta2)
    variance = np.diag(residuals.T @ residuals) / (t - k - 1)
    errors = np.sqrt(variance * np.linalg.inv(design.T @ design)[0, 0])
    columns = returns.columns
    return GRSResult(
        statistic=statistic,
        df_num=n,
        df_den=t - n - k,
        pvalue=float(scipy.stats.f.sf(statistic, n, t - n - k)),
        wald=wald,
        wald_pvalue=float(scipy.stats.chi2.sf(wald, n)),
        alphas=pd.Series(alphas, index=columns, name="alpha"),
        alpha_tvalues=pd.Series(alphas / errors, index=columns, name="alpha_tvalue"),
        sharpe_factors=float(np.sqrt(theta2)),
        sharpe_all=float(np.sqrt(theta2 + form)),
        residual_covariance=pd.DataFrame(sigma, index=columns, columns=columns),
        n_periods=t,
        n_assets=n,
        n_factors=k,
    )


def pricing_error_tests(
    excess_returns: pd.DataFrame,
    factors: pd.DataFrame,
    *,
    intercept: bool,
    hac_lags: int,
) -> PricingErrorTests:
    """Return the χ² that every cross-sectional pricing error of Fama-MacBeth is zero.

    Parameters
    ----------
    excess_returns, factors, intercept, hac_lags
        As :func:`~qrlab.stats.fama_macbeth`, whose premia, betas and ``c`` are used.

    Raises
    ------
    ValidationError
        As :func:`~qrlab.stats.fama_macbeth`, and for a singular covariance of the pricing
        errors (two assets with the same returns, for example).
    AlignmentError
        If the returns and the factors have different indexes.
    """
    fm = fama_macbeth(excess_returns, factors, intercept=intercept, hac_lags=hac_lags)
    returns, drivers = _frames(excess_returns, factors)
    r = returns.to_numpy()
    t, n = r.shape
    betas = fm.betas.to_numpy()
    x = np.column_stack([np.ones(n), betas]) if intercept else betas
    k = x.shape[1]
    basis = np.linalg.qr(x, mode="complete")[0][:, k:]  # N x (N - k), orthogonal to X
    projected = r @ basis  # Q' alpha_t = Q' R_t, since Q' X = 0
    mean = projected.mean(axis=0)
    fm_cov = bartlett_covariance(projected - mean, lags=hac_lags) / (t - 1)
    _, _, residuals = _first_pass(r, drivers.to_numpy(), drivers.columns)
    c = fm.shanken_c
    shanken_cov = (1.0 + c) * basis.T @ (residuals.T @ residuals / t) @ basis / t
    chi2 = _quadratic(mean, fm_cov, "Fama-MacBeth")
    chi2_shanken = _quadratic(mean, shanken_cov, "Shanken")
    df = n - k
    return PricingErrorTests(
        pricing_errors=fm.cross_section.pricing_errors,
        chi2=chi2,
        pvalue=float(scipy.stats.chi2.sf(chi2, df)),
        chi2_shanken=chi2_shanken,
        pvalue_shanken=float(scipy.stats.chi2.sf(chi2_shanken, df)),
        df=df,
        hac_lags=hac_lags,
        shanken_c=c,
    )


def _frames(
    excess_returns: pd.DataFrame, factors: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    returns = validate_frame(excess_returns, nan_policy=NanPolicy.RAISE, name="excess_returns")
    if returns.shape[1] == 0:
        raise ValidationError("excess_returns must have at least one asset")
    drivers = validate_frame(factors, nan_policy=NanPolicy.RAISE, name="factors")
    if drivers.shape[1] == 0:
        raise ValidationError("factors must have at least one factor")
    require_same_index(returns, drivers)
    return returns, drivers


def _first_pass(
    r: np.ndarray, f: np.ndarray, names: pd.Index
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the design [1, f], the coefficients ((K + 1) x N) and the residuals (T x N)."""
    t, k = f.shape
    if t <= k + 1:
        raise ValidationError(
            f"{t} periods for {k} factors: the first pass needs more periods than factors + 1"
        )
    for j, name in enumerate(names):
        if float(np.ptp(f[:, j])) == 0.0:
            raise ValidationError(f"factor {name!r} has zero variance")
    design = np.column_stack([np.ones(t), f])
    if int(np.linalg.matrix_rank(design)) < k + 1:
        raise ValidationError("factors are collinear (together with the constant)")
    coefficients = np.linalg.solve(design.T @ design, design.T @ r)
    return design, coefficients, r - design @ coefficients


def _quadratic(mean: np.ndarray, covariance: np.ndarray, which: str) -> float:
    if int(np.linalg.matrix_rank(covariance)) < len(mean):
        raise ValidationError(
            f"the pricing errors' covariance ({which}) is singular: two assets, or a "
            "combination of assets, have the same returns after the factors"
        )
    return float(mean @ np.linalg.solve(covariance, mean))
