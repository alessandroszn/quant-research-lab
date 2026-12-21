r"""Fama-MacBeth regressions with Newey-West and Shanken standard errors (design note 13.2).

What expected return does a unit of exposure to a factor earn across assets? With N test assets
and K factors over T periods:

- **First pass** (:func:`fama_macbeth` only): for each asset, OLS over the full sample of its
  excess return on a constant and the factors, :math:`R_{it}=a_i+\beta_i^\top f_t+\varepsilon_{it}`.
  This gives the betas :math:`B` (N x K).
- **Second pass**: for each period, OLS across the assets of :math:`R_t` on :math:`X=[1, B]`
  (or :math:`B` alone, without an intercept). With :math:`A=(X^\top X)^{-1}X^\top`, the
  coefficients are :math:`\hat\gamma_t=A R_t`; the premia are their time averages
  :math:`\hat\lambda`, and the pricing errors the averages of the residuals.
- **Fama-MacBeth errors**: :math:`\hat V_{FM}=\hat\Psi/(T-1)`, with :math:`\hat\Psi` the
  Bartlett long-run covariance of :math:`\hat\gamma_t-\hat\lambda` with explicit lags. With no
  lags this is the classic :math:`s^2(\hat\gamma_t)/T`; with lags it equals statsmodels' OLS on
  a constant with ``cov_type="HAC"`` and ``use_correction=True`` (Newey and West, 1987).
- **Shanken (1992) errors**: :math:`\hat V_{Sh}=\tfrac1T[(1+c)A\hat\Sigma A^\top+\hat\Sigma_f^*]`,
  with :math:`\hat\Sigma` the first pass's residual covariance, :math:`\hat\Sigma_f` the factors'
  covariance (both with the divisor T), :math:`\hat\Sigma_f^*` that covariance bordered with
  zeros for the intercept, and :math:`c=\hat\lambda_f^\top\hat\Sigma_f^{-1}\hat\lambda_f` on the
  factor premia. They assume errors that are iid over time, so they have no lags.

Inference is Student-t with T - 1 degrees of freedom. Everything is per period, in the units of
the inputs, which must be **excess** returns in the same currency as the factors (the caller's
stated responsibility, as in :func:`~qrlab.stats.factors.factor_exposures`).

The Shanken correction fixes the variance, not the bias: estimated betas pull the premia
towards zero by a term of order 1/T. A large t-statistic on a factor whose betas barely differ
across assets is not evidence (Kan and Zhang, 1999).

:func:`characteristic_premia` (design note 19.3) runs the second pass on an **unbalanced**
panel of characteristics that change each period, each lagged by a stated number of periods:
one cross-section per period on the assets with a return and every characteristic. There is
no first pass, so Shanken's correction does not apply: a characteristic is observed, not
estimated (unless the caller passes estimates, such as rolling betas, as characteristics).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy

from qrlab.core.errors import ValidationError
from qrlab.core.series import NanPolicy, require_same_index, validate_frame
from qrlab.stats._long_run import bartlett_covariance
from qrlab.stats.regression import INTERCEPT

__all__ = [
    "CharacteristicPremiaResult",
    "CrossSectionResult",
    "FamaMacBethResult",
    "characteristic_premia",
    "cross_sectional_premia",
    "fama_macbeth",
]

TABLE_COLUMNS = ("premium", "std_error", "tvalue", "pvalue")
SHANKEN_COLUMNS = ("std_error_shanken", "tvalue_shanken", "pvalue_shanken", "factor_mean")
_FLAT = 1e-12  # a coefficient whose spread over time is below this share of the returns' scale


@dataclass(frozen=True)
class CrossSectionResult:
    r"""The second pass: one cross-sectional regression per period, averaged over time.

    Attributes
    ----------
    table
        One row per coefficient (``const`` first with an intercept, then the regressors), with
        the columns ``premium``, ``std_error``, ``tvalue`` and ``pvalue`` (Fama-MacBeth errors
        with ``hac_lags`` Newey-West lags).
    gammas
        The coefficients of every period (T rows, one column per coefficient).
    pricing_errors
        Each asset's average residual (N).
    r_squared
        :math:`1-\sum_i\hat\alpha_i^2/\sum_i(\bar R_i-\bar{\bar R})^2`, the fit of the average
        returns. Without an intercept it can be negative; it is NaN when every asset has the
        same average return.
    intercept, hac_lags, n_periods, n_assets
        The settings and the panel's size.
    """

    table: pd.DataFrame
    gammas: pd.DataFrame
    pricing_errors: pd.Series
    r_squared: float
    intercept: bool
    hac_lags: int
    n_periods: int
    n_assets: int


@dataclass(frozen=True)
class FamaMacBethResult:
    r"""The two passes, with Fama-MacBeth and Shanken standard errors side by side.

    Attributes
    ----------
    table
        The second pass's columns, then ``std_error_shanken``, ``tvalue_shanken``,
        ``pvalue_shanken`` and ``factor_mean`` (NaN for ``const``). For a traded factor, a
        premium far from its mean is a sign of misspecification.
    betas
        The first pass's betas (N x K).
    shanken_c
        :math:`c=\hat\lambda_f^\top\hat\Sigma_f^{-1}\hat\lambda_f`.
    cross_section
        The second pass on the betas.
    """

    table: pd.DataFrame
    betas: pd.DataFrame
    shanken_c: float
    cross_section: CrossSectionResult


@dataclass(frozen=True)
class CharacteristicPremiaResult:
    r"""Fama-MacBeth on an unbalanced panel of lagged characteristics (design note 19.3).

    Attributes
    ----------
    table
        One row per coefficient (``const`` first with an intercept, then the characteristics),
        with ``premium``, ``std_error``, ``tvalue`` and ``pvalue``: Fama-MacBeth errors with
        ``hac_lags`` Newey-West lags, Student-t with T' - 1 degrees of freedom over the T'
        periods kept.
    gammas
        The coefficients of every period kept (T' rows), indexed by the return's date.
    n_assets
        The assets in each period kept.
    r_squared
        Each period's cross-sectional R-squared (NaN when the returns do not vary).
    skipped
        The return periods left out, indexed by date, with a ``reason``.
    pricing_errors, periods_per_asset
        Each asset's mean residual over the periods it is in, and their number (0 and NaN for
        an asset in none).
    mean_r_squared
        The mean of ``r_squared`` over the periods where it is defined.
    lag, intercept, hac_lags, min_assets
        The settings.
    """

    table: pd.DataFrame
    gammas: pd.DataFrame
    n_assets: pd.Series
    r_squared: pd.Series
    skipped: pd.DataFrame
    pricing_errors: pd.Series
    periods_per_asset: pd.Series
    mean_r_squared: float
    lag: int
    intercept: bool
    hac_lags: int
    min_assets: int


def characteristic_premia(
    returns: pd.DataFrame,
    characteristics: Mapping[str, pd.DataFrame],
    *,
    lag: int,
    intercept: bool,
    hac_lags: int,
    min_assets: int,
) -> CharacteristicPremiaResult:
    """Fama-MacBeth's cross-sections on characteristics known ``lag`` periods before the return.

    Parameters
    ----------
    returns
        T x N (excess) returns, one row per period with no missing row, NaN where an asset has
        no return.
    characteristics
        Name -> T x N frame on the same index and columns, each value dated by its row, NaN
        where it is unknown.
    lag
        Rows between a characteristic and the return it explains, an int >= 1: the return of
        row t is regressed on the characteristics of row t - lag. A lag of 0 would be
        look-ahead (a value dated t is known at the end of t).
    intercept
        Whether each cross-section has a constant (``const``).
    hac_lags
        Newey-West lags of the Fama-MacBeth errors, an int >= 0. With lags, a skipped period
        between kept ones is refused: the lags need consecutive periods.
    min_assets
        The fewest assets a period needs, above the number of coefficients; a period with
        fewer, or with collinear characteristics, is skipped and listed.

    Raises
    ------
    ValidationError
        For bad settings, misaligned frames, infinite values, fewer than 3 periods kept, a
        skipped period inside the kept ones with ``hac_lags`` > 0, or a coefficient that does
        not vary over the periods kept.
    """
    _check_intercept(intercept)
    if type(lag) is not int or lag < 1:
        raise ValidationError("lag must be an int >= 1: a characteristic must be known first")
    if type(hac_lags) is not int or hac_lags < 0:
        raise ValidationError("hac_lags must be an int >= 0")
    frame = validate_frame(returns, nan_policy=NanPolicy.KEEP, name="returns")
    if frame.shape[1] == 0:
        raise ValidationError("returns must have at least one asset")
    if not characteristics:
        raise ValidationError("characteristics must have at least one characteristic")
    names = [str(name) for name in characteristics]
    if intercept and INTERCEPT in names:
        raise ValidationError(f"a characteristic named {INTERCEPT!r} clashes with the intercept")
    labels = [INTERCEPT, *names] if intercept else names
    k = len(labels)
    if type(min_assets) is not int or min_assets <= k:
        raise ValidationError(f"min_assets must be above the {k} coefficients, got {min_assets!r}")
    values = []
    for name, given in characteristics.items():
        checked = validate_frame(given, nan_policy=NanPolicy.KEEP, name=f"characteristic {name}")
        if not (checked.index.equals(frame.index) and checked.columns.equals(frame.columns)):
            raise ValidationError(
                f"characteristic {name} must have the same index and columns as the returns"
            )
        values.append(checked.to_numpy())
    r = frame.to_numpy()
    for what, array in (("returns", r), *zip(names, values, strict=True)):
        if np.isinf(array).any():
            raise ValidationError(f"{what}: infinite values")
    z = np.stack(values, axis=2)  # T x N x K
    dates = frame.index
    kept: list[int] = []
    gammas, counts, fits = [], [], []
    residuals = np.full(r.shape, np.nan)
    skipped: dict[pd.Timestamp, str] = {}
    for row in range(lag, len(dates)):
        x = z[row - lag]
        alive = np.isfinite(r[row]) & np.isfinite(x).all(axis=1)
        n = int(alive.sum())
        if n < min_assets:
            skipped[dates[row]] = f"{n} assets, fewer than min_assets {min_assets}"
            continue
        design = np.column_stack([np.ones(n), x[alive]]) if intercept else x[alive]
        if int(np.linalg.matrix_rank(design)) < k:
            skipped[dates[row]] = "the characteristics are collinear in this period"
            continue
        y = r[row, alive]
        gamma = np.linalg.solve(design.T @ design, design.T @ y)
        error = y - design @ gamma
        total = float(np.sum((y - y.mean()) ** 2))
        fits.append(1.0 - float(error @ error) / total if total > 0.0 else math.nan)
        residuals[row, alive] = error
        kept.append(row)
        gammas.append(gamma)
        counts.append(n)
    periods = len(kept)
    if periods == 0:
        raise ValidationError(f"no period has min_assets {min_assets} assets with every value")
    if periods < 3:
        raise ValidationError(
            f"{periods} periods kept, fewer than 3 periods: too few for the standard errors"
        )
    inside = [dates[row] for row in range(kept[0], kept[-1] + 1) if dates[row] in skipped]
    if hac_lags > 0 and inside:
        raise ValidationError(
            f"a skipped period inside the kept ones ({inside[0]:%Y-%m-%d}): Newey-West lags "
            "need consecutive periods; use hac_lags = 0 or a window without it"
        )
    if hac_lags >= periods:
        raise ValidationError("hac_lags must be smaller than the number of periods kept")
    g = np.array(gammas)
    scale = max(float(np.nanmax(np.abs(r))), 1.0)
    for j, label in enumerate(labels):
        if float(np.ptp(g[:, j])) <= _FLAT * scale:
            raise ValidationError(
                f"the cross-sectional coefficient {label!r} does not vary over time: its "
                "standard error is zero"
            )
    premia = g.mean(axis=0)
    psi = bartlett_covariance(g - premia, lags=hac_lags)
    errors = np.sqrt(np.diag(psi) / (periods - 1))
    tvalues = premia / errors
    index = pd.Index(labels, dtype=object)
    table = pd.DataFrame(
        {
            "premium": premia,
            "std_error": errors,
            "tvalue": tvalues,
            "pvalue": 2.0 * scipy.stats.t.sf(np.abs(tvalues), periods - 1),
        },
        index=index,
    )
    when = dates[kept]
    present = np.isfinite(residuals).sum(axis=0)
    with np.errstate(invalid="ignore"):
        means = np.where(present > 0, np.nansum(residuals, axis=0) / np.maximum(present, 1), np.nan)
    fit = pd.Series(fits, index=when, name="r_squared")
    return CharacteristicPremiaResult(
        table=table,
        gammas=pd.DataFrame(g, index=when, columns=index),
        n_assets=pd.Series(counts, index=when, name="n_assets"),
        r_squared=fit,
        skipped=pd.DataFrame(
            {"reason": list(skipped.values())},
            index=pd.DatetimeIndex(list(skipped), name="date"),
        ),
        pricing_errors=pd.Series(means, index=frame.columns, name="pricing_errors"),
        periods_per_asset=pd.Series(present, index=frame.columns, name="periods"),
        mean_r_squared=float(fit.mean()),
        lag=lag,
        intercept=intercept,
        hac_lags=hac_lags,
        min_assets=min_assets,
    )


def cross_sectional_premia(
    excess_returns: pd.DataFrame,
    exposures: pd.DataFrame,
    *,
    intercept: bool,
    hac_lags: int,
) -> CrossSectionResult:
    """Fama-MacBeth's second pass on exposures the caller gives (not estimated).

    Parameters
    ----------
    excess_returns
        T x N excess returns on one sorted, unique time index, without NaN (a balanced panel).
    exposures
        N x K exposures, indexed by the return columns in the same order, finite and numeric.
    intercept
        Whether each cross-sectional regression has a constant (``const``).
    hac_lags
        Newey-West lags of the Fama-MacBeth errors, an int in [0, T); 0 gives the classic ones.

    Raises
    ------
    ValidationError
        For misaligned or missing data, fewer than 3 periods, no more assets than coefficients,
        collinear exposures, or a coefficient that does not vary over time.
    """
    _check_intercept(intercept)
    returns = _returns(excess_returns)
    regressors = _exposures(exposures, returns.columns)
    return _second_pass(
        returns, regressors, intercept=intercept, hac_lags=hac_lags, what="exposures"
    )[0]


def fama_macbeth(
    excess_returns: pd.DataFrame,
    factors: pd.DataFrame,
    *,
    intercept: bool,
    hac_lags: int,
) -> FamaMacBethResult:
    """Fama-MacBeth's two passes on full-sample betas, with Shanken's correction beside.

    Parameters
    ----------
    excess_returns
        T x N excess returns of the test assets, without NaN (a balanced panel).
    factors
        T x K factor returns on the same index, in the same currency.
    intercept
        Whether the cross-sectional regressions have a constant (the zero-beta rate).
    hac_lags
        Newey-West lags of the Fama-MacBeth errors, an int in [0, T). Shanken's errors assume
        iid errors and take no lags.

    Raises
    ------
    ValidationError
        As :func:`cross_sectional_premia`, and for T <= K + 1, a factor with zero variance,
        collinear factors, or a factor named ``const`` together with an intercept.
    AlignmentError
        If the returns and the factors have different indexes.
    """
    _check_intercept(intercept)
    returns = _returns(excess_returns)
    drivers = validate_frame(factors, nan_policy=NanPolicy.RAISE, name="factors")
    if drivers.shape[1] == 0:
        raise ValidationError("factors must have at least one factor")
    require_same_index(returns, drivers)
    n, k = drivers.shape
    if n <= k + 1:
        raise ValidationError(
            f"{n} periods for {k} factors: the first pass needs more periods than factors + 1"
        )
    f = drivers.to_numpy()
    for j, name in enumerate(drivers.columns):
        if float(np.ptp(f[:, j])) == 0.0:
            raise ValidationError(f"factor {name!r} has zero variance")
    design = np.column_stack([np.ones(n), f])
    if int(np.linalg.matrix_rank(design)) < k + 1:
        raise ValidationError("factors are collinear (together with the constant)")
    r = returns.to_numpy()
    coefficients = np.linalg.solve(design.T @ design, design.T @ r)
    residuals = r - design @ coefficients
    betas = pd.DataFrame(coefficients[1:].T, index=returns.columns, columns=drivers.columns)
    section, weights = _second_pass(
        returns, betas, intercept=intercept, hac_lags=hac_lags, what="betas"
    )

    centred = f - f.mean(axis=0)
    sigma_f = centred.T @ centred / n
    premia = section.table["premium"].to_numpy()
    factor_premia = premia[1:] if intercept else premia
    c = float(factor_premia @ np.linalg.solve(sigma_f, factor_premia))
    omega = weights @ (residuals.T @ residuals / n) @ weights.T
    bordered = np.zeros_like(omega)
    bordered[-k:, -k:] = sigma_f
    variance = np.diag(((1.0 + c) * omega + bordered) / n)
    errors = np.sqrt(np.maximum(variance, 0.0))
    tvalues = premia / errors
    table = section.table.copy()
    table["std_error_shanken"] = errors
    table["tvalue_shanken"] = tvalues
    table["pvalue_shanken"] = 2.0 * scipy.stats.t.sf(np.abs(tvalues), n - 1)
    means = np.concatenate([[math.nan], f.mean(axis=0)]) if intercept else f.mean(axis=0)
    table["factor_mean"] = means
    return FamaMacBethResult(table=table, betas=betas, shanken_c=c, cross_section=section)


def _check_intercept(intercept: object) -> None:
    if not isinstance(intercept, bool):
        raise ValidationError(f"intercept must be a bool, got {intercept!r}")


def _returns(excess_returns: pd.DataFrame) -> pd.DataFrame:
    frame = validate_frame(excess_returns, nan_policy=NanPolicy.RAISE, name="excess_returns")
    if frame.shape[1] == 0:
        raise ValidationError("excess_returns must have at least one asset")
    return frame


def _exposures(exposures: pd.DataFrame, assets: pd.Index) -> pd.DataFrame:
    given: object = exposures
    if not isinstance(given, pd.DataFrame):
        raise ValidationError(f"exposures: expected a pandas DataFrame, got {type(given).__name__}")
    if exposures.shape[1] == 0:
        raise ValidationError("exposures must have at least one column")
    if exposures.columns.has_duplicates:
        raise ValidationError("exposures: duplicated column labels")
    if not exposures.index.equals(assets):
        raise ValidationError("exposures must be indexed by the return columns, in the same order")
    if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in exposures.dtypes):
        raise ValidationError("exposures must be numbers")
    values = exposures.to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise ValidationError("exposures must be finite, without missing values")
    return pd.DataFrame(values, index=exposures.index, columns=exposures.columns)


def _second_pass(
    returns: pd.DataFrame,
    regressors: pd.DataFrame,
    *,
    intercept: bool,
    hac_lags: int,
    what: str,
) -> tuple[CrossSectionResult, np.ndarray]:
    """Return the second pass and its weights A = (X'X)^-1 X' (coefficients x assets)."""
    n, assets = returns.shape
    if n < 3:
        raise ValidationError(f"the cross-sectional regressions need at least 3 periods, got {n}")
    if type(hac_lags) is not int or hac_lags < 0:
        raise ValidationError("hac_lags must be an int >= 0")
    if hac_lags >= n:
        raise ValidationError("hac_lags must be smaller than the number of periods")
    names = [str(name) for name in regressors.columns]
    if intercept and INTERCEPT in names:
        raise ValidationError(f"a regressor named {INTERCEPT!r} clashes with the intercept")
    labels = [INTERCEPT, *names] if intercept else names
    k = len(labels)
    if assets <= k:
        raise ValidationError(
            f"{assets} assets for {k} coefficients: the cross-section needs more assets than "
            "coefficients"
        )
    exposures = regressors.to_numpy()
    x = np.column_stack([np.ones(assets), exposures]) if intercept else exposures
    rank = int(np.linalg.matrix_rank(x))
    if rank < k:
        raise ValidationError(f"{what} are collinear: rank {rank} < {k} coefficients")
    weights = np.linalg.solve(x.T @ x, x.T)
    r = returns.to_numpy()
    gammas = r @ weights.T
    scale = max(float(np.max(np.abs(r))), 1.0)
    for j, label in enumerate(labels):
        if float(np.ptp(gammas[:, j])) <= _FLAT * scale:
            raise ValidationError(
                f"the cross-sectional coefficient {label!r} does not vary over time: its "
                "standard error is zero"
            )
    premia = gammas.mean(axis=0)
    psi = bartlett_covariance(gammas - premia, lags=hac_lags)
    errors = np.sqrt(np.diag(psi) / (n - 1))
    tvalues = premia / errors
    table = pd.DataFrame(
        {
            "premium": premia,
            "std_error": errors,
            "tvalue": tvalues,
            "pvalue": 2.0 * scipy.stats.t.sf(np.abs(tvalues), n - 1),
        },
        index=pd.Index(labels, dtype=object),
    )
    averages = r.mean(axis=0)
    pricing_errors = averages - x @ premia
    total = float(np.sum((averages - averages.mean()) ** 2))
    r_squared = 1.0 - float(np.sum(pricing_errors**2)) / total if total > 0.0 else math.nan
    section = CrossSectionResult(
        table=table,
        gammas=pd.DataFrame(gammas, index=returns.index, columns=pd.Index(labels, dtype=object)),
        pricing_errors=pd.Series(pricing_errors, index=returns.columns, name="pricing_errors"),
        r_squared=r_squared,
        intercept=intercept,
        hac_lags=hac_lags,
        n_periods=n,
        n_assets=assets,
    )
    return section, weights
