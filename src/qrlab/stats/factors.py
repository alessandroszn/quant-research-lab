"""Factor exposures: CAPM, Fama-French 3 and 5 factors, with or without momentum.

Inputs are **excess** returns (the portfolio's returns minus the factor file's risk-free
rate) and factor returns **in the same currency** and frequency. Ken French factors are in USD:
convert EUR returns first with :func:`qrlab.core.returns.convert_return_currency`, or the
factors into the investor's currency with :func:`factors_in_currency`; otherwise currency moves end
up inside the betas. A series cannot carry its currency, so this is the
caller's documented responsibility.

Results report estimates, standard errors, t-statistics and p-values. They never label an
alpha "significant": testing many models or funds needs multiple-testing corrections (5.1).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import pandas as pd

from qrlab.core.calendar import require_periods_per_year
from qrlab.core.errors import ValidationError
from qrlab.core.series import NanPolicy, require_same_index, validate_frame, validate_series
from qrlab.stats.regression import INTERCEPT, CovType, OlsResult, ols

__all__ = ["FactorResult", "FactorSet", "factor_exposures", "factors_in_currency"]

MOMENTUM = "MOM"
MARKET, RISK_FREE = "Mkt-RF", "RF"


class FactorSet(Enum):
    """Factor sets.

    ``MOM`` stands for the momentum column (``Mom`` in US files, ``WML`` in Developed and
    Europe files), chosen with ``momentum_column``.
    """

    CAPM = ("Mkt-RF",)
    FF3 = ("Mkt-RF", "SMB", "HML")
    FF5 = ("Mkt-RF", "SMB", "HML", "RMW", "CMA")
    FF3_MOM = ("Mkt-RF", "SMB", "HML", MOMENTUM)
    FF5_MOM = ("Mkt-RF", "SMB", "HML", "RMW", "CMA", MOMENTUM)

    @property
    def uses_momentum(self) -> bool:
        """Whether the model includes the momentum factor."""
        return MOMENTUM in self.value


@dataclass(frozen=True)
class FactorResult:
    """Factor regression of excess returns.

    Attributes
    ----------
    model
        Factor set used.
    alpha, alpha_annualised, alpha_se_annualised
        Intercept per period, times periods per year (arithmetic), and its standard error.
    betas, std_errors
        Factor loadings and their standard errors (``MOM`` for momentum).
    tvalues, pvalues
        For the intercept (``const``) and every factor.
    r_squared, nobs
        Fit and number of observations.
    regression
        The underlying :class:`~qrlab.stats.regression.OlsResult`.
    """

    model: FactorSet
    alpha: float
    alpha_annualised: float
    alpha_se_annualised: float
    betas: pd.Series
    std_errors: pd.Series
    tvalues: pd.Series
    pvalues: pd.Series
    r_squared: float
    nobs: int
    regression: OlsResult


def factor_exposures(
    excess_returns: pd.Series,
    factors: pd.DataFrame,
    *,
    model: FactorSet,
    periods_per_year: float,
    cov_type: CovType,
    hac_lags: int | None,
    momentum_column: str | None,
) -> FactorResult:
    """Regress excess returns on the factors of ``model`` with an intercept.

    Parameters
    ----------
    excess_returns
        Portfolio or fund returns minus the risk-free rate, same currency as ``factors``.
    factors
        Factor returns (extra columns such as ``RF`` are ignored); identical index.
    model
        Factor set.
    periods_per_year
        Used to annualise alpha.
    cov_type, hac_lags
        As in :func:`qrlab.stats.regression.ols`; ``CovType.HAC`` is recommended for returns.
    momentum_column
        Name of the momentum column (``"Mom"`` or ``"WML"``); required when the model uses
        momentum and ``None`` otherwise.
    """
    if not isinstance(model, FactorSet):
        raise ValidationError(f"model must be a FactorSet, got {model!r}")
    require_periods_per_year(periods_per_year, getattr(excess_returns, "index", None))
    if model.uses_momentum != (momentum_column is not None):
        raise ValidationError(
            "momentum_column is required for models with momentum and must be None otherwise"
        )
    columns = {name: (momentum_column if name == MOMENTUM else name) for name in model.value}
    missing = [source for source in columns.values() if source not in factors.columns]
    if missing:
        raise ValidationError(f"factor columns {missing} not found in {list(factors.columns)}")
    design = factors[[str(source) for source in columns.values()]].copy()
    design.columns = list(columns)
    fit = ols(excess_returns, design, add_intercept=True, cov_type=cov_type, hac_lags=hac_lags)
    alpha = float(fit.params[INTERCEPT])
    return FactorResult(
        model=model,
        alpha=alpha,
        alpha_annualised=alpha * periods_per_year,
        alpha_se_annualised=float(fit.std_errors[INTERCEPT]) * periods_per_year,
        betas=fit.params.drop(INTERCEPT).rename("betas"),
        std_errors=fit.std_errors.drop(INTERCEPT),
        tvalues=fit.tvalues,
        pvalues=fit.pvalues,
        r_squared=fit.r_squared,
        nobs=fit.nobs,
        regression=fit,
    )


def factors_in_currency(
    factors: pd.DataFrame, *, exchange: pd.Series, cash: pd.Series
) -> pd.DataFrame:
    r"""Return factor returns as an investor in another currency earns them.

    The market is an investment: with the factor file's own rate, :math:`(1+m)(1+x)-1-c`, where
    :math:`m` is ``Mkt-RF`` plus ``RF``. A long-short factor invests nothing at the start, so its
    profit is only brought home at the period's rate, :math:`f(1+x)`.

    Parameters
    ----------
    factors
        Factor returns with ``Mkt-RF`` and ``RF``; every other column is a long-short factor.
    exchange
        The return of the factors' currency in the investor's, :math:`x` (0 when they agree).
    cash
        The return of the investor's own cash, :math:`c`.

    Returns
    -------
    pandas.DataFrame
        The same columns without ``RF``; ``Mkt-RF`` is now the market above ``cash``.
    """
    frame = validate_frame(factors, nan_policy=NanPolicy.RAISE, name="factors")
    missing = [c for c in (MARKET, RISK_FREE) if c not in frame.columns]
    if missing:
        raise ValidationError(f"factor columns {missing} not found in {list(frame.columns)}")
    growth = 1.0 + validate_series(exchange, nan_policy=NanPolicy.RAISE, name="exchange")
    home = validate_series(cash, nan_policy=NanPolicy.RAISE, name="cash")
    require_same_index(frame, growth, home)
    out = frame.drop(columns=RISK_FREE).mul(growth, axis=0)
    out[MARKET] = (1.0 + frame[MARKET] + frame[RISK_FREE]) * growth - 1.0 - home
    return out
