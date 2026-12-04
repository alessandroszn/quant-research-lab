"""Statistical inference for financial time series.

Returns are rarely independent, so inference here is explicit about dependence:

- ``regression``: :func:`ols` with classical, White (HC1) and Newey-West (HAC) standard
  errors; lags always explicit (:func:`newey_west_lags` is a documented rule, never implicit).
- ``rolling``: :func:`rolling_ols` on trailing windows only (no look-ahead).
- ``factors``: :func:`factor_exposures` for CAPM, Fama-French 3/5 factors and momentum;
  returns and factors must be excess returns in the same currency.
- ``bootstrap``: :func:`stationary_bootstrap` and :func:`circular_block_bootstrap_indices`
  (Politis-Romano) with a required seeded generator; :func:`natural_block_covariance` and
  :func:`studentized_bootstrap_pvalue` for studentized bootstrap tests.

- ``multiple_testing``: :func:`adjust_pvalues` with Holm, Benjamini-Hochberg and
  Benjamini-Yekutieli corrections; Romano and Wolf's stepdown, generic (:func:`romano_wolf`)
  and on means (:func:`romano_wolf_means`).
- ``panel``: :func:`fixed_effects_ols` with entity fixed effects and cluster-robust errors.

Sharpe-ratio inference (PSR, DSR, tests of differences) is in :mod:`qrlab.metrics`.
"""

from qrlab.stats.bootstrap import (
    ALTERNATIVES,
    BootstrapResult,
    circular_block_bootstrap_indices,
    natural_block_covariance,
    stationary_bootstrap,
    stationary_bootstrap_indices,
    studentized_bootstrap_pvalue,
)
from qrlab.stats.factors import FactorResult, FactorSet, factor_exposures
from qrlab.stats.multiple_testing import (
    Correction,
    CorrectionResult,
    RomanoWolfTest,
    StepdownResult,
    adjust_pvalues,
    romano_wolf,
    romano_wolf_means,
)
from qrlab.stats.panel import LinearContrast, PanelResult, contrast, fixed_effects_ols
from qrlab.stats.regression import CovType, OlsResult, newey_west_lags, ols
from qrlab.stats.rolling import RollingResult, rolling_ols

__all__ = [
    "ALTERNATIVES",
    "BootstrapResult",
    "Correction",
    "CorrectionResult",
    "CovType",
    "FactorResult",
    "FactorSet",
    "LinearContrast",
    "OlsResult",
    "PanelResult",
    "RollingResult",
    "RomanoWolfTest",
    "StepdownResult",
    "adjust_pvalues",
    "circular_block_bootstrap_indices",
    "contrast",
    "factor_exposures",
    "fixed_effects_ols",
    "natural_block_covariance",
    "newey_west_lags",
    "ols",
    "rolling_ols",
    "romano_wolf",
    "romano_wolf_means",
    "stationary_bootstrap",
    "stationary_bootstrap_indices",
    "studentized_bootstrap_pvalue",
]
