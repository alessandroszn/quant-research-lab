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
  on means (:func:`romano_wolf_means`) and on means of an unbalanced panel
  (:func:`romano_wolf_panel_means`).
- ``panel``: :func:`fixed_effects_ols` with entity fixed effects and cluster-robust errors,
  :func:`two_way_fixed_effects_ols` with entity and time effects, :func:`contrast` and the joint
  :func:`wald` test.
- ``cross_section``: :func:`fama_macbeth`, the two-pass regressions with Fama-MacBeth
  (Newey-West) and Shanken standard errors side by side, and :func:`cross_sectional_premia`,
  the second pass on given exposures; :func:`characteristic_premia`, the cross-sections of an
  unbalanced panel on characteristics lagged by a stated number of periods.
- ``pricing_tests``: joint tests that every pricing error is zero: :func:`grs_test` on the
  time-series intercepts (Gibbons, Ross and Shanken), and :func:`pricing_error_tests`, the
  Fama-MacBeth χ² with and without Shanken's correction.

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
from qrlab.stats.cross_section import (
    CharacteristicPremiaResult,
    CrossSectionResult,
    FamaMacBethResult,
    characteristic_premia,
    cross_sectional_premia,
    fama_macbeth,
)
from qrlab.stats.factors import (
    FactorResult,
    FactorSet,
    factor_exposures,
    factors_in_currency,
)
from qrlab.stats.multiple_testing import (
    Correction,
    CorrectionResult,
    RomanoWolfTest,
    StepdownResult,
    adjust_pvalues,
    romano_wolf,
    romano_wolf_means,
    romano_wolf_panel_means,
)
from qrlab.stats.panel import (
    LinearContrast,
    PanelResult,
    WaldTest,
    contrast,
    fixed_effects_ols,
    two_way_fixed_effects_ols,
    wald,
)
from qrlab.stats.pricing_tests import GRSResult, PricingErrorTests, grs_test, pricing_error_tests
from qrlab.stats.regression import CovType, OlsResult, newey_west_lags, ols
from qrlab.stats.rolling import RollingResult, rolling_ols

__all__ = [
    "ALTERNATIVES",
    "BootstrapResult",
    "CharacteristicPremiaResult",
    "Correction",
    "CorrectionResult",
    "CovType",
    "CrossSectionResult",
    "FactorResult",
    "FactorSet",
    "FamaMacBethResult",
    "GRSResult",
    "LinearContrast",
    "OlsResult",
    "PanelResult",
    "PricingErrorTests",
    "RollingResult",
    "RomanoWolfTest",
    "StepdownResult",
    "WaldTest",
    "adjust_pvalues",
    "characteristic_premia",
    "circular_block_bootstrap_indices",
    "contrast",
    "cross_sectional_premia",
    "factor_exposures",
    "factors_in_currency",
    "fama_macbeth",
    "fixed_effects_ols",
    "grs_test",
    "natural_block_covariance",
    "newey_west_lags",
    "ols",
    "pricing_error_tests",
    "rolling_ols",
    "romano_wolf",
    "romano_wolf_means",
    "romano_wolf_panel_means",
    "stationary_bootstrap",
    "stationary_bootstrap_indices",
    "studentized_bootstrap_pvalue",
    "two_way_fixed_effects_ols",
    "wald",
]
