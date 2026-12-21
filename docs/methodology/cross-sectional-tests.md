# Errors in variables in cross-sectional tests

A Fama-MacBeth test asks what expected return a unit of exposure to a factor earns across
assets. It does so in two passes: first each asset's betas, from its own time series, then one
cross-sectional regression of returns on those betas per period. The second pass treats the
betas as known, but they are estimated. That has two consequences, and they are different:

- **The usual standard errors are too small.** The Fama-MacBeth errors come from the spread of
  the per-period coefficients, which does not include the uncertainty of the betas. Shanken
  (1992) derived the correction.
- **The premium itself is biased towards zero.** Noise in the betas attenuates the slope, as in
  any regression on a noisy regressor. The bias is of order 1/T. No standard error fixes it.

## How it goes wrong

One non-traded factor with σ_f = 0.5 and a premium λ = 1, so c = λ²/σ_f² = 4. There are 25
assets with betas evenly spread from 0.2 to 1.8 and idiosyncratic σ = 1, over 240 periods.
With 1,000 simulated panels (the unit test's seeded run):

| | Value |
|---|---:|
| Spread of the estimated premium (standard deviation) | 0.0599 |
| Mean Fama-MacBeth standard error, as a share of that spread | 0.69 |
| Mean Shanken standard error, as a share of that spread | 1.08 |
| Mean bias of the premium at T = 240 | −0.058 |
| Mean bias of the premium at T = 2,400 (300 panels) | −0.007 |

The Fama-MacBeth errors understate the uncertainty by about 30 %, so their t-statistics are
about 45 % too large. Shanken's errors are about right. The premium is still 6 % short of its
true value at T = 240, and Shanken's correction does not change that.

## How qrlab prevents it

- **Both standard errors, side by side.** {py:func}`qrlab.stats.fama_macbeth` reports the
  Fama-MacBeth errors and Shanken's in one table, with `c`. Neither replaces the other:
  - **Fama-MacBeth**, with explicit Newey-West lags (`hac_lags`, no default). With 0 lags these
    are the classic errors; with lags they are robust to autocorrelation in the per-period
    coefficients.
  - **Shanken**, which corrects for the estimated betas but assumes errors that are iid over
    time. It takes no lags.
- **Factor means beside the premia.** For a traded factor, a premium far from the factor's
  mean return is a sign of misspecification.
- **The pricing errors and the cross-sectional R²** are reported with every test.
- **Exposures the caller knows.** {py:func}`qrlab.stats.cross_sectional_premia` runs the second
  pass on given exposures, with no errors in variables.
- **Refusals instead of silent answers:**
  - exactly collinear betas or factors;
  - a factor with zero variance;
  - no more assets than coefficients;
  - missing values (only balanced panels);
  - a coefficient that does not vary over time, whose standard error would be zero.

## What guards it

`tests/unit/stats/test_cross_section.py`:

- **The note's seven hand examples:**
  - `test_example_1_first_pass_betas`;
  - `test_example_2_gammas_and_premia`;
  - `test_example_3_pricing_errors`;
  - `test_example_4_cross_sectional_r_squared`;
  - `test_example_5_fama_macbeth_errors_without_lags`;
  - `test_example_6_newey_west_with_one_lag`;
  - `test_example_7_shanken`.
- **statsmodels and the library's own routes:**
  - `test_every_regression_equals_statsmodels`, for every first-pass and second-pass
    regression;
  - `test_errors_equal_statsmodels_on_the_gamma_series`, for 0, 1, 3 and 6 lags;
  - `test_without_intercept_equals_statsmodels`;
  - `test_first_pass_equals_factor_exposures`.
- **An exact identity:** `test_shanken_equals_its_fama_macbeth_form`. In sample, Shanken's
  variance equals (1 + c)(T − 1)/T times the Fama-MacBeth variance, less c Σ_f/T.
- **Simulations, seeded:**
  - `test_known_exposures_recover_the_premium`: with known exposures, the bias is within three
    Monte Carlo standard errors and the 95 % coverage lies in [93 %, 97 %]. The run gave
    +0.003 (SE 0.003) and 95.0 %.
  - `test_shanken_matches_the_simulated_spread`: Shanken's ratio lies in [0.90, 1.15], and the
    Fama-MacBeth ratio is below it.
  - `test_the_attenuation_bias_shrinks_with_the_sample`: the bias at T = 2,400 is under a third
    of the bias at T = 240.

`tests/unit/experiments/test_fama_macbeth_kind.py` checks the kind `fama_macbeth`, which runs
the test from a config on Ken French files. Its tables must equal the library's exactly, and the
synthetic example's premia must lie within three Shanken standard errors of the factor means.

## On real data (descriptive)

`configs/studies/fama_macbeth_ff3_25.toml` runs the three-factor model on the 25 size and
book-to-market portfolios (value-weighted), with an intercept and 6 Newey-West lags. The sample
is 1963-07 to 2026-09, 759 months, from Ken French's files of the 2026-11-12 vintage:

- `25_Portfolios_5x5`, SHA-256 `ec3a80f94edf…`;
- `F-F_Research_Data_Factors`, SHA-256 `b03d39e4bb25…`.

This is a description, not a test of a claim. In percent a month:

| Coefficient | Premium | SE (FM, 6 lags) | SE (Shanken) | Factor mean |
|---|---:|---:|---:|---:|
| const | 1.161 | 0.266 | 0.261 | |
| Mkt-RF | −0.555 | 0.296 | 0.306 | 0.600 |
| SMB | 0.114 | 0.117 | 0.113 | 0.143 |
| HML | 0.326 | 0.134 | 0.110 | 0.292 |

The cross-sectional R² is 0.66, the mean absolute pricing error is 0.071 % a month, and
c = 0.030.

How to read it:

- **The market premium comes out negative, against a factor mean of +0.60 %, and the
  intercept is large.** The portfolios' market betas only run from 0.89 to 1.14. With so
  little spread, the cross-section can hardly tell the market premium from the zero-beta
  rate, and the two estimates offset each other. Average returns have long been known to be
  flat in market beta (Fama and French 1992). This is a pattern of the data and of this
  design, not a finding about the market.
- **HML's premium is close to its mean.** That fits a traded factor that prices the
  book-to-market spread. SMB's premium is also close to its mean, and small.
- **Shanken's error on HML is below the Fama-MacBeth error.** c is small (0.03), so the
  errors-in-variables correction barely matters here. The difference comes from the 6 lags in
  the Fama-MacBeth errors, which Shanken's errors do not use.
- **The R² of 0.66 flatters** (Lewellen, Nagel and Shanken 2010). The 25 portfolios line up
  on two characteristics, and the factors were built from the same characteristics.

## Joint tests of the pricing errors (step 19.2)

One t-value per test asset is N tests on correlated errors, which cannot be combined by eye.
{py:mod}`qrlab.stats.pricing_tests` tests that every pricing error is zero at once, in two
ways, and the kind `fama_macbeth` writes both in its table `joint_tests`.

- **GRS** ({py:func}`qrlab.stats.grs_test`, Gibbons, Ross and Shanken 1989): the time-series
  intercepts of the test assets on **traded** factors, on F(N, T − N − K). The F is exact when
  the errors are normal and independent over time given the factors, and the test needs
  T > N + K. It is read as Sharpe ratios: it asks whether the test assets raise the largest
  Sharpe ratio the factors reach, and both ratios are reported.
- **The Fama-MacBeth χ²** ({py:func}`qrlab.stats.pricing_error_tests`, Cochrane 2005, §12.2):
  the mean cross-sectional errors on χ²(N − k), with Fama-MacBeth's covariance (the stated
  Newey-West lags) and with Shanken's (iid, for estimated betas). The covariance is singular,
  of rank N − k; the errors are projected on an orthonormal basis of the space orthogonal to
  the regressors, which is the Moore-Penrose form exactly. With full-sample betas and no lags
  the two statistics differ by a scalar, $\chi^2_{Sh}=\chi^2_{FM}\,T/((T-1)(1+c))$.

**What a rejection means.** The errors are not all zero, not that they are large: with 25
portfolios and fifty years, a small error rejects. The Sharpe ratios and the mean absolute
error give the economic size, reported apart. **GRS's F is exact only for normal errors;**
monthly returns have fat tails and changing volatility. Several models on the same portfolios
are several tests: their p-values are not corrected for multiple testing.

**What guards it:** `tests/unit/stats/test_pricing_tests.py` checks the note's two hand
examples in exact fractions; the alphas and their t-values against statsmodels; the
Sharpe-ratio reading; the χ² against a pseudo-inverse and the scalar identity; invariance to
units and to the assets' order; and GRS's size (2,000 seeded draws at T = 60) and Shanken's
χ² size (500 draws at T = 600) within three binomial standard errors of 5 %.

**On real data:** the CAPM, FF3 and FF5 on the 25 size and book-to-market portfolios,
1963-07 to 2013-12, are all rejected. GRS gives 4.43, 3.57 and 3.12, every p below 1e-6; the
Fama-MacBeth χ² gives 73.3, 54.4 and 54.7, every p below 1e-4. The factors' best monthly Sharpe
ratio rises from 0.11 to 0.34. With the portfolios added it is 0.45 to 0.51, an in-sample
maximum that the fit flatters. The numbers are from one vintage of the files (design note 19.2).

## Characteristics and unbalanced panels (step 19.3)

{py:func}`qrlab.stats.characteristic_premia` runs one cross-section a period on the assets
that have a return and every characteristic `lag` periods before, and the kind
`fama_macbeth_characteristics` applies it to Ken French portfolios with log size.

- **Assets enter and leave.** Each period stands on its own, on the assets present then. An
  asset's pricing error is its mean residual over its own periods, reported with their number.
- **The lag is stated, at least 1.** A characteristic dated t is known at the end of t, after
  the return of t, so a lag of 0 is refused. Ken French's firm size for a month may already be
  measured at the end of the month before, so a lag of 1 is the least delay, never less.
- **No Shanken correction.** It corrects for betas estimated from the same returns. A
  characteristic is observed, so the Fama-MacBeth errors (with the stated Newey-West lags) are
  the errors. That stops being true if estimates, such as rolling betas, are passed as
  characteristics.
- **Periods left out are listed.** A period with fewer than `min_assets` assets, or with
  characteristics that do not vary, is skipped and listed. With Newey-West lags a skipped period
  between kept ones is refused, because the lags need consecutive periods.

**What guards it:** `tests/unit/stats/test_characteristic_premia.py` checks the note's hand
example in exact fractions; every period against statsmodels; the balanced, fixed-exposure case
against `cross_sectional_premia`; that a characteristic dated after a return never enters; and
a seeded simulation of a known premium with random entry and exit (unbiased, 95 % coverage
within [93 %, 97 %] over 400 panels).

**On real data (descriptive):** log size on the 49 industries, value-weighted, lag 1, with an
intercept. The industries are not sorted on size, so the test has little spread to work with.

| Months | Mean industries | Size premium a month | t |
|---|---|---|---|
| 1926-08 to 2026-10 (1,203) | 46.6 | −0.041 % | −0.92 |
| 1963-07 to 2013-12 (606) | 48.8 | −0.019 % | −0.33 (−0.28 with 6 lags) |
| 1983-01 to 2026-10 (526) | 49 | +0.035 % | 0.58 |
| 1926-08 to 2026-10, equal-weighted | 46.6 | −0.001 % | −0.03 |

No estimate is distinguishable from zero. The sign is negative over the whole century and
positive since 1983, the pattern reported for the size effect in stocks, but here it is much
weaker. Three months of the full-sample run (1930-01, 1958-06 and 2020-03) were recomputed
with statsmodels from the stored file, and matched to 2e-14. The numbers are from one vintage of the files (design note 19.3).

## Limits

- **The bias is reported, not corrected.** Estimators that correct it (for example Shanken's
  1992 adjusted estimator) are not implemented. Test assets with a wide spread of betas keep it
  small, which is the usual reason for using portfolios rather than single stocks.
- **Shanken's errors assume iid errors.** With autocorrelated or heteroskedastic errors, only
  the Fama-MacBeth errors with lags are robust, and they still ignore the estimated betas.
  Jagannathan and Wang's (1998) GMM errors handle both and are in `docs/IDEAS.md`.
- **Weak factors.** A factor whose betas barely differ across assets can show a large
  t-statistic by accident (Kan and Zhang 1999). Only exact collinearity is refused.
- **Misspecification.** If the model is wrong, both sets of errors are wrong (Kan, Robotti and
  Shanken 2013). Misspecification-robust errors are in `docs/IDEAS.md`.
- **The cross-sectional R² flatters.** A few test assets that line up on one characteristic
  give a high R² to almost any factor that is correlated with it (Lewellen, Nagel and Shanken
  2010).
- **Not yet supported:**
  - full-sample betas only (Fama and MacBeth's rolling betas are in IDEAS);
  - balanced panels only;
  - exposures that do not change over time;
  - no joint test of the pricing errors.
