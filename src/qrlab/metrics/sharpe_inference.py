r"""Inference on Sharpe ratios: probabilistic and deflated Sharpe ratios, tests of differences.

All Sharpe ratios here are **per period** (as in the papers), from simple or excess returns
as the caller passes them. Skewness :math:`\gamma_3` and kurtosis :math:`\gamma_4` (not excess)
are the bias-corrected estimators of :mod:`qrlab.metrics.moments`.

- **PSR** (Bailey and Lopez de Prado 2012):
  :math:`\Phi\big((\widehat{SR}-SR^*)\sqrt{T-1}\,/\sqrt{1-\gamma_3\widehat{SR}+\tfrac{\gamma_4-1}{4}\widehat{SR}^2}\big)`.
- **DSR** (Bailey and Lopez de Prado 2014): PSR at
  :math:`SR^*_0=\sqrt V\,[(1-\gamma)\Phi^{-1}(1-1/N)+\gamma\Phi^{-1}(1-1/(Ne))]`, the expected
  maximum Sharpe ratio of :math:`N` independent trials with variance :math:`V`.
- **Jobson-Korkie with Memmel's (2003) correction** (i.i.d. normal returns):
  :math:`\theta=\frac1T[2-2\rho+\frac12(SR_1^2+SR_2^2-2SR_1SR_2\rho^2)]`.
- **Ledoit-Wolf (2008) HAC test:** delta method on the first and second moments of both series,
  with a Bartlett-kernel HAC covariance and explicit lags; Sharpe ratios use the ``ddof=0``
  variance there, as in the paper.
- **Ledoit-Wolf (2008) studentized bootstrap test** (their section 3.2, design note 13.1):
  the HAC test's statistic on the sample; on each circular block resample, the same delta
  method with the *natural* block covariance; the p-value counts the resampled
  :math:`|\hat\Delta^*-\hat\Delta|/s(\hat\Delta^*)` at least as large as
  :math:`|\hat\Delta-\Delta_0|/s(\hat\Delta)` (or the one-sided versions). It keeps its size
  better than the HAC test in short samples with fat tails or volatility clustering. The block
  length is explicit (their calibration, Algorithm 3.1, is not implemented).
  :func:`sharpe_difference_interval` adds the symmetric interval from the same draws, and
  :func:`detectable_difference` and :func:`periods_to_detect` say what a sample can show.
- **Romano-Wolf on Sharpe ratios against a benchmark** (design note 13.1, step 13.1b): each
  column's difference with the benchmark gets the studentized test's statistic and draws, all
  on the same resampled rows, and :mod:`qrlab.stats.multiple_testing`'s stepdown adjusts the
  p-values for the family-wise error rate.
- **Stationary-bootstrap percentile interval** of the difference (``ddof=1`` Sharpe ratios).

Not rejecting a difference is not evidence that the two Sharpe ratios are equal.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy

from qrlab.core.errors import ValidationError
from qrlab.core.series import NanPolicy, require_same_index, validate_frame, validate_series
from qrlab.metrics._inputs import returns_array
from qrlab.metrics.errors import UndefinedMetricError
from qrlab.metrics.moments import excess_kurtosis, skewness
from qrlab.stats._long_run import bartlett_covariance
from qrlab.stats.bootstrap import (
    BootstrapResult,
    check_alternative,
    check_block_length,
    circular_block_bootstrap_indices,
    natural_block_covariance,
    stationary_bootstrap,
    studentized_bootstrap_pvalue,
)
from qrlab.stats.multiple_testing import (
    RomanoWolfTest,
    check_alpha,
    check_hac_lags,
    check_null,
    romano_wolf_table,
)

__all__ = [
    "EULER_GAMMA",
    "ProbabilisticSharpe",
    "SharpeDifference",
    "SharpeDifferenceTest",
    "deflated_sharpe_ratio",
    "detectable_difference",
    "expected_max_sharpe",
    "jkm_statistic",
    "periods_to_detect",
    "probabilistic_sharpe",
    "probabilistic_sharpe_ratio",
    "romano_wolf_sharpe",
    "sharpe_difference_bootstrap",
    "sharpe_difference_hac",
    "sharpe_difference_interval",
    "sharpe_difference_jkm",
    "sharpe_difference_studentized_bootstrap",
]

EULER_GAMMA = 0.5772156649015329
_CHUNK_CELLS = 2_000_000
"""Resampled rows times observations per chunk of :func:`romano_wolf_sharpe`'s draws."""


@dataclass(frozen=True)
class ProbabilisticSharpe:
    """Probability that the true per-period Sharpe ratio exceeds ``benchmark``."""

    sharpe: float
    benchmark: float
    z: float
    probability: float
    skewness: float
    kurtosis: float
    n: int


@dataclass(frozen=True)
class SharpeDifference:
    """Test of :math:`SR_1 - SR_2 = 0` (two-sided)."""

    sharpe_1: float
    sharpe_2: float
    difference: float
    standard_error: float
    z: float
    pvalue: float
    method: str
    n: int


@dataclass(frozen=True)
class SharpeDifferenceTest:
    r"""Studentized bootstrap test of :math:`SR_1 - SR_2 = \Delta_0` (Ledoit and Wolf 2008).

    The Sharpe ratios are per period with ``ddof = 0``; ``standard_error`` is the HAC test's;
    ``statistic`` is ``(difference - null) / standard_error``.
    """

    sharpe_1: float
    sharpe_2: float
    difference: float
    null: float
    standard_error: float
    statistic: float
    pvalue: float
    alternative: str
    block_length: int
    hac_lags: int
    n_resamples: int
    n: int
    method: str = "ledoit_wolf_studentized_bootstrap"
    interval: tuple[float, float] | None = None
    """From :func:`sharpe_difference_interval`: the differences the test would not refuse."""


def probabilistic_sharpe(
    sharpe: float, *, n: int, skew: float, kurtosis: float, benchmark: float
) -> ProbabilisticSharpe:
    """Return the PSR from a per-period Sharpe ratio and its sample moments."""
    if type(n) is not int or n < 3:
        raise UndefinedMetricError("PSR needs at least 3 observations")
    denominator = 1.0 - skew * sharpe + (kurtosis - 1.0) / 4.0 * sharpe**2
    if not denominator > 0:
        raise UndefinedMetricError(
            f"PSR is undefined for these moments (skewness {skew:.3f}, kurtosis {kurtosis:.3f})"
        )
    z = (sharpe - benchmark) * math.sqrt(n - 1) / math.sqrt(denominator)
    return ProbabilisticSharpe(
        sharpe, benchmark, z, float(scipy.stats.norm.cdf(z)), skew, kurtosis, n
    )


def probabilistic_sharpe_ratio(returns: pd.Series, *, benchmark: float) -> ProbabilisticSharpe:
    """Return the PSR of ``returns`` against a per-period benchmark Sharpe ratio."""
    sharpe, n = _sharpe(returns)
    return probabilistic_sharpe(
        sharpe,
        n=n,
        skew=skewness(returns),
        kurtosis=excess_kurtosis(returns) + 3.0,
        benchmark=benchmark,
    )


def expected_max_sharpe(*, n_trials: int, variance: float) -> float:
    """Return the expected maximum per-period Sharpe ratio of ``n_trials`` independent trials."""
    if type(n_trials) is not int or n_trials < 2:
        raise ValidationError("n_trials must be an int >= 2")
    if not (math.isfinite(variance) and variance >= 0):
        raise ValidationError("variance must be finite and >= 0")
    q1 = float(scipy.stats.norm.ppf(1.0 - 1.0 / n_trials))
    q2 = float(scipy.stats.norm.ppf(1.0 - 1.0 / (n_trials * math.e)))
    return math.sqrt(variance) * ((1.0 - EULER_GAMMA) * q1 + EULER_GAMMA * q2)


def deflated_sharpe_ratio(
    returns: pd.Series,
    *,
    n_trials: int,
    trial_sharpes: pd.Series | None,
    variance: float | None,
) -> ProbabilisticSharpe:
    """Return the DSR: PSR at the expected maximum Sharpe ratio of the trials.

    Give exactly one of ``trial_sharpes`` (per-period Sharpe ratios of every trial; the
    variance is estimated with ``ddof=1``) or ``variance``.
    """
    if (trial_sharpes is None) == (variance is None):
        raise ValidationError("give exactly one of trial_sharpes or variance")
    if trial_sharpes is not None:
        values = trial_sharpes.to_numpy(dtype=np.float64)
        if len(values) < 2 or not np.all(np.isfinite(values)):
            raise ValidationError("trial_sharpes needs at least two finite values")
        v = float(np.var(values, ddof=1))
    else:
        v = float(variance)  # type: ignore[arg-type]
    threshold = expected_max_sharpe(n_trials=n_trials, variance=v)
    return probabilistic_sharpe_ratio(returns, benchmark=threshold)


def jkm_statistic(sharpe_1: float, sharpe_2: float, *, rho: float, n: int) -> tuple[float, float]:
    """Return Memmel's variance of the difference and its z statistic."""
    theta = (
        2.0 - 2.0 * rho + 0.5 * (sharpe_1**2 + sharpe_2**2 - 2.0 * sharpe_1 * sharpe_2 * rho**2)
    ) / n
    if not theta > 0:
        raise UndefinedMetricError("the difference of the Sharpe ratios has zero variance")
    return theta, (sharpe_1 - sharpe_2) / math.sqrt(theta)


def sharpe_difference_jkm(first: pd.Series, second: pd.Series) -> SharpeDifference:
    """Jobson-Korkie test with Memmel's correction (assumes i.i.d. normal returns)."""
    a, b = _pair(first, second)
    s1, s2 = _sr(a, 1), _sr(b, 1)
    rho = float(np.corrcoef(a, b)[0, 1])
    theta, z = jkm_statistic(s1, s2, rho=rho, n=len(a))
    return SharpeDifference(
        s1, s2, s1 - s2, math.sqrt(theta), z, _two_sided(z), "jobson_korkie_memmel", len(a)
    )


def sharpe_difference_hac(
    first: pd.Series, second: pd.Series, *, hac_lags: int
) -> SharpeDifference:
    """Ledoit-Wolf (2008) test with a Bartlett-kernel HAC covariance (explicit lags)."""
    if type(hac_lags) is not int or hac_lags < 0:
        raise ValidationError("hac_lags must be an int >= 0")
    a, b = _pair(first, second)
    n = len(a)
    if hac_lags >= n:
        raise ValidationError("hac_lags must be smaller than the number of observations")
    s1, s2, se = _hac_parts(a, b, hac_lags)
    z = (s1 - s2) / se
    return SharpeDifference(
        s1, s2, s1 - s2, se, z, _two_sided(z), f"ledoit_wolf_hac({hac_lags})", n
    )


def sharpe_difference_studentized_bootstrap(
    first: pd.Series,
    second: pd.Series,
    *,
    alternative: str,
    null: float,
    block_length: int,
    hac_lags: int,
    n_resamples: int,
    rng: np.random.Generator,
) -> SharpeDifferenceTest:
    r"""Ledoit-Wolf (2008) studentized circular block bootstrap test of a Sharpe difference.

    Parameters
    ----------
    first, second
        Returns on the same sorted, unique index, without NaN (at least 3).
    alternative
        ``"two-sided"``, ``"greater"`` (first above second plus ``null``) or ``"less"``.
    null
        The difference under the null hypothesis, :math:`\Delta_0` (usually 0).
    block_length
        Fixed block length of the circular bootstrap, an int from 1 to half the sample.
    hac_lags
        Bartlett lags of the sample's HAC standard error (as :func:`sharpe_difference_hac`).
    n_resamples
        Number of resamples (>= 100).
    rng
        Seeded generator, e.g. ``np.random.default_rng(seed)``.

    Notes
    -----
    Not rejecting is not evidence that the two Sharpe ratios are equal.
    """
    return _studentized_test(
        first, second, alternative=alternative, null=null, block_length=block_length,
        hac_lags=hac_lags, n_resamples=n_resamples, rng=rng, confidence=None,
    )  # fmt: skip


def sharpe_difference_interval(
    first: pd.Series,
    second: pd.Series,
    *,
    confidence: float,
    block_length: int,
    hac_lags: int,
    n_resamples: int,
    rng: np.random.Generator,
) -> SharpeDifferenceTest:
    r"""Return the two-sided test of no difference together with the difference's interval.

    The interval is symmetric, :math:`\hat\Delta \pm q\,s(\hat\Delta)`, with :math:`q` the
    quantile of the absolute draws of :func:`sharpe_difference_studentized_bootstrap` that leaves
    zero inside exactly when the p-value is above ``1 - confidence``. The other parameters are
    that function's.
    """
    if type(confidence) is not float or not 0.0 < confidence < 1.0:
        raise ValidationError(f"confidence must be a float in (0, 1), got {confidence!r}")
    if type(n_resamples) is int and _interval_rank(confidence, n_resamples) > n_resamples:
        raise ValidationError(
            f"n_resamples = {n_resamples} are too few for a {confidence:.4g} interval"
        )
    return _studentized_test(
        first, second, alternative="two-sided", null=0.0, block_length=block_length,
        hac_lags=hac_lags, n_resamples=n_resamples, rng=rng, confidence=confidence,
    )  # fmt: skip


def _studentized_test(
    first: pd.Series,
    second: pd.Series,
    *,
    alternative: str,
    null: float,
    block_length: int,
    hac_lags: int,
    n_resamples: int,
    rng: np.random.Generator,
    confidence: float | None,
) -> SharpeDifferenceTest:
    check_alternative(alternative)
    if type(null) not in (int, float) or not math.isfinite(null):
        raise ValidationError(f"null must be a finite number, got {null!r}")
    if type(hac_lags) is not int or hac_lags < 0:
        raise ValidationError("hac_lags must be an int >= 0")
    a, b = _pair(first, second)
    n = len(a)
    if hac_lags >= n:
        raise ValidationError("hac_lags must be smaller than the number of observations")
    check_block_length(block_length, n)
    s1, s2, se = _hac_parts(a, b, hac_lags)
    difference = s1 - s2
    statistic = (difference - float(null)) / se
    indices = circular_block_bootstrap_indices(
        n, block_length=block_length, n_resamples=n_resamples, rng=rng
    )
    pairs = np.column_stack([a, b])[indices]  # (resamples, n, 2)
    resampled, resampled_se = _resampled_parts(pairs, block_length)
    draws = (resampled - difference) / resampled_se
    interval = None
    if confidence is not None:
        rank = _interval_rank(confidence, n_resamples)
        half = float(np.sort(np.abs(draws))[rank - 1]) * se
        interval = (difference - half, difference + half)
    return SharpeDifferenceTest(
        sharpe_1=s1,
        sharpe_2=s2,
        difference=difference,
        null=float(null),
        standard_error=se,
        statistic=statistic,
        pvalue=studentized_bootstrap_pvalue(statistic, draws, alternative=alternative),
        alternative=alternative,
        block_length=block_length,
        hac_lags=hac_lags,
        n_resamples=n_resamples,
        n=n,
        interval=interval,
    )


def _interval_rank(confidence: float, n_resamples: int) -> int:
    """Return which absolute draw, from the smallest, bounds the interval."""
    return math.ceil((n_resamples + 1) * confidence - 1e-9)


def detectable_difference(standard_error: float, *, alpha: float, power: float) -> float:
    r"""Return the smallest true difference a two-sided test finds with probability ``power``.

    With a normal statistic it is :math:`(z_{1-\alpha/2} + z_{power})\,s`. It is a property of
    the sample's length and noise, not of the difference observed. ``power`` is above ``alpha``.
    """
    if not math.isfinite(standard_error) or standard_error <= 0.0:
        raise ValidationError("the standard error must be a finite number above zero")
    if not 0.0 < alpha < 1.0 or not alpha < power < 1.0:
        raise ValidationError("alpha must be in (0, 1) and power in (alpha, 1)")
    normal = scipy.stats.norm
    return float(normal.ppf(1.0 - alpha / 2.0) + normal.ppf(power)) * standard_error


def periods_to_detect(
    difference: float, standard_error: float, *, n: int, alpha: float, power: float
) -> float:
    r"""Return how many periods a test needs to find a true difference as large as this one.

    The standard error falls with the root of the sample, so :math:`n\,(d_{min}/d)^2` with
    :math:`d_{min}` from :func:`detectable_difference`; infinite for no difference. It assumes
    that the periods to come are like the sample's.
    """
    if type(n) is not int or n < 1 or not math.isfinite(difference):
        raise ValidationError("n must be a positive int and the difference a finite number")
    smallest = detectable_difference(standard_error, alpha=alpha, power=power)
    return math.inf if difference == 0.0 else n * (smallest / difference) ** 2


def romano_wolf_sharpe(
    returns: pd.DataFrame,
    benchmark: pd.Series,
    *,
    null: float,
    alternative: str,
    block_length: int,
    hac_lags: int,
    n_resamples: int,
    rng: np.random.Generator,
    alpha: float,
) -> RomanoWolfTest:
    r"""Romano-Wolf tests of each column's Sharpe ratio less the benchmark's.

    Parameters
    ----------
    returns
        Strategies' returns as columns, on one sorted, unique index without NaN.
    benchmark
        The benchmark's returns on the same index (at least 3 observations).
    null
        The difference under the null hypothesis, :math:`\Delta_0`, the same for every column.
    alternative
        ``"two-sided"``, ``"greater"`` (a column above the benchmark plus ``null``) or
        ``"less"``.
    block_length
        Fixed block length of the circular bootstrap, an int from 1 to half the sample.
    hac_lags
        Bartlett lags of the sample's HAC standard errors (as :func:`sharpe_difference_hac`).
    n_resamples
        Number of resamples (>= 100), shared by every column.
    rng
        Seeded generator, e.g. ``np.random.default_rng(seed)``.
    alpha
        Family-wise error rate, a float in (0, 1).

    Returns
    -------
    RomanoWolfTest
        The ``estimate`` column holds the per-period Sharpe difference (``ddof = 0``) and
        ``standard_error`` its HAC standard error, as :func:`sharpe_difference_hac`.

    Notes
    -----
    With one column this is :func:`sharpe_difference_studentized_bootstrap` with the same
    generator. Not rejecting is not evidence that the Sharpe ratios are equal.
    """
    check_alternative(alternative)
    check_null(null)
    check_alpha(alpha)
    frame = validate_frame(returns, nan_policy=NanPolicy.RAISE, name="returns")
    base = validate_series(benchmark, nan_policy=NanPolicy.RAISE, name="benchmark")
    if frame.shape[1] == 0:
        raise ValidationError("returns must have at least one column")
    require_same_index(frame, base)
    n = len(frame)
    if n < 3:
        raise UndefinedMetricError("a Sharpe-ratio test needs at least 3 observations")
    check_hac_lags(hac_lags, n)
    check_block_length(block_length, n)
    b = base.to_numpy()
    labels = [str(label) for label in frame.columns]
    columns = [frame.iloc[:, j].to_numpy() for j in range(frame.shape[1])]
    # Every column's sample is checked before any resample, so a refusal names the column at
    # fault whatever the draws.
    estimates, errors = np.empty(len(columns)), np.empty(len(columns))
    for j, (label, a) in enumerate(zip(labels, columns, strict=True)):
        if np.array_equal(a, b):
            raise UndefinedMetricError(f"column {label!r} is identical to the benchmark")
        with _naming(label):
            s1, s2, se = _hac_parts(a, b, hac_lags)
        estimates[j], errors[j] = s1 - s2, se
    indices = circular_block_bootstrap_indices(
        n, block_length=block_length, n_resamples=n_resamples, rng=rng
    )
    chunk = max(1, _CHUNK_CELLS // n)
    draws = np.empty((n_resamples, len(columns)))
    for j, (label, a) in enumerate(zip(labels, columns, strict=True)):
        pairs = np.column_stack([a, b])
        for start in range(0, n_resamples, chunk):
            rows = indices[start : start + chunk]
            with _naming(label):
                resampled, resampled_se = _resampled_parts(pairs[rows], block_length)
            draws[start : start + chunk, j] = (resampled - estimates[j]) / resampled_se
    return romano_wolf_table(
        frame.columns,
        estimates=estimates,
        errors=errors,
        statistics=(estimates - float(null)) / errors,
        draws=draws,
        alternative=alternative,
        null=float(null),
        block_length=block_length,
        hac_lags=hac_lags,
        n=n,
        alpha=alpha,
        method="romano_wolf_sharpe",
    )


def sharpe_difference_bootstrap(
    first: pd.Series,
    second: pd.Series,
    *,
    mean_block_length: float,
    n_resamples: int,
    confidence: float,
    rng: np.random.Generator,
) -> BootstrapResult:
    """Stationary-bootstrap percentile interval of the difference of per-period Sharpe ratios."""
    _pair(first, second)
    frame = pd.concat([first.rename("first"), second.rename("second")], axis=1)

    def difference(values: np.ndarray) -> float:
        return _sr(values[:, 0], 1) - _sr(values[:, 1], 1)

    return stationary_bootstrap(
        frame,
        difference,
        mean_block_length=mean_block_length,
        n_resamples=n_resamples,
        confidence=confidence,
        rng=rng,
    )


@contextmanager
def _naming(label: str) -> Iterator[None]:
    """Prefix an :class:`UndefinedMetricError` raised inside with the column's label."""
    try:
        yield
    except UndefinedMetricError as error:
        raise UndefinedMetricError(f"column {label!r}: {error}") from error


def _moments(pairs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the means, mean squares, Sharpe ratios and gradients of ``(..., n, 2)`` pairs.

    Returns ``mu (..., 2)``, ``gamma (..., 2)``, ``sharpe (..., 2)`` and ``gradient (..., 4)``;
    a zero variance is refused by the caller.
    """
    mu = pairs.mean(axis=-2)
    gamma = (pairs**2).mean(axis=-2)
    variance = gamma - mu**2
    root = np.sqrt(np.where(variance > 0, variance, np.nan))
    sharpe = mu / root
    cube = np.where(variance > 0, variance, np.nan) ** 1.5
    gradient = np.stack(
        [
            gamma[..., 0] / cube[..., 0],
            -gamma[..., 1] / cube[..., 1],
            -0.5 * mu[..., 0] / cube[..., 0],
            0.5 * mu[..., 1] / cube[..., 1],
        ],
        axis=-1,
    )
    return mu, gamma, sharpe, gradient


def _centred(pairs: np.ndarray, mu: np.ndarray, gamma: np.ndarray) -> np.ndarray:
    """Return the rows (r1 - mu1, r2 - mu2, r1^2 - gamma1, r2^2 - gamma2), ``(..., n, 4)``."""
    return np.concatenate([pairs - mu[..., None, :], pairs**2 - gamma[..., None, :]], axis=-1)


def _hac_parts(a: np.ndarray, b: np.ndarray, hac_lags: int) -> tuple[float, float, float]:
    """Return the two Sharpe ratios (``ddof = 0``) and the HAC standard error of the difference."""
    pairs = np.column_stack([a, b])
    mu, gamma, sharpe, gradient = _moments(pairs)
    if not np.isfinite(sharpe).all():
        raise UndefinedMetricError("a series has zero variance")
    psi = bartlett_covariance(_centred(pairs, mu, gamma), lags=hac_lags)
    variance = float(gradient @ psi @ gradient) / len(a)
    if not variance > 1e-300:
        raise UndefinedMetricError("the difference of the Sharpe ratios has zero variance")
    return float(sharpe[0]), float(sharpe[1]), math.sqrt(variance)


def _resampled_parts(pairs: np.ndarray, block_length: int) -> tuple[np.ndarray, np.ndarray]:
    """Return each resample's Sharpe difference and its natural-covariance standard error."""
    mu, gamma, sharpe, gradient = _moments(pairs)
    if not np.isfinite(sharpe).all():
        raise UndefinedMetricError("a resample has zero variance; use a longer sample")
    psi = natural_block_covariance(_centred(pairs, mu, gamma), block_length=block_length)
    variance = np.einsum("ri,rij,rj->r", gradient, psi, gradient) / pairs.shape[-2]
    if not (variance > 1e-300).all():
        raise UndefinedMetricError(
            "a resample's Sharpe difference has zero variance; use a longer sample"
        )
    return sharpe[:, 0] - sharpe[:, 1], np.sqrt(variance)


def _sharpe(returns: pd.Series) -> tuple[float, int]:
    values = returns_array(returns, name="returns", min_n=3)
    return _sr(values, 1), len(values)


def _sr(values: np.ndarray, ddof: int) -> float:
    std = float(np.std(values, ddof=ddof))
    if not std > 0:
        raise UndefinedMetricError("a series has zero variance")
    return float(np.mean(values)) / std


def _pair(first: pd.Series, second: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    a = validate_series(first, nan_policy=NanPolicy.RAISE, name="first")
    b = validate_series(second, nan_policy=NanPolicy.RAISE, name="second")
    require_same_index(a, b)
    if len(a) < 3:
        raise UndefinedMetricError("a Sharpe-ratio test needs at least 3 observations")
    return a.to_numpy(), b.to_numpy()


def _two_sided(z: float) -> float:
    return float(2.0 * scipy.stats.norm.sf(abs(z)))
