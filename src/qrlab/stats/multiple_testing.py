r"""Corrections for testing many hypotheses at once.

With sorted p-values :math:`p_{(1)}\le\dots\le p_{(m)}`:

- **Holm (1979)**, family-wise error rate under any dependence:
  :math:`\tilde p_{(i)}=\max_{j\le i}\min\{1,(m-j+1)p_{(j)}\}`;
- **Benjamini-Hochberg (1995)**, false discovery rate under independence or positive
  dependence: :math:`\tilde p_{(i)}=\min_{j\ge i}\min\{1,m\,p_{(j)}/j\}`;
- **Benjamini-Yekutieli (2001)**, false discovery rate under any dependence: BH with
  :math:`m` replaced by :math:`m\,c(m)`, :math:`c(m)=\sum_{k=1}^m 1/k`.

A hypothesis is rejected when its adjusted p-value is at most :math:`\alpha`. Not rejecting is
not evidence that there is no effect.

**Romano and Wolf's stepdown** (Romano and Wolf 2005; adjusted p-values as in Romano and Wolf
2016; design note 13.1, step 13.1b) controls the family-wise error rate using the dependence
between the tests. It needs S sample statistics :math:`t_s` and B bootstrap draws of their null
versions :math:`t^*_{b,s}`, computed on the *same* resampled rows for every hypothesis. With the
statistics turned so that large means evidence (absolute values for a two-sided test, negated
for ``"less"``) and sorted :math:`t_{(1)}\ge\dots\ge t_{(S)}`,

.. math::

   \tilde p_{(j)} = \max_{i\le j}\frac{1+\#\{b:\max_{k\ge i}t^*_{b,(k)}\ge t_{(i)}\}}{B+1}.

With one hypothesis this is the single studentized bootstrap test. Holm assumes the worst
dependence; Romano-Wolf gains power when the tests are correlated. With independent tests its
first step is close to Sidak's :math:`1-(1-p)^S`, little different from Holm.

- :func:`romano_wolf` is the generic step, on any statistics and draws.
- :func:`romano_wolf_means` tests each column's mean against ``null``: Bartlett HAC standard
  errors (explicit lags, no small-sample scaling) on the sample, the natural block variance on
  each circular block resample, draws centred at the estimate.
- Sharpe ratios against a benchmark are :func:`qrlab.metrics.romano_wolf_sharpe`.

For :func:`romano_wolf_means` every column must share one sample, and the block length is
the caller's choice.

- :func:`romano_wolf_panel_means` (design note 13.4) tests means on an **unbalanced** panel,
  each column on its own non-missing rows. One circular block bootstrap of the whole index
  draws calendar rows jointly; each column keeps the drawn rows where it has a value, in drawn
  order, and is studentized by the Bartlett HAC standard error of those rows (blocks cut at a
  window's edge rule out the natural block variance). A draw that keeps fewer than
  ``min_rows`` rows, or has zero variance, cannot be studentized: it counts against rejection
  and is reported in :attr:`RomanoWolfTest.thin_draws`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from enum import Enum

import numpy as np
import pandas as pd

from qrlab.core.errors import ValidationError
from qrlab.core.series import NanPolicy, validate_frame
from qrlab.stats._long_run import bartlett_covariance
from qrlab.stats.bootstrap import (
    check_alternative,
    check_block_length,
    circular_block_bootstrap_indices,
    natural_block_covariance,
)

__all__ = [
    "Correction",
    "CorrectionResult",
    "RomanoWolfTest",
    "StepdownResult",
    "adjust_pvalues",
    "romano_wolf",
    "romano_wolf_means",
    "romano_wolf_panel_means",
]

TABLE_COLUMNS = ("estimate", "standard_error", "statistic", "pvalue", "adjusted", "rejected")
"""The columns of :attr:`RomanoWolfTest.table`."""


class Correction(Enum):
    """Multiple-testing correction."""

    HOLM = "holm"
    BENJAMINI_HOCHBERG = "benjamini_hochberg"
    BENJAMINI_YEKUTIELI = "benjamini_yekutieli"


@dataclass(frozen=True)
class CorrectionResult:
    """Adjusted p-values and rejections, in the input order."""

    pvalues: pd.Series
    adjusted: pd.Series
    rejected: pd.Series
    method: Correction
    alpha: float

    @property
    def m(self) -> int:
        """Return the number of hypotheses."""
        return len(self.pvalues)


@dataclass(frozen=True)
class StepdownResult:
    """Romano-Wolf adjusted p-values and rejections, in the input order.

    Attributes
    ----------
    statistics
        The sample statistics as given (not turned).
    pvalues
        Each hypothesis's single bootstrap p-value.
    adjusted
        Romano-Wolf adjusted p-values.
    rejected
        ``adjusted <= alpha``.
    alternative, alpha, n_resamples
        Settings used; ``n_resamples`` is the number of draws B.
    """

    statistics: pd.Series
    pvalues: pd.Series
    adjusted: pd.Series
    rejected: pd.Series
    alternative: str
    alpha: float
    n_resamples: int
    method: str = "romano_wolf"


@dataclass(frozen=True)
class RomanoWolfTest:
    """Romano-Wolf tests on the columns of a frame.

    Attributes
    ----------
    table
        One row per column, with the columns of :data:`TABLE_COLUMNS`: the estimate, its
        standard error, the studentized statistic, the single bootstrap p-value, the
        Romano-Wolf adjusted p-value and the rejection at ``alpha``.
    alternative, null, block_length, hac_lags, n_resamples, n, alpha
        Settings used; ``n`` is the number of observations (rows of the index, for a panel).
    method
        ``"romano_wolf_means"``, ``"romano_wolf_sharpe"`` or ``"romano_wolf_panel_means"``.
    thin_draws
        For a panel only: per column, the draws that could not be studentized and counted
        against rejection.
    """

    table: pd.DataFrame
    alternative: str
    null: float
    block_length: int
    hac_lags: int
    n_resamples: int
    n: int
    alpha: float
    method: str
    thin_draws: pd.Series | None = None


def adjust_pvalues(pvalues: pd.Series, *, method: Correction, alpha: float) -> CorrectionResult:
    """Adjust ``pvalues`` (labelled by hypothesis) for multiple testing."""
    if not isinstance(method, Correction):
        raise ValidationError(f"method must be a Correction, got {method!r}")
    check_alpha(alpha)
    given: object = pvalues
    if not isinstance(given, pd.Series) or given.empty:
        raise ValidationError("pvalues must be a non-empty pandas Series")
    if pvalues.index.has_duplicates:
        raise ValidationError("hypothesis labels must be unique")
    p = pvalues.to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(p)) or (p < 0).any() or (p > 1).any():
        raise ValidationError("p-values must be finite and in [0, 1]")
    m = len(p)
    order = np.argsort(p, kind="stable")
    ranked = p[order]
    ranks = np.arange(1, m + 1)
    if method is Correction.HOLM:
        adjusted_sorted = np.maximum.accumulate(np.minimum(1.0, (m - ranks + 1) * ranked))
    else:
        factor = m * (_harmonic(m) if method is Correction.BENJAMINI_YEKUTIELI else 1.0)
        raw = np.minimum(1.0, factor * ranked / ranks)
        adjusted_sorted = np.minimum.accumulate(raw[::-1])[::-1]
    adjusted = np.empty(m)
    adjusted[order] = adjusted_sorted
    adjusted_series = pd.Series(adjusted, index=pvalues.index, name="adjusted")
    return CorrectionResult(
        pvalues=pvalues.astype("float64"),
        adjusted=adjusted_series,
        rejected=(adjusted_series <= alpha).rename("rejected"),
        method=method,
        alpha=float(alpha),
    )


def romano_wolf(
    statistics: pd.Series, null_draws: pd.DataFrame, *, alternative: str, alpha: float
) -> StepdownResult:
    r"""Romano-Wolf stepdown adjusted p-values of S studentized statistics.

    Parameters
    ----------
    statistics
        The S sample statistics, e.g. :math:`(\hat\theta_s-\theta_0)/s(\hat\theta_s)`, with
        unique labels.
    null_draws
        B rows of their null versions, e.g. :math:`(\hat\theta^*_{b,s}-\hat\theta_s)/s(\hat
        \theta^*_{b,s})`, all computed on the same resampled rows, with the same labels in the
        same order (any other order is refused, not realigned).
    alternative
        ``"two-sided"`` (absolute values), ``"greater"`` or ``"less"`` (both negated).
    alpha
        Family-wise error rate, a float in (0, 1).

    Notes
    -----
    Tied statistics get the same adjusted p-value. Not rejecting is not evidence that there
    is no effect.
    """
    check_alternative(alternative)
    check_alpha(alpha)
    given: object = statistics
    if not isinstance(given, pd.Series) or given.empty:
        raise ValidationError("statistics must be a non-empty pandas Series")
    draws_given: object = null_draws
    if not isinstance(draws_given, pd.DataFrame):
        raise ValidationError("null_draws must be a pandas DataFrame")
    if statistics.index.has_duplicates:
        raise ValidationError("the statistics' labels must be unique")
    if list(null_draws.columns) != list(statistics.index):
        raise ValidationError(
            "null_draws must have the statistics' labels as columns, the same labels in the "
            "same order"
        )
    if len(null_draws) == 0:
        raise ValidationError("null_draws must have at least one row")
    values = statistics.to_numpy(dtype=np.float64)
    draws = null_draws.to_numpy(dtype=np.float64)
    if not np.isfinite(values).all() or not np.isfinite(draws).all():
        raise ValidationError("the statistics and the draws must be finite")
    single, adjusted = _stepdown(values, draws, alternative)
    adjusted_series = pd.Series(adjusted, index=statistics.index, name="adjusted")
    return StepdownResult(
        statistics=statistics.astype("float64"),
        pvalues=pd.Series(single, index=statistics.index, name="pvalue"),
        adjusted=adjusted_series,
        rejected=(adjusted_series <= alpha).rename("rejected"),
        alternative=alternative,
        alpha=float(alpha),
        n_resamples=len(draws),
    )


def romano_wolf_means(
    returns: pd.DataFrame,
    *,
    null: float,
    alternative: str,
    block_length: int,
    hac_lags: int,
    n_resamples: int,
    rng: np.random.Generator,
    alpha: float,
) -> RomanoWolfTest:
    """Romano-Wolf tests of each column's mean against ``null``.

    Parameters
    ----------
    returns
        Columns on one sorted, unique index, without NaN (at least 3 rows and one column).
    null
        The mean under the null hypothesis, the same for every column (usually 0).
    alternative
        ``"two-sided"``, ``"greater"`` (the mean above ``null``) or ``"less"``.
    block_length
        Fixed block length of the circular bootstrap, an int from 1 to half the sample.
    hac_lags
        Bartlett lags of the sample's HAC standard errors, an int in [0, n).
    n_resamples
        Number of resamples (>= 100), shared by every column.
    rng
        Seeded generator, e.g. ``np.random.default_rng(seed)``.
    alpha
        Family-wise error rate, a float in (0, 1).

    Notes
    -----
    Not rejecting is not evidence that a mean equals ``null``.
    """
    check_alternative(alternative)
    check_null(null)
    check_alpha(alpha)
    frame = validate_frame(returns, nan_policy=NanPolicy.RAISE, name="returns")
    if frame.shape[1] == 0:
        raise ValidationError("returns must have at least one column")
    n = len(frame)
    if n < 3:
        raise ValidationError(f"a test of means needs at least 3 observations, got {n}")
    check_hac_lags(hac_lags, n)
    check_block_length(block_length, n)
    indices = circular_block_bootstrap_indices(
        n, block_length=block_length, n_resamples=n_resamples, rng=rng
    )
    values = frame.to_numpy()
    labels = [str(label) for label in frame.columns]
    # Every column's sample is checked before any resample, so a refusal names the column at
    # fault whatever the draws.
    parts = [
        _mean_estimate(values[:, j], hac_lags=hac_lags, name=label)
        for j, label in enumerate(labels)
    ]
    means = np.array([mean for mean, _ in parts])
    errors = np.array([error for _, error in parts])
    draws = np.column_stack(
        [
            _mean_draws(values[:, j], means[j], indices, block_length=block_length, name=label)
            for j, label in enumerate(labels)
        ]
    )
    statistics = (means - float(null)) / errors
    return romano_wolf_table(
        frame.columns,
        estimates=means,
        errors=errors,
        statistics=statistics,
        draws=draws,
        alternative=alternative,
        null=float(null),
        block_length=block_length,
        hac_lags=hac_lags,
        n=n,
        alpha=alpha,
        method="romano_wolf_means",
    )


def romano_wolf_panel_means(
    returns: pd.DataFrame,
    *,
    null: float,
    alternative: str,
    block_length: int,
    hac_lags: int,
    n_resamples: int,
    rng: np.random.Generator,
    alpha: float,
    min_rows: int = 3,
) -> RomanoWolfTest:
    """Romano-Wolf tests of each column's mean on an unbalanced panel.

    Parameters
    ----------
    returns
        Columns on one sorted, unique :class:`~pandas.DatetimeIndex`; NaN anywhere, each column
        is tested on its non-missing rows (at least ``min_rows`` and more than ``hac_lags``).
    null, alternative, alpha
        As :func:`romano_wolf_means`.
    block_length
        Block length of the joint circular bootstrap of the whole index, from 1 to half of it.
    hac_lags
        Bartlett lags, for the sample and for every draw.
    n_resamples
        Number of resamples (>= 100), shared by every column.
    rng
        Seeded generator, e.g. ``np.random.default_rng(seed)``.
    min_rows
        Fewest rows a draw must keep to be studentized, an int >= 3.

    Notes
    -----
    On a frame without NaN the sample statistics equal :func:`romano_wolf_means`'s; the draws
    differ only in their studentization (HAC on the drawn rows here, the natural block
    variance there). The HAC of a draw whose blocks are cut is an approximation (design note
    13.4). Not rejecting is not evidence that a mean equals ``null``.
    """
    check_alternative(alternative)
    check_null(null)
    check_alpha(alpha)
    if type(min_rows) is not int or min_rows < 3:
        raise ValidationError(f"min_rows must be an int >= 3, got {min_rows!r}")
    frame = validate_frame(returns, nan_policy=NanPolicy.KEEP, name="returns")
    if frame.shape[1] == 0:
        raise ValidationError("returns must have at least one column")
    n = len(frame)
    values = frame.to_numpy()
    labels = [str(label) for label in frame.columns]
    parts = []
    for j, label in enumerate(labels):
        kept = values[~np.isnan(values[:, j]), j]
        if len(kept) < min_rows:
            raise ValidationError(
                f"column {label!r} has {len(kept)} values; at least {min_rows} are needed"
            )
        check_hac_lags(hac_lags, len(kept))
        parts.append(_mean_estimate(kept, hac_lags=hac_lags, name=label))
    check_block_length(block_length, n)
    indices = circular_block_bootstrap_indices(
        n, block_length=block_length, n_resamples=n_resamples, rng=rng
    )
    means = np.array([mean for mean, _ in parts])
    errors = np.array([error for _, error in parts])
    # A thin draw counts against rejection: +inf once turned, whatever the alternative.
    worst = -math.inf if alternative == "less" else math.inf
    columns, thin = [], []
    for j in range(len(labels)):
        draws, count = _panel_draws(
            values[:, j], means[j], indices, hac_lags=hac_lags, min_rows=min_rows
        )
        columns.append(np.where(np.isnan(draws), worst, draws))
        thin.append(count)
    result = romano_wolf_table(
        frame.columns,
        estimates=means,
        errors=errors,
        statistics=(means - float(null)) / errors,
        draws=np.column_stack(columns),
        alternative=alternative,
        null=float(null),
        block_length=block_length,
        hac_lags=hac_lags,
        n=n,
        alpha=alpha,
        method="romano_wolf_panel_means",
    )
    return replace(
        result, thin_draws=pd.Series(thin, index=frame.columns.copy(), name="thin_draws")
    )


def romano_wolf_table(
    labels: pd.Index,
    *,
    estimates: np.ndarray,
    errors: np.ndarray,
    statistics: np.ndarray,
    draws: np.ndarray,
    alternative: str,
    null: float,
    block_length: int,
    hac_lags: int,
    n: int,
    alpha: float,
    method: str,
) -> RomanoWolfTest:
    """Assemble a :class:`RomanoWolfTest` from checked estimates, statistics and draws."""
    single, adjusted = _stepdown(statistics, draws, alternative)
    table = pd.DataFrame(
        {
            "estimate": estimates,
            "standard_error": errors,
            "statistic": statistics,
            "pvalue": single,
            "adjusted": adjusted,
            "rejected": adjusted <= alpha,
        },
        index=labels.copy(),
    )
    return RomanoWolfTest(
        table=table,
        alternative=alternative,
        null=null,
        block_length=block_length,
        hac_lags=hac_lags,
        n_resamples=len(draws),
        n=n,
        alpha=float(alpha),
        method=method,
    )


def check_alpha(alpha: object) -> None:
    """Refuse an ``alpha`` that is not a float strictly between 0 and 1."""
    if type(alpha) is not float or not 0.0 < alpha < 1.0:
        raise ValidationError(f"alpha must be a float strictly between 0 and 1, got {alpha!r}")


def check_null(null: object) -> None:
    """Refuse a ``null`` that is not a finite number."""
    if type(null) not in (int, float) or not math.isfinite(null):  # type: ignore[arg-type]
        raise ValidationError(f"null must be a finite number, got {null!r}")


def check_hac_lags(hac_lags: object, n: int) -> None:
    """Refuse HAC lags that are not an int in [0, n)."""
    if type(hac_lags) is not int or hac_lags < 0:
        raise ValidationError("hac_lags must be an int >= 0")
    if hac_lags >= n:
        raise ValidationError("hac_lags must be smaller than the number of observations")


def _mean_parts(
    values: np.ndarray, indices: np.ndarray, *, block_length: int, hac_lags: int, name: str
) -> tuple[float, float, np.ndarray]:
    """Return a column's mean, its HAC standard error and its studentized, centred draws."""
    mean, error = _mean_estimate(values, hac_lags=hac_lags, name=name)
    return mean, error, _mean_draws(values, mean, indices, block_length=block_length, name=name)


def _mean_estimate(values: np.ndarray, *, hac_lags: int, name: str) -> tuple[float, float]:
    """Return a column's mean and its Bartlett HAC standard error."""
    n = len(values)
    mean = float(values.mean())
    variance = float(bartlett_covariance((values - mean)[:, None], lags=hac_lags)[0, 0]) / n
    if not variance > 1e-300:
        raise ValidationError(f"column {name!r} has zero variance")
    return mean, math.sqrt(variance)


def _mean_draws(
    values: np.ndarray, mean: float, indices: np.ndarray, *, block_length: int, name: str
) -> np.ndarray:
    """Return a column's draws (mean* - mean) / s*, with the natural block variance."""
    n = len(values)
    resampled = values[indices]
    means = resampled.mean(axis=1)
    psi = natural_block_covariance(
        (resampled - means[:, None])[..., None], block_length=block_length
    )
    resampled_variance = psi[:, 0, 0] / n
    if not (resampled_variance > 1e-300).all():
        raise ValidationError(
            f"a resample of column {name!r} has zero variance; use a longer sample"
        )
    out: np.ndarray = (means - mean) / np.sqrt(resampled_variance)
    return out


def _panel_draws(
    values: np.ndarray, mean: float, indices: np.ndarray, *, hac_lags: int, min_rows: int
) -> tuple[np.ndarray, int]:
    """Return a column's draws (mean* - mean) / s* on the drawn rows it has, and the thin count.

    ``values`` holds the column on the whole index (NaN outside its rows); ``indices`` the
    drawn rows ``(B, n)``. Each draw keeps its non-missing values in drawn order; ``s*`` is the
    Bartlett HAC standard error of those values. A draw keeping fewer than ``min_rows`` values,
    or with zero variance, is NaN and counted.
    """
    drawn = values[indices]
    present = ~np.isnan(drawn)
    counts = present.sum(axis=1)
    # Move each draw's values to the front, in drawn order; the rest become zeros.
    order = np.argsort(~present, axis=1, kind="stable")
    packed = np.take_along_axis(np.where(present, drawn, 0.0), order, axis=1)
    valid = np.take_along_axis(present, order, axis=1)
    safe = np.maximum(counts, 1).astype(np.float64)
    means = packed.sum(axis=1) / safe
    deviations = np.where(valid, packed - means[:, None], 0.0)
    psi = (deviations**2).sum(axis=1)
    for lag in range(1, hac_lags + 1):
        weight = 1.0 - lag / (hac_lags + 1.0)
        psi = psi + 2.0 * weight * (deviations[:, lag:] * deviations[:, :-lag]).sum(axis=1)
    variance = psi / safe / safe
    thin = (counts < min_rows) | ~(variance > 1e-300)
    with np.errstate(divide="ignore", invalid="ignore"):
        out: np.ndarray = np.where(thin, np.nan, (means - mean) / np.sqrt(variance))
    return out, int(thin.sum())


def _turn(values: np.ndarray, alternative: str) -> np.ndarray:
    """Turn statistics or draws so that a large value means evidence against the null."""
    if alternative == "two-sided":
        absolute: np.ndarray = np.abs(values)
        return absolute
    if alternative == "less":
        return -values
    return values


def _stepdown(
    statistics: np.ndarray, draws: np.ndarray, alternative: str
) -> tuple[np.ndarray, np.ndarray]:
    """Return the single and the Romano-Wolf adjusted p-values, in the input order."""
    t = _turn(statistics, alternative)
    d = _turn(draws, alternative)
    resamples = len(d)
    single = (1 + (d >= t).sum(axis=0)) / (resamples + 1)
    order = np.argsort(-t, kind="stable")
    # maxima[b, j] = max over k >= j of the j-th largest statistic's draws.
    maxima = np.maximum.accumulate(d[:, order][:, ::-1], axis=1)[:, ::-1]
    raw = (1 + (maxima >= t[order]).sum(axis=0)) / (resamples + 1)
    adjusted = np.empty(len(t))
    adjusted[order] = np.maximum.accumulate(raw)
    return single.astype(np.float64), adjusted


def _harmonic(m: int) -> float:
    return math.fsum(1.0 / k for k in range(1, m + 1))
