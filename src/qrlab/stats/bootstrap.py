r"""Block bootstraps for dependent data: stationary and circular (Politis and Romano).

**Stationary bootstrap** (Politis and Romano 1994). Resamples are built from blocks of
consecutive observations whose lengths are geometric with mean ``mean_block_length``; blocks
start at uniformly random positions and wrap around the end of the sample (circular), so every
resample is a stationary series. Block resampling preserves short-range dependence that the iid
bootstrap destroys; ``mean_block_length = 1`` gives the iid bootstrap.

**Circular block bootstrap** (Politis and Romano 1992; design note 13.1): blocks of a fixed
length ``b`` start at uniform positions and wrap around the end; a resample of length ``T``
takes ``ceil(T / b)`` blocks, the last one cut to fit. Inside a resample, the *natural*
covariance of centred rows is :math:`\frac1T\sum_j S_j S_j^\top`, with :math:`S_j` the sum
over the resample's ``j``-th block: Ledoit and Wolf's (2008) estimator when ``b`` divides
``T``, the shorter last block entering with its own sum otherwise.
:func:`studentized_bootstrap_pvalue` turns a studentized statistic and its studentized,
centred resampled versions into a p-value.

The random generator is a required argument: results are reproducible and no hidden global
seed is used. The block length is always explicit (automatic selection, e.g. Politis and White
2004 or Ledoit and Wolf's calibration, is not implemented).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from qrlab.core.errors import ValidationError
from qrlab.core.series import NanPolicy, validate_frame, validate_series

__all__ = [
    "ALTERNATIVES",
    "BootstrapResult",
    "check_block_length",
    "circular_block_bootstrap_indices",
    "natural_block_covariance",
    "stationary_bootstrap",
    "stationary_bootstrap_indices",
    "studentized_bootstrap_pvalue",
]

MIN_RESAMPLES = 100
ALTERNATIVES = ("two-sided", "greater", "less")
"""The directions of a test: the parameter differs from the null, is above it, or below it."""


@dataclass(frozen=True)
class BootstrapResult:
    """Bootstrap estimate and percentile confidence interval.

    Attributes
    ----------
    estimate
        Statistic on the original sample.
    low, high
        Percentile interval at ``confidence`` (NumPy's default linear quantile interpolation).
    confidence, mean_block_length, n_resamples
        Settings used.
    method
        Always ``"percentile"``.
    distribution
        The statistic on every resample, for diagnostics.
    """

    estimate: float
    low: float
    high: float
    confidence: float
    mean_block_length: float
    n_resamples: int
    method: str = "percentile"
    distribution: np.ndarray = field(default_factory=lambda: np.empty(0), compare=False, repr=False)


def stationary_bootstrap_indices(
    n: int, *, mean_block_length: float, n_resamples: int, rng: np.random.Generator
) -> np.ndarray:
    """Row indices of ``n_resamples`` stationary-bootstrap resamples of a length-``n`` sample.

    Returns an integer array of shape ``(n_resamples, n)``.
    """
    _check_settings(mean_block_length, n_resamples, rng)
    if type(n) is not int or n < 2:
        raise ValidationError(f"need at least 2 observations, got {n!r}")
    probability = 1.0 / mean_block_length
    new_block = rng.random((n_resamples, n)) < probability
    new_block[:, 0] = True
    starts = rng.integers(0, n, size=(n_resamples, n))
    positions = np.arange(n)
    # Position of the most recent block start for every cell, then offset from it (circular).
    last_start = np.maximum.accumulate(np.where(new_block, positions, 0), axis=1)
    start_values = np.take_along_axis(starts, last_start, axis=1)
    indices: np.ndarray = (start_values + positions - last_start) % n
    return indices


def stationary_bootstrap(
    data: pd.Series | pd.DataFrame,
    statistic: Callable[[np.ndarray], float],
    *,
    mean_block_length: float,
    n_resamples: int,
    confidence: float,
    rng: np.random.Generator,
) -> BootstrapResult:
    """Percentile confidence interval of ``statistic`` by stationary bootstrap.

    Parameters
    ----------
    data
        Time-ordered observations without NaN; for a frame, whole rows are resampled together.
    statistic
        Function of the values array (1-D for a series, 2-D rows x columns for a frame)
        returning a finite number.
    mean_block_length
        Expected block length (>= 1); larger values preserve longer dependence.
    n_resamples
        Number of resamples (>= 100).
    confidence
        Interval level in (0, 1).
    rng
        Seeded generator, e.g. ``np.random.default_rng(seed)``.
    """
    _check_settings(mean_block_length, n_resamples, rng)
    if not 0.0 < confidence < 1.0:
        raise ValidationError(f"confidence must be in (0, 1), got {confidence}")
    values: np.ndarray
    if isinstance(data, pd.DataFrame):
        values = validate_frame(data, nan_policy=NanPolicy.RAISE, name="data").to_numpy()
    else:
        values = validate_series(data, nan_policy=NanPolicy.RAISE, name="data").to_numpy()
    if len(values) < 2:
        raise ValidationError(f"need at least 2 observations, got {len(values)}")
    estimate = _evaluate(statistic, values)
    indices = stationary_bootstrap_indices(
        len(values), mean_block_length=mean_block_length, n_resamples=n_resamples, rng=rng
    )
    distribution = np.array([_evaluate(statistic, values[row]) for row in indices])
    low, high = np.quantile(distribution, [(1.0 - confidence) / 2.0, (1.0 + confidence) / 2.0])
    return BootstrapResult(
        estimate=estimate,
        low=float(low),
        high=float(high),
        confidence=confidence,
        mean_block_length=mean_block_length,
        n_resamples=n_resamples,
        distribution=distribution,
    )


def circular_block_bootstrap_indices(
    n: int, *, block_length: int, n_resamples: int, rng: np.random.Generator
) -> np.ndarray:
    """Row indices of ``n_resamples`` circular block resamples of a length-``n`` sample.

    Parameters
    ----------
    n
        Sample length (>= 2).
    block_length
        Fixed block length, an int from 1 (the iid bootstrap) to ``n // 2``.
    n_resamples
        Number of resamples (>= 100).
    rng
        Seeded generator, e.g. ``np.random.default_rng(seed)``.

    Returns
    -------
    numpy.ndarray
        Integer array of shape ``(n_resamples, n)``; positions ``[j b, (j + 1) b)`` of a row
        are its ``j``-th block.
    """
    if type(n) is not int or n < 2:
        raise ValidationError(f"need at least 2 observations, got {n!r}")
    check_block_length(block_length, n)
    _check_resamples(n_resamples, rng)
    blocks = -(-n // block_length)
    starts = rng.integers(0, n, size=(n_resamples, blocks))
    return _circular_rows(starts, n=n, block_length=block_length)


def natural_block_covariance(centred: np.ndarray, *, block_length: int) -> np.ndarray:
    r"""Return the natural covariance of a circular block resample's centred rows.

    Parameters
    ----------
    centred
        Array ``(..., n, k)``: one resample's rows (or a batch of resamples), each column
        centred at that resample's own mean, in the resample's order.
    block_length
        The resample's block length (an int >= 1), as in
        :func:`circular_block_bootstrap_indices`.

    Returns
    -------
    numpy.ndarray
        Array ``(..., k, k)``: :math:`\frac1n\sum_j S_j S_j^\top` over the blocks.
    """
    values = np.asarray(centred, dtype=np.float64)
    if values.ndim < 2:
        raise ValidationError("centred must have rows and columns (shape (..., n, k))")
    n, k = values.shape[-2:]
    if type(block_length) is not int or block_length < 1:
        raise ValidationError(f"block_length must be an int >= 1, got {block_length!r}")
    blocks = -(-n // block_length)
    padding = blocks * block_length - n
    if padding:
        pad = [(0, 0)] * values.ndim
        pad[-2] = (0, padding)
        values = np.pad(values, pad)
    sums = values.reshape(*values.shape[:-2], blocks, block_length, k).sum(axis=-2)
    out: np.ndarray = np.einsum("...ji,...jl->...il", sums, sums) / n
    return out


def studentized_bootstrap_pvalue(statistic: float, draws: np.ndarray, *, alternative: str) -> float:
    r"""Return the bootstrap p-value of a studentized statistic.

    Parameters
    ----------
    statistic
        :math:`(\hat\theta - \theta_0) / s(\hat\theta)` on the sample.
    draws
        :math:`(\hat\theta^* - \hat\theta) / s(\hat\theta^*)` on every resample.
    alternative
        ``"two-sided"`` (absolute values), ``"greater"`` or ``"less"``.

    Returns
    -------
    float
        :math:`(1 + \#\{\text{draws at least as extreme}\}) / (M + 1)`.
    """
    check_alternative(alternative)
    values = np.asarray(draws, dtype=np.float64)
    if values.ndim != 1 or len(values) == 0:
        raise ValidationError("draws must be a non-empty one-dimensional array")
    if not math.isfinite(statistic) or not np.isfinite(values).all():
        raise ValidationError("the statistic and the draws must be finite")
    if alternative == "two-sided":
        count = int(np.sum(np.abs(values) >= abs(statistic)))
    elif alternative == "greater":
        count = int(np.sum(values >= statistic))
    else:
        count = int(np.sum(values <= statistic))
    return (1 + count) / (len(values) + 1)


def check_block_length(block_length: object, n: int) -> None:
    """Refuse a block length that is not an int from 1 to ``n // 2``."""
    if type(block_length) is not int or not 1 <= block_length <= n // 2:
        raise ValidationError(
            f"block_length must be an int from 1 to {n // 2} (half the sample), "
            f"got {block_length!r}"
        )


def check_alternative(alternative: object) -> None:
    """Refuse an alternative that is not one of :data:`ALTERNATIVES`."""
    if alternative not in ALTERNATIVES:
        raise ValidationError(
            f"alternative must be one of {list(ALTERNATIVES)}, got {alternative!r}"
        )


def _circular_rows(starts: np.ndarray, *, n: int, block_length: int) -> np.ndarray:
    """Rows of resamples whose blocks start at ``starts`` ``(resamples, blocks)``, cut to ``n``."""
    rows = (starts[:, :, None] + np.arange(block_length)) % n
    out: np.ndarray = rows.reshape(len(starts), -1)[:, :n]
    return out


def _check_resamples(n_resamples: object, rng: object) -> None:
    if type(n_resamples) is not int or n_resamples < MIN_RESAMPLES:
        raise ValidationError(f"n_resamples must be an int >= {MIN_RESAMPLES}, got {n_resamples!r}")
    if not isinstance(rng, np.random.Generator):
        raise ValidationError(
            "rng must be a numpy.random.Generator (e.g. np.random.default_rng(seed))"
        )


def _evaluate(statistic: Callable[[np.ndarray], float], values: np.ndarray) -> float:
    result = float(statistic(values))
    if not math.isfinite(result):
        raise ValidationError(f"statistic must return a finite number, got {result}")
    return result


def _check_settings(mean_block_length: object, n_resamples: object, rng: object) -> None:
    if (
        isinstance(mean_block_length, bool)
        or not isinstance(mean_block_length, int | float)
        or not math.isfinite(mean_block_length)
        or mean_block_length < 1
    ):
        raise ValidationError(f"mean_block_length must be a number >= 1, got {mean_block_length!r}")
    _check_resamples(n_resamples, rng)
