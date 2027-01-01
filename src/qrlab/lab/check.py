r"""How far to trust the future lab's methods: a check against history (design note 14.4).

At every **origin** a method is calibrated on a window that ends before it and projects one
portfolio forward; the realised outcome over the same horizon is then compared with the
projection. Origins come from the library's walk-forward splits
(:mod:`qrlab.validation`) with an **embargo of one period**: the window ends at period
:math:`s-1`, the decision is taken at the end of period :math:`s` (the origin), and the
horizon starts at :math:`s+1`, so a value published after the period it describes (the HICP)
is never used before it existed.

The portfolio is a constant mix (rebalanced every period, no flows, costs or taxes); the
outcome is its cumulative log return over the horizon, real when inflation is given.

Measures, per origin: the **PIT** (the share of simulated outcomes at or below the realised
one), whether the realised outcome fell inside each central band, and the **CRPS** of the
simulated sample, :math:`E|X-y| - \tfrac12 E|X-X'|` (lower is better), and the **interval
score** of each band (22.14), which charges a band for its width and for every miss. Tests use only
**non-overlapping** origins: an exact binomial test of each band's coverage and a
Kolmogorov-Smirnov test of the PIT values against the uniform distribution.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy

from qrlab.core.errors import ValidationError
from qrlab.validation import expanding_splits, rolling_splits

__all__ = [
    "Origin",
    "band_hits",
    "coverage_test",
    "crps",
    "independent",
    "interval_score",
    "origins",
    "pit",
    "pit_test",
    "portfolio_log_outcome",
    "separate_dates",
    "sign_change_test",
]

MAX_SIGNS = 40
"""The most differences :func:`sign_change_test` takes: two halves of a million sums each."""
_WHOLE = 20  # up to here every sum is written out


@dataclass(frozen=True)
class Origin:
    """One origin: the calibration window and the first period of the horizon (positions)."""

    window_first: int
    window_last: int
    origin: int  # the period at whose end the decision is taken
    first: int  # the first period of the horizon, origin + 1
    horizon: int


def origins(
    periods: pd.DatetimeIndex,
    *,
    window: int,
    expanding: bool,
    step: int,
    horizon: int,
) -> list[Origin]:
    """Return every origin whose horizon lies inside ``periods``.

    ``window`` is the rolling window's length, or the shortest expanding window. Built on the
    walk-forward splits with ``embargo=1`` and a one-period test, whose leakage rule is checked
    on every split.
    """
    if type(horizon) is not int or horizon < 1:
        raise ValidationError("the horizon must be a whole number of periods >= 1")
    if type(window) is not int or window < 2:
        raise ValidationError("the window needs at least two periods")
    common = {"test_size": 1, "step": step, "embargo": 1, "label_ends": None}
    try:
        splits = (
            expanding_splits(periods, min_train=window, **common)  # type: ignore[arg-type]
            if expanding
            else rolling_splits(periods, train_size=window, **common)  # type: ignore[arg-type]
        )
    except ValidationError as exc:
        raise ValidationError(f"no origin fits: {exc}") from None
    out = []
    for split in splits.splits:
        first = int(split.test[0])
        if first + horizon <= len(periods):
            out.append(Origin(int(split.train[0]), int(split.train[-1]), first - 1, first, horizon))
    return out


def independent(found: Sequence[Origin]) -> list[bool]:
    """Flag a subset of origins whose horizons do not overlap, taken greedily from the first."""
    flags, end = [], -1
    for item in found:
        keep = item.first > end
        flags.append(keep)
        if keep:
            end = item.first + item.horizon - 1
    return flags


def separate_dates(periods: int, *, window: int, horizon: int) -> int:
    """Return how many horizons fit one after the other behind a window and its embargo.

    The number of non-overlapping origins that :func:`origins` finds in ``periods`` periods.
    """
    if min(periods, window, horizon) < 1:
        raise ValidationError("periods, window and horizon must be at least 1")
    return max(0, (periods - window - 1) // horizon)


def portfolio_log_outcome(
    returns: np.ndarray, weights: np.ndarray, inflation: np.ndarray | float | None
) -> np.ndarray:
    """Return the cumulative log return of a constant mix over the last axis but one.

    ``returns`` has shape (..., periods, assets); ``inflation`` (..., periods), a per-period
    constant rate, or ``None`` for nominal outcomes.
    """
    gross = 1.0 + returns @ weights
    if np.any(gross <= 0.0):
        raise ValidationError("a portfolio return of -100 % or less has no log return")
    logs = np.log(gross)
    if inflation is not None:
        logs = logs - np.log1p(inflation)
    return np.asarray(logs.sum(axis=-1), dtype=np.float64)


def pit(simulated: np.ndarray, realised: float) -> float:
    """Return the share of simulated outcomes at or below the realised one."""
    return float(np.mean(np.asarray(simulated) <= realised))


def band_hits(simulated: np.ndarray, realised: float, bands: Sequence[float]) -> dict[float, bool]:
    """Return, per central band in percent, whether the realised outcome fell inside it."""
    out = {}
    for band in bands:
        low, high = np.quantile(simulated, [0.5 - band / 200.0, 0.5 + band / 200.0])
        out[float(band)] = bool(low <= realised <= high)
    return out


def crps(simulated: np.ndarray, realised: float) -> float:
    r"""Return the CRPS of a sample, :math:`E|X-y| - \tfrac12 E|X-X'|`.

    Both expectations are over the sample (all ordered pairs, :math:`i = j` included); the
    pairs' term comes from the sorted sample in :math:`O(n \log n)`.
    """
    x = np.sort(np.asarray(simulated, dtype=np.float64))
    n = len(x)
    first = float(np.mean(np.abs(x - realised)))
    weights = 2.0 * np.arange(1, n + 1) - n - 1
    pairs = 2.0 * float(np.sum(weights * x)) / (n * n)  # E|X - X'| over all ordered pairs
    return first - 0.5 * pairs


def interval_score(simulated: np.ndarray, realised: float, band: float) -> float:
    r"""Return the interval score of a central band in percent (Gneiting and Raftery 2007).

    With the band :math:`[l, u]` at level :math:`1 - \alpha`:
    :math:`(u - l) + \tfrac{2}{\alpha} (l - y)^+ + \tfrac{2}{\alpha} (y - u)^+`. Lower is better:
    a wide band pays for its width, a narrow one for what it misses.
    """
    if not 0.0 < band < 100.0:
        raise ValidationError(f"a band is a percentage between 0 and 100, got {band}")
    low, high = np.quantile(simulated, [0.5 - band / 200.0, 0.5 + band / 200.0])
    missed = max(low - realised, 0.0) + max(realised - high, 0.0)
    return float(high - low + 2.0 / (1.0 - band / 100.0) * missed)


def sign_change_test(differences: Sequence[float]) -> float:
    """Return the exact one-sided p-value that the differences are not below zero.

    If each difference is as likely to be positive as negative, all :math:`2^n` ways to set their
    signs are equally likely; the p-value is the share of them whose sum is at or below the
    observed sum. The differences must not overlap in time.
    """
    d = np.asarray(differences, dtype=np.float64)
    if d.ndim != 1 or not 2 <= len(d) <= MAX_SIGNS or not np.isfinite(d).all():
        raise ValidationError(f"the sign test needs 2 to {MAX_SIGNS} finite differences")
    sizes = np.abs(d)
    limit = float(d.sum()) + 1e-12 * float(sizes.sum())  # equal sums must count as equal
    if len(d) <= _WHOLE:
        return float(np.mean(_signed_sums(sizes) <= limit))
    # The same count without writing out 2^n sums: for each sum of the first half, how many of
    # the second half's keep the total at or below the limit (design note 22.22).
    half = len(d) // 2
    first, second = _signed_sums(sizes[:half]), np.sort(_signed_sums(sizes[half:]))
    count = int(np.searchsorted(second, limit - first, side="right").sum())
    return count / float(2 ** len(d))


def _signed_sums(sizes: np.ndarray) -> np.ndarray:
    """Return the sums of ``sizes`` under every choice of their signs."""
    sums = np.zeros(1)
    for size in sizes:
        sums = np.concatenate([sums - size, sums + size])
    return sums


def coverage_test(hits: Sequence[bool], nominal: float) -> float:
    """Return the two-sided exact binomial p-value of the hits against ``nominal`` (a share)."""
    n = len(hits)
    if n < 2:
        raise ValidationError("a coverage test needs at least two independent origins")
    return float(scipy.stats.binomtest(int(sum(hits)), n, nominal).pvalue)


def pit_test(values: Sequence[float]) -> float:
    """Return the Kolmogorov-Smirnov p-value of the PIT values against the uniform."""
    if len(values) < 2:
        raise ValidationError("a PIT test needs at least two independent origins")
    return float(scipy.stats.kstest(np.asarray(values, dtype=np.float64), "uniform").pvalue)
