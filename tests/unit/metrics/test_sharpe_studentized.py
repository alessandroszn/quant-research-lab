"""Ledoit and Wolf's (2008) studentized bootstrap test of a Sharpe difference (design note 13.1).

Hand value (example 4): r1 = (2, -1, 3, 0) %, r2 = (1, 1, 0, 2) % give per-period Sharpe ratios
(ddof = 0) 0.632456 and 1.414214, a difference of -0.781758. The p-value's counting rule is
example 5, tested in ``tests/unit/stats/test_circular_bootstrap.py``.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from qrlab.core.errors import AlignmentError, ValidationError
from qrlab.metrics.errors import UndefinedMetricError
from qrlab.metrics.sharpe_inference import (
    SharpeDifferenceTest,
    sharpe_difference_hac,
    sharpe_difference_studentized_bootstrap,
)


def _series(values: np.ndarray) -> pd.Series:
    return pd.Series(values, index=pd.date_range("2000-01-31", periods=len(values), freq="ME"))


def _test(
    a: pd.Series,
    b: pd.Series,
    *,
    alternative: str = "two-sided",
    block_length: int = 5,
    hac_lags: int = 4,
    n_resamples: int = 499,
    seed: int = 7,
) -> SharpeDifferenceTest:
    return sharpe_difference_studentized_bootstrap(
        a,
        b,
        alternative=alternative,
        null=0.0,
        block_length=block_length,
        hac_lags=hac_lags,
        n_resamples=n_resamples,
        rng=np.random.default_rng(seed),
    )


def _pair(rng: np.random.Generator, n: int, gap: float) -> tuple[pd.Series, pd.Series]:
    z1 = rng.normal(0.0, 1.0, n)
    z2 = 0.5 * z1 + math.sqrt(0.75) * rng.normal(0.0, 1.0, n)
    return _series(0.04 * (0.1 + gap + z1)), _series(0.04 * (0.1 + z2))


def test_example_4_the_difference() -> None:
    a = _series(np.array([0.02, -0.01, 0.03, 0.0]))
    b = _series(np.array([0.01, 0.01, 0.0, 0.02]))
    hac = sharpe_difference_hac(a, b, hac_lags=0)
    assert hac.sharpe_1 == pytest.approx(0.632456, abs=1e-6)
    assert hac.sharpe_2 == pytest.approx(1.414214, abs=1e-6)
    assert hac.difference == pytest.approx(-0.781758, abs=1e-6)


def test_the_sample_statistic_is_the_hac_tests(rng: np.random.Generator) -> None:
    a, b = _pair(rng, 240, 0.1)
    result = _test(a, b)
    hac = sharpe_difference_hac(a, b, hac_lags=4)
    assert result.sharpe_1 == hac.sharpe_1
    assert result.sharpe_2 == hac.sharpe_2
    assert result.difference == hac.difference
    assert result.standard_error == hac.standard_error
    assert result.statistic == pytest.approx(hac.difference / hac.standard_error, rel=1e-15)
    assert (result.n, result.n_resamples, result.block_length, result.hac_lags) == (240, 499, 5, 4)
    assert result.method == "ledoit_wolf_studentized_bootstrap"
    assert 0.0 < result.pvalue <= 1.0


def test_reproducible_and_one_sided_pvalues_add_up(rng: np.random.Generator) -> None:
    a, b = _pair(rng, 120, 0.05)
    assert _test(a, b) == _test(a, b)
    greater = _test(a, b, alternative="greater").pvalue
    less = _test(a, b, alternative="less").pvalue
    # Same draws: counts above and below the statistic add up to M (no ties), plus 2.
    assert greater + less == pytest.approx((499 + 2) / (499 + 1), abs=1e-12)


def test_a_clear_difference_is_found(rng: np.random.Generator) -> None:
    a, b = _pair(rng, 240, 0.6)
    assert _test(a, b).pvalue < 0.01
    assert _test(a, b, alternative="less").pvalue > 0.9


def test_a_null_other_than_zero(rng: np.random.Generator) -> None:
    a, b = _pair(rng, 240, 0.1)
    centred = sharpe_difference_studentized_bootstrap(
        a,
        b,
        alternative="two-sided",
        null=sharpe_difference_hac(a, b, hac_lags=4).difference,
        block_length=5,
        hac_lags=4,
        n_resamples=499,
        rng=np.random.default_rng(7),
    )
    assert centred.statistic == pytest.approx(0.0, abs=1e-12)
    assert centred.pvalue == 1.0


def _garch_t(rng: np.random.Generator, n: int, shocks: np.ndarray) -> np.ndarray:
    """GARCH(1, 1) with unit unconditional variance on the given unit-variance shocks."""
    omega, alpha, beta = 0.05, 0.10, 0.85
    out = np.empty(n)
    variance = 1.0
    for t in range(n):
        out[t] = math.sqrt(variance) * shocks[t]
        variance = omega + alpha * out[t] ** 2 + beta * variance
    return out


def test_size_with_fat_tails_and_volatility_clustering(rng: np.random.Generator) -> None:
    """Design note 13.1: 300 null samples of 120 months, t(5) shocks, GARCH(1, 1), M = 499."""
    replications, n = 300, 120
    scale = math.sqrt(3.0 / 5.0)  # a t(5) draw times this has unit variance
    rejections = 0
    for _ in range(replications):
        e1 = rng.standard_t(5, n) * scale
        e2 = 0.5 * e1 + math.sqrt(0.75) * rng.standard_t(5, n) * scale
        a = _series(0.1 + _garch_t(rng, n, e1))
        b = _series(0.1 + _garch_t(rng, n, e2))
        result = sharpe_difference_studentized_bootstrap(
            a,
            b,
            alternative="two-sided",
            null=0.0,
            block_length=5,
            hac_lags=4,
            n_resamples=499,
            rng=rng,
        )
        rejections += result.pvalue <= 0.05
    assert 0.02 <= rejections / replications <= 0.09


def test_refusals() -> None:
    a = _series(np.array([0.01, -0.02, 0.03, 0.0, 0.01, 0.02]))
    b = _series(np.array([0.02, 0.0, -0.01, 0.01, 0.03, -0.02]))
    with pytest.raises(ValidationError, match="alternative"):
        _test(a, b, alternative="both", block_length=2, hac_lags=1)
    with pytest.raises(ValidationError, match="block_length"):
        _test(a, b, block_length=4, hac_lags=1)
    with pytest.raises(ValidationError, match="hac_lags"):
        _test(a, b, block_length=2, hac_lags=6)
    with pytest.raises(ValidationError, match="hac_lags"):
        _test(a, b, block_length=2, hac_lags=-1)
    with pytest.raises(ValidationError, match="n_resamples"):
        _test(a, b, block_length=2, hac_lags=1, n_resamples=10)
    with pytest.raises(AlignmentError):
        _test(a, b.iloc[1:], block_length=2, hac_lags=1)
    with pytest.raises(UndefinedMetricError, match="zero variance"):
        _test(_series(np.full(6, 0.01)), b, block_length=2, hac_lags=1)
    with pytest.raises(ValidationError, match="null"):
        sharpe_difference_studentized_bootstrap(
            a, b, alternative="less", null=float("nan"), block_length=2, hac_lags=1,
            n_resamples=100, rng=np.random.default_rng(0),
        )  # fmt: skip


def test_a_resample_whose_difference_has_zero_variance_is_refused() -> None:
    # The series differ only in the last month: a resample that misses it has a == b, so its
    # delta-method variance is exactly 0.
    a = _series(np.array([0.01, 0.02, 0.03, 0.04, 0.05, 0.06]))
    b = _series(np.array([0.01, 0.02, 0.03, 0.04, 0.05, -0.02]))
    with pytest.raises(UndefinedMetricError, match="Sharpe difference has zero variance"):
        _test(a, b, block_length=2, hac_lags=1, n_resamples=100)


def test_a_resample_with_zero_variance_is_refused() -> None:
    a = _series(np.array([0.01, 0.01, 0.01, 0.02, 0.02, 0.02]))
    b = _series(np.array([0.02, 0.0, -0.01, 0.01, 0.03, -0.02]))
    with pytest.raises(UndefinedMetricError, match="a resample"):
        _test(a, b, block_length=3, hac_lags=1, n_resamples=200)
