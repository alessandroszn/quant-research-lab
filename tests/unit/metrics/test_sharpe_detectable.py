"""How small a Sharpe difference a sample can show, and the interval (design note 22.19, D).

By hand: 120 months, a monthly difference of 0.05 with a standard error of 0.04. At 5 % and four
times out of five the smallest difference seen is (1.959964 + 0.841621) * 0.04 = 0.112063, and the
one observed needs 120 * (0.112063 / 0.05)^2 = 602.8 months, about 50 years.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from qrlab.core.errors import ValidationError
from qrlab.metrics import (
    detectable_difference,
    periods_to_detect,
    sharpe_difference_hac,
    sharpe_difference_interval,
    sharpe_difference_studentized_bootstrap,
)
from qrlab.metrics.sharpe_inference import SharpeDifferenceTest


def test_the_hand_example() -> None:
    smallest = detectable_difference(0.04, alpha=0.05, power=0.8)
    assert smallest == pytest.approx(0.112063, abs=5e-7)
    months = periods_to_detect(0.05, 0.04, n=120, alpha=0.05, power=0.8)
    assert months == pytest.approx(602.79, abs=0.01)
    assert months / 12 == pytest.approx(50.2, abs=0.05)
    assert periods_to_detect(-0.05, 0.04, n=120, alpha=0.05, power=0.8) == months


def test_no_difference_is_never_found() -> None:
    assert periods_to_detect(0.0, 0.04, n=120, alpha=0.05, power=0.8) == math.inf


@pytest.mark.parametrize(
    ("error", "alpha", "power"),
    [(0.0, 0.05, 0.8), (math.nan, 0.05, 0.8), (0.04, 0.0, 0.8), (0.04, 0.05, 1.0),
     (0.04, 0.05, 0.02)],
)  # fmt: skip
def test_refusals(error: float, alpha: float, power: float) -> None:
    with pytest.raises(ValidationError):
        detectable_difference(error, alpha=alpha, power=power)


def _pair(rng: np.random.Generator, n: int, gap: float) -> tuple[pd.Series, pd.Series]:
    index = pd.date_range("2000-01-31", periods=n, freq="ME")
    common = rng.normal(0.0, 1.0, n)
    one = 0.04 * (0.1 + gap + common)
    two = 0.04 * (0.1 + 0.8 * common + 0.6 * rng.normal(0.0, 1.0, n))
    return pd.Series(one, index=index), pd.Series(two, index=index)


def _interval(a: pd.Series, b: pd.Series, confidence: float) -> SharpeDifferenceTest:
    return sharpe_difference_interval(
        a, b, confidence=confidence, block_length=3, hac_lags=3, n_resamples=199,
        rng=np.random.default_rng(3),
    )  # fmt: skip


def test_the_interval_agrees_with_the_p_value(rng: np.random.Generator) -> None:
    """Zero is outside the interval exactly when the test rejects at the same level."""
    outside = 0
    for gap in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
        a, b = _pair(rng, 80, gap)
        found = _interval(a, b, 0.95)
        assert found.interval is not None
        low, high = found.interval
        assert (low + high) / 2 == pytest.approx(found.difference, abs=1e-14)
        rejected = found.pvalue <= 0.05
        assert (not low <= 0.0 <= high) == rejected
        outside += rejected
    assert 0 < outside < 6  # both cases were met


def test_it_is_the_studentized_test_with_an_interval(rng: np.random.Generator) -> None:
    a, b = _pair(rng, 80, 0.2)
    plain = sharpe_difference_studentized_bootstrap(
        a, b, alternative="two-sided", null=0.0, block_length=3, hac_lags=3, n_resamples=199,
        rng=np.random.default_rng(3),
    )  # fmt: skip
    found = _interval(a, b, 0.9)
    assert plain.interval is None
    assert (plain.pvalue, plain.standard_error) == (found.pvalue, found.standard_error)


def test_refused_confidences(rng: np.random.Generator) -> None:
    a, b = _pair(rng, 80, 0.2)
    with pytest.raises(ValidationError, match="confidence"):
        _interval(a, b, 1.0)
    with pytest.raises(ValidationError, match="too few"):  # 99.9 % needs at least 999
        _interval(a, b, 0.999)


def test_the_stated_power_is_reached(rng: np.random.Generator) -> None:
    """At the smallest visible difference the HAC test rejects about four times in five."""
    n, runs = 240, 400
    a, b = _pair(rng, 200_000, 0.0)
    one_period = sharpe_difference_hac(a, b, hac_lags=0).standard_error * math.sqrt(200_000)
    gap = detectable_difference(one_period / math.sqrt(n), alpha=0.05, power=0.8)
    rejected = sum(
        sharpe_difference_hac(*_pair(rng, n, gap), hac_lags=0).pvalue <= 0.05 for _ in range(runs)
    )
    assert 0.72 < rejected / runs < 0.88
