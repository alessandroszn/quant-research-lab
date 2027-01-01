"""Bands that count estimation error (22.14): by hand, against the exact Student t, and coverage."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from qrlab.core.errors import ValidationError
from qrlab.core.returns import ReturnKind
from qrlab.core.series import NanPolicy
from qrlab.lab import (
    Scenario,
    interval_score,
    shifted_scenario,
    sign_change_test,
    simulate_bootstrap,
    simulate_estimated,
)
from qrlab.lab.check import _signed_sums
from qrlab.simulation import MAX_CELLS, draw_moments, log_moments


def _frame(logs: np.ndarray, names: list[str]) -> pd.DataFrame:
    index = pd.date_range("2001-01-31", periods=len(logs), freq="ME")
    return pd.DataFrame(np.expm1(logs), index=index, columns=names)


def _estimated(window: pd.DataFrame, *, uncertain: bool, **changes: object) -> Scenario:
    options: dict[str, object] = {
        "engine": "normal", "dof": None, "paths": 50, "periods": 6,
        "rng": np.random.default_rng(5), "periods_per_year": 12, "max_cells": MAX_CELLS,
    } | changes  # fmt: skip
    return simulate_estimated(window, estimation_uncertainty=uncertain, **options)  # type: ignore[arg-type]


def _bootstrap(window: pd.DataFrame, *, uncertain: bool, **changes: object) -> Scenario:
    options: dict[str, object] = {
        "mean_block_length": 1.0, "paths": 50, "periods": 6, "rng": np.random.default_rng(5),
        "periods_per_year": 12, "max_cells": MAX_CELLS,
    } | changes  # fmt: skip
    return simulate_bootstrap(window, estimation_uncertainty=uncertain, **options)  # type: ignore[arg-type]


def test_interval_score_by_hand() -> None:
    # Band [-1, 2] at 90 %: 2/alpha = 20.
    sample = np.linspace(-1.0 - 3.0 / 18.0, 2.0 + 3.0 / 18.0, 21)  # 5th and 95th: -1 and 2
    assert np.quantile(sample, [0.05, 0.95]) == pytest.approx([-1.0, 2.0])
    assert interval_score(sample, 0.0, 90.0) == pytest.approx(3.0)
    assert interval_score(sample, 2.5, 90.0) == pytest.approx(13.0)
    assert interval_score(sample, -1.1, 90.0) == pytest.approx(5.0)
    with pytest.raises(ValidationError, match="between 0 and 100"):
        interval_score(sample, 0.0, 100.0)


def test_sign_changes_by_hand() -> None:
    # Sums of (+-3 +-1 +-1): -5, -3, -3, -1, 1, 3, 3, 5; three are at or below -3.
    assert sign_change_test([-3.0, -1.0, 1.0]) == pytest.approx(3 / 8)
    assert sign_change_test([-1.0] * 12) == pytest.approx(1 / 4096)
    assert sign_change_test([0.0, 0.0]) == 1.0
    # Above 20 the sums are counted, not written out. All 28 at their lowest: one way in 2^28.
    assert sign_change_test([-1.0] * 28) == 1 / 2**28
    # One of 28 equal differences is positive: the sums at or below it have at most one sign up.
    assert sign_change_test([-1.0] * 27 + [1.0]) == 29 / 2**28
    drawn = np.random.default_rng(7).normal(-0.3, 1.0, 20)
    limit = drawn.sum() + 1e-12 * np.abs(drawn).sum()
    first, second = (_signed_sums(np.abs(half)) for half in (drawn[:9], drawn[9:]))
    counted = int((first[:, None] + second[None, :] <= limit).sum())  # two halves, by brute force
    assert sign_change_test(drawn.tolist()) == counted / 2**20
    for bad in ([-1.0], [math.nan, 1.0], [1.0] * 41):
        with pytest.raises(ValidationError):
            sign_change_test(bad)


def test_bootstrap_of_two_values_has_the_variance_worked_out_by_hand() -> None:
    """The sum of two draws from {-1, +1}: variance 2, and 3 with the window resampled."""
    window = _frame(np.array([[-1.0], [1.0]]), ["a"])
    shares = {}
    for uncertain in (False, True):
        drawn = _bootstrap(window, uncertain=uncertain, paths=200_000, periods=2)
        total = np.log1p(drawn.returns.returns[:, :, 0]).sum(axis=1).round(6)
        shares[uncertain] = [float((total == v).mean()) for v in (-2.0, 0.0, 2.0)]
    assert shares[False] == pytest.approx([1 / 4, 1 / 2, 1 / 4], abs=0.005)
    assert shares[True] == pytest.approx([3 / 8, 1 / 4, 3 / 8], abs=0.005)


def test_one_series_follows_the_exact_student_t() -> None:
    """36 months, 12 ahead: Student t with 35 degrees of freedom, scale s sqrt(12 (1 + 12/36))."""
    logs = np.random.default_rng(1).normal(0.005, 0.04, (36, 1))
    drawn = _estimated(_frame(logs, ["a"]), uncertain=True, paths=100_000, periods=12)
    total = np.log1p(drawn.returns.returns[:, :, 0]).sum(axis=1)
    m, s = logs.mean(), logs.std(ddof=1)
    exact = stats.t(35, loc=12 * m, scale=4.0 * s)
    assert exact.ppf(0.95) == pytest.approx(12 * m + 6.758 * s, rel=1e-3)
    assert stats.kstest(total, exact.cdf).pvalue > 0.01
    plain = _estimated(_frame(logs, ["a"]), uncertain=False, paths=100_000, periods=12)
    assert (
        stats.kstest(np.log1p(plain.returns.returns[:, :, 0]).sum(axis=1), exact.cdf).pvalue < 1e-6
    )


def test_drawn_moments_have_the_right_average() -> None:
    """E[Sigma*] = (T - 1) S / (T - N - 2), and Var(mu*) = E[Sigma*] / T."""
    rng = np.random.default_rng(3)
    logs = rng.multivariate_normal([0.01, 0.0], [[4e-4, 1e-4], [1e-4, 1e-4]], size=40)
    moments = log_moments(_frame(logs, ["a", "b"]), kind=ReturnKind.SIMPLE, missing=NanPolicy.RAISE)
    means, factors = draw_moments(moments, n_paths=100_000, rng=rng)
    covariances = factors @ np.swapaxes(factors, 1, 2)
    expected = 39 * moments.covariance.to_numpy() / (40 - 2 - 2)
    assert covariances.mean(axis=0) == pytest.approx(expected, rel=0.02)
    assert means.mean(axis=0) == pytest.approx(moments.mean.to_numpy(), abs=5e-5)
    assert np.cov(means, rowvar=False) == pytest.approx(expected / 40, rel=0.04)


def test_more_series_than_the_window_can_tell_apart_are_refused() -> None:
    window = _frame(np.random.default_rng(2).normal(0, 0.01, (3, 3)), ["a", "b", "c"])
    with pytest.raises(ValidationError, match="3 periods for 3 series"):
        _estimated(window, uncertain=True)


@pytest.mark.parametrize(("engine", "dof"), [("normal", None), ("student_t", 5.0)])
def test_volatility_up_is_a_new_draw_from_the_stretched_window(
    engine: str, dof: float | None
) -> None:
    """Stretching around the window's mean stretches each path's own mean as well."""
    logs = np.random.default_rng(4).normal(0.004, 0.03, (60, 2))
    mean = logs.mean(axis=0)
    window, stretched = (_frame(x, ["a", "b"]) for x in (logs, mean + 1.25 * (logs - mean)))
    base = _estimated(window, uncertain=True, engine=engine, dof=dof)
    changed = shifted_scenario(base, "vol_up", periods_per_year=12)
    again = _estimated(stretched, uncertain=True, engine=engine, dof=dof)
    assert changed is not None
    assert changed.returns.returns == pytest.approx(again.returns.returns, rel=1e-9)


def test_off_is_the_default_and_the_source_says_when_it_is_on() -> None:
    logs = np.random.default_rng(6).normal(0.004, 0.03, (40, 2))
    window = _frame(logs, ["a", "b"])
    common = {"paths": 20, "periods": 5, "periods_per_year": 12, "max_cells": MAX_CELLS}
    plain = simulate_bootstrap(
        window,
        mean_block_length=3.0,
        rng=np.random.default_rng(5),
        **common,  # type: ignore[arg-type]
    )
    off = _bootstrap(window, uncertain=False, mean_block_length=3.0, paths=20, periods=5)
    on = _bootstrap(window, uncertain=True, mean_block_length=3.0, paths=20, periods=5)
    assert np.array_equal(plain.returns.returns, off.returns.returns)
    assert not np.array_equal(off.returns.returns, on.returns.returns)
    assert np.isin(on.returns.returns[:, :, 0], window["a"].to_numpy()).all()
    assert "estimation error" not in off.assumptions["source"].iloc[0]
    assert "estimation error" in on.assumptions["source"].iloc[0]


def test_the_resampled_windows_count_towards_the_size_limit() -> None:
    window = _frame(np.random.default_rng(6).normal(0, 0.03, (40, 1)), ["a"])
    _bootstrap(window, uncertain=False, paths=50, periods=6, max_cells=300)
    with pytest.raises(ValidationError, match="max_cells"):
        _bootstrap(window, uncertain=True, paths=50, periods=6, max_cells=300)


def test_coverage_of_a_known_model_reaches_its_claim() -> None:
    """24 months of iid normal returns, 24 ahead: a 90 % band holds 90 %, not about 75 %."""
    rng = np.random.default_rng(22)
    n = 1500
    held = {False: 0, True: 0}
    for _ in range(n):
        logs = rng.normal(0.0, 0.03, (24, 1))
        outcome = rng.normal(0.0, 0.03, 24).sum()
        for uncertain in held:
            drawn = _estimated(
                _frame(logs, ["a"]), uncertain=uncertain, paths=400, periods=24, rng=rng
            )
            low, high = np.quantile(np.log1p(drawn.returns.returns[:, :, 0]).sum(axis=1),
                                    [0.05, 0.95])  # fmt: skip
            held[uncertain] += int(low <= outcome <= high)
    assert held[False] / n < 0.79
    assert held[True] / n == pytest.approx(0.90, abs=0.03)
