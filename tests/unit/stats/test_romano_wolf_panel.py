"""Romano-Wolf on an unbalanced panel (design note 13.4, step 13.4a).

Hand values (from the approved design note):

- Example 8: one column (1, 2, NaN, 4) with mean m = 7/3; the drawn rows (0, 2, 3, 3) keep
  (1, 4, 4), whose mean is 3; with no lags the variance is ((-2)^2 + 1^2 + 1^2) / 3 / 3 = 2/3,
  so t* = (3 - 7/3) / sqrt(2/3) = sqrt(2/3).
- Example 9: a column with 3 values and a draw that keeps 2 of them is thin: its draw counts
  against rejection, and ``thin_draws`` counts it.
- Example 10: with one column the adjusted p-value is its single bootstrap p-value.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from qrlab.core.errors import ValidationError
from qrlab.stats import (
    RomanoWolfTest,
    circular_block_bootstrap_indices,
    romano_wolf_means,
    romano_wolf_panel_means,
)
from qrlab.stats._long_run import bartlett_covariance
from qrlab.stats.multiple_testing import TABLE_COLUMNS, _panel_draws


def _months(n: int) -> pd.DatetimeIndex:
    return pd.date_range("1990-01-31", periods=n, freq="ME")


def _staggered(rng: np.random.Generator, n: int = 240, columns: int = 6) -> pd.DataFrame:
    common = rng.normal(0.0, 1.0, size=n)
    data = {}
    for j in range(columns):
        values = 0.6 * common + 0.8 * rng.normal(0.0, 1.0, size=n) + (0.4 if j < 2 else 0.0)
        start, stop = 15 * j, n - 10 * (j % 3)
        column = np.full(n, np.nan)
        column[start:stop] = values[start:stop]
        column[start + 7] = np.nan  # a gap inside the window
        data[f"s{j}"] = column
    return pd.DataFrame(data, index=_months(n))


def _test(frame: pd.DataFrame, **overrides: object) -> RomanoWolfTest:
    settings: dict[str, object] = {
        "null": 0.0,
        "alternative": "two-sided",
        "block_length": 6,
        "hac_lags": 6,
        "n_resamples": 299,
        "rng": np.random.default_rng(20261210),
        "alpha": 0.05,
    }
    settings.update(overrides)
    return romano_wolf_panel_means(frame, **settings)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- hand examples
def test_one_unbalanced_draw_by_hand() -> None:
    values = np.array([0.01, 0.02, np.nan, 0.04])
    mean = 0.07 / 3
    draws, thin = _panel_draws(values, mean, np.array([[0, 2, 3, 3]]), hac_lags=0, min_rows=3)
    assert draws[0] == pytest.approx(math.sqrt(2.0 / 3.0), rel=1e-12)
    assert thin == 0


def test_one_draw_with_lags_matches_the_bartlett_helper() -> None:
    values = np.array([0.5, np.nan, -1.0, 2.0, np.nan, 0.3, 1.1, -0.4])
    kept = values[~np.isnan(values)]
    mean = float(kept.mean())
    rows = np.array([[3, 4, 5, 6, 7, 0, 1, 1]])  # keeps 2.0, 0.3, 1.1, -0.4, 0.5 in that order
    draws, _ = _panel_draws(values, mean, rows, hac_lags=2, min_rows=3)
    drawn = np.array([2.0, 0.3, 1.1, -0.4, 0.5])
    psi = bartlett_covariance((drawn - drawn.mean())[:, None], lags=2)[0, 0]
    expected = (drawn.mean() - mean) / math.sqrt(psi / len(drawn))
    assert draws[0] == pytest.approx(expected, rel=1e-12)


def test_thin_draws_count_against_rejection() -> None:
    values = np.array([1.0, np.nan, 2.0, np.nan, 4.0, np.nan])
    rows = np.array([[0, 1, 2, 3, 5, 5], [0, 2, 4, 4, 1, 1]])  # 2 kept, then 4 kept
    draws, thin = _panel_draws(values, 7.0 / 3.0, rows, hac_lags=0, min_rows=3)
    assert np.isnan(draws[0])
    assert np.isfinite(draws[1])
    assert thin == 1


def test_a_draw_with_zero_variance_is_thin() -> None:
    values = np.array([1.0, 2.0, 4.0, np.nan])
    draws, thin = _panel_draws(values, 7.0 / 3.0, np.array([[1, 1, 1, 3]]), hac_lags=0, min_rows=3)
    assert np.isnan(draws[0])
    assert thin == 1


@pytest.mark.parametrize("alternative", ["two-sided", "greater", "less"])
def test_thin_draws_are_conservative_in_every_direction(alternative: str) -> None:
    """Thin draws count as exceedances, whatever the alternative.

    The sparse column has 3 values far from zero on the side of the alternative, so its
    statistic is huge. A draw keeps about 3 of its rows on average, so P(fewer than 3) is about
    P(Poisson(3) <= 2) = 0.42: those thin draws alone keep its p-value above 0.4.
    """
    n = 200
    sign = -1.0 if alternative == "less" else 1.0
    sparse = np.full(n, np.nan)
    sparse[[3, 4, 5]] = [sign * 5.0, sign * 5.1, sign * 4.9]
    dense = np.random.default_rng(3).normal(0.0, 1.0, size=n)
    frame = pd.DataFrame({"dense": dense, "sparse": sparse}, index=_months(n))
    result = _test(frame, alternative=alternative, hac_lags=0, block_length=1, n_resamples=199)
    assert result.thin_draws is not None
    assert result.thin_draws["dense"] == 0
    assert result.thin_draws["sparse"] > 50
    assert result.table.loc["sparse", "pvalue"] >= (1 + result.thin_draws["sparse"]) / 200
    assert not result.table.loc["sparse", "rejected"]


def test_one_column_adjusted_equals_single(rng: np.random.Generator) -> None:
    frame = _staggered(rng)[["s1"]]
    result = _test(frame)
    assert result.table["adjusted"]["s1"] == result.table["pvalue"]["s1"]


# --------------------------------------------------------------------------- the function
def test_sample_statistics_use_each_columns_own_rows(rng: np.random.Generator) -> None:
    frame = _staggered(rng)
    result = _test(frame)
    assert list(result.table.columns) == list(TABLE_COLUMNS)
    assert result.method == "romano_wolf_panel_means"
    assert result.n == len(frame)
    for label in frame.columns:
        kept = frame[label].dropna().to_numpy()
        mean = kept.mean()
        psi = bartlett_covariance((kept - mean)[:, None], lags=6)[0, 0]
        se = math.sqrt(psi / len(kept))
        row = result.table.loc[label]
        assert row["estimate"] == pytest.approx(mean, rel=1e-12)
        assert row["standard_error"] == pytest.approx(se, rel=1e-12)
        assert row["statistic"] == pytest.approx(mean / se, rel=1e-12)
    assert result.thin_draws is not None
    assert list(result.thin_draws.index) == list(frame.columns)
    assert (result.thin_draws == 0).all()


def test_draws_share_the_resampled_rows(rng: np.random.Generator) -> None:
    """The same seed gives the same rows: each column's draws equal the helper's on them."""
    frame = _staggered(rng)
    result = _test(frame, n_resamples=199)
    indices = circular_block_bootstrap_indices(
        len(frame), block_length=6, n_resamples=199, rng=np.random.default_rng(20261210)
    )
    for label in frame.columns:
        values = frame[label].to_numpy()
        draws, _ = _panel_draws(values, float(np.nanmean(values)), indices, hac_lags=6, min_rows=3)
        statistic = float(result.table["statistic"][label])
        single = (1 + (np.abs(draws) >= abs(statistic)).sum()) / 200
        assert result.table.loc[label, "pvalue"] == pytest.approx(single)


def test_balanced_frame_shares_the_sample_with_romano_wolf_means(rng: np.random.Generator) -> None:
    frame = _staggered(rng).iloc[60:180].dropna(axis=0)
    panel = _test(frame)
    means = romano_wolf_means(
        frame,
        null=0.0,
        alternative="two-sided",
        block_length=6,
        hac_lags=6,
        n_resamples=299,
        rng=np.random.default_rng(20261210),
        alpha=0.05,
    )
    for column in ("estimate", "standard_error", "statistic"):
        assert panel.table[column].to_numpy() == pytest.approx(means.table[column].to_numpy())


def test_null_shifts_the_statistic_not_the_draws(rng: np.random.Generator) -> None:
    frame = _staggered(rng)
    zero = _test(frame)
    shifted = _test(frame + 1.0, null=1.0)
    assert shifted.table["statistic"].to_numpy() == pytest.approx(
        zero.table["statistic"].to_numpy()
    )
    assert shifted.table["adjusted"].to_numpy() == pytest.approx(zero.table["adjusted"].to_numpy())


def test_inputs_are_not_mutated(rng: np.random.Generator) -> None:
    frame = _staggered(rng)
    copy = frame.copy()
    _test(frame)
    pd.testing.assert_frame_equal(frame, copy)


def test_inputs_are_validated(rng: np.random.Generator) -> None:
    frame = _staggered(rng)
    with pytest.raises(ValidationError, match="DatetimeIndex"):
        _test(frame.reset_index(drop=True))
    with pytest.raises(ValidationError, match="at least one column"):
        _test(frame.iloc[:, :0])
    short = frame.copy()
    short["s0"] = np.nan
    short.iloc[:2, 0] = 1.0
    with pytest.raises(ValidationError, match="'s0' has 2 values"):
        _test(short)
    with pytest.raises(ValidationError, match="hac_lags"):
        _test(frame[["s0"]].iloc[:20], hac_lags=19)  # 19 values: the lags must be fewer
    with pytest.raises(ValidationError, match="zero variance"):
        _test(frame.assign(s0=frame["s0"].where(frame["s0"].isna(), 1.0)))
    with pytest.raises(ValidationError, match="min_rows"):
        _test(frame, min_rows=2)
    with pytest.raises(ValidationError, match="block_length"):
        _test(frame, block_length=0)
    with pytest.raises(ValidationError, match="alternative"):
        _test(frame, alternative="both")
    with pytest.raises(ValidationError, match="null"):
        _test(frame, null=math.nan)
    with pytest.raises(ValidationError, match="alpha"):
        _test(frame, alpha=1.0)
    with pytest.raises(ValidationError, match="n_resamples"):
        _test(frame, n_resamples=10)


# --------------------------------------------------------------------------- size
def test_size_under_the_null_with_staggered_windows() -> None:
    """Family-wise error rate at 10 % on correlated zero-mean columns with ragged windows."""
    rng = np.random.default_rng(13_4)
    n, columns, replications = 260, 8, 300
    windows = [(0, 200), (20, 220), (40, 260), (60, 200), (100, 260), (0, 120), (150, 260),
               (30, 130)]  # fmt: skip
    rejections = 0
    for _ in range(replications):
        common = rng.normal(0.0, 1.0, size=n)
        data = {}
        for j, (start, stop) in enumerate(windows[:columns]):
            values = math.sqrt(0.5) * common + math.sqrt(0.5) * rng.normal(0.0, 1.0, size=n)
            column = np.full(n, np.nan)
            column[start:stop] = values[start:stop]
            data[f"s{j}"] = column
        result = romano_wolf_panel_means(
            pd.DataFrame(data, index=_months(n)),
            null=0.0,
            alternative="two-sided",
            block_length=6,
            hac_lags=6,
            n_resamples=199,
            rng=rng,
            alpha=0.10,
        )
        rejections += bool(result.table["rejected"].any())
    share = rejections / replications
    assert 0.04 <= share <= 0.16, share
