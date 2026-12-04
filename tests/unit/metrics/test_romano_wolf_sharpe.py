"""Romano-Wolf on Sharpe ratios against a benchmark (design note 13.1, step 13.1b).

Each column's estimate and standard error are 13.1a's (``sharpe_difference_hac``, whose hand
value is example 4); with one column the whole test is 13.1a's single test with the same seed.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from qrlab.core.errors import AlignmentError, ValidationError
from qrlab.metrics import romano_wolf_sharpe, sharpe_difference_hac
from qrlab.metrics.errors import UndefinedMetricError
from qrlab.metrics.sharpe_inference import sharpe_difference_studentized_bootstrap
from qrlab.stats import RomanoWolfTest


def _index(n: int) -> pd.DatetimeIndex:
    return pd.date_range("2000-01-31", periods=n, freq="ME")


def _test(
    returns: pd.DataFrame,
    benchmark: pd.Series,
    *,
    alternative: str = "two-sided",
    null: float = 0.0,
    block_length: int = 5,
    hac_lags: int = 4,
    n_resamples: int = 499,
    seed: int = 7,
    alpha: float = 0.05,
) -> RomanoWolfTest:
    return romano_wolf_sharpe(
        returns,
        benchmark,
        null=null,
        alternative=alternative,
        block_length=block_length,
        hac_lags=hac_lags,
        n_resamples=n_resamples,
        rng=np.random.default_rng(seed),
        alpha=alpha,
    )


def _strategies(
    rng: np.random.Generator, n: int, gaps: list[float]
) -> tuple[pd.DataFrame, pd.Series]:
    z = rng.normal(0.0, 1.0, n)
    benchmark = pd.Series(0.04 * (0.1 + z), index=_index(n), name="bench")
    columns = {}
    for j, gap in enumerate(gaps):
        own = 0.5 * z + math.sqrt(0.75) * rng.normal(0.0, 1.0, n)
        columns[f"s{j}"] = 0.04 * (0.1 + gap + own)
    return pd.DataFrame(columns, index=_index(n)), benchmark


def test_each_statistic_is_the_hac_tests(rng: np.random.Generator) -> None:
    returns, benchmark = _strategies(rng, 180, [0.0, 0.2, 0.4])
    result = _test(returns, benchmark)
    for label in returns.columns:
        hac = sharpe_difference_hac(returns[label], benchmark, hac_lags=4)
        assert result.table.loc[label, "estimate"] == hac.difference
        assert result.table.loc[label, "standard_error"] == hac.standard_error
    assert result.method == "romano_wolf_sharpe"
    assert (result.n, result.n_resamples, result.null) == (180, 499, 0.0)


@pytest.mark.parametrize("alternative", ["two-sided", "greater", "less"])
def test_one_column_is_the_single_test(rng: np.random.Generator, alternative: str) -> None:
    returns, benchmark = _strategies(rng, 120, [0.15])
    many = _test(returns, benchmark, alternative=alternative, null=0.05, seed=13)
    single = sharpe_difference_studentized_bootstrap(
        returns["s0"],
        benchmark,
        alternative=alternative,
        null=0.05,
        block_length=5,
        hac_lags=4,
        n_resamples=499,
        rng=np.random.default_rng(13),
    )
    row = many.table.loc["s0"]
    assert row["statistic"] == single.statistic
    assert row["pvalue"] == single.pvalue
    assert row["adjusted"] == single.pvalue


def test_the_resamples_are_chunked_without_changing_anything(
    rng: np.random.Generator, monkeypatch: pytest.MonkeyPatch
) -> None:
    import qrlab.metrics.sharpe_inference as module

    returns, benchmark = _strategies(rng, 100, [0.0, 0.3])
    whole = _test(returns, benchmark).table
    monkeypatch.setattr(module, "_CHUNK_CELLS", 3 * 100)  # three resamples per chunk
    pd.testing.assert_frame_equal(_test(returns, benchmark).table, whole)


def test_a_clear_winner_is_found(rng: np.random.Generator) -> None:
    returns, benchmark = _strategies(rng, 240, [0.0, 0.0, 0.8, 0.0])
    result = _test(returns, benchmark, alternative="greater")
    assert result.table["rejected"].tolist() == [False, False, True, False]
    assert (result.table["adjusted"] >= result.table["pvalue"]).all()


def test_refusals(rng: np.random.Generator) -> None:
    returns, benchmark = _strategies(rng, 6, [0.0, 0.1])
    with pytest.raises(ValidationError, match="alternative"):
        _test(returns, benchmark, alternative="up", block_length=2, hac_lags=1)
    with pytest.raises(ValidationError, match="null"):
        _test(returns, benchmark, null=math.inf, block_length=2, hac_lags=1)
    with pytest.raises(ValidationError, match="block_length"):
        _test(returns, benchmark, block_length=4, hac_lags=1)
    with pytest.raises(ValidationError, match="hac_lags"):
        _test(returns, benchmark, block_length=2, hac_lags=6)
    with pytest.raises(ValidationError, match="alpha"):
        _test(returns, benchmark, block_length=2, hac_lags=1, alpha=1.5)
    with pytest.raises(ValidationError, match="at least one column"):
        _test(returns.iloc[:, :0], benchmark, block_length=2, hac_lags=1)
    with pytest.raises(AlignmentError):
        _test(returns, benchmark.iloc[1:], block_length=2, hac_lags=1)
    with pytest.raises(UndefinedMetricError, match="at least 3"):
        _test(returns.iloc[:2], benchmark.iloc[:2], block_length=1, hac_lags=1)
    with pytest.raises(UndefinedMetricError, match="column 's1' is identical to the benchmark"):
        _test(returns.assign(s1=benchmark), benchmark, block_length=2, hac_lags=1)
    with pytest.raises(UndefinedMetricError, match=r"column 's0'.*zero variance"):
        _test(returns.assign(s0=0.01), benchmark, block_length=2, hac_lags=1)


def test_a_resample_with_zero_variance_names_the_column() -> None:
    index = _index(6)
    returns = pd.DataFrame(
        {
            "flat": [0.01, 0.01, 0.01, 0.02, 0.02, 0.02],
            "ok": [0.02, 0.0, -0.01, 0.01, 0.03, -0.02],
        },
        index=index,
    )
    benchmark = pd.Series([0.01, -0.02, 0.03, 0.0, 0.01, 0.02], index=index)
    with pytest.raises(UndefinedMetricError, match="column 'flat': a resample"):
        _test(returns, benchmark, block_length=3, hac_lags=1, n_resamples=200)
