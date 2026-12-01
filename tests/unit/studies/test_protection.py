"""Study 5's statistics (design note ``docs/design/17.7-study-5-protection.md``).

Examples 1 to 6 are the note's hand calculations; the rest are edge cases and second routes.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from qrlab.core.errors import ValidationError
from qrlab.stats import Correction, adjust_pvalues
from qrlab.studies.protection import (
    HYPOTHESES,
    SERIES,
    bootstrap_pvalue,
    break_even,
    hypothesis_tests,
    max_drawdown,
    paired_quarters,
    roll_period_returns,
    sharpe_ratio,
    statistics,
    verdicts,
)


# ------------------------------------------------------------------ the hand examples
def test_example_1_a_roll_periods_return() -> None:
    out = roll_period_returns(np.array([0.02, -0.05, 0.01]), months=3)
    assert out.tolist() == pytest.approx([1.02 * 0.95 * 1.01 - 1], abs=1e-15)
    assert out[0] == pytest.approx(-0.02131, abs=1e-12)
    # trailing months that do not fill a period are left out
    assert roll_period_returns(np.array([0.1, 0.0, 0.0, 0.5]), months=3).tolist() == (
        pytest.approx([0.1])
    )
    with pytest.raises(ValidationError, match="at least one whole roll period"):
        roll_period_returns(np.array([0.1, 0.2]), months=3)


def test_example_2_the_bootstrap_pvalue() -> None:
    resampled = np.array([-2.0, -1.5, -0.5, 0.0, -1.0])
    assert bootstrap_pvalue(-1.0, resampled, null=0.0, side="below") == pytest.approx(1 / 3)
    assert bootstrap_pvalue(1.0, -resampled, null=0.0, side="above") == pytest.approx(1 / 3)
    # an estimate on the wrong side of the null: no evidence at all
    assert bootstrap_pvalue(1.0, resampled + 2.0, null=0.0, side="below") == 1.0
    with pytest.raises(ValidationError, match="side"):
        bootstrap_pvalue(1.0, resampled, null=0.0, side="sideways")


def test_example_3_holm_over_five() -> None:
    pvalues = {"H1": 0.001, "H2": 0.04, "H3": 0.03, "H4": 0.2, "H5": 0.01}
    out = verdicts(pvalues, alpha=0.05)
    assert out["adjusted"].to_dict() == pytest.approx(
        {"H1": 0.005, "H2": 0.09, "H3": 0.09, "H4": 0.2, "H5": 0.04}
    )
    assert out["supported"].to_dict() == {"H1": True, "H2": False, "H3": False, "H4": False,
                                           "H5": True}  # fmt: skip
    # the library's own Holm, a second route
    holm = adjust_pvalues(pd.Series(pvalues), method=Correction.HOLM, alpha=0.05)
    assert out["adjusted"].tolist() == holm.adjusted.tolist()


def test_example_4_the_sharpe_ratio() -> None:
    half = 0.04 / math.sqrt(2)  # two months whose standard deviation (ddof=1) is 4 %
    excess = np.array([0.005 + half, 0.005 - half])
    cash = np.array([0.001, 0.002])
    assert sharpe_ratio(excess + cash, cash) == pytest.approx(0.43301270, abs=1e-8)
    assert sharpe_ratio(excess + cash, cash) == pytest.approx(0.005 / 0.04 * math.sqrt(12))


def test_example_5_whole_quarters_keep_the_order_of_months() -> None:
    a, b = [0.10, -0.05, 0.02], [-0.20, 0.05, 0.05]
    assert max_drawdown(np.array(b + a)) == pytest.approx(-0.20, abs=1e-15)
    assert max_drawdown(np.array(a + b)) == pytest.approx(0.85272 / 1.1 - 1, abs=1e-15)
    assert max_drawdown(np.array(a + b)) == pytest.approx(-0.2248, abs=1e-12)
    assert np.prod(1 + np.array(a + b)) == pytest.approx(0.9401238, abs=1e-12)
    assert max_drawdown(np.array([0.01, 0.02])) == 0.0  # never below its peak
    assert np.asarray(max_drawdown(np.array([[0.1, -0.1], [-0.5, 0.0]]))).tolist() == pytest.approx(
        [-0.1, -0.5]
    )  # along the last axis


def test_example_6_the_break_even_by_bisection() -> None:
    found = break_even(lambda ratio: 0.01 - 0.008 * ratio, low=0.5, high=3.0, tolerance=1e-6)
    assert found == pytest.approx(1.25, abs=1e-6)
    rising = break_even(lambda ratio: ratio - 2.0, low=0.5, high=3.0, tolerance=1e-6)
    assert rising == pytest.approx(2.0, abs=1e-6)
    with pytest.raises(ValidationError, match="does not change sign"):
        break_even(lambda ratio: 1.0, low=0.5, high=3.0, tolerance=1e-6)
    with pytest.raises(ValidationError, match="low must be below high"):
        break_even(lambda ratio: ratio, low=3.0, high=0.5, tolerance=1e-6)
    assert break_even(lambda ratio: ratio - 0.5, low=0.5, high=3.0, tolerance=1e-6) == 0.5
    assert break_even(lambda ratio: ratio - 3.0, low=0.5, high=3.0, tolerance=1e-6) == 3.0
    # a root exactly at the first midpoint, (0.5 + 3.0) / 2, is returned at once
    assert break_even(lambda ratio: ratio - 1.75, low=0.5, high=3.0, tolerance=1e-6) == 1.75


# ------------------------------------------------------------------ the paired sample
def _series(months: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    unprotected = rng.normal(0.006, 0.045, months)
    put = np.maximum(unprotected, -0.05) - 0.01  # a floor that costs every month
    collar = np.clip(unprotected, -0.05, 0.03)
    cash = np.full(months, 0.001)
    return {"unprotected": unprotected, "put": put, "collar": collar, "cash": cash}


def test_the_paired_quarters(rng: np.random.Generator) -> None:
    series = _series(31, rng)  # ten whole quarters and one month left out
    sample = paired_quarters(series, months=3)
    assert sample.shape == (10, 3, 4)
    assert SERIES == ("unprotected", "put", "collar", "cash")
    assert sample[2, 1, SERIES.index("put")] == series["put"][7]
    with pytest.raises(ValidationError, match="the series"):
        paired_quarters({k: v for k, v in series.items() if k != "cash"}, months=3)
    with pytest.raises(ValidationError, match="same length"):
        paired_quarters({**series, "cash": series["cash"][:-1]}, months=3)
    with pytest.raises(ValidationError, match="finite"):
        paired_quarters({**series, "put": np.full(31, np.nan)}, months=3)


def test_the_statistics_by_hand(rng: np.random.Generator) -> None:
    series = _series(30, rng)
    sample = paired_quarters(series, months=3)
    values = statistics(sample)
    quarters = {k: roll_period_returns(v, months=3) for k, v in series.items()}
    assert values["H1"] == pytest.approx(np.mean(quarters["put"] - quarters["unprotected"]))
    assert values["H2"] == pytest.approx(
        np.std(series["put"], ddof=1) / np.std(series["unprotected"], ddof=1)
    )
    assert values["H3"] == pytest.approx(
        sharpe_ratio(series["put"], series["cash"])
        - sharpe_ratio(series["unprotected"], series["cash"])
    )
    assert values["H4"] == pytest.approx(
        max_drawdown(series["put"]) - max_drawdown(series["unprotected"])
    )
    assert values["H5"] == pytest.approx(np.mean(quarters["collar"] - quarters["put"]))
    # leading dimensions: one value per resample
    stacked = statistics(np.stack([sample, sample[::-1]]))
    first = np.asarray(stacked["H1"])
    assert first.shape == (2,)
    assert first[1] == pytest.approx(values["H1"])  # order does not move a mean
    assert [h.key for h in HYPOTHESES] == ["H1", "H2", "H3", "H4", "H5"]


def test_the_tests_on_a_clear_cost(rng: np.random.Generator) -> None:
    series = _series(300, rng)
    table = hypothesis_tests(
        paired_quarters(series, months=3), mean_block_length=4.0, n_resamples=999,
        rng=np.random.default_rng(1), alpha=0.05,
    )  # fmt: skip
    assert list(table.index) == ["H1", "H2", "H3", "H4", "H5"]
    assert list(table.columns) == ["statement", "estimate", "null", "side", "low", "high",
                                   "p_value", "adjusted", "supported"]  # fmt: skip
    h1 = table.to_dict(orient="index")["H1"]
    assert h1["estimate"] < 0
    assert h1["p_value"] == pytest.approx(1 / 1000)  # no resample crosses
    assert bool(h1["supported"])
    assert h1["low"] <= h1["estimate"] <= h1["high"]
    assert (table["adjusted"] >= table["p_value"]).all()
    again = hypothesis_tests(
        paired_quarters(series, months=3), mean_block_length=4.0, n_resamples=999,
        rng=np.random.default_rng(1), alpha=0.05,
    )  # fmt: skip
    pd.testing.assert_frame_equal(table, again)  # seeded: the same resamples


def test_no_difference_is_no_evidence(rng: np.random.Generator) -> None:
    series = _series(60, rng)
    same = {**series, "put": series["unprotected"], "collar": series["unprotected"]}
    table = hypothesis_tests(
        paired_quarters(same, months=3), mean_block_length=4.0, n_resamples=199,
        rng=np.random.default_rng(2), alpha=0.05,
    )  # fmt: skip
    assert table.loc["H1", "estimate"] == 0.0
    assert table.loc["H1", "p_value"] == 1.0
    assert not table["supported"].any()


def test_too_few_quarters(rng: np.random.Generator) -> None:
    with pytest.raises(ValidationError, match="at least 2 roll periods"):
        hypothesis_tests(
            paired_quarters(_series(5, rng), months=3), mean_block_length=4.0, n_resamples=99,
            rng=np.random.default_rng(3), alpha=0.05,
        )  # fmt: skip
