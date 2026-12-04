"""Romano and Wolf's stepdown: the generic step and the means (design note 13.1, step 13.1b).

Hand values:

- Example 6: t = (A 3.0, B 2.0, C 0.5) with four draws gives adjusted p-values (0.4, 0.6, 0.6);
  the single p-values are (0.4, 0.4, 0.6).
- Example 8: x = (2, 0, 3, 1, -1), null 0, one lag: t = 1 / 0.529150 = 1.889822; the resample
  rows (3, 4, 4, 0, 0) with b = 2 give (1, -1, -1, 2, 2), block sums -1.2, -0.2 and 1.4,
  Psi* = 0.688, s* = 0.370945 and t* = (0.6 - 1) / 0.370945 = -1.078328.
- Example 9: tied statistics (A 2.0, B 2.0), draws A (1.0, 3.0) and B (2.5, 0.0), give (1, 1)
  in either order.
- Example 10: example 6 negated with ``"less"``, or with B's signs flipped and
  ``"two-sided"``, gives the same (0.4, 0.6, 0.6).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from arch.bootstrap import StepM

from qrlab.core.errors import AlignmentError, ValidationError
from qrlab.stats import (
    RomanoWolfTest,
    StepdownResult,
    adjust_pvalues,
    circular_block_bootstrap_indices,
    natural_block_covariance,
    romano_wolf,
    romano_wolf_means,
    studentized_bootstrap_pvalue,
)
from qrlab.stats._long_run import bartlett_covariance
from qrlab.stats.multiple_testing import Correction, _mean_parts

EXAMPLE_6 = pd.Series({"A": 3.0, "B": 2.0, "C": 0.5})
DRAWS_6 = pd.DataFrame(
    [[1.0, 2.5, 0.2], [3.5, 0.1, 0.3], [0.5, 0.4, 0.6], [2.2, 1.9, 2.1]], columns=["A", "B", "C"]
)


def _series(values: np.ndarray) -> pd.Series:
    return pd.Series(values, index=pd.date_range("2000-01-31", periods=len(values), freq="ME"))


def _frame(values: np.ndarray, columns: list[str] | None = None) -> pd.DataFrame:
    labels = columns or [f"s{j}" for j in range(values.shape[1])]
    index = pd.date_range("2000-01-31", periods=len(values), freq="ME")
    return pd.DataFrame(values, index=index, columns=labels)


def _means(
    returns: pd.DataFrame,
    *,
    alternative: str = "two-sided",
    null: float = 0.0,
    block_length: int = 5,
    hac_lags: int = 4,
    n_resamples: int = 499,
    seed: int = 7,
    alpha: float = 0.05,
) -> RomanoWolfTest:
    return romano_wolf_means(
        returns,
        null=null,
        alternative=alternative,
        block_length=block_length,
        hac_lags=hac_lags,
        n_resamples=n_resamples,
        rng=np.random.default_rng(seed),
        alpha=alpha,
    )


# --------------------------------------------------------------------------- the generic step
def test_example_6_by_hand() -> None:
    result = romano_wolf(EXAMPLE_6, DRAWS_6, alternative="greater", alpha=0.5)
    assert isinstance(result, StepdownResult)
    np.testing.assert_allclose(result.adjusted.to_numpy(), [0.4, 0.6, 0.6], atol=1e-15)
    np.testing.assert_allclose(result.pvalues.to_numpy(), [0.4, 0.4, 0.6], atol=1e-15)
    assert result.rejected.tolist() == [True, False, False]
    assert list(result.adjusted.index) == ["A", "B", "C"]
    assert (result.alternative, result.alpha, result.n_resamples) == ("greater", 0.5, 4)
    # Holm on the same single p-values gives 1, 1 and 1 (the note's comparison).
    holm = adjust_pvalues(result.pvalues, method=Correction.HOLM, alpha=0.5)
    np.testing.assert_allclose(holm.adjusted.to_numpy(), [1.0, 1.0, 1.0])


def test_the_input_order_does_not_matter() -> None:
    order = ["C", "A", "B"]
    result = romano_wolf(EXAMPLE_6[order], DRAWS_6[order], alternative="greater", alpha=0.5)
    assert result.adjusted.to_dict() == pytest.approx({"A": 0.4, "B": 0.6, "C": 0.6})
    assert list(result.adjusted.index) == order


@pytest.mark.parametrize("order", [["A", "B"], ["B", "A"]])
def test_example_9_ties(order: list[str]) -> None:
    statistics = pd.Series({"A": 2.0, "B": 2.0})[order]
    draws = pd.DataFrame({"A": [1.0, 3.0], "B": [2.5, 0.0]})[order]
    result = romano_wolf(statistics, draws, alternative="greater", alpha=0.05)
    assert result.adjusted.to_dict() == pytest.approx({"A": 1.0, "B": 1.0})


def test_example_10_the_direction() -> None:
    less = romano_wolf(-EXAMPLE_6, -DRAWS_6, alternative="less", alpha=0.5)
    np.testing.assert_allclose(less.adjusted.to_numpy(), [0.4, 0.6, 0.6], atol=1e-15)
    flipped = DRAWS_6.copy()
    flipped["B"] = -flipped["B"]
    statistics = pd.Series({"A": 3.0, "B": -2.0, "C": 0.5})
    both = romano_wolf(statistics, flipped, alternative="two-sided", alpha=0.5)
    np.testing.assert_allclose(both.adjusted.to_numpy(), [0.4, 0.6, 0.6], atol=1e-15)
    # The statistics are reported as given, not turned.
    assert both.statistics.tolist() == [3.0, -2.0, 0.5]


@pytest.mark.parametrize("alternative", ["two-sided", "greater", "less"])
def test_the_single_pvalues_are_the_studentized_tests(
    rng: np.random.Generator, alternative: str
) -> None:
    statistics = pd.Series(rng.normal(0.0, 2.0, 4), index=list("abcd"))
    draws = pd.DataFrame(rng.normal(0.0, 1.0, (199, 4)), columns=list("abcd"))
    result = romano_wolf(statistics, draws, alternative=alternative, alpha=0.05)
    for label in statistics.index:
        single = studentized_bootstrap_pvalue(
            float(statistics[label]), draws[label].to_numpy(), alternative=alternative
        )
        assert result.pvalues[label] == single


def test_identical_columns_are_one_test(rng: np.random.Generator) -> None:
    # Example 7, first limit: the same statistic and draws S times give the single p-value.
    column = rng.normal(0.0, 1.0, 299)
    draws = pd.DataFrame({"a": column, "b": column, "c": column})
    statistics = pd.Series({"a": 1.7, "b": 1.7, "c": 1.7})
    result = romano_wolf(statistics, draws, alternative="greater", alpha=0.05)
    np.testing.assert_array_equal(result.adjusted.to_numpy(), result.pvalues.to_numpy())


def test_independent_columns_approach_sidak(rng: np.random.Generator) -> None:
    # Example 7, second limit: five independent N(0, 1) draws, all statistics 2.0. The first
    # step's p-value is close to 1 - (1 - p)^5 with p = P(Z >= 2).
    draws = pd.DataFrame(rng.normal(0.0, 1.0, (20_000, 5)), columns=list("abcde"))
    statistics = pd.Series(2.0, index=list("abcde"))
    result = romano_wolf(statistics, draws, alternative="greater", alpha=0.05)
    p = 0.5 * math.erfc(2.0 / math.sqrt(2.0))
    assert result.adjusted.max() == pytest.approx(1.0 - (1.0 - p) ** 5, abs=0.01)


def _algorithm_3_1(t: np.ndarray, draws: np.ndarray, alpha: float) -> set[int]:
    """Romano and Wolf (2005), Algorithm 3.1, as a plain loop with the (1 + count) rule."""
    active = list(range(len(t)))
    rejected: set[int] = set()
    while active:
        maxima = draws[:, active].max(axis=1)
        new = {j for j in active if (1 + int(np.sum(maxima >= t[j]))) / (len(draws) + 1) <= alpha}
        if not new:
            break
        rejected |= new
        active = [j for j in active if j not in new]
    return rejected


@pytest.mark.parametrize("alpha", [0.05, 0.10])
def test_two_routes_reject_the_same_set(rng: np.random.Generator, alpha: float) -> None:
    for _ in range(50):
        s = int(rng.integers(2, 9))
        t = rng.normal(1.5, 1.5, s)
        mixing = rng.normal(0.0, 1.0, (s, s))
        draws = rng.normal(0.0, 1.0, (199, s)) @ mixing / math.sqrt(s)
        labels = [f"h{j}" for j in range(s)]
        result = romano_wolf(
            pd.Series(t, index=labels),
            pd.DataFrame(draws, columns=labels),
            alternative="greater",
            alpha=alpha,
        )
        by_pvalues = {j for j in range(s) if result.rejected.iloc[j]}
        assert by_pvalues == _algorithm_3_1(t, draws, alpha)


def test_the_generic_step_refuses() -> None:
    with pytest.raises(ValidationError, match="alternative"):
        romano_wolf(EXAMPLE_6, DRAWS_6, alternative="up", alpha=0.05)
    with pytest.raises(ValidationError, match="alpha"):
        romano_wolf(EXAMPLE_6, DRAWS_6, alternative="greater", alpha=1.0)
    with pytest.raises(ValidationError, match="same labels in the same order"):
        romano_wolf(EXAMPLE_6, DRAWS_6[["B", "A", "C"]], alternative="greater", alpha=0.05)
    with pytest.raises(ValidationError, match="same labels in the same order"):
        romano_wolf(EXAMPLE_6, DRAWS_6[["A", "B"]], alternative="greater", alpha=0.05)
    with pytest.raises(ValidationError, match="non-empty"):
        romano_wolf(EXAMPLE_6.iloc[:0], DRAWS_6.iloc[:, :0], alternative="greater", alpha=0.05)
    with pytest.raises(ValidationError, match="at least one row"):
        romano_wolf(EXAMPLE_6, DRAWS_6.iloc[:0], alternative="greater", alpha=0.05)
    with pytest.raises(ValidationError, match="unique"):
        romano_wolf(
            pd.Series([1.0, 2.0], index=["a", "a"]),
            pd.DataFrame([[0.0, 0.0]], columns=["a", "a"]),
            alternative="greater",
            alpha=0.05,
        )
    with pytest.raises(ValidationError, match="finite"):
        romano_wolf(
            pd.Series({"A": 3.0, "B": math.nan, "C": 0.5}),
            DRAWS_6,
            alternative="greater",
            alpha=0.05,
        )
    with pytest.raises(ValidationError, match="finite"):
        romano_wolf(EXAMPLE_6, DRAWS_6.replace(0.5, math.inf), alternative="greater", alpha=0.05)
    with pytest.raises(ValidationError, match="Series"):
        romano_wolf(EXAMPLE_6.to_numpy(), DRAWS_6, alternative="greater", alpha=0.05)  # type: ignore[arg-type]
    with pytest.raises(ValidationError, match="DataFrame"):
        romano_wolf(EXAMPLE_6, DRAWS_6.to_numpy(), alternative="greater", alpha=0.05)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- the means
def test_example_8_the_statistic_and_one_draw() -> None:
    x = np.array([2.0, 0.0, 3.0, 1.0, -1.0])
    mean, error, draws = _mean_parts(
        x, np.array([[3, 4, 4, 0, 0]]), block_length=2, hac_lags=1, name="x"
    )
    assert mean == 1.0
    assert error == pytest.approx(0.529150262, abs=1e-9)
    assert mean / error == pytest.approx(1.889822365, abs=1e-9)
    assert draws == pytest.approx([-1.078327732], abs=1e-9)


def test_the_means_parts_match_the_shared_helpers(rng: np.random.Generator) -> None:
    x = rng.normal(0.1, 1.0, 60)
    indices = circular_block_bootstrap_indices(60, block_length=4, n_resamples=100, rng=rng)
    mean, error, draws = _mean_parts(x, indices, block_length=4, hac_lags=3, name="x")
    centred = (x - x.mean())[:, None]
    assert error == pytest.approx(math.sqrt(bartlett_covariance(centred, lags=3)[0, 0] / 60))
    resampled = x[indices]
    means = resampled.mean(axis=1)
    psi = natural_block_covariance((resampled - means[:, None])[..., None], block_length=4)
    np.testing.assert_allclose(draws, (means - mean) / np.sqrt(psi[:, 0, 0] / 60), rtol=1e-12)


def test_the_means_table(rng: np.random.Generator) -> None:
    returns = _frame(rng.normal(0.0, 1.0, (120, 3)) + np.array([0.5, 0.0, -0.1]))
    result = _means(returns)
    assert isinstance(result, RomanoWolfTest)
    assert list(result.table.columns) == [
        "estimate", "standard_error", "statistic", "pvalue", "adjusted", "rejected",
    ]  # fmt: skip
    assert list(result.table.index) == ["s0", "s1", "s2"]
    np.testing.assert_allclose(result.table["estimate"].to_numpy(), returns.mean().to_numpy())
    assert (result.table["adjusted"] >= result.table["pvalue"]).all()
    assert result.table.loc["s0", "rejected"]
    assert (result.alternative, result.null, result.block_length, result.hac_lags) == (
        "two-sided", 0.0, 5, 4,
    )  # fmt: skip
    assert (result.n_resamples, result.n, result.alpha) == (499, 120, 0.05)
    assert result.method == "romano_wolf_means"


def test_one_column_is_the_single_test(rng: np.random.Generator) -> None:
    returns = _frame(rng.normal(0.2, 1.0, (90, 1)))
    result = _means(returns, alternative="greater", null=0.1, seed=11)
    indices = circular_block_bootstrap_indices(
        90, block_length=5, n_resamples=499, rng=np.random.default_rng(11)
    )
    x = returns["s0"].to_numpy()
    mean, error, draws = _mean_parts(x, indices, block_length=5, hac_lags=4, name="s0")
    statistic = (mean - 0.1) / error
    single = studentized_bootstrap_pvalue(statistic, draws, alternative="greater")
    assert result.table.loc["s0", "statistic"] == statistic
    assert result.table.loc["s0", "pvalue"] == single
    assert result.table.loc["s0", "adjusted"] == single


def test_reproducible(rng: np.random.Generator) -> None:
    returns = _frame(rng.normal(0.0, 1.0, (80, 4)))
    pd.testing.assert_frame_equal(_means(returns).table, _means(returns).table)


def test_the_same_three_as_arch_stepm(rng: np.random.Generator) -> None:
    # Three clear means and five means of 0; StepM's "superior models" against zero losses
    # are the columns whose mean is above 0, compared as sets only.
    n = 240
    effects = np.array([0.6, 0.0, 0.7, 0.0, 0.0, 0.5, 0.0, 0.0])
    returns = _frame(rng.normal(0.0, 1.0, (n, 8)) + effects)
    ours = _means(returns, alternative="greater", n_resamples=999)
    found = set(ours.table.index[ours.table["rejected"]])
    step = StepM(
        np.zeros(n),
        -returns,
        size=0.05,
        block_size=5,
        reps=999,
        bootstrap="circular",
        studentize=True,
        seed=np.random.default_rng(3),
    )
    step.compute()
    assert found == {"s0", "s2", "s5"}
    assert set(step.superior_models) == found


def test_the_family_wise_error(rng: np.random.Generator) -> None:
    """Design note 13.1b: 200 null samples of five strategies, correlation 0.5, T = 120."""
    replications, n, s = 200, 120, 5
    root = np.linalg.cholesky(np.full((s, s), 0.5) + 0.5 * np.eye(s))
    any_rw = any_holm = 0
    for _ in range(replications):
        returns = _frame(rng.normal(0.0, 1.0, (n, s)) @ root.T)
        result = romano_wolf_means(
            returns,
            null=0.0,
            alternative="two-sided",
            block_length=5,
            hac_lags=4,
            n_resamples=499,
            rng=rng,
            alpha=0.05,
        )
        any_rw += bool(result.table["rejected"].any())
        holm = adjust_pvalues(result.table["pvalue"], method=Correction.HOLM, alpha=0.05)
        any_holm += bool(holm.rejected.any())
    rate = any_rw / replications
    print(f"family-wise error: Romano-Wolf {rate:.3f}, Holm {any_holm / replications:.3f}")
    assert 0.02 <= rate <= 0.09


def test_the_means_refuse(rng: np.random.Generator) -> None:
    returns = _frame(rng.normal(0.0, 1.0, (6, 2)))
    with pytest.raises(ValidationError, match="alternative"):
        _means(returns, alternative="both", block_length=2, hac_lags=1)
    with pytest.raises(ValidationError, match="null"):
        _means(returns, null=math.nan, block_length=2, hac_lags=1)
    with pytest.raises(ValidationError, match="block_length"):
        _means(returns, block_length=4, hac_lags=1)
    with pytest.raises(ValidationError, match="hac_lags"):
        _means(returns, block_length=2, hac_lags=6)
    with pytest.raises(ValidationError, match="hac_lags"):
        _means(returns, block_length=2, hac_lags=-1)
    with pytest.raises(ValidationError, match="n_resamples"):
        _means(returns, block_length=2, hac_lags=1, n_resamples=10)
    with pytest.raises(ValidationError, match="alpha"):
        _means(returns, block_length=2, hac_lags=1, alpha=0.0)
    with pytest.raises(ValidationError, match="at least one column"):
        _means(returns.iloc[:, :0], block_length=2, hac_lags=1)
    with pytest.raises(ValidationError, match="at least 3"):
        _means(returns.iloc[:2], block_length=1, hac_lags=1)
    with_nan = returns.copy()
    with_nan.iloc[2, 0] = math.nan
    with pytest.raises(ValidationError, match="NaN"):
        _means(with_nan, block_length=2, hac_lags=1)
    with pytest.raises(ValidationError, match="duplicated"):
        _means(_frame(returns.to_numpy(), ["a", "a"]), block_length=2, hac_lags=1)
    constant = returns.assign(s1=0.01)
    with pytest.raises(ValidationError, match=r"column 's1'.*zero variance"):
        _means(constant, block_length=2, hac_lags=1)


def test_a_resample_with_zero_variance_names_the_column() -> None:
    returns = _frame(
        np.column_stack(
            [[0.01, 0.01, 0.01, 0.02, 0.02, 0.02], [0.02, 0.0, -0.01, 0.01, 0.03, -0.02]]
        ),
        ["flat", "ok"],
    )
    with pytest.raises(ValidationError, match="a resample of column 'flat' has zero variance"):
        _means(returns, block_length=3, hac_lags=1, n_resamples=200)


def test_unsorted_index_is_refused(rng: np.random.Generator) -> None:
    returns = _frame(rng.normal(0.0, 1.0, (10, 2))).iloc[::-1]
    with pytest.raises((ValidationError, AlignmentError)):
        _means(returns, block_length=2, hac_lags=1)
