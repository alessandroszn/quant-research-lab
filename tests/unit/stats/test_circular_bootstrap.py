"""Circular block bootstrap, natural block covariance, studentized p-values (design note 13.1).

Hand values:

- example 1: T = 5, b = 2, block starts (3, 4, 0) give rows (3, 4, 4, 0, 0);
- example 2: centred y = (1, -1, 2, 0, -2), b = 2: block sums 0, 2, -2, covariance 8 / 5 = 1.6;
- example 3: the same y with one Bartlett lag: gamma_0 = 2, gamma_1 = -0.6, long-run variance
  1.4, standard error of the mean sqrt(1.4 / 5) = 0.529150 (statsmodels: 0.52915026);
- example 5: statistic 2, draws (1, -2.5, 4, 0, -0.5): two-sided p = 3 / 6 = 0.5, greater
  2 / 6, less 5 / 6.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import statsmodels.api as sm

from qrlab.core.errors import ValidationError
from qrlab.stats._long_run import bartlett_covariance
from qrlab.stats.bootstrap import (
    _circular_rows,
    circular_block_bootstrap_indices,
    natural_block_covariance,
    studentized_bootstrap_pvalue,
)

Y = np.array([1.0, -1.0, 2.0, 0.0, -2.0])


# --------------------------------------------------------------------------- indices
def test_example_1_block_starts_to_rows() -> None:
    rows = _circular_rows(np.array([[3, 4, 0]]), n=5, block_length=2)
    assert rows.tolist() == [[3, 4, 4, 0, 0]]


def test_indices_shape_range_and_blocks(rng: np.random.Generator) -> None:
    idx = circular_block_bootstrap_indices(50, block_length=5, n_resamples=200, rng=rng)
    assert idx.shape == (200, 50)
    assert idx.min() >= 0
    assert idx.max() <= 49
    steps = (np.diff(idx, axis=1) % 50) == 1
    inside = np.ones(49, dtype=bool)
    inside[4::5] = False  # positions 4, 9, ... end a block
    assert steps[:, inside].all()  # every block is consecutive, wrapping around


def test_a_shorter_last_block_and_reproducibility() -> None:
    first = circular_block_bootstrap_indices(
        7, block_length=3, n_resamples=100, rng=np.random.default_rng(5)
    )
    again = circular_block_bootstrap_indices(
        7, block_length=3, n_resamples=100, rng=np.random.default_rng(5)
    )
    assert first.shape == (100, 7)
    assert np.array_equal(first, again)
    assert ((first[:, 6] - first[:, 5]) % 7 != 1).any()  # row 6 starts the third block


def test_block_length_one_is_the_iid_bootstrap(rng: np.random.Generator) -> None:
    idx = circular_block_bootstrap_indices(20, block_length=1, n_resamples=2000, rng=rng)
    counts = np.bincount(idx.ravel(), minlength=20) / idx.size
    assert np.allclose(counts, 1 / 20, atol=0.005)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"n": 1}, "at least 2 observations"),
        ({"block_length": 0}, "block_length"),
        ({"block_length": 26}, "block_length"),
        ({"block_length": 2.0}, "block_length"),
        ({"n_resamples": 99}, "n_resamples"),
        ({"rng": 1}, "rng must be"),
    ],
)
def test_index_refusals(kwargs: dict[str, object], message: str) -> None:
    settings: dict[str, object] = {
        "n": 50, "block_length": 5, "n_resamples": 100, "rng": np.random.default_rng(0),
    }  # fmt: skip
    settings.update(kwargs)
    n = settings.pop("n")
    with pytest.raises(ValidationError, match=message):
        circular_block_bootstrap_indices(n, **settings)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- natural covariance
def test_example_2_natural_covariance() -> None:
    psi = natural_block_covariance(Y.reshape(5, 1), block_length=2)
    assert psi.shape == (1, 1)
    assert psi[0, 0] == pytest.approx(1.6, abs=1e-15)


def test_natural_covariance_is_ledoit_wolfs_when_b_divides_t(rng: np.random.Generator) -> None:
    y = rng.normal(size=(12, 3))
    y -= y.mean(axis=0)
    zeta = y.reshape(4, 3, 3).sum(axis=1) / math.sqrt(3)  # l = 4 blocks of b = 3
    expected = zeta.T @ zeta / 4
    assert natural_block_covariance(y, block_length=3) == pytest.approx(expected, abs=1e-14)
    # b = 1: the plain covariance of the centred rows
    assert natural_block_covariance(y, block_length=1) == pytest.approx(y.T @ y / 12, abs=1e-14)


def test_natural_covariance_on_a_batch(rng: np.random.Generator) -> None:
    y = rng.normal(size=(4, 10, 2))
    batch = natural_block_covariance(y, block_length=3)
    assert batch.shape == (4, 2, 2)
    for i in range(4):
        assert batch[i] == pytest.approx(natural_block_covariance(y[i], block_length=3))


def test_natural_covariance_refusals() -> None:
    with pytest.raises(ValidationError, match="rows and columns"):
        natural_block_covariance(Y, block_length=2)
    with pytest.raises(ValidationError, match="block_length"):
        natural_block_covariance(Y.reshape(5, 1), block_length=0)


# --------------------------------------------------------------------------- Bartlett HAC
def test_example_3_bartlett_long_run_variance() -> None:
    psi = bartlett_covariance(Y.reshape(5, 1), lags=1)
    assert psi[0, 0] == pytest.approx(1.4, abs=1e-15)
    assert math.sqrt(psi[0, 0] / 5) == pytest.approx(0.529150, abs=1e-6)
    assert bartlett_covariance(Y.reshape(5, 1), lags=0)[0, 0] == pytest.approx(2.0)


@pytest.mark.parametrize("lags", [0, 1, 4])
def test_bartlett_against_statsmodels(lags: int, rng: np.random.Generator) -> None:
    y = rng.standard_t(5, size=120) + 0.3
    fit = sm.OLS(y, np.ones(len(y))).fit(
        cov_type="HAC", cov_kwds={"maxlags": lags, "use_correction": False}
    )
    centred = (y - y.mean()).reshape(-1, 1)
    se = math.sqrt(bartlett_covariance(centred, lags=lags)[0, 0] / len(y))
    assert se == pytest.approx(float(fit.bse[0]), rel=1e-10)


# --------------------------------------------------------------------------- p-values
@pytest.mark.parametrize(
    ("alternative", "expected"), [("two-sided", 0.5), ("greater", 2 / 6), ("less", 5 / 6)]
)
def test_example_5_studentized_pvalue(alternative: str, expected: float) -> None:
    draws = np.array([1.0, -2.5, 4.0, 0.0, -0.5])
    assert studentized_bootstrap_pvalue(2.0, draws, alternative=alternative) == pytest.approx(
        expected
    )


def test_pvalue_refusals() -> None:
    with pytest.raises(ValidationError, match="alternative"):
        studentized_bootstrap_pvalue(1.0, np.zeros(3), alternative="both")
    with pytest.raises(ValidationError, match="finite"):
        studentized_bootstrap_pvalue(float("nan"), np.zeros(3), alternative="less")
    with pytest.raises(ValidationError, match="finite"):
        studentized_bootstrap_pvalue(1.0, np.array([0.0, np.inf]), alternative="less")
    with pytest.raises(ValidationError, match="one-dimensional"):
        studentized_bootstrap_pvalue(1.0, np.zeros((2, 2)), alternative="less")
