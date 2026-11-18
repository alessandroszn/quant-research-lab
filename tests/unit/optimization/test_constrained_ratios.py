"""Maximum Sharpe and maximum diversification under bounds and groups (design note 14.5b).

Hand-calculated cases on two uncorrelated assets, a brute-force grid on three, and the
unconstrained path left exactly as it was.
"""

from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import optimize

from qrlab.core.errors import ValidationError
from qrlab.optimization import Constraints, maximum_diversification, maximum_sharpe
from qrlab.risk import CovarianceEstimate

NAMES = ["a", "b"]
# Two uncorrelated assets: volatilities 20 % and 10 %.
TWO = CovarianceEstimate(
    pd.DataFrame([[0.04, 0.0], [0.0, 0.01]], index=NAMES, columns=NAMES), "sample", 60, 0
)
MU = pd.Series({"a": 0.04, "b": 0.02})


def _constraints(
    bounds: dict[str, tuple[float, float]] | None = None,
    groups: dict[str, tuple[tuple[str, ...], float, float]] | None = None,
    *,
    long_only: bool = True,
    turnover: float | None = None,
    current: pd.Series | None = None,
) -> Constraints:
    return Constraints(
        long_only=long_only,
        bounds=bounds or {},
        groups=groups or {},
        turnover=turnover,
        current=current,
    )


def test_maximum_sharpe_with_a_bound_by_hand() -> None:
    # Unconstrained: w is proportional to inverse(Sigma) mu = (0.04/0.04, 0.02/0.01) = (1, 2),
    # so w = (1/3, 2/3) and the squared Sharpe ratio is mu' inverse(Sigma) mu = 0.04 + 0.04.
    free = maximum_sharpe(MU, TWO)
    assert free.weights.to_numpy() == pytest.approx([1 / 3, 2 / 3], abs=1e-7)
    assert free.objective == pytest.approx(math.sqrt(0.08), abs=1e-9)
    # With a at least 50 %, the bound binds: w = (0.5, 0.5),
    # Sharpe = 0.03 / sqrt(0.25 * 0.04 + 0.25 * 0.01) = 0.03 / sqrt(0.0125) = 0.268328.
    bound = maximum_sharpe(MU, TWO, constraints=_constraints({"a": (0.5, 1.0)}))
    assert bound.weights.to_numpy() == pytest.approx([0.5, 0.5], abs=1e-8)
    assert bound.objective == pytest.approx(0.03 / math.sqrt(0.0125), abs=1e-9)
    assert bound.active == ("a",)
    assert bound.inputs["constraints"] == "long-only, fully invested, 1 asset bounds"
    assert bound.method == "maximum_sharpe"


def test_maximum_sharpe_with_a_group_by_hand() -> None:
    # b at most 60 %: w = (0.4, 0.6), mu'w = 0.016 + 0.012 = 0.028,
    # variance 0.16 * 0.04 + 0.36 * 0.01 = 0.01, so Sharpe = 0.028 / 0.1 = 0.28.
    result = maximum_sharpe(MU, TWO, constraints=_constraints(groups={"g": (("b",), 0.0, 0.6)}))
    assert result.weights.to_numpy() == pytest.approx([0.4, 0.6], abs=1e-8)
    assert result.objective == pytest.approx(0.28, abs=1e-9)
    assert result.weights.sum() == pytest.approx(1.0, abs=1e-12)


def test_maximum_diversification_with_a_bound_by_hand() -> None:
    # The diversification ratio is the Sharpe ratio with mu = sigma: unconstrained,
    # inverse(Sigma) sigma = (0.2/0.04, 0.1/0.01) = (5, 10), w = (1/3, 2/3), ratio sqrt(2).
    free = maximum_diversification(TWO)
    assert free.weights.to_numpy() == pytest.approx([1 / 3, 2 / 3], abs=1e-7)
    assert free.objective == pytest.approx(math.sqrt(2.0), abs=1e-9)
    # With a at least 50 %: w = (0.5, 0.5), ratio 0.15 / sqrt(0.0125) = 1.341641.
    bound = maximum_diversification(TWO, constraints=_constraints({"a": (0.5, 1.0)}))
    assert bound.weights.to_numpy() == pytest.approx([0.5, 0.5], abs=1e-8)
    assert bound.objective == pytest.approx(0.15 / math.sqrt(0.0125), abs=1e-9)
    assert bound.inputs["diversification_ratio"] == pytest.approx(bound.objective)
    assert bound.method == "maximum_diversification"
    assert bound.active == ("a",)


def test_a_bound_that_does_not_bind_gives_the_unconstrained_answer() -> None:
    loose = _constraints({"a": (0.0, 0.9)}, {"g": (("a", "b"), 0.0, 1.0)})
    assert maximum_sharpe(MU, TWO, constraints=loose).weights.to_numpy() == pytest.approx(
        maximum_sharpe(MU, TWO).weights.to_numpy(), abs=1e-7
    )
    assert maximum_diversification(TWO, constraints=loose).weights.to_numpy() == pytest.approx(
        maximum_diversification(TWO).weights.to_numpy(), abs=1e-7
    )


def test_plain_long_only_constraints_take_the_unconstrained_path_exactly() -> None:
    plain = _constraints()
    for got, want in (
        (maximum_sharpe(MU, TWO, constraints=plain), maximum_sharpe(MU, TWO)),
        (maximum_diversification(TWO, constraints=plain), maximum_diversification(TWO)),
    ):
        pd.testing.assert_series_equal(got.weights, want.weights)
        assert got.objective == want.objective
        assert got.iterations == want.iterations


def _grid_best(
    mu: np.ndarray, sigma: np.ndarray, ok: object, step: float = 0.005
) -> tuple[float, np.ndarray]:
    best, where = -math.inf, np.zeros(3)
    ticks = np.arange(0.0, 1.0 + step / 2, step)
    for x, y in itertools.product(ticks, ticks):
        if x + y > 1.0 + 1e-12:
            continue
        w = np.array([x, y, 1.0 - x - y])
        if not ok(w):  # type: ignore[operator]
            continue
        ratio = float(w @ mu / math.sqrt(w @ sigma @ w))
        if ratio > best:
            best, where = ratio, w
    return best, where


def test_three_assets_against_a_grid(rng: np.random.Generator) -> None:
    names = ["x", "y", "z"]
    loadings = rng.normal(size=(3, 3)) * 0.1
    sigma = loadings @ loadings.T + np.diag([0.01, 0.02, 0.015])
    cov = CovarianceEstimate(pd.DataFrame(sigma, index=names, columns=names), "sample", 60, 0)
    mu = np.array([0.05, 0.03, 0.04])
    constraints = _constraints({"x": (0.1, 0.4)}, {"yz": (("y", "z"), 0.6, 0.9)})

    def ok(w: np.ndarray) -> bool:
        return bool(0.1 - 1e-12 <= w[0] <= 0.4 + 1e-12 and 0.6 - 1e-12 <= w[1] + w[2] <= 0.9)

    result = maximum_sharpe(pd.Series(mu, index=names), cov, constraints=constraints)
    best, where = _grid_best(mu, sigma, ok)
    assert ok(result.weights.to_numpy())
    # The solver is at least as good as the best grid point, and close to it.
    assert result.objective >= best - 1e-12
    assert result.objective == pytest.approx(best, rel=1e-3)
    assert result.weights.to_numpy() == pytest.approx(where, abs=0.02)
    vol = np.sqrt(np.diag(sigma))
    div = maximum_diversification(cov, constraints=constraints)
    best_div, _ = _grid_best(vol, sigma, ok)
    assert ok(div.weights.to_numpy())
    assert div.objective >= best_div - 1e-12
    assert div.objective == pytest.approx(best_div, rel=1e-3)


@pytest.mark.parametrize(
    ("constraints", "message"),
    [
        (_constraints(long_only=False), "long-only"),
        (
            _constraints(turnover=0.1, current=pd.Series({"a": 0.5, "b": 0.5})),
            "turnover",
        ),
        (_constraints({"a": (0.0, 0.1), "b": (0.0, 0.1)}), "infeasible"),
        (_constraints({"a": (0.0, 0.0)}, {"g": (("b",), 1.0, 1.0)}), "positive"),
    ],
)
def test_refusals(constraints: Constraints, message: str) -> None:
    mu = pd.Series({"a": 0.05, "b": -0.02})
    with pytest.raises(ValidationError, match=message):
        maximum_sharpe(mu, TWO, constraints=constraints)


def test_bounds_on_unknown_assets_are_refused() -> None:
    with pytest.raises(ValidationError, match="unknown assets"):
        maximum_diversification(TWO, constraints=_constraints({"c": (0.0, 0.5)}))


def test_a_solver_failure_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    real = optimize.minimize

    def failing(*args: Any, **kwargs: Any) -> Any:
        result = real(*args, **kwargs)
        result.success, result.message = False, "made to fail"
        return result

    monkeypatch.setattr(optimize, "minimize", failing)
    with pytest.raises(ValidationError, match="optimisation failed: made to fail"):
        maximum_sharpe(MU, TWO, constraints=_constraints({"a": (0.5, 1.0)}))
