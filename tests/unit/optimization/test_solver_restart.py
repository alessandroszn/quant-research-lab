"""SLSQP stops in exit mode 8 or 9 are accepted only by a first-order (KKT) check (CI, 2026-12-02).

Regression for CI runs 46895886551 and 46940016794: SLSQP stopped the construction lab's maximum
Sharpe in mode 8 ("Positive directional derivative for linesearch") at its optimum, on Windows
and then, after one restart, again on Ubuntu, and the run was refused. Such a stop is now
accepted when the point meets every constraint and its KKT residual is small
(design note ``docs/design/ci-2026-12-portability.md``, addendum).

Hand cases on two uncorrelated assets with variances 0.04 and 0.01, minimising w'Σw with
w_a + w_b = 1, so the gradient is g = 2Σw = (0.08 w_a, 0.02 w_b):

- the minimum-variance weights are proportional to 1/variance, (25, 100) / 125 = (0.2, 0.8),
  where g = (0.016, 0.016) = 0.016 · (1, 1): the residual is 0;
- at (0.5, 0.5), g = (0.04, 0.01). The best multiple of (1, 1) is the mean, 0.025, which leaves
  (0.015, -0.015); divided by the largest gradient, 0.04, the residual is 0.375;
- with w_a >= 0.5 the bound binds at (0.5, 0.5): g = 0.01 · (1, 1) + 0.03 · (1, 0), a
  multiplier 0.03 >= 0 on the bound, so the residual is 0;
- with w_b >= 0.5 instead, (0.5, 0.5) would need g = 0.04 · (1, 1) - 0.03 · (0, 1), a negative
  multiplier: the bound does not hold the point there, so the residual stays 0.375;
- a cap w_b <= 0.5 enters as -(0, 1): g = 0.04 · (1, 1) + 0.03 · (-(0, 1)), residual 0; a cap
  w_a <= 0.5 would need g = 0.01 · (1, 1) - 0.03 · (-(1, 0)), a negative multiplier: 0.375.

The maximum Sharpe ratio with mu = (0.04, 0.02) is at Σ^-1 mu = (1, 2); with w_a >= 0.5 the
bound binds and the weights are (0.5, 0.5).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import optimize

from qrlab.core.errors import ValidationError
from qrlab.optimization import Constraints, maximum_sharpe, minimum_variance
from qrlab.optimization.constraints import _kkt_residual
from qrlab.risk import CovarianceEstimate

NAMES = ["a", "b"]
SIGMA = np.diag([0.04, 0.01])
TWO = CovarianceEstimate(pd.DataFrame(SIGMA, index=NAMES, columns=NAMES), "sample", 60, 0)
MU = pd.Series({"a": 0.04, "b": 0.02})
LONG_ONLY = Constraints(long_only=True, bounds={}, groups={}, turnover=None, current=None)
A_HALF = Constraints(
    long_only=True, bounds={"a": (0.5, 1.0)}, groups={}, turnover=None, current=None
)
MESSAGE = "Positive directional derivative for linesearch"
SUM_TO_ONE = [{"type": "eq", "fun": lambda w: w.sum() - 1.0, "jac": lambda w: np.ones(2)}]


def _gradient(w: np.ndarray) -> np.ndarray:
    return np.asarray(2.0 * SIGMA @ w, dtype=np.float64)


@pytest.mark.parametrize(
    ("point", "bounds", "expected"),
    [
        ((0.2, 0.8), [(0.0, None), (0.0, None)], 0.0),
        ((0.5, 0.5), [(0.0, None), (0.0, None)], 0.375),
        ((0.5, 0.5), [(0.5, 1.0), (0.0, None)], 0.0),
        ((0.5, 0.5), [(0.0, None), (0.5, 1.0)], 0.375),
        ((0.5, 0.5), [(0.0, None), (0.0, 0.5)], 0.0),
        ((0.5, 0.5), [(0.0, 0.5), (0.0, None)], 0.375),
    ],
    ids=[
        "optimum",
        "interior",
        "held-by-a-floor",
        "wrong-side-of-a-floor",
        "held-by-a-cap",
        "wrong-side-of-a-cap",
    ],
)
def test_the_first_order_residual_by_hand(
    point: tuple[float, float], bounds: list[tuple[float, float | None]], expected: float
) -> None:
    residual = _kkt_residual(np.array(point), _gradient, bounds, SUM_TO_ONE)
    assert residual == pytest.approx(expected, abs=1e-12)


def test_an_inequality_constraint_counts_only_when_active() -> None:
    # w_a - 0.5 >= 0 as a constraint function: active at (0.5, 0.5), as the bound above.
    floor = {"type": "ineq", "fun": lambda w: w[0] - 0.5, "jac": lambda w: np.array([1.0, 0.0])}
    bounds = [(0.0, None), (0.0, None)]
    at = _kkt_residual(np.array([0.5, 0.5]), _gradient, bounds, [*SUM_TO_ONE, floor])
    assert at == pytest.approx(0.0, abs=1e-12)
    # At (0.6, 0.4) it is slack, and g = (0.048, 0.008) leaves (0.02, -0.02) / 0.048.
    off = _kkt_residual(np.array([0.6, 0.4]), _gradient, bounds, [*SUM_TO_ONE, floor])
    assert off == pytest.approx(0.02 / 0.048, abs=1e-12)


def test_without_constraints_any_gradient_is_the_residual() -> None:
    # Nothing can balance g = (0.016, 0.004) at (0.2, 0.2): the residual is g / 0.016.
    residual = _kkt_residual(np.array([0.2, 0.2]), _gradient, [(None, None), (None, None)], [])
    assert residual == 1.0


def test_a_zero_gradient_is_stationary() -> None:
    residual = _kkt_residual(np.zeros(2), lambda w: np.zeros(2), [(None, None), (None, None)], [])
    assert residual == 0.0


class _Stub:
    """Run the real SLSQP, then report ``status`` at ``point`` (the optimum when None)."""

    def __init__(self, status: int, point: tuple[float, ...] | None = None) -> None:
        self.real = optimize.minimize
        self.status = status
        self.point = point
        self.calls = 0

    def __call__(self, fun: Any, x0: Any, **kwargs: Any) -> Any:
        self.calls += 1
        result = self.real(fun, x0, **kwargs)
        if self.point is not None:
            result.x = np.array(self.point, dtype=float)
        result.status, result.success = self.status, False
        result.message = MESSAGE if self.status == 8 else "Iteration limit reached"
        return result


@pytest.mark.parametrize("status", [8, 9])
def test_a_stop_at_the_optimum_is_accepted_and_recorded(
    monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    plain = minimum_variance(TWO, LONG_ONLY)
    assert not plain.verified_stop
    stub = _Stub(status)
    monkeypatch.setattr(optimize, "minimize", stub)
    result = minimum_variance(TWO, LONG_ONLY)
    assert result.verified_stop
    assert stub.calls == 1  # no restart
    np.testing.assert_allclose(result.weights.to_numpy(), [0.2, 0.8], atol=1e-9)


def test_the_ratio_optimiser_is_checked_too(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(optimize, "minimize", _Stub(8))
    result = maximum_sharpe(MU, TWO, constraints=A_HALF)
    assert result.verified_stop
    np.testing.assert_allclose(result.weights.to_numpy(), [0.5, 0.5], atol=1e-9)


@pytest.mark.parametrize("status", [8, 9])
def test_a_stop_short_of_the_optimum_is_refused(
    monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    monkeypatch.setattr(optimize, "minimize", _Stub(status, point=(0.5, 0.5)))
    with pytest.raises(ValidationError, match=r"first-order residual 3\.8e-01 above 1e-05"):
        minimum_variance(TWO, LONG_ONLY)


def test_a_stop_with_a_violation_is_refused_without_the_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import qrlab.optimization.constraints as constraints

    def never(*args: object) -> float:
        raise AssertionError("the check must not run at a point with a violation")

    monkeypatch.setattr(constraints, "_kkt_residual", never)
    monkeypatch.setattr(optimize, "minimize", _Stub(8, point=(0.6, 0.6)))  # sums to 1.2
    with pytest.raises(ValidationError, match="weights sum to"):
        minimum_variance(TWO, LONG_ONLY)


def test_the_ratio_optimiser_refuses_a_stop_with_a_violation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # y = (1, 9) gives w = (0.1, 0.9), below the floor w_a >= 0.5.
    monkeypatch.setattr(optimize, "minimize", _Stub(8, point=(1.0, 9.0)))
    with pytest.raises(ValidationError, match=r"optimisation failed: .*\['bounds'\]"):
        maximum_sharpe(MU, TWO, constraints=A_HALF)


def test_another_failure_is_not_checked(monkeypatch: pytest.MonkeyPatch) -> None:
    # Mode 4 ("inequality constraints incompatible") at the optimum is still refused.
    monkeypatch.setattr(optimize, "minimize", _Stub(4))
    with pytest.raises(ValidationError, match="optimisation failed"):
        minimum_variance(TWO, LONG_ONLY)
