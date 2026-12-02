"""SLSQP's exit mode 8 at a point that meets every constraint gets one restart (CI, 2026-12-02).

Regression for CI run 46895886551: on the Windows runner SLSQP stopped the construction lab's
optimiser with "Positive directional derivative for linesearch" at a point with no violations,
and the run was refused. The stub below makes the first run end that way at the true optimum.
Hand cases on two uncorrelated assets with variances 0.04 and 0.01: the minimum-variance
weights are proportional to 1/variance, (25, 100) / 125 = (0.2, 0.8); the maximum Sharpe
ratio with mu = (0.04, 0.02) is at Sigma^-1 mu = (1, 2), so with a >= 0.5 the bound binds and
the weights are (0.5, 0.5).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import optimize

from qrlab.core.errors import ValidationError
from qrlab.optimization import Constraints, maximum_sharpe, minimum_variance
from qrlab.risk import CovarianceEstimate

NAMES = ["a", "b"]
TWO = CovarianceEstimate(
    pd.DataFrame([[0.04, 0.0], [0.0, 0.01]], index=NAMES, columns=NAMES), "sample", 60, 0
)
MU = pd.Series({"a": 0.04, "b": 0.02})
LONG_ONLY = Constraints(long_only=True, bounds={}, groups={}, turnover=None, current=None)
A_HALF = Constraints(
    long_only=True, bounds={"a": (0.5, 1.0)}, groups={}, turnover=None, current=None
)
MESSAGE = "Positive directional derivative for linesearch"


class _Stub:
    """Run the real SLSQP and mark its first ``stopped`` results as exit mode 8."""

    def __init__(self, stopped: int, *, move: float = 0.0) -> None:
        self.real = optimize.minimize
        self.stopped = stopped
        self.move = move
        self.starts: list[np.ndarray] = []
        self.results: list[Any] = []

    def __call__(self, fun: Any, x0: Any, **kwargs: Any) -> Any:
        self.starts.append(np.array(x0, dtype=float))
        result = self.real(fun, x0, **kwargs)
        if len(self.starts) <= self.stopped:
            result.x = result.x + self.move
            result.status, result.success, result.message = 8, False, MESSAGE
        self.results.append(result)
        return result


def test_a_mode_8_stop_at_a_feasible_point_is_restarted_from_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plain = minimum_variance(TWO, LONG_ONLY)
    assert not plain.restarted
    stub = _Stub(stopped=1)
    monkeypatch.setattr(optimize, "minimize", stub)
    result = minimum_variance(TWO, LONG_ONLY)
    assert result.restarted
    assert len(stub.starts) == 2
    np.testing.assert_array_equal(stub.starts[1], stub.results[0].x)
    np.testing.assert_allclose(result.weights.to_numpy(), [0.2, 0.8], atol=1e-9)
    assert result.iterations == stub.results[0].nit + stub.results[1].nit


def test_the_ratio_optimiser_is_restarted_too(monkeypatch: pytest.MonkeyPatch) -> None:
    stub = _Stub(stopped=1)
    monkeypatch.setattr(optimize, "minimize", stub)
    result = maximum_sharpe(MU, TWO, constraints=A_HALF)
    assert result.restarted
    assert len(stub.starts) == 2
    np.testing.assert_allclose(result.weights.to_numpy(), [0.5, 0.5], atol=1e-9)


def test_a_second_mode_8_stop_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    stub = _Stub(stopped=2)
    monkeypatch.setattr(optimize, "minimize", stub)
    with pytest.raises(ValidationError, match=f"optimisation failed: {MESSAGE}; no violations"):
        minimum_variance(TWO, LONG_ONLY)
    assert len(stub.starts) == 2  # one restart, never more


def test_a_mode_8_stop_with_a_violation_is_refused_without_a_restart(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stub = _Stub(stopped=1, move=0.1)  # the weights then sum to 1.2
    monkeypatch.setattr(optimize, "minimize", stub)
    with pytest.raises(ValidationError, match="weights sum to"):
        minimum_variance(TWO, LONG_ONLY)
    assert len(stub.starts) == 1
