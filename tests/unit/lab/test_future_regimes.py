"""The future lab's regime method and its example data (design note 16.4, step 16.4b).

A path starts from the window's last regime probabilities, follows the fitted chain, and draws
each month's normal log returns from the current regime.
"""

from __future__ import annotations

import math
from pathlib import Path

import make_example_regime_blocks as regime_data
import numpy as np
import pandas as pd
import pytest

from qrlab.core.errors import ValidationError
from qrlab.lab import INFLATION, Scenario, shifted_scenario, simulate_estimated, simulate_regimes
from qrlab.risk.regimes import RegimeFit, draw_regime_returns, fit_regimes, simulate_states

ROOT = Path(__file__).parents[3]
P = np.array([[0.9, 0.1], [0.3, 0.7]])


# ------------------------------------------------------------------------------ the chain
def test_the_chain_s_draws_by_hand_and_in_frequency(rng: np.random.Generator) -> None:
    # A chain that never leaves its start stays there; from (1, 0) the first state is 0.
    stuck = simulate_states(np.eye(2), np.array([1.0, 0.0]), shape=(3, 4), rng=rng)
    assert stuck.tolist() == [[0] * 4] * 3
    # 2000 paths of 500 periods: the transitions' frequencies reproduce P, the first period's
    # its start, and the spells last 1 / (1 - p_kk): 10 and 3.33 periods.
    states = simulate_states(P, np.array([0.25, 0.75]), shape=(2000, 500), rng=rng)
    assert states.shape == (2000, 500)
    assert (states[:, 0] == 0).mean() == pytest.approx(0.25, abs=0.03)
    before, after = states[:, :-1].ravel(), states[:, 1:].ravel()
    for i in range(2):
        for j in range(2):
            share = float(((before == i) & (after == j)).sum() / (before == i).sum())
            assert share == pytest.approx(P[i, j], abs=0.005), (i, j)
    with pytest.raises(ValidationError, match="shape"):
        simulate_states(P, np.array([0.5, 0.5]), shape=(0, 3), rng=rng)


def _known(rng: np.random.Generator) -> RegimeFit:
    """Return a fit on two well-separated regimes, used for its parameters."""
    state, rows = 0, []
    for _ in range(1500):
        mean, sd = ((0.008, 0.002), (0.03, 0.01)) if state == 0 else ((-0.02, 0.0), (0.08, 0.03))
        rows.append(rng.normal(mean, sd))
        state = state if rng.random() < (0.97 if state == 0 else 0.9) else 1 - state
    frame = pd.DataFrame(rows, columns=["equity", "bonds"])
    return fit_regimes(frame, regimes=2, starts=1, rng=rng)


def test_the_draws_reproduce_each_regime(rng: np.random.Generator) -> None:
    fit = _known(rng)
    states, logs = draw_regime_returns(fit, start=fit.next_probabilities, shape=(400, 300), rng=rng)
    assert states.shape == (400, 300)
    assert logs.shape == (400, 300, 2)
    for k in range(2):
        inside = logs[states == k]
        np.testing.assert_allclose(inside.mean(axis=0), fit.means[k], atol=4 * 0.08 / 100)
        scale = float(np.diag(fit.covariances[k]).max())  # near-zero covariances: absolute
        np.testing.assert_allclose(
            np.cov(inside, rowvar=False), fit.covariances[k], rtol=0.05, atol=0.03 * scale
        )


# ------------------------------------------------------------------------------ the method
def _window(rng: np.random.Generator, n: int = 300) -> pd.DataFrame:
    """Monthly returns of two blocks and inflation, switching between two regimes."""
    state, rows = 0, []
    for _ in range(n):
        if state == 0:
            rows.append(rng.normal([0.008, 0.003, 0.0015], [0.04, 0.015, 0.0015]))
        else:
            rows.append(rng.normal([-0.015, 0.01, 0.0005], [0.08, 0.03, 0.003]))
        state = state if rng.random() < (0.97 if state == 0 else 0.9) else 1 - state
    index = pd.date_range("1995-01-31", periods=n, freq="ME", name="date")
    return pd.DataFrame(rows, index=index, columns=["equity", "bonds", INFLATION])


def _simulate(window: pd.DataFrame, seed: int = 3, paths: int = 500) -> Scenario:
    return simulate_regimes(
        window, regimes=2, starts=2, paths=paths, periods=120, rng=np.random.default_rng(seed),
        periods_per_year=12, max_cells=10_000_000,
    )  # fmt: skip


def test_the_method(rng: np.random.Generator) -> None:
    window = _window(rng)
    scenario = _simulate(window)
    assert scenario.method == "regimes"
    assert scenario.returns.engine == "regimes"
    assert scenario.returns.assets == ("equity", "bonds")
    assert scenario.returns.returns.shape == (500, 120, 2)
    assert scenario.inflation is not None
    assert scenario.inflation.shape == (500, 120)
    fit = scenario.regimes
    assert fit is not None
    reference = fit_regimes(
        window.apply(np.log1p), regimes=2, starts=2, rng=np.random.default_rng(3)
    )
    assert fit.loglik == pytest.approx(reference.loglik)
    assert fit.series == ("equity", "bonds", INFLATION)
    # The stated moments are the window's, as for the other methods.
    estimated = simulate_estimated(
        window, engine="normal", dof=None, paths=10, periods=12, rng=np.random.default_rng(1),
        periods_per_year=12, max_cells=10_000_000,
    )  # fmt: skip
    numbers = ["annual_mean_log_return", "annual_volatility", "standard_error_of_mean", "periods"]
    pd.testing.assert_frame_equal(scenario.assumptions[numbers], estimated.assumptions[numbers])
    assert scenario.assumptions["source"].iloc[0] == (
        "fitted with 2 regimes from 1995-01 to 2019-12; the paths start from its last month's "
        "regimes"
    )
    # No single mean to stretch around: the volatility change does not apply.
    assert scenario.period_means is None
    assert shifted_scenario(scenario, "vol_up", periods_per_year=12) is None
    # The same seed, the same paths.
    again = _simulate(window)
    np.testing.assert_array_equal(scenario.returns.returns, again.returns.returns)


def test_bad_months_come_in_runs(rng: np.random.Generator) -> None:
    # The point of the method: volatility persists. The size of one month's equity return
    # predicts the next one's; with independent months (estimated) it does not.
    window = _window(rng)
    regimes = _simulate(window, paths=400).returns.returns[..., 0]
    estimated = simulate_estimated(
        window, engine="normal", dof=None, paths=400, periods=120,
        rng=np.random.default_rng(3), periods_per_year=12, max_cells=10_000_000,
    ).returns.returns[..., 0]  # fmt: skip

    def persistence(values: np.ndarray) -> float:
        size = np.abs(values - values.mean())
        return float(np.corrcoef(size[:, :-1].ravel(), size[:, 1:].ravel())[0, 1])

    assert persistence(regimes) > 0.05
    assert abs(persistence(estimated)) < 0.02


def test_what_is_refused(rng: np.random.Generator) -> None:
    window = _window(rng)
    with pytest.raises(ValidationError, match="199 periods; 2 regimes on 3 series have 20"):
        _simulate(window.iloc[:199])
    with pytest.raises(ValidationError, match="cells exceed max_cells"):
        simulate_regimes(
            window, regimes=2, starts=1, paths=500, periods=120, rng=rng, periods_per_year=12,
            max_cells=1000,
        )  # fmt: skip
    with pytest.raises(ValidationError, match="paths must be a positive int, got 0"):
        simulate_regimes(
            window, regimes=2, starts=1, paths=0, periods=120, rng=rng, periods_per_year=12,
            max_cells=1000,
        )  # fmt: skip


# ------------------------------------------------------------------------------ the data
def test_the_regime_example_files_are_the_generated_ones(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("sys.platform", "linux")  # the bytes must not depend on it (CI, 2026-12-02)
    generated = regime_data.files()
    assert sorted(generated) == sorted(regime_data.FILES)
    folder = ROOT / "examples" / "data" / "blocks_regimes"
    for name, content in generated.items():
        assert (folder / name).read_bytes() == content, (
            f"{name}: run uv run python scripts/make_example_regime_blocks.py"
        )
    states = regime_data.states()
    assert set(states.unique()) == {0, 1}
    assert states.index[0] == pd.Timestamp("1998-12-31")
    assert math.isclose(regime_data.TRANSITION.sum(axis=1).max(), 1.0)
    monkeypatch.setattr(regime_data, "ROOT", tmp_path)
    monkeypatch.setattr(regime_data, "OUTPUT", tmp_path / "out")
    assert regime_data.main([]) == 0
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == sorted(regime_data.FILES)
    assert regime_data.main(["--help"]) == 2
