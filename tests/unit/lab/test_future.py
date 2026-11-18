"""The future lab's scenarios and comparisons, by hand and against the engines (14.3a)."""

from __future__ import annotations

import math
from collections.abc import Mapping
from datetime import date

import numpy as np
import pandas as pd
import pytest

from qrlab.core.errors import ValidationError
from qrlab.core.money import Currency
from qrlab.lab import (
    INFLATION,
    candidate_table,
    fan_table,
    paired_table,
    project_candidates,
    sensitivity_table,
    shifted_scenario,
    simulate_bootstrap,
    simulate_estimated,
    simulate_typed,
    summaries,
    typed_moments,
)
from qrlab.lab.future import Scenario
from qrlab.simulation import MAX_CELLS, Plan, ProjectionSummary, SimulatedReturns, TaxModel

NAMES = ["eq", "bd"]


def _plan(**changes: object) -> Plan:
    fields: dict[str, object] = {
        "initial_wealth": 100.0,
        "currency": Currency("EUR"),
        "weights": pd.Series({"eq": 1.0, "bd": 0.0}),
        "periods_per_year": 12,
        "flows": (),
        "flow_timing": "start",
        "rebalance_every": None,
        "annual_cost": 0.0,
        "inflation": 0.0,
        "taxes": TaxModel(0.0, 0.0),
        **changes,
    }
    return Plan(**fields)  # type: ignore[arg-type]


def _window(rng: np.random.Generator, months: int = 24) -> pd.DataFrame:
    index = pd.date_range("2020-01-31", periods=months, freq="ME")
    return pd.DataFrame(
        {
            "eq": rng.normal(0.006, 0.04, months),
            "bd": rng.normal(0.002, 0.01, months),
            INFLATION: rng.normal(0.002, 0.002, months),
        },
        index=index,
    )


def test_typed_moments_by_hand() -> None:
    corr = pd.DataFrame([[1.0, 0.3], [0.3, 1.0]], index=NAMES, columns=NAMES)
    moments = typed_moments(
        pd.Series([0.06, 0.02], index=NAMES), pd.Series([0.12, 0.06], index=NAMES), corr,
        periods_per_year=12,
    )  # fmt: skip
    assert moments.mean.tolist() == pytest.approx([0.005, 0.02 / 12])
    sd = np.array([0.12, 0.06]) / math.sqrt(12)
    assert moments.covariance.to_numpy() == pytest.approx(
        np.array([[sd[0] ** 2, 0.3 * sd[0] * sd[1]], [0.3 * sd[0] * sd[1], sd[1] ** 2]])
    )


@pytest.mark.parametrize(
    ("corr", "vols", "message"),
    [
        ([[1.0, 0.3], [0.2, 1.0]], [0.1, 0.1], "symmetric with ones"),
        ([[0.9, 0.3], [0.3, 1.0]], [0.1, 0.1], "symmetric with ones"),
        ([[1.0, 1.5], [1.5, 1.0]], [0.1, 0.1], "between -1 and 1"),
        ([[1.0, 0.0], [0.0, 1.0]], [-0.1, 0.1], "not negative"),
    ],
)
def test_typed_moments_are_checked(
    corr: list[list[float]], vols: list[float], message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        typed_moments(
            pd.Series([0.0, 0.0], index=NAMES), pd.Series(vols, index=NAMES),
            pd.DataFrame(corr, index=NAMES, columns=NAMES), periods_per_year=12,
        )  # fmt: skip
    other = pd.DataFrame(np.eye(2), index=["x", "y"], columns=["x", "y"])
    with pytest.raises(ValidationError, match="rows and columns"):
        typed_moments(
            pd.Series([0.0, 0.0], index=NAMES), pd.Series([0.1, 0.1], index=NAMES), other,
            periods_per_year=12,
        )  # fmt: skip
    with pytest.raises(ValidationError, match="same blocks"):
        typed_moments(
            pd.Series([0.0, 0.0], index=NAMES), pd.Series([0.1, 0.1], index=["x", "y"]),
            pd.DataFrame(np.eye(2), index=NAMES, columns=NAMES), periods_per_year=12,
        )  # fmt: skip


def test_an_estimated_scenario_states_its_window_and_the_error_of_its_means(
    rng: np.random.Generator,
) -> None:
    window = _window(rng)
    scenario = simulate_estimated(
        window, engine="normal", dof=None, paths=20, periods=6,
        rng=np.random.default_rng(1), periods_per_year=12, max_cells=MAX_CELLS,
    )  # fmt: skip
    assert scenario.method == "estimated"
    assert scenario.returns.assets == ("eq", "bd")
    assert scenario.inflation is not None
    assert scenario.inflation.shape == (20, 6)  # inflation split off, one rate per path
    logs = np.log1p(window["eq"].to_numpy())
    table = scenario.assumptions
    assert table.loc["eq", "annual_mean_log_return"] == pytest.approx(logs.mean() * 12)
    vol = logs.std(ddof=1) * math.sqrt(12)
    assert table.loc["eq", "annual_volatility"] == pytest.approx(vol)
    assert table.loc["eq", "standard_error_of_mean"] == pytest.approx(vol / math.sqrt(2))
    assert table.loc[INFLATION, "periods"] == 24
    assert "estimated from 2020-01 to 2021-12" in str(table.loc["eq", "source"])
    assert scenario.correlation.loc["eq", "eq"] == pytest.approx(1.0)
    t = simulate_estimated(
        window, engine="student_t", dof=5.0, paths=20, periods=6,
        rng=np.random.default_rng(1), periods_per_year=12, max_cells=MAX_CELLS,
    )  # fmt: skip
    assert t.returns.engine == "student_t"
    with pytest.raises(ValidationError, match="engine must be"):
        simulate_estimated(
            window, engine="student_t", dof=None, paths=20, periods=6,
            rng=np.random.default_rng(1), periods_per_year=12, max_cells=MAX_CELLS,
        )  # fmt: skip


def test_windows_are_checked(rng: np.random.Generator) -> None:
    window = _window(rng)
    with pytest.raises(ValidationError, match="at least two periods"):
        simulate_estimated(
            window.iloc[:1], engine="normal", dof=None, paths=10, periods=2,
            rng=rng, periods_per_year=12, max_cells=MAX_CELLS,
        )  # fmt: skip
    gap = window.copy()
    gap.iloc[3, 0] = np.nan
    with pytest.raises(ValidationError, match="no value for 2020-04-30"):
        simulate_bootstrap(
            gap, mean_block_length=2, paths=10, periods=2, rng=rng, periods_per_year=12,
            max_cells=MAX_CELLS,
        )  # fmt: skip
    with pytest.raises(ValidationError, match="longer than the window"):
        simulate_bootstrap(
            window, mean_block_length=30, paths=10, periods=2, rng=rng, periods_per_year=12,
            max_cells=MAX_CELLS,
        )  # fmt: skip


def test_the_engines_reproduce_their_windows(rng: np.random.Generator) -> None:
    """Seeded checks with tolerances of four Monte Carlo standard errors."""
    window = _window(rng, months=60)
    estimated = simulate_estimated(
        window, engine="normal", dof=None, paths=4000, periods=12,
        rng=np.random.default_rng(7), periods_per_year=12, max_cells=MAX_CELLS,
    )  # fmt: skip
    logs = np.log1p(estimated.returns.returns[:, :, 0]).ravel()
    target = np.log1p(window["eq"].to_numpy())
    assert abs(logs.mean() - target.mean()) < 4 * target.std(ddof=1) / math.sqrt(len(logs))
    assert logs.std() == pytest.approx(target.std(ddof=1), rel=0.02)
    boot = simulate_bootstrap(
        window, mean_block_length=3, paths=4000, periods=12, rng=np.random.default_rng(7),
        periods_per_year=12, max_cells=MAX_CELLS,
    )  # fmt: skip
    drawn = boot.returns.returns[:, :, 0].ravel()
    simple = window["eq"].to_numpy()
    # Blocks make draws dependent: allow for it with a generous four errors of the block mean.
    assert abs(drawn.mean() - simple.mean()) < 4 * simple.std(ddof=1) * math.sqrt(3) / math.sqrt(
        len(drawn) / 3
    )
    assert boot.inflation is not None
    assert set(np.round(boot.inflation.ravel(), 12)) <= set(np.round(window[INFLATION], 12))
    assert "in blocks of 3 periods" in str(boot.assumptions.loc["eq", "source"])


def test_common_random_numbers_and_the_paired_comparison_by_hand() -> None:
    """Two paths, two months; equities +10 % then -10 % on path 0, flat on path 1."""
    returns = np.array([[[0.10, 0.0], [-0.10, 0.0]], [[0.0, 0.0], [0.0, 0.0]]])
    scenario = Scenario(
        SimulatedReturns(returns, ("eq", "bd"), "test"), None, "typed",
        pd.DataFrame(), pd.DataFrame(),
    )  # fmt: skip
    candidates = {
        "equity": pd.Series({"eq": 1.0}),
        "same": pd.Series({"eq": 1.0}),
        "half": pd.Series({"eq": 0.5, "bd": 0.5}),
    }
    projections = project_candidates(scenario, candidates, _plan())
    assert projections["equity"].real[:, -1].tolist() == pytest.approx([99.0, 100.0])
    # Half and half, never rebalanced: 50 x 1.1 x 0.9 + 50 = 99.5 on path 0.
    assert projections["half"].real[:, -1].tolist() == pytest.approx([99.5, 100.0])
    paired = paired_table(projections, [50.0])
    assert paired.loc["same", "share_higher"] == 0.0
    assert paired.loc["same", "mean_difference"] == 0.0
    assert paired.loc["half", "share_higher"] == 0.5
    assert paired.loc["half", "share_higher_se"] == pytest.approx(math.sqrt(0.25 / 2))
    assert paired.loc["half", "mean_difference"] == pytest.approx(0.25)
    assert paired.loc["half", "difference_p50"] == pytest.approx(0.25)
    assert paired.loc["half", "reference"] == "equity"
    with pytest.raises(ValidationError, match="not simulated"):
        project_candidates(scenario, {"x": pd.Series({"gold": 1.0})}, _plan())


def test_tables_and_independence_from_the_candidate_list() -> None:
    corr = pd.DataFrame(np.eye(2), index=NAMES, columns=NAMES)
    moments = typed_moments(
        pd.Series([0.05, 0.02], index=NAMES), pd.Series([0.15, 0.05], index=NAMES), corr,
        periods_per_year=12,
    )  # fmt: skip

    def run(names: list[str]) -> Mapping[str, ProjectionSummary]:
        scenario = simulate_typed(
            moments, engine="normal", dof=None, paths=50, periods=24,
            rng=np.random.default_rng(3), periods_per_year=12, max_cells=MAX_CELLS,
        )  # fmt: skip
        weights = {
            "a": pd.Series({"eq": 0.6, "bd": 0.4}),
            "b": pd.Series({"eq": 1.0}),
        }
        projections = project_candidates(scenario, {n: weights[n] for n in names}, _plan())
        return summaries(
            projections, scenario, start=date(2026, 12, 31), goal_real=110.0,
            percentiles=(5.0, 50.0, 95.0), early_periods=12,
        )  # fmt: skip

    alone, both = run(["a"]), run(["a", "b"])
    assert alone["a"].terminal_real == both["a"].terminal_real
    table = candidate_table(both)
    assert list(table.index) == ["a", "b"]
    assert {"real_p50", "after_tax_p95", "p_goal", "p_goal_se", "sequence_worst"} <= set(
        table.columns
    )
    fan = fan_table(both)
    assert list(fan.columns)[:3] == ["a_p5", "a_p50", "a_p95"]
    assert len(fan) == 25
    assert fan.index[0] == pd.Timestamp("2026-12-31")
    t = simulate_typed(
        moments, engine="student_t", dof=6.0, paths=10, periods=2,
        rng=np.random.default_rng(3), periods_per_year=12, max_cells=MAX_CELLS,
    )  # fmt: skip
    assert t.inflation is None
    assert t.assumptions["standard_error_of_mean"].isna().all()
    with pytest.raises(ValidationError, match="engine must be"):
        simulate_typed(
            moments, engine="lognormal", dof=None, paths=10, periods=2,
            rng=np.random.default_rng(3), periods_per_year=12, max_cells=MAX_CELLS,
        )  # fmt: skip


def test_a_window_without_inflation(rng: np.random.Generator) -> None:
    """Called directly without an inflation column: the plan's constant inflation applies."""
    window = _window(rng).drop(columns=[INFLATION])
    scenario = simulate_estimated(
        window, engine="normal", dof=None, paths=10, periods=2, rng=rng,
        periods_per_year=12, max_cells=MAX_CELLS,
    )  # fmt: skip
    assert scenario.inflation is None
    assert scenario.returns.assets == ("eq", "bd")


def test_shifted_scenarios_by_hand() -> None:
    returns = np.array([[[0.10, 0.02]]])  # one path, one month
    scenario = Scenario(
        SimulatedReturns(returns, ("eq", "bd"), "test"), np.array([[0.01]]), "estimated",
        pd.DataFrame(), pd.DataFrame(), pd.Series({"eq": 0.005, "bd": 0.001}),
    )  # fmt: skip
    down = shifted_scenario(scenario, "mean_down", periods_per_year=12)
    assert down is not None
    assert down.returns.returns[0, 0].tolist() == pytest.approx(
        [1.10 * math.exp(-0.01 / 12) - 1, 1.02 * math.exp(-0.01 / 12) - 1]
    )
    up = shifted_scenario(scenario, "vol_up", periods_per_year=12)
    assert up is not None
    expected = math.expm1(0.005 + 1.25 * (math.log(1.10) - 0.005))
    assert up.returns.returns[0, 0, 0] == pytest.approx(expected)
    hot = shifted_scenario(scenario, "inflation_up", periods_per_year=12)
    assert hot is not None
    assert hot.inflation is not None
    assert hot.inflation[0, 0] == pytest.approx(1.01 * math.exp(0.01 / 12) - 1)
    assert (hot.returns.returns == returns).all()  # inflation alone changes
    same = shifted_scenario(scenario, "cost_up", periods_per_year=12)
    assert same is not None
    assert (same.returns.returns == returns).all()
    no_means = Scenario(scenario.returns, None, "bootstrap", pd.DataFrame(), pd.DataFrame(), None)
    assert shifted_scenario(no_means, "vol_up", periods_per_year=12) is None
    with pytest.raises(ValidationError, match="unknown sensitivity 'luck'"):
        shifted_scenario(scenario, "luck", periods_per_year=12)


def test_the_sensitivity_table() -> None:
    corr = pd.DataFrame(np.eye(2), index=NAMES, columns=NAMES)
    moments = typed_moments(
        pd.Series([0.05, 0.02], index=NAMES), pd.Series([0.15, 0.05], index=NAMES), corr,
        periods_per_year=12,
    )  # fmt: skip
    scenario = simulate_typed(
        moments, engine="normal", dof=None, paths=400, periods=60,
        rng=np.random.default_rng(5), periods_per_year=12, max_cells=MAX_CELLS,
    )  # fmt: skip
    candidates = {"mix": pd.Series({"eq": 0.6, "bd": 0.4}), "eq": pd.Series({"eq": 1.0})}
    plan = _plan(annual_cost=0.002, inflation=0.02)
    table = sensitivity_table(scenario, candidates, plan, goal_real=110.0)
    assert len(table) == 10
    assert table["applicable"].all()
    goal, median, se = _by(table, "p_goal"), _by(table, "median_real"), _by(table, "p_goal_se")
    base = project_candidates(scenario, candidates, plan)["mix"].real[:, -1]
    assert goal["mix", "base"] == pytest.approx(float((base >= 110.0).mean()))
    assert median["mix", "base"] == pytest.approx(float(np.median(base)))
    for change in ("mean_down", "inflation_up", "cost_up"):
        assert median["mix", change] < median["mix", "base"]
    p = goal["eq", "base"]
    assert se["eq", "base"] == pytest.approx(math.sqrt(p * (1 - p) / 400))
    boot = Scenario(scenario.returns, None, "bootstrap", pd.DataFrame(), pd.DataFrame(), None)
    no_vol = sensitivity_table(boot, candidates, plan, goal_real=110.0)
    vol = no_vol[no_vol["change"] == "vol_up"]
    assert not vol["applicable"].astype(bool).any()
    assert vol["p_goal"].isna().all()


def _by(table: pd.DataFrame, column: str) -> dict[tuple[str, str], float]:
    """Map (candidate, change) to a column's value, as floats."""
    values = table[column].to_numpy(dtype=float)
    return {
        (str(c), str(k)): float(v)
        for c, k, v in zip(table["candidate"], table["change"], values, strict=True)
    }
