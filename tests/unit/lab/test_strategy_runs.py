"""Strategies side by side: one window, figures by hand, trials counted (design note 22.10b)."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import replace
from datetime import date

import numpy as np
import pandas as pd
import pytest

from qrlab.backtest import TradeOnSignal
from qrlab.core.errors import ValidationError
from qrlab.core.money import Money
from qrlab.lab import Plan, hold
from qrlab.lab.strategies import (
    Estimated,
    Estimation,
    FixedWeights,
    Limits,
    Momentum,
    Rule,
    Trend,
    VolatilityTarget,
)
from qrlab.lab.strategy_runs import (
    Strategy,
    StrategyRun,
    Terms,
    Trial,
    against_benchmark,
    attempt,
    calendar_years,
    choice_after,
    deflated,
    grid_table,
    grid_trials,
    monthly_fee,
    opening,
    run_strategy,
    sensitivity_trials,
    sharpe,
    subperiod_table,
    summary_table,
)
from qrlab.metrics import deflated_sharpe_ratio, expected_max_sharpe
from qrlab.optimization import CalendarPolicy, CostModel
from qrlab.simulation import TaxModel

TERMS = Terms(
    every=1,
    lag=1,
    estimation=Estimation("growing", 12, "sample", None),
    limits=Limits(None, {}, {}),
    risk_free=None,
    costs=CostModel(0.0, 0.0),
    trade_limits=None,
    tax=None,
    yearly_fees={},
    initial=Money.of("1000", "EUR"),
    plan=None,
)
SIGNAL = TradeOnSignal()
MIX = Strategy("mix", FixedWeights({"A": 0.6, "B": 0.4}), SIGNAL)
BEST = Strategy("best", Momentum(("A", "B"), 6, 0, 1, "CASH"), SIGNAL)


def _frame(**columns: list[float]) -> pd.DataFrame:
    n = len(next(iter(columns.values())))
    return pd.DataFrame(columns, index=pd.date_range("2020-01-31", periods=n, freq="ME"))


@pytest.fixture
def returns(rng: np.random.Generator) -> pd.DataFrame:
    values = rng.normal([0.006, 0.004, 0.001], [0.05, 0.03, 0.001], (96, 3))
    return pd.DataFrame(
        values, index=pd.date_range("2012-01-31", periods=96, freq="ME"), columns=["A", "B", "CASH"]
    )


# --- the window


def test_every_ledger_opens_with_the_slowest_strategy(returns: pd.DataFrame) -> None:
    months = pd.DatetimeIndex(returns.index)
    assert opening([(MIX, TERMS)], months, start=None) == 2  # one month of data and the lag
    assert opening([(MIX, TERMS), (BEST, TERMS)], months, start=None) == 7
    assert opening([(MIX, TERMS)], months, start=None, also=[(BEST, TERMS)]) == 7
    # with a start the months before it are the signals'
    assert opening([(BEST, TERMS)], months, start=date(2013, 1, 15)) == 12


def test_a_start_too_early_names_the_first_possible(returns: pd.DataFrame) -> None:
    months = pd.DatetimeIndex(returns.index)
    with pytest.raises(ValidationError, match=r"best needs 7 months.*2012-08"):
        opening([(MIX, TERMS), (BEST, TERMS)], months, start=date(2012, 5, 1))
    with pytest.raises(ValidationError, match="11 months are left"):
        opening([(MIX, TERMS)], months, start=date(2019, 2, 1))
    with pytest.raises(ValidationError, match="too short"):
        opening([(BEST, TERMS)], months[:5], start=date(2012, 3, 1))


def test_the_first_decision_is_already_held() -> None:
    # A wins months 1-3, B after: decided on months 1-3, held from month 5 (lag 1)
    frame = _frame(A=[0.1] * 3 + [0.0] * 13, B=[0.0] * 3 + [0.02] * 13, CASH=[0.0] * 16)
    chooser = Strategy("c", Momentum(("A", "B"), 3, 0, 1, None), SIGNAL)
    run = run_strategy(chooser, frame, replace(TERMS, every=2), opened=4)
    assert run.result is not None
    assert run.result.net_returns.index[0] == frame.index[4]
    assert run.net.iloc[0] == 0.0  # still A, chosen at the close of month 3
    # decided again at month 5 (A +10 %, B +4.04 %: A), then at month 7 (B), which earns from 9
    assert run.net.to_list()[:6] == pytest.approx([0.0, 0.0, 0.0, 0.0, 0.02, 0.02])


def test_one_fixed_strategy_is_the_history_lab(returns: pd.DataFrame) -> None:
    costs, tax = CostModel(0.002, 1.0), TaxModel(0.26, 0.0)
    terms = replace(TERMS, costs=costs, tax=tax)
    mix = replace(MIX, policy=CalendarPolicy(6))
    run = run_strategy(mix, returns, terms, opened=12)
    weights = pd.Series({"A": 0.6, "B": 0.4, "CASH": 0.0})
    same = hold(returns.iloc[12:], weights, policy=CalendarPolicy(6), costs=costs, tax=tax,
                initial_value=TERMS.initial)  # fmt: skip
    assert run.result is not None
    np.testing.assert_array_equal(run.result.net_values, same.net_values)
    np.testing.assert_array_equal(run.result.gross_values, same.gross_values)


def test_never_rebalancing_is_for_fixed_weights() -> None:
    with pytest.raises(ValidationError, match="never rebalancing"):
        Strategy("best", BEST.rule, None)


def test_never_rebalancing_makes_no_trade(returns: pd.DataFrame) -> None:
    run = run_strategy(replace(MIX, policy=None), returns, TERMS, opened=2)
    assert run.result is not None
    assert run.result.executions == ()


def test_a_run_that_is_not_ready(returns: pd.DataFrame) -> None:
    with pytest.raises(ValidationError, match="needs 7 months"):
        run_strategy(BEST, returns, TERMS, opened=6)
    failed = attempt(Trial({}, BEST, TERMS), returns, opened=6)
    assert failed.result is None
    assert "needs 7 months" in failed.problem
    assert failed.net.empty


# --- figures


def test_monthly_fee() -> None:
    assert (1.0 - monthly_fee(0.012)) ** 12 == pytest.approx(0.988)
    with pytest.raises(ValidationError):
        monthly_fee(1.0)


def test_summary_by_hand() -> None:
    frame = _frame(A=[0.0] * 2 + [0.20] + [0.0] * 11, B=[0.0] * 14)
    half = Strategy("half", FixedWeights({"A": 0.5, "B": 0.5}), None)
    terms = replace(TERMS, costs=CostModel(0.001, 0.0), tax=TaxModel(0.26, 0.0))
    run = run_strategy(half, frame, terms, opened=2)
    row = summary_table([run], terms, risk_free=None, price_index=None).loc["half"]
    assert row["final_value"] == pytest.approx(1100.0)
    assert row["net_return"] == pytest.approx(0.10)  # twelve months
    assert row["worst_year"] == pytest.approx(0.10)
    # sell 600 bought at 500 and 500 bought at 500: 26 of tax and 1.1 of costs
    assert row["value_if_sold"] == pytest.approx(1072.9)
    assert row["sample"] == "in_sample"
    assert row["rebalances"] == 0


def test_fees_and_costs_in_the_summary(returns: pd.DataFrame) -> None:
    terms = replace(TERMS, yearly_fees={"A": 0.012}, costs=CostModel(0.0, 0.0, {"A": 0.01}))
    run = run_strategy(MIX, returns, terms, opened=2)
    row = summary_table([run], terms, risk_free=None, price_index=None).loc["mix"]
    assert row["fees_paid"] > 0
    assert row["costs_paid"] > 0
    assert row["gross_return"] > row["net_return"]
    assert row["value_if_sold"] < row["final_value"]  # A costs 1 % to sell


def test_real_terms_and_a_plan() -> None:
    frame = _frame(A=[0.0] * 14)
    months = frame.index[2:]
    index = pd.Series(1.01 ** np.arange(1, 13), index=months)
    terms = replace(TERMS, plan=Plan(100.0, False))
    run = run_strategy(Strategy("a", FixedWeights({"A": 1.0}), None), frame, terms, opened=2)
    row = summary_table([run], terms, risk_free=None, price_index=index).loc["a"]
    assert row["final_value"] == pytest.approx(2200.0)  # 1,000 and twelve times 100
    assert row["net_return"] == pytest.approx(0.0)
    assert row["net_real_return"] == pytest.approx(1 / 1.01**12 - 1)
    assert row["final_real_value"] == pytest.approx(2200 / 1.01**12)
    assert row["money_weighted_return"] == pytest.approx(0.0, abs=1e-9)
    assert row["depleted_on"] == ""


def test_a_withdrawal_that_empties_the_portfolio() -> None:
    frame = _frame(A=[0.0] * 20)
    terms = replace(TERMS, plan=Plan(-300.0, False))
    run = run_strategy(Strategy("a", FixedWeights({"A": 1.0}), None), frame, terms, opened=2)
    row = summary_table([run], terms, risk_free=None, price_index=None).loc["a"]
    assert row["depleted_on"] == "2020-06"  # 1000, 700, 400, 100, then 300 are not there
    assert row["value_if_sold"] == 0.0
    assert pd.isna(row["worst_year"])


def test_sharpe_with_and_without_a_risk_free_block() -> None:
    frame = _frame(A=[0.02, 0.00, 0.02, 0.00], CASH=[0.01, 0.0, 0.01, 0.0])
    # excess 1 %, 0, 1 %, 0: mean 0.5 %, sd 0.57735 %
    assert sharpe(frame["A"], frame["CASH"]) == pytest.approx(0.005 / 0.0057735 * 12**0.5, rel=1e-4)
    assert sharpe(frame["A"], None) == pytest.approx(0.01 / 0.011547 * 12**0.5, rel=1e-4)
    assert pd.isna(sharpe(frame["A"], frame["A"]))
    assert pd.isna(sharpe(frame["A"].iloc[:1], None))


def test_calendar_years_compound() -> None:
    frame = _frame(A=[0.01] * 26)
    run = run_strategy(Strategy("a", FixedWeights({"A": 1.0}), None), frame, TERMS, opened=2)
    table = calendar_years([run])
    assert table["months"].to_dict() == {2020: 10, 2021: 12, 2022: 2}
    assert table["a"].to_list() == pytest.approx([1.01**10 - 1, 1.01**12 - 1, 1.01**2 - 1])


def test_subperiods_cover_every_month_once(returns: pd.DataFrame) -> None:
    run = run_strategy(MIX, returns, TERMS, opened=6)  # 90 months
    table = subperiod_table([run], 3, risk_free=None)
    assert table[["from", "to"]].to_numpy().tolist() == [
        ["2012-07", "2014-12"], ["2015-01", "2017-06"], ["2017-07", "2019-12"]]  # fmt: skip
    chained = np.prod((1.0 + table["net_return"].to_numpy()) ** 2.5)
    assert chained == pytest.approx(float(np.prod(1.0 + run.net.to_numpy())))
    with pytest.raises(ValidationError, match="shorter than 12"):
        subperiod_table([run], 8, risk_free=None)


def test_against_the_benchmark(returns: pd.DataFrame) -> None:
    base = run_strategy(replace(MIX, name="benchmark"), returns, TERMS, opened=7)
    same = run_strategy(MIX, returns, TERMS, opened=7)
    best = run_strategy(BEST, returns, TERMS, opened=7)
    other = run_strategy(Strategy("a", FixedWeights({"A": 1.0}), None), returns, TERMS, opened=7)
    table = against_benchmark([same, best, other], base, risk_free=returns["CASH"])
    assert table.loc["mix", "return_difference"] == 0.0
    assert table["pvalue"].isna().to_dict()["mix"]  # nothing to test
    tested = table.loc[["best", "a"]]
    assert (tested["adjusted_pvalue"] >= tested["pvalue"]).all()
    active = best.net - base.net
    assert table.loc["best", "tracking_error"] == pytest.approx(active.std() * 12**0.5)
    assert table.loc["best", "information_ratio"] == pytest.approx(
        active.mean() / active.std() * 12**0.5
    )
    alone = against_benchmark([same], base, risk_free=None)
    assert alone["adjusted_pvalue"].isna().all()


# --- trials


def test_a_grid_is_every_combination() -> None:
    trials = grid_trials(BEST, TERMS, {"lookback": [3, 6], "hold": [1, 2], "decide_every": [1]})
    assert [dict(t.settings) for t in trials] == [
        {"lookback": 3, "hold": 1, "decide_every": 1},
        {"lookback": 3, "hold": 2, "decide_every": 1},
        {"lookback": 6, "hold": 1, "decide_every": 1},
        {"lookback": 6, "hold": 2, "decide_every": 1},
    ]
    assert trials[1].strategy.rule == Momentum(("A", "B"), 3, 0, 2, "CASH")


def test_a_grid_of_the_estimation_window() -> None:
    least = Strategy("least", Estimated("minimum_variance", ("A", "B")), SIGNAL)
    trials = grid_trials(least, TERMS, {"estimation_months": [24, 36]})
    assert [t.terms.estimation.months for t in trials if t.terms.estimation] == [24, 36]


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({"target": [0.1]}, "no setting"),
        ({"lookback": [3.5]}, "whole"),
        ({"skip": [6]}, "skip"),
        ({"decide_every": [0]}, "decide_every"),
    ],
)
def test_grids_that_are_refused(values: dict[str, list[float]], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        grid_trials(BEST, TERMS, values)


def test_sensitivity_changes_one_number_at_a_time() -> None:
    target = Strategy("v", VolatilityTarget({"A": 1.0}, 0.10, 12, 1.0, "CASH"), SIGNAL)
    terms = replace(TERMS, costs=CostModel(0.001, 0.0))
    made = [(name, value) for name, value, _ in sensitivity_trials(target, terms, [0.5, 1.5])]
    assert made == [
        ("target", 0.05),
        ("target", pytest.approx(0.15)),
        ("lookback", 6),
        ("lookback", 18),
        ("maximum", 0.5),  # 1.5 would borrow: left out
        ("decide_every", 2),  # 0.5 rounds to 1, the present value
        ("costs", 0.5),
        ("costs", 1.5),
        ("execution_lag", 2),
    ]


def test_sensitivity_of_a_portfolio_never_traded() -> None:
    assert sensitivity_trials(replace(MIX, policy=None), TERMS, [0.5, 2.0]) == []
    trend = Strategy("t", Trend({"A": 1.0}, "moving_average", 10, "CASH"), SIGNAL)
    names = {name for name, _, _ in sensitivity_trials(trend, TERMS, [2.0])}
    assert names == {"lookback", "decide_every", "execution_lag"}  # no cost to change


def test_a_failed_cell_keeps_its_reason_and_is_counted(returns: pd.DataFrame) -> None:
    trials = grid_trials(BEST, TERMS, {"lookback": [3, 6, 60]})
    runs = [attempt(t, returns, opened=7) for t in trials]
    table = grid_table(trials, runs, risk_free=None, until=None)
    assert list(table.index) == [1, 2, 3]
    assert table["problem"].iloc[:2].to_list() == ["", ""]
    assert "needs 61 months" in table["problem"].iloc[2]
    assert pd.isna(table["sharpe"].iloc[2])


def test_a_cell_chosen_before_a_date_is_judged_after_it(returns: pd.DataFrame) -> None:
    trials = grid_trials(BEST, TERMS, {"lookback": [3, 6, 12]})
    runs = [attempt(t, returns, opened=13) for t in trials]
    table = grid_table(trials, runs, risk_free=None, until=date(2016, 6, 3))
    before = runs[0].net[:"2016-06-30"]
    assert table["sharpe_before"].iloc[0] == pytest.approx(sharpe(before, None))
    made = choice_after(table)
    assert made is not None
    best = table["sharpe_before"].idxmax()
    assert made["cell"] == best
    assert made["sharpe_after"] == table["sharpe_after"].max() or made["rank_after"] > 1
    assert made["median_after"] == table["sharpe_after"].median()
    assert made["cells"] == 3


def test_choice_by_hand() -> None:
    table = pd.DataFrame(
        {"sharpe_before": [0.5, 0.9, math.nan, 0.9], "sharpe_after": [0.4, 0.1, 2.0, 0.3]},
        index=pd.RangeIndex(1, 5, name="cell"),
    )
    assert choice_after(table) == pytest.approx(
        {"cell": 2, "sharpe_before": 0.9, "sharpe_after": 0.1, "median_after": 0.3,
         "rank_after": 3, "cells": 3})  # fmt: skip
    assert choice_after(table.iloc[2:3]) is None


def test_deflated_is_the_library_s(returns: pd.DataFrame) -> None:
    net = returns["A"]
    trials = [0.2, 0.5, 0.8, math.nan]
    made = deflated(net, risk_free=None, trial_sharpes=trials, trials=10)
    variance = float(np.var(np.array(trials[:3]) / 12**0.5, ddof=1))
    bar = expected_max_sharpe(n_trials=10, variance=variance)
    direct = deflated_sharpe_ratio(net, n_trials=10, trial_sharpes=None, variance=variance)
    assert made["sharpe_by_luck"] == pytest.approx(bar * 12**0.5)
    assert made["probability"] == pytest.approx(direct.probability)
    # more trials, a higher bar, a lower probability
    more = deflated(net, risk_free=None, trial_sharpes=trials, trials=100)
    assert more["probability"] < made["probability"]


def test_deflated_at_its_edges(returns: pd.DataFrame) -> None:
    one = deflated(returns["A"], risk_free=None, trial_sharpes=[0.4], trials=1)
    assert one["sharpe_by_luck"] == 0.0
    assert 0.0 < one["probability"] < 1.0
    few = deflated(returns["A"], risk_free=None, trial_sharpes=[0.4], trials=3)
    assert math.isnan(few["probability"])  # no spread to judge the luck by
    flat = deflated(returns["A"] * 0.0, risk_free=None, trial_sharpes=[0.1, 0.2], trials=2)
    assert math.isnan(flat["probability"])


def test_an_empty_run_has_no_returns() -> None:
    assert StrategyRun(MIX, None, problem="x").net.empty


# --- an independent computation, with no engine and no rule of the library


def _trend_by_hand(past: np.ndarray) -> np.ndarray:
    levels = np.cumprod(1.0 + past, axis=0)
    up = levels[-1, :2] > levels[-10:, :2].mean(axis=0)
    weights = np.where(up, [0.6, 0.4], 0.0)
    return np.array([*weights, 1.0 - weights.sum()])


def _strongest_by_hand(past: np.ndarray) -> np.ndarray:
    grown = np.prod(1.0 + past[-12:-1], axis=0)  # twelve months, the last skipped
    winner = int(np.argmax(grown[:2]))
    held = winner if grown[winner] > grown[2] else 2
    return np.array([float(place == held) for place in range(3)])


def _calm_by_hand(past: np.ndarray) -> np.ndarray:
    mix = past[-12:, :2] @ np.array([0.6, 0.4])
    share = min(1.0, 0.10 / (float(np.std(mix, ddof=1)) * math.sqrt(12)))
    return np.array([0.6 * share, 0.4 * share, 1.0 - share])


@pytest.mark.parametrize(
    ("rule", "by_hand", "needs"),
    [
        (Trend({"A": 0.6, "B": 0.4}, "moving_average", 10, "CASH"), _trend_by_hand, 10),
        (Momentum(("A", "B"), 12, 1, 1, "CASH"), _strongest_by_hand, 12),
        (VolatilityTarget({"A": 0.6, "B": 0.4}, 0.10, 12, 1.0, "CASH"), _calm_by_hand, 12),
    ],
)
@pytest.mark.parametrize("lag", [1, 2])
def test_returns_recomputed_without_the_engine(
    returns: pd.DataFrame, rule: Rule, by_hand: Callable[[np.ndarray], np.ndarray], needs: int,
    lag: int,
) -> None:  # fmt: skip
    table = returns.to_numpy()
    terms = replace(TERMS, lag=lag)
    run = run_strategy(Strategy("s", rule, SIGNAL), returns, terms, opened=needs + lag)
    # decided at the close of month t - lag - 1, traded at the close of t - 1, earned in t
    expected = [table[t] @ by_hand(table[: t - lag]) for t in range(needs + lag, len(table))]
    np.testing.assert_allclose(run.net.to_numpy(), expected, atol=1e-12)
