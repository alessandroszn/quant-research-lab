"""The engine's settings of step 22.10b, each on its hand example (design note 22.10b)."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from qrlab.backtest import BacktestResult, TradeOnSignal, run_backtest_targets
from qrlab.core.errors import ValidationError
from qrlab.core.money import Money
from qrlab.optimization import CalendarPolicy, CostModel, ThresholdPolicy, TradeLimits, trade

FREE = CostModel(0.0, 0.0)


def _months(n: int) -> pd.DatetimeIndex:
    return pd.date_range("2020-01-31", periods=n, freq="ME")


def _flat(n: int, *names: str) -> pd.DataFrame:
    return pd.DataFrame(0.0, index=_months(n), columns=list(names))


def _targets(frame: pd.DataFrame, rows: dict[int, list[float]]) -> pd.DataFrame:
    index = pd.DatetimeIndex([frame.index[i] for i in rows])
    return pd.DataFrame(list(rows.values()), index=index, columns=frame.columns, dtype=float)


def _run(frame: pd.DataFrame, rows: dict[int, list[float]], first: list[float],
         **changes: object) -> BacktestResult:  # fmt: skip
    kwargs: dict[str, object] = {
        "execution_lag": 1, "policy": TradeOnSignal(), "costs": FREE, "taxes": None,
        "initial_weights": pd.Series(first, index=frame.columns),
        "initial_value": Money.of("1000", "EUR"), "long_only": True,
    }  # fmt: skip
    kwargs.update(changes)
    return run_backtest_targets(frame, _targets(frame, rows), **kwargs)  # type: ignore[arg-type]


# --- the cap on trades and the smallest trade


def test_a_cap_covers_part_of_the_way() -> None:
    current = pd.Series({"A": 0.5, "B": 0.5})
    target = pd.Series({"A": 0.9, "B": 0.1})
    reached = TradeLimits(max_turnover=0.4, min_trade=0.0).apply(current, target)
    assert reached.to_list() == pytest.approx([0.7, 0.3])
    # a trade inside the cap is untouched
    assert TradeLimits(0.8, 0.0).apply(current, target).to_list() == [0.9, 0.1]


def test_small_moves_are_dropped_and_the_larger_side_scaled() -> None:
    current = pd.Series({"A": 0.30, "B": 0.40, "C": 0.30})
    target = pd.Series({"A": 0.40, "B": 0.305, "C": 0.295})
    reached = TradeLimits(None, 0.01).apply(current, target)
    assert (reached - current).to_list() == pytest.approx([0.095, -0.095, 0.0])
    # selling a whole holding never goes below zero: the buy is the side that shrinks
    out = TradeLimits(None, 0.01).apply(
        pd.Series({"A": 0.0, "B": 0.095, "C": 0.905}), pd.Series({"A": 0.10, "B": 0.0, "C": 0.90})
    )
    assert out.to_list() == pytest.approx([0.095, 0.0, 0.905])


def test_only_small_moves_is_no_trade() -> None:
    frame = _flat(3, "A", "B")
    result = _run(frame, {0: [0.505, 0.495]}, [0.5, 0.5], trade_limits=TradeLimits(None, 0.01))
    assert result.executions == ()
    assert result.weights.iloc[-1].to_list() == [0.5, 0.5]


def test_the_cap_comes_before_the_smallest_trade() -> None:
    # 50/50 to 90/10 capped at 0.1 moves 5 points a side: under a smallest trade of 6, nothing
    current, target = pd.Series({"A": 0.5, "B": 0.5}), pd.Series({"A": 0.9, "B": 0.1})
    assert TradeLimits(0.1, 0.06).apply(current, target).to_list() == [0.5, 0.5]
    assert TradeLimits(0.1, 0.04).apply(current, target).to_list() == pytest.approx([0.55, 0.45])


def test_a_capped_signal_goes_on_at_the_next_one() -> None:
    frame = _flat(4, "A", "B")
    result = _run(
        frame, {0: [0.9, 0.1], 1: [0.9, 0.1]}, [0.5, 0.5], trade_limits=TradeLimits(0.4, 0.0)
    )
    assert result.weights["A"].to_list() == pytest.approx([0.5, 0.7, 0.9, 0.9])


@pytest.mark.parametrize(("cap", "smallest"), [(0.0, 0.0), (-1.0, 0.0), (None, -0.1), (None, 1.0)])
def test_bad_trade_limits(cap: float | None, smallest: float) -> None:
    with pytest.raises(ValidationError):
        TradeLimits(cap, smallest)


# --- the relative band


def test_relative_band() -> None:
    policy = ThresholdPolicy(0.25, "target", relative=True)
    target = pd.Series({"A": 0.10, "B": 0.90})
    assert not policy.due(1, pd.Series({"A": 0.124, "B": 0.876}), target)
    assert policy.due(1, pd.Series({"A": 0.126, "B": 0.874}), target)


def test_relative_band_to_its_edge() -> None:
    policy = ThresholdPolicy(0.25, "band", relative=True)
    target = pd.Series({"A": 0.10, "B": 0.90})
    reached = policy.destination(pd.Series({"A": 0.15, "B": 0.85}), target)
    assert reached.to_list() == pytest.approx([0.125, 0.875])


def test_relative_band_leaves_a_block_with_no_target_at_once() -> None:
    policy = ThresholdPolicy(0.25, "target", relative=True)
    target = pd.Series({"A": 0.0, "B": 1.0})
    assert policy.due(1, pd.Series({"A": 0.01, "B": 0.99}), target)
    assert not policy.due(1, pd.Series({"A": 0.0, "B": 1.0}), target)


# --- costs per asset


def test_costs_per_asset() -> None:
    costs = CostModel(0.001, 0.0, by_asset={"B": 0.005})
    done = trade(pd.Series({"A": 0.5, "B": 0.5}), pd.Series({"A": 0.4, "B": 0.6}), 1000.0, costs)
    assert done.cost == pytest.approx(0.6)  # 100 sold at 0.1 %, 100 bought at 0.5 %
    result = _run(_flat(3, "A", "B"), {0: [0.4, 0.6]}, [0.5, 0.5], costs=costs)
    assert result.costs_paid == pytest.approx(0.6)
    assert result.net_values.iloc[-1] == pytest.approx(999.4)


def test_costs_per_asset_on_flows() -> None:
    frame = _flat(2, "A", "B")
    costs = CostModel(0.001, 0.0, by_asset={"B": 0.005})
    flows = pd.Series([100.0, -100.0], index=frame.index)
    result = _run(frame, {}, [0.5, 0.5], costs=costs, flows=flows)
    # 50 at 0.1 % and 50 at 0.5 % on the way in; the same shares on the way out
    assert [f.cost for f in result.flows] == pytest.approx([0.3, 0.3])


def test_costs_by_asset_are_checked() -> None:
    with pytest.raises(ValidationError, match="by_asset"):
        CostModel(0.001, 0.0, by_asset={"B": -0.1})
    with pytest.raises(ValidationError, match=r"not held.*C"):
        _run(_flat(2, "A", "B"), {}, [0.5, 0.5], costs=CostModel(0.0, 0.0, by_asset={"C": 0.1}))


# --- ongoing fees


def test_a_yearly_fee_for_twelve_months() -> None:
    frame = _flat(12, "A", "B")
    monthly = 1.0 - (1.0 - 0.012) ** (1 / 12)
    fees = pd.Series({"A": monthly, "B": monthly})
    result = _run(frame, {}, [0.5, 0.5], ongoing_fees=fees)
    assert result.net_values.iloc[-1] == pytest.approx(988.0)
    assert result.fees_paid == pytest.approx(12.0)
    assert result.gross_values.iloc[-1] == 1000.0


def test_fees_are_charged_after_the_return() -> None:
    frame = pd.DataFrame({"A": [0.10]}, index=_months(1))
    result = _run(frame, {}, [1.0], ongoing_fees=pd.Series({"A": 0.01}))
    assert result.net_values.iloc[-1] == pytest.approx(1000 * 1.1 * 0.99)
    assert result.fees_paid == pytest.approx(11.0)


@pytest.mark.parametrize("fees", [{"A": 0.1}, {"A": -0.1, "B": 0.0}, {"A": 1.0, "B": 0.0}])
def test_bad_fees(fees: dict[str, float]) -> None:
    with pytest.raises(ValidationError, match="ongoing_fees"):
        _run(_flat(2, "A", "B"), {}, [0.5, 0.5], ongoing_fees=pd.Series(fees))


# --- a ledger that opens after the data begin


def test_the_ledger_opens_at_begin_and_reads_earlier_decisions() -> None:
    frame = pd.DataFrame({"A": [0.5, 0.0, 0.1, 0.1], "B": [0.0] * 4}, index=_months(4))
    # decided at the close of month 2, the last before the ledger: it trades at the close of 3
    result = _run(frame, {1: [0.0, 1.0]}, [1.0, 0.0], begin=date(2020, 3, 1))
    assert list(result.net_returns.index) == list(frame.index[2:])
    assert result.net_values.index[0] == frame.index[1]
    assert result.net_returns.to_list() == pytest.approx([0.1, 0.0])
    assert result.executions[0].decided == date(2020, 2, 29)
    assert result.executions[0].executed == date(2020, 3, 31)


def test_a_decision_already_in_force_is_not_traded_again() -> None:
    frame = _flat(4, "A", "B")
    result = _run(frame, {0: [0.0, 1.0]}, [1.0, 0.0], begin=date(2020, 3, 1))
    assert result.executions == ()  # it would have traded at the close of month 2, before begin


def test_begin_on_the_first_period_changes_nothing() -> None:
    rng = np.random.default_rng(7)
    frame = pd.DataFrame(rng.normal(0.005, 0.03, (24, 2)), index=_months(24), columns=["A", "B"])
    rows = {3: [0.2, 0.8], 10: [0.9, 0.1]}
    plain = _run(frame, rows, [0.5, 0.5])
    same = _run(frame, rows, [0.5, 0.5], begin=date(2020, 1, 1))
    pd.testing.assert_series_equal(plain.net_returns, same.net_returns, check_exact=True)
    assert plain.executions == same.executions


@pytest.mark.parametrize("day", [date(2021, 1, 1), date(2020, 12, 31)])
def test_begin_after_the_data(day: date) -> None:
    with pytest.raises(ValidationError, match="begin"):
        _run(_flat(3, "A"), {}, [1.0], begin=day)


def test_flows_belong_to_the_ledger() -> None:
    frame = _flat(4, "A")
    with pytest.raises(ValidationError, match="flow dates"):
        _run(frame, {}, [1.0], begin=date(2020, 3, 1),
             flows=pd.Series([10.0], index=frame.index[:1]))  # fmt: skip


# --- what does not change


@pytest.mark.parametrize(
    "policy", [TradeOnSignal(), CalendarPolicy(3), ThresholdPolicy(0.05, "band")]
)
def test_neutral_settings_are_bit_identical(policy: object) -> None:
    rng = np.random.default_rng(11)
    frame = pd.DataFrame(rng.normal(0.005, 0.04, (60, 3)), index=_months(60), columns=list("ABC"))
    rows = {5: [0.2, 0.3, 0.5], 30: [0.6, 0.3, 0.1]}
    costs = CostModel(0.002, 1.0)
    plain = _run(frame, rows, [0.4, 0.4, 0.2], policy=policy, costs=costs)
    neutral = _run(
        frame, rows, [0.4, 0.4, 0.2], policy=policy, costs=costs,
        trade_limits=TradeLimits(None, 0.0), ongoing_fees=pd.Series(0.0, index=list("ABC")),
    )  # fmt: skip
    pd.testing.assert_series_equal(plain.net_values, neutral.net_values, check_exact=True)
    assert plain.executions == neutral.executions
    assert neutral.fees_paid == 0.0
