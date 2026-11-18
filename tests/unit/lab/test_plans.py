"""Plans, the money-weighted return and cohorts, by hand (design note 14.2b)."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from qrlab.core.calendar import Frequency
from qrlab.core.errors import ValidationError
from qrlab.core.money import Money
from qrlab.lab import (
    Plan,
    cohort_summary,
    cohorts,
    hold,
    money_weighted,
    period_starts,
    plan_flows,
    plan_records,
    price_index,
)
from qrlab.optimization.rebalancing import CostModel

YEARS = pd.date_range("2001-12-31", periods=3, freq="YE")
ONE = pd.Series({"a": 1.0})
NO_COSTS = CostModel(0.0, 0.0)


def _hold(returns: pd.Series, flows: pd.Series | None, initial: str = "1000") -> object:
    return hold(
        returns.to_frame("a"), ONE, policy=None, costs=NO_COSTS, tax=None,
        initial_value=Money.of(initial, "EUR"), flows=flows,
    )  # fmt: skip


def test_plan_flows_and_period_starts() -> None:
    index = pd.Series([1.10, 1.21, 1.331], index=YEARS)
    assert plan_flows(YEARS, Plan(-100.0, False), None).tolist() == [-100.0] * 3
    # Indexed: each flow is the plan's amount times the price level at the period's start.
    assert plan_flows(YEARS, Plan(-100.0, True), index).tolist() == pytest.approx(
        [-100.0, -110.0, -121.0]
    )
    with pytest.raises(ValidationError, match="an indexed plan needs a price index"):
        plan_flows(YEARS, Plan(-100.0, True), None)
    with pytest.raises(ValidationError, match="finite number"):
        Plan(math.inf, False)
    starts = period_starts(YEARS, Frequency.ANNUAL)
    assert [f"{d:%Y-%m-%d}" for d in starts] == ["2000-12-31", "2001-12-31", "2002-12-31"]
    months = pd.date_range("2024-01-31", periods=2, freq="ME")
    assert f"{period_starts(months, Frequency.MONTHLY)[0]:%Y-%m-%d}" == "2023-12-31"


def test_the_money_weighted_return_by_hand() -> None:
    """1000 in, 10 % a year, 1000 more after a year: 2310 at the end, exactly 10 %."""
    returns = pd.Series([0.10, 0.10], index=YEARS[:2])
    result = _hold(returns, pd.Series([1000.0], index=YEARS[1:2]))
    assert result.net_values.iloc[-1] == pytest.approx(2310.0)  # type: ignore[attr-defined]
    starts = period_starts(YEARS[:2], Frequency.ANNUAL)
    assert money_weighted(result, starts) == pytest.approx(0.10, abs=1e-10)  # type: ignore[arg-type]
    # Prices up 5 % a year: every amount in real terms, so 1.10 / 1.05 - 1.
    index = pd.Series([1.05, 1.05**2], index=YEARS[:2])
    real = money_weighted(result, starts, index=index)  # type: ignore[arg-type]
    assert real == pytest.approx(1.10 / 1.05 - 1, abs=1e-10)
    nothing = _hold(pd.Series([-1.0 + 1e-9], index=YEARS[:1]), None)
    assert math.isnan(money_weighted(nothing, period_starts(YEARS[:1], Frequency.ANNUAL)))  # type: ignore[arg-type]


def test_cohorts_by_hand() -> None:
    """Three years of 0 %, -50 % and +20 %; a two-year plan withdrawing 300 a year from 1000."""
    returns = pd.DataFrame({"a": [0.0, -0.5, 0.2]}, index=YEARS)
    index = pd.Series([1.0, 1.0, 1.0], index=YEARS)
    table = cohorts(
        returns, ONE, policy=None, costs=NO_COSTS, tax=None,
        initial_value=Money.of("1000", "EUR"), plan=Plan(-300.0, False), horizon_years=2,
        frequency=Frequency.ANNUAL, inflation=index - 1.0,
    )  # fmt: skip
    assert table["start"].tolist() == ["2000", "2001"]
    first, second = table.iloc[0], table.iloc[1]
    # From 2000: 1000 - 300 = 700 at 0 %, then 700 - 300 = 400 at -50 %: 200 at the end.
    assert first["final_value"] == pytest.approx(200.0)
    assert first["final_real_value"] == pytest.approx(200.0)
    assert first["paid_in_real"] == pytest.approx(1000.0)
    assert first["taken_out_real"] == pytest.approx(600.0)
    assert not first["depleted"]
    assert first["worst_real_drawdown"] == pytest.approx(-0.5)
    # From 2001: 700 at -50 % is 350; 350 - 300 = 50, then +20 %: 60.
    assert second["final_value"] == pytest.approx(60.0)
    summary = cohort_summary(table, real=True)
    row = summary.loc["final_real_value"]
    assert row["cohorts"] == 2
    assert row["p50"] == pytest.approx(130.0)
    assert (row["worst_start"], row["best_start"]) == ("2001", "2000")
    assert row["share_depleted"] == 0.0
    # Both ended with less than they paid in, counting what they took out: 800 and 660.
    assert row["share_lost"] == 1.0
    assert "not a probability" in str(row["note"])


def test_a_cohort_that_runs_out_and_one_too_long() -> None:
    returns = pd.DataFrame({"a": [-0.5, 0.0]}, index=YEARS[:2])
    table = cohorts(
        returns, ONE, policy=None, costs=NO_COSTS, tax=None,
        initial_value=Money.of("1000", "EUR"), plan=Plan(-600.0, False), horizon_years=2,
        frequency=Frequency.ANNUAL, inflation=None,
    )  # fmt: skip
    (row,) = table.to_dict("records")
    assert row["depleted"]
    assert row["depleted_on"] == "2002"  # 1000 - 600 = 400 at -50 % = 200 < 600
    assert row["final_value"] == 0.0
    assert math.isnan(row["final_real_value"])
    nominal = cohort_summary(table, real=False)
    assert nominal.loc["final_value", "share_depleted"] == 1.0
    assert "share_lost" not in nominal.columns
    none = cohorts(
        returns, ONE, policy=None, costs=NO_COSTS, tax=None,
        initial_value=Money.of("1000", "EUR"), plan=Plan(-1.0, False), horizon_years=3,
        frequency=Frequency.ANNUAL, inflation=None,
    )  # fmt: skip
    assert none.empty
    empty = cohort_summary(none, real=False)
    assert "no cohort" in str(empty.loc["final_value", "note"])
    with pytest.raises(ValidationError, match="cohort horizon"):
        cohorts(
            returns, ONE, policy=None, costs=NO_COSTS, tax=None,
            initial_value=Money.of("1000", "EUR"), plan=Plan(-1.0, False), horizon_years=0,
            frequency=Frequency.ANNUAL, inflation=None,
        )  # fmt: skip


def test_the_flow_records() -> None:
    returns = pd.Series([0.0, 0.0], index=YEARS[:2])
    result = _hold(returns, pd.Series([50.0, -20.0], index=YEARS[:2]))
    table = plan_records(result, Frequency.ANNUAL)  # type: ignore[arg-type]
    assert table["period"].tolist() == ["2001", "2002"]
    assert table["made"].tolist() == [50.0, -20.0]
    assert price_index(pd.Series([0.1], index=YEARS[:1]), YEARS[:1]).tolist() == [1.1]


def test_a_saving_cohort_in_real_terms() -> None:
    """100 a year paid in while prices rise 10 % a year: the real amounts are deflated."""
    returns = pd.DataFrame({"a": [0.0, 0.0]}, index=YEARS[:2])
    table = cohorts(
        returns, ONE, policy=None, costs=NO_COSTS, tax=None,
        initial_value=Money.of("1000", "EUR"), plan=Plan(100.0, False), horizon_years=2,
        frequency=Frequency.ANNUAL, inflation=pd.Series([0.10, 0.10], index=YEARS[:2]),
    )  # fmt: skip
    (row,) = table.to_dict("records")
    # Paid in: 1000 at the start, 100 at the start of each year (price levels 1 and 1.1).
    assert row["paid_in_real"] == pytest.approx(1000 + 100 / 1.0 + 100 / 1.1)
    assert row["final_value"] == pytest.approx(1200.0)
    assert row["final_real_value"] == pytest.approx(1200 / 1.21)
    assert row["taken_out_real"] == 0.0
