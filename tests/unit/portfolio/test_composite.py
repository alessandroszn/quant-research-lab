"""A benchmark of several components (design note 20.3), with the note's hand values.

A in euros: 100, 110, 99. B in dollars: 200, 200, 220, with a dollar at 0.80, 0.84, 0.80 euros:
160, 168, 176. Weights 60/40.

- First period: 0.6 x 10 % + 0.4 x 5 % = 8 %.
- Weights before the rebalancing: 0.66 / 1.08 = 61.1111 % and 0.42 / 1.08 = 38.8889 %.
- Second period, monthly: -6 % + 0.4 x 4.761905 % = -4.095238 %, C = 1.0357714.
- Second period, never: C = 0.6 x 0.99 + 0.4 x 1.10 = 1.034, so -4.259259 %.
- A change to 30/70 at the first close: -3 % + 3.333333 % = 0.333333 %, C = 1.0836.
"""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from qrlab.core.errors import ValidationError
from qrlab.core.money import Currency, Money
from qrlab.lab.history import hold
from qrlab.optimization.rebalancing import CalendarPolicy, CostModel
from qrlab.portfolio import (
    Rebalancing,
    WeightChange,
    composite_level,
    weights_held,
    weights_in_force,
)

DAYS = pd.DatetimeIndex(["2026-01-30", "2026-02-27", "2026-03-31"])
VALUES = pd.DataFrame({"a": [100.0, 110.0, 99.0], "b": [160.0, 168.0, 176.0]}, index=DAYS)
MIX = {"a": 0.6, "b": 0.4}


def _returns(level: pd.Series) -> list[float]:
    return level.pct_change().iloc[1:].tolist()


def test_monthly_by_hand() -> None:
    path = composite_level(VALUES, MIX, rebalancing=Rebalancing.MONTHLY)
    assert path.level.tolist() == pytest.approx([1.0, 1.08, 1.0357714285714286], abs=1e-12)
    assert _returns(path.level) == pytest.approx([0.08, -0.04095238095238095], abs=1e-12)
    rows = path.rebalancings
    # The start, then the end of February; nothing at the last date, where no period follows.
    assert rows.index.get_level_values("date").unique().tolist() == [DAYS[0], DAYS[1]]
    second = rows.xs(DAYS[1], level="date")
    assert second["before"].tolist() == pytest.approx([0.66 / 1.08, 0.42 / 1.08], abs=1e-12)
    assert second["after"].tolist() == [0.6, 0.4]


def test_never_by_hand() -> None:
    path = composite_level(VALUES, MIX, rebalancing=Rebalancing.NEVER)
    assert path.level.tolist() == pytest.approx([1.0, 1.08, 1.034], abs=1e-12)
    assert _returns(path.level)[1] == pytest.approx(-0.04259259259259259, abs=1e-12)
    assert len(path.rebalancings) == 2  # only the start


def test_new_weights_apply_at_the_first_close_on_or_after_their_date() -> None:
    change = WeightChange(date(2026, 2, 10), {"a": 0.3, "b": 0.7})
    path = composite_level(VALUES, MIX, rebalancing=Rebalancing.NEVER, changes=[change])
    assert path.level.tolist() == pytest.approx([1.0, 1.08, 1.0836], abs=1e-12)
    assert path.rebalancings.xs(DAYS[1], level="date")["after"].tolist() == [0.3, 0.7]


def test_quarters_and_years_end_on_the_last_date_they_hold() -> None:
    days = pd.DatetimeIndex(
        ["2025-11-28", "2025-12-15", "2025-12-30", "2026-01-30", "2026-03-20", "2026-04-30"]
    )
    values = pd.DataFrame({"a": [1.0, 1.1, 1.2, 1.3, 1.4, 1.5], "b": 1.0}, index=days)

    def dates(rule: Rebalancing) -> list[str]:
        rows = composite_level(values, MIX, rebalancing=rule).rebalancings
        found = rows.index.get_level_values("date").unique()[1:]
        return [f"{d:%Y-%m-%d}" for d in found]

    assert dates(Rebalancing.YEARLY) == ["2025-12-30"]
    assert dates(Rebalancing.QUARTERLY) == ["2025-12-30", "2026-03-20"]
    assert dates(Rebalancing.MONTHLY) == ["2025-12-30", "2026-01-30", "2026-03-20"]


def test_one_component_is_itself_whatever_the_rule() -> None:
    for rule in Rebalancing:
        path = composite_level(VALUES[["b"]], {"b": 1.0}, rebalancing=rule)
        assert path.level.tolist() == pytest.approx([1.0, 1.05, 1.1], abs=1e-15)


def test_a_component_needs_values_only_while_it_is_held() -> None:
    values = VALUES.assign(new=[np.nan, 50.0, 55.0])
    change = WeightChange(date(2026, 2, 27), {"new": 1.0})
    path = composite_level(values, MIX, rebalancing=Rebalancing.NEVER, changes=[change])
    assert path.level.tolist() == pytest.approx([1.0, 1.08, 1.08 * 1.1], abs=1e-12)
    force = weights_in_force(DAYS, MIX, [change])
    assert force["new"].tolist() == [0.0, 1.0, 1.0]
    with pytest.raises(ValidationError, match="new has no value on 2026-02-27"):
        composite_level(
            values.assign(new=[np.nan, np.nan, 55.0]), MIX, rebalancing=Rebalancing.NEVER,
            changes=[change],
        )  # fmt: skip


def test_a_change_after_the_last_date_waits() -> None:
    later = WeightChange(date(2027, 1, 1), {"a": 1.0})
    with_change = composite_level(VALUES, MIX, rebalancing=Rebalancing.MONTHLY, changes=[later])
    without = composite_level(VALUES, MIX, rebalancing=Rebalancing.MONTHLY)
    pd.testing.assert_series_equal(with_change.level, without.level)
    pd.testing.assert_frame_equal(with_change.rebalancings, without.rebalancings)


@pytest.mark.parametrize(("rule", "every"), [("never", None), ("monthly", 1), ("yearly", 12)])
def test_it_equals_the_labs_engine_without_costs(
    rng: np.random.Generator, rule: str, every: int | None
) -> None:
    ends = pd.date_range("2005-01-31", periods=60, freq="ME")  # from January: years are calendar
    returns = pd.DataFrame(rng.normal(0.005, 0.04, (60, 2)), index=ends, columns=["a", "b"])
    start = pd.DataFrame(1.0, index=[pd.Timestamp("2004-12-31")], columns=["a", "b"])
    values = pd.concat([start, (1.0 + returns).cumprod()])
    held = hold(
        returns, pd.Series(MIX), policy=None if every is None else CalendarPolicy(every),
        costs=CostModel(0.0, 0.0), tax=None, initial_value=Money(Decimal(1000), Currency("EUR")),
    )  # fmt: skip
    path = composite_level(values, MIX, rebalancing=Rebalancing(rule))
    assert _returns(path.level) == pytest.approx(held.net_returns.tolist(), abs=1e-13)


@pytest.mark.parametrize(
    ("weights", "message"),
    [
        ({"a": 0.6, "b": 0.3}, "add up to 0.9"),
        ({"a": 1.2, "b": -0.2}, "b: a weight must be a positive number"),
        ({"a": 1.0, "b": 0.0}, "b: a weight must be a positive number"),
        ({"a": 0.6, "c": 0.4}, r"no values for \['c'\]"),
        ({}, "at least one component"),
        ({"a": True}, "a: a weight must be a positive number"),
    ],
)
def test_bad_weights_are_refused(weights: dict[str, float], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        composite_level(VALUES, weights, rebalancing=Rebalancing.NEVER)


def test_changes_must_follow_the_first_date_in_order() -> None:
    early = WeightChange(date(2026, 1, 30), {"a": 1.0})
    with pytest.raises(ValidationError, match="after the first date compared, 2026-01-30"):
        weights_in_force(DAYS, MIX, [early])
    one, two = (WeightChange(date(2026, 2, d), {"a": 1.0}) for d in (20, 10))
    with pytest.raises(ValidationError, match="in date order"):
        weights_in_force(DAYS, MIX, [one, two])
    with pytest.raises(ValidationError, match="both apply on 2026-02-27"):
        weights_in_force(DAYS, MIX, [two, one])


def test_bad_values_are_refused() -> None:
    with pytest.raises(ValidationError, match="sorted"):
        composite_level(VALUES.iloc[::-1], MIX, rebalancing=Rebalancing.NEVER)
    with pytest.raises(ValidationError, match="at least one date"):
        composite_level(VALUES.iloc[:0], MIX, rebalancing=Rebalancing.NEVER)
    with pytest.raises(ValidationError, match="a has no value on 2026-02-27"):
        composite_level(VALUES.assign(a=[1.0, 0.0, 1.0]), MIX, rebalancing=Rebalancing.NEVER)


def test_the_weights_a_period_starts_with() -> None:
    """60/40, a gains 10 % then loses 5 %, b gains 0 then 5 %: 0.66/1.06, then back to 60/40."""
    days = pd.DatetimeIndex(["2025-11-30", "2025-12-31", "2026-01-31"])
    values = pd.DataFrame({"a": [1.0, 1.1, 1.045], "b": [1.0, 1.0, 1.05]}, index=days)
    drift = weights_held(values, composite_level(values, MIX, rebalancing=Rebalancing.NEVER))
    assert drift["a"].tolist() == pytest.approx([0.6, 0.66 / 1.06, 0.627 / 1.047])
    back = weights_held(values, composite_level(values, MIX, rebalancing=Rebalancing.YEARLY))
    assert back["a"].tolist() == pytest.approx([0.6, 0.6, 0.57 / 0.99])


def test_the_weights_held_give_the_composite_s_returns(rng: np.random.Generator) -> None:
    ends = pd.date_range("2020-01-31", periods=40, freq="ME")
    grown = np.cumprod(1.0 + rng.normal(0.005, 0.04, (40, 3)), axis=0)
    values = pd.DataFrame(grown, index=ends, columns=["a", "b", "c"])
    values.loc[ends[:10], "c"] = np.nan  # not held yet
    changes = [WeightChange(date(2021, 5, 3), {"b": 0.3, "c": 0.7})]
    path = composite_level(values, MIX, rebalancing=Rebalancing.QUARTERLY, changes=changes)
    held = weights_held(values, path)
    assert held.sum(axis=1).tolist() == pytest.approx([1.0] * 40)
    earned = (held.shift(1) * values.pct_change(fill_method=None)).sum(axis=1).iloc[1:]
    assert earned.tolist() == pytest.approx(_returns(path.level), abs=1e-13)
