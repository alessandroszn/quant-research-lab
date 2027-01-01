"""Series beside a portfolio's falls (design note 22.22, D): every number by hand."""

from __future__ import annotations

import math
from typing import Any

import pandas as pd
import pytest

from qrlab.core.errors import ValidationError
from qrlab.lab.economy import around_falls, changes, from_100, worst_falls


def _row(frame: pd.DataFrame, name: object) -> dict[str, Any]:
    return {str(k): v for k, v in frame.loc[name].items()}  # type: ignore[call-overload]


def _quarters(first: str, values: list[float]) -> pd.Series:
    return pd.Series(values, index=pd.date_range(first, periods=len(values), freq="QE"))


def _months(first: str, values: list[float]) -> pd.Series:
    return pd.Series(values, index=pd.date_range(first, periods=len(values), freq="ME"))


def test_indices_start_at_100_on_the_first_date_they_all_have() -> None:
    frame = pd.DataFrame(
        {
            "IT": _quarters("2010-03-31", [80, 90, 100, 110]),
            "DE": _quarters("2010-06-30", [50, 55, 65]),
        }
    )
    found = from_100(frame)
    assert found.index[0] == pd.Timestamp("2010-06-30")  # Germany's first quarter
    assert found["IT"].tolist() == pytest.approx([100, 100 * 100 / 90, 100 * 110 / 90])
    assert found["DE"].tolist() == pytest.approx([100, 110, 130])
    apart = pd.DataFrame({"IT": _quarters("2010-03-31", [80]), "DE": _quarters("2010-06-30", [50])})
    with pytest.raises(ValidationError, match="IT, DE have no date in common"):
        from_100(apart)


def test_changes_are_ratios_for_an_index_and_differences_for_a_share() -> None:
    # Six years of quarters: 100, 101, … 124; the last is 124, a year before 120, five years 104.
    prices = pd.DataFrame({"IT": _quarters("2010-12-31", [100.0 + i for i in range(25)])})
    row = _row(changes(prices, relative=True), "IT")
    assert row["latest"] == 124.0
    assert row["year"] == pytest.approx(124 / 120 - 1)
    assert row["five_years"] == pytest.approx(124 / 104 - 1)
    assert row["whole"] == pytest.approx(0.24)
    assert row["highest_on"] == pd.Timestamp("2016-12-31")
    debts = pd.DataFrame({"IT": _quarters("2019-12-31", [1.1, 1.3, 1.25, 1.2, 1.15, math.nan])})
    row = _row(changes(debts, relative=False), "IT")
    assert row["last"] == pd.Timestamp("2020-12-31")  # its own last value
    assert row["year"] == pytest.approx(0.05)  # 1.15 - 1.10
    assert math.isnan(row["five_years"])  # a year and a quarter of data
    assert (row["highest"], row["highest_on"]) == (1.3, pd.Timestamp("2020-03-31"))


def test_the_falls_are_the_deepest_with_their_dates() -> None:
    # 1 -> 0.9 -> 0.99 (still below) -> 1.089 (new high) -> 0.8712 -> 0.95832: not recovered.
    returns = _months("2020-01-31", [-0.1, 0.1, 0.1, -0.2, 0.1])
    found = worst_falls(returns, 5)
    assert found["depth"].tolist() == pytest.approx([-0.2, -0.1])
    assert found.loc[0, "began"] == pd.Timestamp("2020-03-31")
    assert found.loc[0, "lowest"] == pd.Timestamp("2020-04-30")
    assert found["recovered"].isna().tolist() == [True, False]
    assert found.loc[1, "began"] == pd.Timestamp("2019-12-31")  # before the first month
    assert len(worst_falls(returns, 1)) == 1
    with pytest.raises(ValidationError, match="at least 1"):
        worst_falls(returns, 0)


def test_how_a_series_stood_when_the_fall_began() -> None:
    prices = pd.DataFrame({"IT": _quarters("2018-12-31", [100, 120, 110, 130, 125, 100])})
    falls = pd.DataFrame(
        {"began": [pd.Timestamp("2020-01-31")], "lowest": [pd.Timestamp("2020-03-31")]}
    )
    row = _row(around_falls(prices, falls, relative=True), 0)
    # The last value known by January is December 2019's 125; a year before (January 2019, so
    # December 2018) 100; at the lowest month, March 2020's 100.
    assert (row["fall"], row["line"], row["at_start"]) == (1, "IT", 125.0)
    assert row["year_before"] == pytest.approx(0.25)
    assert row["during"] == pytest.approx(-0.2)
    assert row["higher_than"] == pytest.approx(3 / 4)  # above 100, 120, 110, not 130
    early = falls.assign(began=pd.Timestamp("2018-06-30"), lowest=pd.Timestamp("2018-12-31"))
    row = _row(around_falls(prices, early, relative=True), 0)
    assert all(math.isnan(row[c]) for c in ("at_start", "year_before", "higher_than"))
    share = _row(around_falls(prices / 100, falls, relative=False), 0)
    assert share["during"] == pytest.approx(-0.25)
