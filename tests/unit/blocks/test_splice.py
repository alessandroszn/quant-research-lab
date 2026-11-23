"""A fund's history continued by its blocks (design note 15.4, step 15.4b).

Every expected value is the note's hand example 7, written before the code.
"""

from __future__ import annotations

import pandas as pd
import pytest

from qrlab.blocks import MIN_OWN_MONTHS, Splice, splice
from qrlab.core.errors import ValidationError


def _series(values: list[float], first: str, name: str = "vwce") -> pd.Series:
    index = pd.date_range(first, periods=len(values), freq="ME")
    return pd.Series(values, index=index, dtype=float, name=name)


def _fund(months: int = 36) -> pd.Series:
    return _series([0.001 * (i + 1) for i in range(months)], "2019-08-31")


# 7. The splice ----------------------------------------------------------------------------


def test_the_blocks_come_before_the_funds_first_month() -> None:
    mix = _series([0.01, 0.02], "2019-06-30", name="blocks")
    fund = _fund()
    result = splice(fund, mix)
    assert isinstance(result, Splice)
    assert result.own_from == pd.Timestamp("2019-08-31")
    assert result.blocks_to == pd.Timestamp("2019-07-31")
    assert result.returns.name == "vwce"
    assert list(result.returns.index[:3]) == list(pd.date_range("2019-06-30", periods=3, freq="ME"))
    assert result.returns.iloc[0] == 0.01
    assert result.returns.iloc[1] == 0.02
    pd.testing.assert_series_equal(result.returns.iloc[2:], fund)
    assert len(result.returns) == 38


def test_the_mix_after_the_funds_first_month_is_not_used() -> None:
    mix = _series([0.01, 0.02, 0.5, 0.5], "2019-06-30", name="blocks")
    result = splice(_fund(), mix)
    assert result.returns.loc["2019-08-31"] == 0.001
    assert len(result.returns) == 38


def test_thirty_five_own_months_are_refused_and_thirty_six_accepted() -> None:
    assert MIN_OWN_MONTHS == 36
    mix = _series([0.01, 0.02], "2019-06-30", name="blocks")
    with pytest.raises(
        ValidationError,
        match="vwce has 35 months of its own; a series continued by its blocks needs 36",
    ):
        splice(_fund(35), mix)
    assert splice(_fund(36), mix).own_from == pd.Timestamp("2019-08-31")


def test_blocks_that_start_with_the_fund_have_nothing_to_continue() -> None:
    mix = _series([0.01] * 40, "2019-08-31", name="blocks")
    with pytest.raises(ValidationError, match="the blocks start in 2019-08, not before vwce"):
        splice(_fund(), mix)


def test_blocks_that_stop_before_the_fund_leave_a_gap() -> None:
    mix = _series([0.01, 0.02], "2019-04-30", name="blocks")  # to 2019-05
    with pytest.raises(ValidationError, match="the blocks have no return for 2019-06"):
        splice(_fund(), mix)


def test_gaps_and_mid_month_labels_are_refused() -> None:
    mix = _series([0.01, 0.02], "2019-06-30", name="blocks")
    gappy = _fund(40).drop(pd.Timestamp("2020-01-31"))
    with pytest.raises(ValidationError, match="no return for 2020-01"):
        splice(gappy, mix)
    shifted = _fund()
    shifted.index = pd.DatetimeIndex(shifted.index) - pd.Timedelta(days=1)
    with pytest.raises(ValidationError, match="calendar month end"):
        splice(shifted, mix)
    with pytest.raises(ValidationError, match="NaN"):
        splice(_fund(), mix.where(mix > 0.015))


def test_the_inputs_are_left_unchanged() -> None:
    mix = _series([0.01, 0.02], "2019-06-30", name="blocks")
    fund = _fund()
    mix_copy, fund_copy = mix.copy(), fund.copy()
    splice(fund, mix)
    pd.testing.assert_series_equal(mix, mix_copy)
    pd.testing.assert_series_equal(fund, fund_copy)


# Which source a window comes from ---------------------------------------------------------


@pytest.mark.parametrize(
    ("first", "last", "source"),
    [
        ("2019-06", "2019-07", "blocks"),
        ("2019-08", "2020-03", "fund"),
        ("2019-07", "2019-09", "both"),
        ("2021-01", "2021-12", "fund"),
    ],
)
def test_a_window_names_its_source(first: str, last: str, source: str) -> None:
    result = splice(_fund(), _series([0.01, 0.02], "2019-06-30", name="blocks"))
    assert result.source(pd.Timestamp(first), pd.Timestamp(last)) == source


def test_an_empty_mix_and_an_unnamed_fund_are_named_in_the_message() -> None:
    with pytest.raises(ValidationError, match="the blocks have no month"):
        splice(_fund(), pd.Series([], index=pd.DatetimeIndex([]), dtype=float))
    with pytest.raises(ValidationError, match="the fund has 2 months of its own"):
        splice(pd.Series([0.01, 0.02], index=pd.date_range("2020-01-31", periods=2, freq="ME")),
               _series([0.01], "2019-12-31"))  # fmt: skip
