"""A fund against the blocks it is mapped to (design note 15.4, step 15.4a).

Every expected value is the note's hand calculation, written before the code.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from qrlab.blocks import (
    MAX_TER,
    BlockComparison,
    against_blocks,
    check_shares,
    fit_against_blocks,
    mix_returns,
    years_against_blocks,
)
from qrlab.core.errors import ValidationError


def _months(first: str, n: int) -> pd.DatetimeIndex:
    return pd.date_range(first, periods=n, freq="ME")


def _series(values: list[float], first: str = "2020-01-31") -> pd.Series:
    return pd.Series(values, index=_months(first, len(values)), dtype=float)


# 1. The mix -------------------------------------------------------------------------------


def test_the_mix_is_rebalanced_monthly_to_the_shares() -> None:
    blocks = pd.DataFrame(
        {"developed_equity": [0.02, 0.01], "emerging_equity": [-0.01, 0.03], "euro_cash": [0, 0]},
        index=_months("2020-01-31", 2),
    )
    mix = mix_returns(blocks, {"developed_equity": 0.9, "emerging_equity": 0.1})
    assert mix.iloc[0] == pytest.approx(0.017, abs=1e-15)  # 0.9 x 2 % + 0.1 x -1 %
    assert mix.iloc[1] == pytest.approx(0.012, abs=1e-15)  # 0.9 x 1 % + 0.1 x 3 %
    assert mix.name == "blocks"
    assert list(mix.index) == list(blocks.index)


def test_the_mix_refuses_a_missing_block_or_value() -> None:
    blocks = pd.DataFrame({"developed_equity": [0.02, np.nan]}, index=_months("2020-01-31", 2))
    with pytest.raises(ValidationError, match="emerging_equity"):
        mix_returns(blocks, {"developed_equity": 0.9, "emerging_equity": 0.1})
    with pytest.raises(ValidationError, match="NaN"):
        mix_returns(blocks, {"developed_equity": 1.0})


@pytest.mark.parametrize(
    ("shares", "match"),
    [
        ({"developed_equity": 0.9, "emerging_equity": 0.2}, "add up to 1.1"),
        ({"world_equity": 1.0}, "not a building block"),
        ({"developed_equity": 0.0, "emerging_equity": 1.0}, r"in \(0, 1\]"),
        ({}, "at least one block"),
        ({"developed_equity": "1"}, "must be a number"),
    ],
)
def test_the_shares_follow_the_mapping_rules(shares: dict[str, object], match: str) -> None:
    with pytest.raises(ValidationError, match=match):
        check_shares(shares, "against")


def test_good_shares_come_back_as_floats_in_order() -> None:
    assert check_shares({"emerging_equity": 0.1, "developed_equity": 0.9}, "against") == {
        "emerging_equity": 0.1,
        "developed_equity": 0.9,
    }


# 2. Block tracking error ------------------------------------------------------------------


def test_block_tracking_error_by_hand() -> None:
    mix = _series([0.01, 0.02, -0.01, 0.00])
    fund = mix + np.array([0.001, -0.001, 0.003, -0.003])
    result = against_blocks(fund, mix)
    # Mean 0; squares 1, 1, 9, 9 (x 1e-6) sum to 20e-6; / 3; root; x sqrt(12).
    assert result.block_tracking_error == pytest.approx(math.sqrt(20e-6 / 3) * math.sqrt(12))
    assert result.block_tracking_error == pytest.approx(0.0089443, abs=1e-7)
    assert result.months == 4
    assert result.fund_annualised is None  # four months: nothing annualised
    assert result.block_difference is None


# 3. Block difference and TER --------------------------------------------------------------


def _grows(total: float, n: int) -> list[float]:
    return [total ** (1 / n) - 1] * n


def test_block_difference_and_ter_by_hand() -> None:
    fund = _series(_grows(1.10, 24))
    mix = _series(_grows(1.12, 24))
    result = against_blocks(fund, mix, ter=0.0022)
    assert result.fund_annualised == pytest.approx(0.048809, abs=1e-6)  # 1.10 ** 0.5 - 1
    assert result.blocks_annualised == pytest.approx(0.058301, abs=1e-6)  # 1.12 ** 0.5 - 1
    assert result.block_difference == pytest.approx(-0.009492, abs=1e-6)
    assert result.ter == 0.0022
    assert result.difference_plus_ter == pytest.approx(-0.007292, abs=1e-6)
    assert result.first == pd.Timestamp("2020-01-31")
    assert result.last == pd.Timestamp("2021-12-31")
    assert result.block_tracking_error == pytest.approx(0.0, abs=1e-12)


def test_without_a_ter_the_sum_is_empty() -> None:
    result = against_blocks(_series(_grows(1.10, 12)), _series(_grows(1.12, 12)))
    assert result.ter is None
    assert result.difference_plus_ter is None
    assert result.block_difference == pytest.approx(-0.02, abs=1e-12)


# 4. Below a year --------------------------------------------------------------------------


def test_eleven_months_are_not_annualised() -> None:
    result = against_blocks(_series(_grows(1.05, 11)), _series(_grows(1.06, 11)), ter=0.002)
    assert isinstance(result, BlockComparison)
    assert (result.fund_annualised, result.blocks_annualised) == (None, None)
    assert (result.block_difference, result.difference_plus_ter) == (None, None)
    assert result.block_tracking_error == pytest.approx(0.0, abs=1e-12)
    assert result.ter == 0.002


def test_two_months_have_no_tracking_error() -> None:
    result = against_blocks(_series([0.01, 0.02]), _series([0.01, 0.03]))
    assert result.block_tracking_error is None
    assert result.months == 2


# 5. Calendar years ------------------------------------------------------------------------


def test_only_complete_calendar_years_are_shown() -> None:
    n = 29  # 2019-08 to 2021-12
    rng = np.random.default_rng(1)
    mix = _series(list(rng.normal(0.005, 0.02, n)), first="2019-08-31")
    fund = mix.copy()
    year_2020 = pd.DatetimeIndex(fund.index).year == 2020
    fund[year_2020] = _grows(1.10, 12)
    mix[year_2020] = _grows(1.11, 12)
    years = years_against_blocks(fund, mix)
    assert list(years.index) == [2020, 2021]
    assert list(years.columns) == ["fund", "blocks", "difference"]
    assert years.loc[2020, "fund"] == pytest.approx(0.10, abs=1e-12)
    assert years.loc[2020, "blocks"] == pytest.approx(0.11, abs=1e-12)
    assert years.loc[2020, "difference"] == pytest.approx(-0.01, abs=1e-12)
    assert years.loc[2021, "difference"] == pytest.approx(0.0, abs=1e-12)


def test_no_complete_year_gives_an_empty_table() -> None:
    years = years_against_blocks(_series([0.01] * 11), _series([0.02] * 11))
    assert years.empty
    assert list(years.columns) == ["fund", "blocks", "difference"]


# 6. Beta and correlation ------------------------------------------------------------------


def test_beta_and_correlation_by_hand() -> None:
    mix = _series([0.01, -0.02, 0.03])
    fund = 0.98 * mix - 0.0001
    fit = fit_against_blocks(fund, mix)
    assert fit.beta == pytest.approx(0.98, abs=1e-12)
    assert fit.correlation == pytest.approx(1.0, abs=1e-12)
    assert fit.months == 3


def test_beta_and_correlation_against_numpy() -> None:
    rng = np.random.default_rng(7)
    mix = _series(list(rng.normal(0.005, 0.04, 60)))
    fund = mix * 1.02 + rng.normal(0.0, 0.003, 60)
    fit = fit_against_blocks(fund, mix)
    slope = np.polyfit(mix.to_numpy(), fund.to_numpy(), 1)[0]
    assert fit.beta == pytest.approx(slope, rel=1e-10)
    assert fit.correlation == pytest.approx(np.corrcoef(fund, mix)[0, 1], rel=1e-12)


def test_a_flat_mix_or_too_few_months_have_no_fit() -> None:
    flat = fit_against_blocks(_series([0.01, 0.02, 0.03]), _series([0.01, 0.01, 0.01]))
    assert (flat.beta, flat.correlation) == (None, None)
    flat_fund = fit_against_blocks(_series([0.01, 0.01, 0.01]), _series([0.01, 0.02, 0.03]))
    assert flat_fund.beta == pytest.approx(0.0, abs=1e-15)
    assert flat_fund.correlation is None
    short = fit_against_blocks(_series([0.01, 0.02]), _series([0.01, 0.03]))
    assert (short.beta, short.correlation, short.months) == (None, None, 2)


# Refusals ---------------------------------------------------------------------------------


def test_the_two_series_must_share_their_months() -> None:
    with pytest.raises(ValidationError):
        against_blocks(_series([0.01, 0.02]), _series([0.01, 0.02], first="2020-02-29"))
    with pytest.raises(ValidationError):
        fit_against_blocks(_series([0.01, 0.02, 0.0]), _series([0.01, 0.02]))
    with pytest.raises(ValidationError):
        years_against_blocks(_series([0.01, 0.02]), _series([0.01, 0.02, 0.0]))


def test_missing_values_and_gaps_are_refused() -> None:
    with pytest.raises(ValidationError):
        against_blocks(_series([0.01, np.nan]), _series([0.01, 0.02]))
    gap = pd.DatetimeIndex(["2020-01-31", "2020-03-31"])
    fund = pd.Series([0.01, 0.02], index=gap)
    with pytest.raises(ValidationError, match="2020-02"):
        against_blocks(fund, fund.copy())
    mid = pd.Series([0.01, 0.02], index=pd.DatetimeIndex(["2020-01-15", "2020-02-15"]))
    with pytest.raises(ValidationError, match="month end"):
        against_blocks(mid, mid.copy())
    with pytest.raises(ValidationError, match="no month"):
        against_blocks(_series([]), _series([]))


@pytest.mark.parametrize("ter", [-0.001, MAX_TER, 0.07, math.nan])
def test_a_ter_outside_its_range_is_refused(ter: float) -> None:
    with pytest.raises(ValidationError, match="ter"):
        against_blocks(_series([0.01, 0.02]), _series([0.01, 0.02]), ter=ter)


def test_the_inputs_are_not_changed() -> None:
    fund, mix = _series([0.01, 0.02, 0.03]), _series([0.02, 0.01, 0.0])
    before = (fund.copy(), mix.copy())
    against_blocks(fund, mix)
    fit_against_blocks(fund, mix)
    years_against_blocks(fund, mix)
    pd.testing.assert_series_equal(fund, before[0])
    pd.testing.assert_series_equal(mix, before[1])
