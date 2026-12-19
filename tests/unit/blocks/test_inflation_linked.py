"""US and UK inflation and US inflation-linked bonds, by hand (design note 22.2b)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from qrlab.blocks import (
    US_CPI_OCTOBER_2025,
    complete_us_cpi,
    inflation_returns,
    reference_cpi,
    tips_returns,
)
from qrlab.core.errors import ValidationError


def _monthly(values: dict[str, float]) -> pd.Series:
    months = pd.DatetimeIndex([pd.Timestamp(m) + pd.offsets.MonthEnd(0) for m in values])
    return pd.Series(list(values.values()), index=months, name="CPI")


CPI_2026 = _monthly({"2026-07": 333.918, "2026-08": 334.980, "2026-09": 336.940})
"""CPI-U of the BLS file of 2026-12-16."""


def test_the_reference_cpi_of_two_days() -> None:
    """30 October: July + 29/31 of July to August, 334.9114839, rounded 334.91148.

    30 November: August + 29/30 of August to September, 336.8746667, rounded 336.87467.
    """
    days = pd.DatetimeIndex(["2026-10-30", "2026-11-30"])
    reference = reference_cpi(CPI_2026, days)
    assert reference.tolist() == [334.91148, 336.87467]


def test_the_first_day_of_a_month_is_the_index_of_three_months_before() -> None:
    reference = reference_cpi(CPI_2026, pd.DatetimeIndex(["2026-10-01", "2026-11-01"]))
    assert reference.tolist() == [333.918, 334.980]


def test_the_reference_cpi_needs_both_months() -> None:
    with pytest.raises(ValidationError, match="no CPI for 2026-06"):
        reference_cpi(CPI_2026, pd.DatetimeIndex(["2026-09-15"]))
    gap = CPI_2026.copy()
    gap.iloc[1] = math.nan
    with pytest.raises(ValidationError, match="no CPI for 2026-08"):
        reference_cpi(gap, pd.DatetimeIndex(["2026-10-30"]))


def _rates(values: dict[str, float]) -> pd.Series:
    return pd.Series(list(values.values()), index=pd.DatetimeIndex(list(values))) / 100.0


def test_the_tips_ten_years_of_november_2026() -> None:
    """From the files of 2026-12-16; 31 days, 30 October to 30 November.

    delta 31 / 365.25 = 0.0848734; rate at the sale 2.8316 - 0.0848734 * 0.057 = 2.8267622;
    real log return (2.6416 * 10 - 2.8267622 * 9.9151266) / 100 = -0.0161171, real return
    -1.598787 %; reference CPI 336.87467 / 334.91148; return -1.021977 %.
    """
    nine = _rates({"2026-10-30": 2.6, "2026-11-30": 2.7746, "2026-12-11": 2.8})
    ten = _rates({"2026-10-30": 2.6416, "2026-11-30": 2.8316, "2026-12-11": 2.9})
    returns = tips_returns(nine, ten, CPI_2026, maturity=10)
    assert returns.index.tolist() == [pd.Timestamp("2026-11-30")]
    assert returns.iloc[0] == pytest.approx(-0.0102197689, abs=1e-10)
    assert returns.name == "tips_10y"


def test_a_tips_month_counts_only_when_the_next_has_started() -> None:
    rates = _rates({"2026-10-30": 2.6, "2026-11-30": 2.7})
    with pytest.raises(ValidationError, match="two finished months"):
        tips_returns(rates, rates, CPI_2026, maturity=10)


def test_without_inflation_a_tips_is_its_real_zero() -> None:
    flat = _monthly({"2026-07": 300.0, "2026-08": 300.0, "2026-09": 300.0})
    nine = _rates({"2026-10-30": 2.6, "2026-11-30": 2.7746, "2026-12-11": 2.8})
    ten = _rates({"2026-10-30": 2.6416, "2026-11-30": 2.8316, "2026-12-11": 2.9})
    returns = tips_returns(nine, ten, flat, maturity=10)
    assert returns.iloc[0] == pytest.approx(math.expm1(-0.0161170533), abs=1e-10)


def test_october_2025_takes_the_treasurys_value() -> None:
    """324.800 * (324.800 / 315.301) ** (1 / 12) = 325.6044, rounded 325.604.

    October +0.2475 % and November -0.4552 %; together -0.2087 %, the change from September to
    November, whatever the value.
    """
    assert round(324.800 * (324.800 / 315.301) ** (1 / 12), 3) == US_CPI_OCTOBER_2025
    cpi = _monthly({"2025-09": 324.800, "2025-10": math.nan, "2025-11": 324.122})
    inflation = inflation_returns(complete_us_cpi(cpi))
    assert inflation.tolist() == pytest.approx([0.0024753695, -0.0045515411], abs=1e-10)
    assert float(np.prod(1 + inflation.to_numpy())) - 1 == pytest.approx(
        324.122 / 324.800 - 1, abs=1e-14
    )


def test_no_other_month_is_filled() -> None:
    cpi = _monthly({"2025-08": 323.976, "2025-09": math.nan, "2025-10": math.nan})
    filled = complete_us_cpi(cpi)
    assert filled.iloc[2] == US_CPI_OCTOBER_2025
    assert math.isnan(filled.iloc[1])
    with pytest.raises(ValidationError, match="no value for 2025-09"):
        inflation_returns(filled)
    published = _monthly({"2025-09": 324.800, "2025-10": 325.0})
    assert complete_us_cpi(published).iloc[1] == 325.0


def test_uk_inflation_of_november_2026() -> None:
    """144.9 to 144.5: -0.27605 %."""
    inflation = inflation_returns(_monthly({"2026-10": 144.9, "2026-11": 144.5}))
    assert inflation.iloc[0] == pytest.approx(-0.0027605245, abs=1e-10)
