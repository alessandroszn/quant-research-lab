"""The Belgian and Japanese bond blocks of design note 22.4, by hand."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest

from qrlab.blocks import CATALOGUE, block
from qrlab.data.mof_japan import JGB_CURRENT_DATASET, JGB_HISTORY_DATASET, JGB_MATURITIES
from qrlab.data.nbb import OLO_CURVE_DATASET, OLO_MATURITIES


@dataclass(frozen=True)
class _Parsed:
    data: pd.DataFrame


def _curve(days: list[str], maturities: tuple[int, ...], rates: dict[int, float]) -> pd.DataFrame:
    index = pd.DatetimeIndex(days)
    return pd.DataFrame(
        {f"Y{m:02d}": [rates.get(m, rates[max(rates)])] * len(index) for m in maturities},
        index=index,
    )


def test_belgian_two_years_on_an_unchanged_curve() -> None:
    """Par 2 % at one year and 3 % at two, at the end of October and of November 2026.

    z1 = ln 1.02, z2 = -ln(0.9423187) / 2 = 0.0297058827; 31 days, delta = 31 / 365.25. The zero
    is bought at z2 for 2 years and sold at z2 - delta (z2 - z1) for 2 - delta years.
    """
    days = ["2026-10-30", "2026-11-30", "2026-12-18"]  # December is still running (TARGET2)
    curve = _curve(days, OLO_MATURITIES, {1: 0.02, 2: 0.03})
    returns = block("belgium_gov_2y").returns({OLO_CURVE_DATASET: _Parsed(curve)})  # type: ignore[dict-item]
    z1, z2 = math.log(1.02), 0.0297058827
    delta = 31 / 365.25  # 30 October to 30 November
    log_return = z2 * 2 - (z2 - delta * (z2 - z1)) * (2 - delta)
    assert returns.index.tolist() == [pd.Timestamp("2026-11-30")]
    assert returns.iloc[0] == pytest.approx(math.expm1(log_return), abs=1e-9)
    assert returns.name == "belgium_gov_2y"


def test_japanese_ten_years_on_a_flat_curve_and_the_closed_month_rule() -> None:
    """A flat 3 % semi-annual par curve is a flat zero curve, 2 ln 1.015: the zero earns it."""
    days = ["2026-09-30", "2026-10-30", "2026-11-30"]
    history = _curve(days, JGB_MATURITIES, {1: 0.03})
    current = _curve(["2026-11-30", "2026-12-01"], JGB_MATURITIES, {1: 0.03})
    data = {JGB_HISTORY_DATASET: _Parsed(history), JGB_CURRENT_DATASET: _Parsed(current)}
    returns = block("japan_gov_10y").returns(data)  # type: ignore[arg-type]
    z = 2 * math.log(1.015)
    days_held = np.array([30.0, 31.0])  # 30 September to 30 October to 30 November
    assert returns.index.tolist() == [pd.Timestamp("2026-10-31"), pd.Timestamp("2026-11-30")]
    assert np.allclose(returns.to_numpy(), np.expm1(z * days_held / 365.25), atol=1e-12)
    alone = block("japan_gov_10y").returns(
        {JGB_HISTORY_DATASET: _Parsed(history), JGB_CURRENT_DATASET: _Parsed(history.iloc[:0])}  # type: ignore[dict-item]
    )
    assert alone.index[-1] == pd.Timestamp("2026-10-31")  # without a December day


def test_the_new_blocks_are_in_the_catalogue_with_their_sources() -> None:
    assert {f"belgium_gov_{m}y" for m in (2, 5, 10, 20)} <= set(CATALOGUE)
    assert {f"japan_gov_{m}y" for m in (2, 5, 10)} <= set(CATALOGUE)
    assert "japan_gov_20y" not in CATALOGUE  # missed the bound on the Bundesbank's curve
    assert block("belgium_gov_10y").first_month == "1994-01"
    assert block("japan_gov_10y").first_month == "1986-08"
    assert block("japan_gov_2y").currency == "JPY"
    assert block("belgium_gov_20y").construction == "model"
