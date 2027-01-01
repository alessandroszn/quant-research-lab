"""The premia of share factors (design note 22.22, D): by hand and against statsmodels."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from qrlab.core.errors import ValidationError
from qrlab.lab.premia import MIN_MONTHS, before_and_after, premia, unbroken
from qrlab.stats.multiple_testing import Correction


def _row(frame: pd.DataFrame, name: object) -> dict[str, Any]:
    return {str(k): v for k, v in frame.loc[name].items()}  # type: ignore[call-overload]


def _series(values: object, first: str = "2000-01-31") -> pd.Series:
    array = np.asarray(values, dtype=float)
    return pd.Series(array, index=pd.date_range(first, periods=len(array), freq="ME"))


def _premia(frame: pd.DataFrame, lags: int = 0) -> pd.DataFrame:
    return premia(frame, hac_lags=lags, correction=Correction.HOLM, alpha=0.05)


def test_the_months_after_the_last_hole() -> None:
    held = unbroken(_series([1, math.nan, 2, math.nan, 3, 4, math.nan]))
    assert held.tolist() == [3.0, 4.0]  # the missing last month is no hole
    assert unbroken(_series([1, 2])).tolist() == [1.0, 2.0]
    assert unbroken(_series([math.nan])).empty


def test_a_premium_by_hand() -> None:
    # 2 % and 0 % in turn for 36 months: mean 1 % a month, 12 % a year.
    row = _row(_premia(pd.DataFrame({"value": _series([0.02, 0.0] * 18)})), "value")
    assert row["premium"] == pytest.approx(0.12)
    deviation = 0.01 * math.sqrt(36 / 35)  # every month is 1 % from the mean
    assert row["volatility"] == pytest.approx(deviation * math.sqrt(12))
    assert row["sharpe"] == pytest.approx(0.01 / deviation * math.sqrt(12))
    # With no lag the robust error is 0.01 / 6 (White), before the small-sample factor 36/35.
    assert row["tvalue"] == pytest.approx(6.0 / math.sqrt(36 / 35))
    assert (row["first_month"], row["last_month"], row["months"]) == ("2000-01", "2002-12", 36)
    assert row["significant"]


def test_the_test_agrees_with_statsmodels_and_counts_the_series(rng: np.random.Generator) -> None:
    frame = pd.DataFrame({k: _series(rng.normal(m, 0.03, 120)) for k, m in
                          (("a", 0.006), ("b", 0.0), ("c", 0.004))})  # fmt: skip
    found = _premia(frame, lags=4)
    for name in frame:
        fit = sm.OLS(frame[name], np.ones(120)).fit(
            cov_type="HAC", cov_kwds={"maxlags": 4, "use_correction": True}, use_t=True
        )
        assert _row(found, name)["tvalue"] == pytest.approx(float(fit.tvalues.iloc[0]))
        assert _row(found, name)["pvalue"] == pytest.approx(float(fit.pvalues.iloc[0]))
    smallest = _row(found, found["pvalue"].idxmin())
    assert smallest["adjusted_pvalue"] == pytest.approx(3 * smallest["pvalue"])


def test_two_periods_by_hand() -> None:
    # 1 % ± 1 % a month for three years, then 0 % ± 1 %: 12 % a year, then nothing.
    returns = _series([0.02, 0.0] * 18 + [0.01, -0.01] * 18)
    split = pd.Timestamp("2003-01-15")  # January 2003 is the first month of the second period
    row = _row(before_and_after(pd.DataFrame({"value": returns}), split, hac_lags=0), "value")
    assert (row["months_before"], row["months_after"]) == (36, 36)
    assert row["premium_before"] == pytest.approx(0.12)
    assert row["premium_after"] == pytest.approx(0.0, abs=1e-15)
    assert row["difference"] == pytest.approx(-0.12)
    # Each mean has White variance 0.01² / 36; their difference twice that, times 72 / 70.
    error = math.sqrt(2 * 0.01**2 / 36 * 72 / 70)
    assert row["tvalue"] == pytest.approx(-0.01 / error)


def test_too_little_data_is_refused() -> None:
    with pytest.raises(ValidationError, match=f"value: 35 months, at least {MIN_MONTHS}"):
        _premia(pd.DataFrame({"value": _series([0.01, 0.0] * 17 + [0.01])}))
    with pytest.raises(ValidationError, match="every month is the same"):
        _premia(pd.DataFrame({"value": _series([0.0] * 40)}))
    returns = pd.DataFrame({"value": _series([0.01, 0.0] * 30)})
    with pytest.raises(ValidationError, match="value from 2004-06: 7 months"):
        before_and_after(returns, pd.Timestamp("2004-06-30"), hac_lags=0)
    with pytest.raises(ValidationError, match="value before 2001-01: 12 months"):
        before_and_after(returns, pd.Timestamp("2001-01-31"), hac_lags=0)
