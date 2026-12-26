"""Factor returns in the investor's currency (hand values from design note 22.19, B).

A market of 2 % in dollars (excess 1.9 % over a rate of 0.1 %), the dollar up 1 %, euro cash 0.2 %:
1.02 * 1.01 - 1 - 0.002 = 2.82 %. A size factor of 1 % invests nothing at the start: 1.01 %.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from qrlab.core.errors import AlignmentError, ValidationError
from qrlab.stats import CovType, factors_in_currency, ols

MONTH = pd.DatetimeIndex(["2025-01-31"])


def _one(value: float) -> pd.Series:
    return pd.Series([value], index=MONTH)


def test_the_hand_example() -> None:
    factors = pd.DataFrame({"Mkt-RF": 0.019, "SMB": 0.01, "RF": 0.001}, index=MONTH)
    found = factors_in_currency(factors, exchange=_one(0.01), cash=_one(0.002))
    assert list(found.columns) == ["Mkt-RF", "SMB"]
    assert found["Mkt-RF"].iloc[0] == pytest.approx(0.0282, abs=1e-15)
    assert found["SMB"].iloc[0] == pytest.approx(0.0101, abs=1e-15)


def test_in_the_same_currency_only_the_cash_changes() -> None:
    factors = pd.DataFrame({"Mkt-RF": 0.019, "HML": -0.02, "RF": 0.001}, index=MONTH)
    found = factors_in_currency(factors, exchange=_one(0.0), cash=_one(0.001))
    assert found["Mkt-RF"].iloc[0] == pytest.approx(0.019, abs=1e-15)
    assert found["HML"].iloc[0] == pytest.approx(-0.02, abs=1e-15)


def test_a_portfolio_built_from_the_factors_gives_its_sensitivities_back(
    rng: np.random.Generator,
) -> None:
    """0.5 of the market and 0.3 of bonds, seen by an investor in another currency."""
    n = 60
    index = pd.date_range("2015-01-31", periods=n, freq="ME")
    dollars = pd.DataFrame(
        rng.normal(0.005, 0.03, (n, 2)), index=index, columns=["Mkt-RF", "SMB"]
    ).assign(RF=0.001)
    exchange = pd.Series(rng.normal(0.0, 0.02, n), index=index)
    cash = pd.Series(0.002, index=index)
    bonds = pd.Series(rng.normal(0.002, 0.01, n), index=index)
    factors = factors_in_currency(dollars, exchange=exchange, cash=cash).assign(bonds=bonds)
    market = (1.0 + dollars["Mkt-RF"] + dollars["RF"]) * (1.0 + exchange) - 1.0
    excess = 0.5 * (market - cash) + 0.3 * bonds
    fit = ols(excess, factors, add_intercept=True, cov_type=CovType.HAC, hac_lags=6)
    assert fit.params["Mkt-RF"] == pytest.approx(0.5, abs=1e-12)
    assert fit.params["SMB"] == pytest.approx(0.0, abs=1e-12)
    assert fit.params["bonds"] == pytest.approx(0.3, abs=1e-12)
    assert fit.params["const"] == pytest.approx(0.0, abs=1e-14)


def test_refusals() -> None:
    whole = pd.DataFrame({"Mkt-RF": 0.019, "RF": 0.001}, index=MONTH)
    with pytest.raises(ValidationError, match="RF"):
        factors_in_currency(whole[["Mkt-RF"]], exchange=_one(0.0), cash=_one(0.0))
    other = pd.Series([0.0], index=pd.DatetimeIndex(["2025-02-28"]))
    with pytest.raises(AlignmentError):
        factors_in_currency(whole, exchange=other, cash=_one(0.0))
    with pytest.raises(ValidationError):
        factors_in_currency(whole, exchange=_one(np.nan), cash=_one(0.0))
