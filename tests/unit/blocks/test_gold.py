"""The gold block: an implied month-end price, two sources joined in January 2011 (22.3).

Hand examples, from the files of 2026-12-18 (Source: Swiss National Bank; ECB):

- SNB, October 2026: 130,927.16296 / 139,770.57408 - 1 = -6.3271 % (the ounces are unchanged).
- Eurosystem, December 2010: EUR 369,335.426 / 346.9911 = 1,064.3945 and 366,190.167 / 346.9621
  = 1,055.4184 an ounce; at the ECB's dollar rates of 30 November and 31 December, 1.2998 and
  1.3362, USD 1,383.50 and 1,410.25: +1.9335 % in dollars, -0.8433 % in euros.
- SNB, January 2011: 44,378.14688 / 47,161.89829 - 1 = -5.9025 % (33.439516 million ounces).
"""

from __future__ import annotations

import pandas as pd
import pytest

from qrlab.blocks import CATALOGUE, block
from qrlab.blocks.series import GOLD_SWITCH, gold_returns, implied_gold_price
from qrlab.core.errors import ValidationError


def _monthly(values: dict[str, float]) -> pd.Series:
    index = pd.DatetimeIndex([pd.Timestamp(f"{m}-01") + pd.offsets.MonthEnd(0) for m in values])
    return pd.Series(list(values.values()), index=index, dtype=float)


EURO_VALUE = _monthly({"2010-11": 369335.42610401596, "2010-12": 366190.16728408926})
EURO_OUNCES = _monthly({"2010-11": 346.9911, "2010-12": 346.9621})
SNB_VALUE = _monthly({"2010-12": 47161.89828803, "2011-01": 44378.14688192})
SNB_OUNCES = _monthly({"2010-12": 33.439516, "2011-01": 33.439516})
FX = pd.DataFrame(
    {"USD": [1.3146, 1.2998, 1.3280, 1.3362, 1.3692]},
    index=pd.DatetimeIndex(["2010-11-29", "2010-11-30", "2010-12-30", "2010-12-31", "2011-01-31"]),
)


def test_the_implied_price_of_december_2010() -> None:
    price = implied_gold_price(EURO_VALUE, EURO_OUNCES)
    assert price.tolist() == pytest.approx([1064.3945, 1055.4184], abs=1e-4)
    assert price.name == "gold"


def test_ounces_that_change_do_not_move_the_price() -> None:
    """Selling a tenth of the gold at the price leaves the price unchanged."""
    value = _monthly({"2026-09": 1000.0, "2026-10": 900.0})
    ounces = _monthly({"2026-09": 1.0, "2026-10": 0.9})
    assert implied_gold_price(value, ounces).tolist() == [1000.0, 1000.0]


def test_the_two_sources_join_in_january_2011() -> None:
    returns = gold_returns(
        implied_gold_price(EURO_VALUE, EURO_OUNCES), implied_gold_price(SNB_VALUE, SNB_OUNCES), FX
    )
    assert pd.Timestamp("2011-01-31") == GOLD_SWITCH
    assert [f"{d:%Y-%m}" for d in returns.index] == ["2010-12", "2011-01"]
    assert returns.loc["2010-12-31"] == pytest.approx(0.019335, abs=1e-6)  # the Eurosystem
    assert returns.loc["2011-01-31"] == pytest.approx(-0.059025, abs=1e-6)  # the SNB
    assert returns.name == "gold"


def test_the_snb_return_of_october_2026() -> None:
    """Every month from December 2010 holds USD 139,770.57 million, then October falls."""
    months = pd.date_range("2010-12-31", "2026-10-31", freq="ME")
    value = pd.Series(139770.57407779, index=months)
    value.loc["2026-10-31"] = 130927.16296074
    late = implied_gold_price(value, pd.Series(33.435, index=months))
    returns = gold_returns(implied_gold_price(EURO_VALUE, EURO_OUNCES), late, FX)
    assert len(returns) == 1 + len(months) - 1  # December 2010, then one return a month
    assert late.loc["2026-09-30"] == pytest.approx(4180.3671, abs=1e-4)
    assert returns.loc["2026-10-31"] == pytest.approx(-0.063271, abs=1e-6)


def test_the_sources_must_meet_at_the_switch() -> None:
    early = implied_gold_price(EURO_VALUE, EURO_OUNCES)
    late = implied_gold_price(SNB_VALUE, SNB_OUNCES)
    with pytest.raises(ValidationError, match="Eurosystem's prices must reach 2010-12"):
        gold_returns(early.iloc[:1], late, FX)
    with pytest.raises(ValidationError, match="Swiss National Bank's prices must start by 2010-12"):
        gold_returns(early, late.iloc[1:], FX)
    with pytest.raises(ValidationError, match="at least two months"):
        gold_returns(early.iloc[1:], late, FX)
    with pytest.raises(ValidationError, match="no ECB dollar rate for the month before 2010-12"):
        gold_returns(early, late, FX.iloc[2:])


def test_impossible_reserves_are_refused() -> None:
    with pytest.raises(ValidationError, match="different months"):
        implied_gold_price(EURO_VALUE, SNB_OUNCES)
    with pytest.raises(ValidationError, match="positive"):
        implied_gold_price(EURO_VALUE, EURO_OUNCES * 0.0)
    with pytest.raises(ValidationError, match="no month"):
        implied_gold_price(EURO_VALUE.iloc[:0], EURO_OUNCES.iloc[:0])
    gap = _monthly({"2010-10": 1.0, "2010-12": 1.0})
    with pytest.raises(ValidationError, match="no value for 2010-11"):
        implied_gold_price(gap, gap)


def test_the_catalogue_entry() -> None:
    gold = block("gold_implied")
    assert gold.asset_class == "gold"
    assert gold.currency == "USD"
    assert gold.first_month == "2000-01"
    assert gold.datasets == (
        "snbimfra_gold",
        "eurosystem_gold_value",
        "eurosystem_gold_ounces",
        "eurofxref-hist",
    )
    assert "no income" in gold.method
    assert len(CATALOGUE) == 167  # 78, 7 bond blocks of 22.4 and 82 of 22.16
