"""Returns of several price files on the days they share (design note 22.5, step 22.5b).

Every number is worked out by hand in the note first.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from qrlab.blocks import PriceFile, aligned_returns
from qrlab.core.errors import ValidationError


def _series(values: dict[str, float]) -> pd.Series:
    return pd.Series(list(values.values()), index=pd.DatetimeIndex(list(values)), dtype=float)


# The note's five days: A is a NAV in USD, B a price in EUR; ECB dollars per euro.
A = _series({"2026-01-02": 100.0, "2026-01-05": 101.0, "2026-01-06": 99.99,
             "2026-01-08": 102.0})  # fmt: skip
B = _series({"2026-01-02": 50.0, "2026-01-05": 50.5, "2026-01-07": 51.0, "2026-01-08": 50.0})
FX = pd.DataFrame(
    {"USD": [1.10, 1.12, 1.11, 1.09, 1.08], "GBP": [0.85, 0.86, 0.86, 0.87, 0.87]},
    index=pd.DatetimeIndex(["2026-01-02", "2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08"]),
)
FILES = {"a": PriceFile(A, "USD", "nav"), "b": PriceFile(B, "EUR", "price")}


def test_days_outside_the_common_span_are_counted_apart() -> None:
    # C starts on 5 January: A's 2 January is outside the span, its 6 January a calendar gap.
    c = _series({"2026-01-05": 10.0, "2026-01-07": 10.5, "2026-01-08": 10.2})
    files = {"a": PriceFile(A, "USD", "nav"), "c": PriceFile(c, "USD", "nav")}
    out = aligned_returns(files, frequency="daily", repeated="keep", currency="native", fx=None)
    assert out.common_days == 2  # 5 and 8 January
    assert out.outside_span == 1  # 2 January
    assert out.lost_to_calendars == 2  # 6 January (A only), 7 January (C only)
    assert (out.first_common, out.last_common) == ("2026-01-05", "2026-01-08")
    assert out.returns["c"].tolist() == pytest.approx([10.2 / 10.0 - 1.0])


def test_the_five_days_by_hand() -> None:
    out = aligned_returns(FILES, frequency="daily", repeated="keep", currency="EUR", fx=FX)
    # Common days 2, 5 and 8 January; 6 January (A only) and 7 January (B only) are lost.
    assert list(out.returns.index) == list(pd.DatetimeIndex(["2026-01-05", "2026-01-08"]))
    assert out.common_days == 3
    assert out.lost_to_calendars == 2
    assert out.outside_span == 0
    assert (out.first_common, out.last_common) == ("2026-01-02", "2026-01-08")
    assert out.lost_to_fx == 0
    # A in EUR: (101/100)(1.10/1.12) - 1 and (102/101)(1.12/1.08) - 1.
    assert out.returns["a"].tolist() == pytest.approx([-0.0080357143, 0.0473047305], abs=1e-9)
    # B: +1 % and 50/50.5 - 1.
    assert out.returns["b"].tolist() == pytest.approx([0.01, -0.0099009901], abs=1e-9)
    portfolio = out.returns @ pd.Series({"a": 0.6, "b": 0.4})
    assert portfolio.tolist() == pytest.approx([-0.0008214286, 0.0244224423], abs=1e-9)


def test_in_dollars_a_is_its_own_return() -> None:
    out = aligned_returns(FILES, frequency="daily", repeated="keep", currency="USD", fx=FX)
    assert out.returns["a"].tolist() == pytest.approx([0.01, 102 / 101 - 1], abs=1e-12)
    # B in USD: 50.5 * 1.12 / (50 * 1.10) - 1.
    assert out.returns["b"].iloc[0] == pytest.approx(50.5 * 1.12 / (50 * 1.10) - 1, abs=1e-12)


def test_a_cross_rate_goes_through_the_euro() -> None:
    out = aligned_returns(FILES, frequency="daily", repeated="keep", currency="GBP", fx=FX)
    # A in GBP on 2 and 5 January: 100 * 0.85/1.10, then 101 * 0.86/1.12.
    expected = (101 * 0.86 / 1.12) / (100 * 0.85 / 1.10) - 1
    assert out.returns["a"].iloc[0] == pytest.approx(expected, abs=1e-12)


def test_the_coverage_table() -> None:
    out = aligned_returns(FILES, frequency="daily", repeated="keep", currency="EUR", fx=FX)
    row = out.coverage.loc["a"]
    assert row["first_date"] == "2026-01-02"
    assert row["last_date"] == "2026-01-08"
    assert row["rows"] == 4
    assert row["rows_used"] == 3
    assert row["repeated_prices"] == 0
    assert not row["repeated_dropped"]
    assert row["weekend_rows"] == 0
    assert row["longest_gap_days"] == 3  # 2 to 5 January
    assert row["price_type"] == "nav"
    assert row["currency"] == "USD"
    assert row["converted"]
    assert not out.coverage.loc["b", "converted"]


def test_repeated_prices_kept_or_dropped() -> None:
    # The note: 100, 100, 102. Kept: 0 % and +2 %. Dropped: one +2 % over two days.
    flat = _series({"2026-01-05": 100.0, "2026-01-06": 100.0, "2026-01-07": 102.0})
    files = {"f": PriceFile(flat, "EUR", "nav")}
    kept = aligned_returns(files, frequency="daily", repeated="keep", currency="EUR", fx=None)
    assert kept.returns["f"].tolist() == pytest.approx([0.0, 0.02])
    assert kept.coverage.loc["f", "repeated_prices"] == 1
    dropped = aligned_returns(files, frequency="daily", repeated="drop", currency="EUR", fx=None)
    assert dropped.returns["f"].tolist() == pytest.approx([0.02])
    assert list(dropped.returns.index) == [pd.Timestamp("2026-01-07")]
    assert dropped.coverage.loc["f", "repeated_prices"] == 1
    assert dropped.coverage.loc["f", "repeated_dropped"]
    assert dropped.coverage.loc["f", "rows_used"] == 2


def test_a_day_without_an_ecb_rate_is_lost_when_converting() -> None:
    fx = FX.drop(index=pd.Timestamp("2026-01-05"))
    out = aligned_returns(FILES, frequency="daily", repeated="keep", currency="EUR", fx=fx)
    assert out.lost_to_fx == 1
    assert list(out.returns.index) == [pd.Timestamp("2026-01-08")]
    # Native-currency files need no rate: nothing is lost.
    euro = {"b": FILES["b"]}
    same = aligned_returns(euro, frequency="daily", repeated="keep", currency="EUR", fx=fx)
    assert same.lost_to_fx == 0


def test_weekly_returns_from_the_last_common_day_of_each_week() -> None:
    days = pd.bdate_range("2026-01-05", "2026-01-29")  # Monday 5 to Thursday 29 January
    prices = pd.Series(np.arange(100.0, 100.0 + len(days)), index=days)
    prices = prices.drop(pd.Timestamp("2026-01-16"))  # a Friday missing mid-file: kept on Thursday
    out = aligned_returns({"p": PriceFile(prices, "EUR", "nav")}, frequency="weekly",
                          repeated="keep", currency="EUR", fx=None)  # fmt: skip
    # Weeks end 9, 15 (Thursday) and 23 January; the last week stops on Thursday 29: cut.
    assert list(out.returns.index) == list(pd.DatetimeIndex(["2026-01-15", "2026-01-23"]))
    assert out.last_cut
    friday9, thursday15, friday23 = prices["2026-01-09"], prices["2026-01-15"], prices["2026-01-23"]
    assert out.returns["p"].tolist() == pytest.approx(
        [thursday15 / friday9 - 1, friday23 / thursday15 - 1]
    )


def test_a_last_week_with_its_friday_counts() -> None:
    days = pd.bdate_range("2026-01-05", "2026-01-16")
    prices = pd.Series(np.linspace(100.0, 110.0, len(days)), index=days)
    out = aligned_returns({"p": PriceFile(prices, "EUR", "nav")}, frequency="weekly",
                          repeated="keep", currency="EUR", fx=None)  # fmt: skip
    assert not out.last_cut
    assert out.returns.index[-1] == pd.Timestamp("2026-01-16")


def test_monthly_returns_follow_the_month_end_rule() -> None:
    days = pd.bdate_range("2025-11-03", "2026-02-11")  # February is still running
    prices = pd.Series(np.linspace(100.0, 120.0, len(days)), index=days)
    out = aligned_returns({"p": PriceFile(prices, "EUR", "nav")}, frequency="monthly",
                          repeated="keep", currency="EUR", fx=None)  # fmt: skip
    assert list(out.returns.index) == list(pd.DatetimeIndex(["2025-12-31", "2026-01-31"]))
    assert out.last_cut
    nov, dec, jan = prices["2025-11-28"], prices["2025-12-31"], prices["2026-01-30"]
    assert out.returns["p"].tolist() == pytest.approx([dec / nov - 1, jan / dec - 1])


def test_weekend_rows_and_the_longest_gap_are_counted() -> None:
    odd = _series({"2026-01-02": 1.0, "2026-01-03": 1.1, "2026-01-12": 1.2})  # Saturday 3
    out = aligned_returns({"o": PriceFile(odd, "EUR", "nav")}, frequency="daily",
                          repeated="keep", currency="EUR", fx=None)  # fmt: skip
    assert out.coverage.loc["o", "weekend_rows"] == 1
    assert out.coverage.loc["o", "longest_gap_days"] == 9


@pytest.mark.parametrize(
    ("files", "kwargs", "message"),
    [
        ({}, {}, "at least one price file"),
        ({"a": PriceFile(A, "USD", "nav")}, {"currency": "native", "fx": None}, None),
        (FILES, {"currency": "native"}, "files in USD and EUR"),
        (FILES, {"fx": None}, "the ECB rates are needed"),
        ({"a": PriceFile(A, "JPY", "nav")}, {}, "no ECB rate for JPY"),
        (FILES, {"frequency": "hourly"}, "frequency must be one of"),
        (FILES, {"repeated": "fill"}, "repeated must be one of"),
        ({"a": PriceFile(A, "USD", "close")}, {}, "price_type must be one of"),
        ({"a": PriceFile(A.iloc[:1], "USD", "nav")}, {}, "a: needs at least two prices"),
        ({"a": PriceFile(A * 0.0, "USD", "nav")}, {}, "a: prices must be positive"),
        ({"a": PriceFile(A * np.nan, "USD", "nav")}, {}, "a: needs at least two prices"),
        ({"a": PriceFile(A.iloc[[0, 0, 1]], "USD", "nav")}, {}, "a: a date appears twice"),
        ({"a": PriceFile(A.iloc[::-1], "USD", "nav")}, {}, None),  # sorted, not refused
        (
            {"a": PriceFile(A.iloc[:2], "USD", "nav"), "b": PriceFile(B.iloc[2:], "EUR", "nav")},
            {},
            "fewer than two days in common",
        ),
    ],
)
def test_refusals(
    files: dict[str, PriceFile], kwargs: dict[str, object], message: str | None
) -> None:
    arguments: dict[str, object] = {"frequency": "daily", "repeated": "keep", "currency": "EUR",
                                    "fx": FX} | kwargs  # fmt: skip
    if message is None:
        out = aligned_returns(files, **arguments)  # type: ignore[arg-type]
        assert out.returns.index.is_monotonic_increasing
        return
    with pytest.raises(ValidationError, match=message):
        aligned_returns(files, **arguments)  # type: ignore[arg-type]


def test_inputs_are_not_changed() -> None:
    before = A.copy()
    aligned_returns(FILES, frequency="daily", repeated="drop", currency="EUR", fx=FX)
    pd.testing.assert_series_equal(A, before)


def test_a_constant_price_gives_zero_returns_or_nothing() -> None:
    flat = _series({"2026-01-05": 10.0, "2026-01-06": 10.0, "2026-01-07": 10.0})
    files = {"f": PriceFile(flat, "EUR", "nav")}
    kept = aligned_returns(files, frequency="daily", repeated="keep", currency="EUR", fx=None)
    assert kept.returns["f"].tolist() == [0.0, 0.0]
    with pytest.raises(ValidationError, match="f: needs at least two prices"):
        aligned_returns(files, frequency="daily", repeated="drop", currency="EUR", fx=None)
