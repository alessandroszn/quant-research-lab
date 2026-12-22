"""The blocks of design note 22.16, worked by hand on synthetic data."""

from __future__ import annotations

import math
from collections import Counter
from datetime import UTC, date, datetime

import pandas as pd
import pytest

from qrlab.blocks import CATALOGUE, NATIVE, block_returns, published_cash_returns
from qrlab.blocks.catalogue import JST_COUNTRIES
from qrlab.blocks.more_blocks import linker_returns, more_blocks
from qrlab.core.calendar import Frequency
from qrlab.core.errors import ValidationError
from qrlab.core.returns import ReturnKind
from qrlab.data.bank_of_canada import CORRA_DATASET
from qrlab.data.bis import POLICY_RATES_DATASET
from qrlab.data.boj import CALL_RATE_DATASET
from qrlab.data.eurostat import COUNTRY_HICP_DATASET
from qrlab.data.ken_french import KEN_FRENCH_DATASETS, STYLE_REGIONS
from qrlab.data.provenance import Dataset, Provenance, Unit
from qrlab.data.snb import SARON_DATASET
from qrlab.data.us_treasury import HQM_DATASETS


def _dataset(name: str, frame: pd.DataFrame, unit: Unit, frequency: Frequency) -> Dataset:
    provenance = Provenance(
        source="test", dataset=name, url=f"file:{name}.csv",
        retrieved_at=datetime(2026, 12, 22, tzinfo=UTC), sha256="0" * 64, size_bytes=1,
        terms="test",
    )  # fmt: skip
    kind = ReturnKind.SIMPLE if unit is Unit.RETURN else None
    return Dataset(frame, provenance, frequency, unit, kind, None, "test")


def _daily(name: str, column: str, first: str, last: str, rate: float) -> dict[str, Dataset]:
    frame = pd.DataFrame({column: rate}, index=pd.bdate_range(first, last))
    return {name: _dataset(name, frame, Unit.RATE_PER_YEAR, Frequency.DAILY)}


def test_the_catalogue_grows_as_the_note_says() -> None:
    new = more_blocks()
    assert Counter(b.asset_class for b in new) == {
        "equity": 24, "credit": 3, "inflation_linked": 3, "inflation": 4, "cash": 6,
    }  # fmt: skip
    assert len(CATALOGUE) == 167
    assert sum(b.frequency is Frequency.ANNUAL for b in CATALOGUE.values()) == 48
    assert len(JST_COUNTRIES) == 16


def test_every_style_and_sector_reads_its_own_column() -> None:
    """Each block returns the number of its own column, and nothing else."""
    months = pd.date_range("2024-01-31", periods=2, freq="ME")
    data, number = {}, {}
    for block in more_blocks():
        for name in block.datasets if block.asset_class == "equity" else ():
            columns = [*KEN_FRENCH_DATASETS[name].columns]
            if name in {f"{region}_6_Portfolios_ME_BE-ME" for region in STYLE_REGIONS}:
                columns.append("SMALL")
            values = {c: (i + 1) / 1000 for i, c in enumerate(columns)}
            number[name] = values
            data[name] = _dataset(
                name, pd.DataFrame(values, index=months), Unit.RETURN, Frequency.MONTHLY
            )
    expected = {
        "large_value": ("ME_BE-ME", "BIG HiBM"), "small_equity": ("ME_BE-ME", "SMALL"),
        "quality": ("ME_OP", "BIG HiOP"), "momentum": ("ME_Prior_12_2", "BIG HiPRIOR"),
    }  # fmt: skip
    where = {
        f"{key}_{style}": (f"{region}_6_Portfolios_{sort}", column)
        for key, region in zip(("developed", "europe", "emerging"), STYLE_REGIONS, strict=True)
        for style, (sort, column) in expected.items()
    }
    where |= {
        "us_low_volatility": ("Portfolios_Formed_on_VAR", "Lo 20"),
        "us_high_dividend": ("Portfolios_Formed_on_D-P", "Hi 30"),
        "us_quality": ("6_Portfolios_ME_OP_2x3", "BIG HiOP"),
        "us_momentum": ("6_Portfolios_ME_Prior_12_2", "BIG HiPRIOR"),
    }
    sectors = {"banks": "Banks", "insurance": "Insur", "drugs": "Drugs", "software": "Softw",
               "chips": "Chips", "oil": "Oil", "food": "Food", "gold_miners": "Gold"}  # fmt: skip
    where |= {f"us_sector_{k}": ("49_Industry_Portfolios", c) for k, c in sectors.items()}
    found = block_returns(list(where), data, currency=NATIVE, real=False).returns
    for key, (name, column) in where.items():
        assert found[key].tolist() == [number[name][column]] * 2, key


def _corporate(second: float) -> dict[str, Dataset]:
    """Return the nine files, a month each but the last: 5.00 %, then ``second``."""
    first = 2 * math.log1p(0.05 / 2)
    later = 2 * math.log1p(second / 2)
    months = pd.date_range("2026-01-31", periods=10, freq="ME")
    columns = [f"HQM{y:02d}" for y in (4, 5, 9, 10, 19, 20)]
    frame = pd.DataFrame(first, index=months, columns=columns)
    frame.loc[months[-1]] = later
    parts = [frame.iloc[i : i + 1] for i in range(8)] + [frame.iloc[8:]]
    return {
        name: _dataset(name, part, Unit.RATE_PER_YEAR, Frequency.MONTHLY)
        for name, part in zip(HQM_DATASETS, parts, strict=True)
    }


@pytest.mark.parametrize(("rate", "days_31"), [(0.051, -0.005542), (0.05, 0.004124)])
def test_a_corporate_bond_by_hand(rate: float, days_31: float) -> None:
    """The note's example, for a twelfth of a year: bought at 5.00 %, sold at 5.10 % or 5.00 %.

    The model counts days over 365.25, 31 in October, so the sale is at 9.915127 years:
    exp(0.493852 - z * 9.915127) - 1 with z = 0.050361 or 0.0493852.
    """
    returns = block_returns(["us_corp_10y"], _corporate(rate), currency=NATIVE, real=False).returns
    z0, z1 = 2 * math.log(1.025), 2 * math.log1p(rate / 2)
    assert math.expm1(z0 * 10 - z1 * (10 - 1 / 12)) == pytest.approx(days_31, abs=1e-6)
    exact = math.expm1(z0 * 10 - z1 * (10 - 31 / 365.25))
    assert returns["us_corp_10y"].iloc[-1] == pytest.approx(exact, abs=1e-12)


def test_an_inflation_linked_gilt_by_hand() -> None:
    """A real curve of 0 %: the return is the change of the reference index alone.

    RPI of January to April 100, 101, 102, 103. On 30 April the reference index is
    100 + 29/30 = 100.96667 and on 31 May 101 + 30/31 = 101.96774: +0.99148 %.
    """
    months = pd.date_range("2024-04-30", periods=2, freq="ME")
    rpi = pd.Series(
        [100.0, 101.0, 102.0, 103.0], index=pd.date_range("2024-01-31", periods=4, freq="ME")
    )
    zero = pd.Series(0.0, index=months)
    found = linker_returns(zero, zero, rpi, maturity=10)
    assert found.index.tolist() == [pd.Timestamp("2024-05-31")]
    assert found.iloc[0] == pytest.approx(101.96774 / 100.96667 - 1, abs=1e-9)
    # A real rate of 1 % adds its month: exp(0.01 * 31 / 365.25).
    one = pd.Series(0.01, index=months)
    real = linker_returns(one, one, rpi, maturity=10).iloc[0]
    assert (1 + real) / (1 + found.iloc[0]) == pytest.approx(math.exp(0.01 * 31 / 365.25))


def test_country_inflation_reads_its_country() -> None:
    months = pd.date_range("2024-01-31", periods=2, freq="ME")
    frame = pd.DataFrame(
        {"italy": [100, 101], "germany": [100, 102], "france": [100, 103], "spain": [100, 104]},
        index=months, dtype=float,
    )  # fmt: skip
    data = {
        COUNTRY_HICP_DATASET: _dataset(
            COUNTRY_HICP_DATASET, frame, Unit.INDEX_LEVEL, Frequency.MONTHLY
        )
    }
    ids = [f"{c}_inflation" for c in frame.columns]
    found = block_returns(ids, data, currency=NATIVE, real=False).returns
    assert found.iloc[0].tolist() == pytest.approx([0.01, 0.02, 0.03, 0.04])


# ------------------------------------------------------------------------------------- cash
def test_cash_of_each_currency_by_its_own_day_count() -> None:
    """A flat 3.6 % over April 2024 (30 days), compounded on the business days.

    30 March 2024 is a Saturday: 31 March and 1 April are under Friday the 29th's fixing.
    """

    def expected(day_count: int) -> float:
        growth, day = 1.0, pd.Timestamp("2024-03-31")
        end = pd.Timestamp("2024-04-30")
        while day < end:  # each fixing until the next business day, or the end of the month
            following = min(day + pd.offsets.BDay(1), end)
            growth *= 1 + 0.036 * (following - day).days / day_count
            day = following
        return growth - 1

    data = _daily(SARON_DATASET, "SARON", "2024-03-01", "2024-05-02", 0.036)
    data |= _daily(CALL_RATE_DATASET, "CALL", "2024-03-01", "2024-05-02", 0.036)
    policy = pd.DataFrame(
        0.036,
        index=pd.bdate_range("2024-03-01", "2024-05-02"),
        columns=["CAD", "AUD", "SEK", "NOK"],
    )
    data[POLICY_RATES_DATASET] = _dataset(
        POLICY_RATES_DATASET, policy, Unit.RATE_PER_YEAR, Frequency.DAILY
    )
    counts = {"swiss_cash": 360, "japan_cash": 365, "australia_cash": 365, "sweden_cash": 360,
              "norway_cash": 365}  # fmt: skip
    for key, day_count in counts.items():
        found = block_returns([key], data, currency=NATIVE, real=False).returns[key]
        assert found.loc["2024-04-30"] == pytest.approx(expected(day_count), rel=1e-9), key


def test_canadian_cash_changes_rate_in_july_2020() -> None:
    policy = _daily(POLICY_RATES_DATASET, "CAD", "1999-12-01", "2020-12-31", 0.0365)
    corra = _daily(CORRA_DATASET, "CORRA", "2020-06-12", "2020-12-31", 0.0)
    cash = CATALOGUE["canada_cash"].returns(policy | corra)
    assert cash.index[0] == pd.Timestamp("2000-01-31")
    assert cash.loc["2020-06-30"] == pytest.approx(0.003, abs=1e-5)  # 0.01 % a day, 30 days
    assert (cash.loc["2020-07-31":] == 0.0).all()
    assert len(cash) == 21 * 12
    late = _daily(CORRA_DATASET, "CORRA", "2020-08-12", "2020-12-31", 0.0)
    with pytest.raises(ValidationError, match="first whole month is 2020-09"):
        CATALOGUE["canada_cash"].returns(policy | late)
    short = _daily(POLICY_RATES_DATASET, "CAD", "1999-12-01", "2020-04-30", 0.0365)
    with pytest.raises(ValidationError, match="must reach June 2020"):
        CATALOGUE["canada_cash"].returns(short | corra)


def test_a_long_holiday_must_be_known() -> None:
    """Japan closed from 27 April to 6 May 2019: eleven days between two rates."""
    days = pd.bdate_range("2019-03-29", "2019-06-03")
    days = days.difference(pd.date_range("2019-04-27", "2019-05-06"))
    rates = pd.Series(0.0365, index=days)

    def cash(known: bool = False) -> pd.Series:
        gaps = [date(2019, 4, 26)] if known else []
        return published_cash_returns(
            rates, name="call rate", day_count=365, max_gap_days=7, known_gaps=gaps
        )

    with pytest.raises(ValidationError, match="no call rate from 2019-04-26 to 2019-05-07"):
        cash()
    assert cash(known=True).index.tolist() == [
        pd.Timestamp("2019-04-30"), pd.Timestamp("2019-05-31"),
    ]  # fmt: skip


def test_a_value_on_a_weekend_is_left_out() -> None:
    days = pd.bdate_range("2024-03-29", "2024-05-02")
    rates = pd.Series(0.03, index=days)
    odd = pd.concat([rates, pd.Series([0.9], index=[pd.Timestamp("2024-04-13")])]).sort_index()
    pd.testing.assert_series_equal(
        published_cash_returns(odd, name="rate", day_count=365, max_gap_days=5),
        published_cash_returns(rates, name="rate", day_count=365, max_gap_days=5),
    )
