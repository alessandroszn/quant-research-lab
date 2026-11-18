"""The catalogue and the history of chosen blocks (design note 14.1)."""

from __future__ import annotations

import re
from datetime import UTC, date, datetime
from types import MappingProxyType

import numpy as np
import pandas as pd
import pytest

from qrlab.blocks import (
    BOND_MATURITIES,
    CATALOGUE,
    JST_COUNTRIES,
    NATIVE,
    OWN,
    BuildingBlock,
    block,
    block_returns,
    check_own_key,
    needed_datasets,
    own_block,
    request_inflation,
)
from qrlab.blocks import catalogue as catalogue_module
from qrlab.core.calendar import Frequency
from qrlab.core.errors import ValidationError
from qrlab.data.bundesbank import BUNDESBANK_SERIES
from qrlab.data.ecb import ECB_SERIES, FX_DATASET
from qrlab.data.ken_french import KEN_FRENCH_DATASETS
from qrlab.data.provenance import Dataset, Provenance, Unit

MONTHS = pd.date_range("2024-01-31", periods=4, freq="ME")  # January to April 2024


def _dataset(name: str, frame: pd.DataFrame, unit: Unit, frequency: Frequency) -> Dataset:
    provenance = Provenance(
        source="test",
        dataset=name,
        url=f"file:{name}.csv",
        retrieved_at=datetime(2026, 11, 17, tzinfo=UTC),
        sha256="0" * 64,
        size_bytes=1,
        terms="test",
    )
    kind = None
    if unit is Unit.RETURN:
        from qrlab.core.returns import ReturnKind

        kind = ReturnKind.SIMPLE
    return Dataset(frame, provenance, frequency, unit, kind, None, "test")


def _data() -> dict[str, Dataset]:
    """US market, FX, €STR, EONIA and HICP for January to April 2024, by hand."""
    us = pd.DataFrame(
        {"Mkt-RF": [0.0200, 0.0100, -0.0300, 0.0050], "RF": [0.0040] * 4}, index=MONTHS
    )
    fx_days = pd.DatetimeIndex(["2023-12-29", *MONTHS])
    fx = pd.DataFrame({"USD": [1.10, 1.10, 1.00, 1.00, 1.05]}, index=fx_days)
    days = pd.bdate_range("2023-12-01", "2024-04-30")
    estr = pd.DataFrame({"ESTR": 0.036}, index=days)
    eonia = pd.DataFrame({"EONIA": 0.040}, index=days)  # all before 2019-10 is ignored here
    hicp = pd.DataFrame(
        {"HICP": [100.0, 100.0, 100.5, 100.5, 101.0]},
        index=pd.date_range("2023-12-31", periods=5, freq="ME"),
    )
    return {
        "F-F_Research_Data_Factors": _dataset(
            "F-F_Research_Data_Factors", us, Unit.RETURN, Frequency.MONTHLY
        ),
        FX_DATASET: _dataset(FX_DATASET, fx, Unit.FX_RATE, Frequency.DAILY),
        "estr": _dataset("estr", estr, Unit.RATE_PER_YEAR, Frequency.DAILY),
        "eonia": _dataset("eonia", eonia, Unit.RATE_PER_YEAR, Frequency.DAILY),
        "hicp_euro_area": _dataset("hicp_euro_area", hicp, Unit.INDEX_LEVEL, Frequency.MONTHLY),
    }


def test_the_catalogue_is_complete() -> None:
    known = set(KEN_FRENCH_DATASETS) | set(ECB_SERIES) | set(BUNDESBANK_SERIES) | {"JSTdatasetR6"}
    jst = [f"jst_{k}_{iso.lower()}" for iso in JST_COUNTRIES for k in ("equity", "bonds", "bills")]
    assert sorted(CATALOGUE) == sorted(
        ["us_equity", "developed_equity", "europe_equity", "emerging_equity", "euro_cash",
         "euro_inflation", *(f"euro_gov_{m}y" for m in BOND_MATURITIES),
         *(f"german_gov_{m}y" for m in BOND_MATURITIES), *jst]
    )  # fmt: skip
    assert len(jst) == 18
    for item in CATALOGUE.values():
        assert item.name_en.strip()
        assert item.name_it.strip()
        assert item.currency in ("USD", "EUR", "GBP", "JPY")
        assert item.construction in ("published", "model")
        annual = item.frequency is Frequency.ANNUAL
        assert annual == item.id.startswith("jst_")
        assert re.fullmatch(r"\d{4}" if annual else r"\d{4}-\d{2}", item.first_month)
        assert (item.deflator is not None) == annual
        assert set(item.datasets) <= known, item.id
    assert block("jst_equity_jpn").first_month == "1886"
    assert block("jst_bills_gbr").currency == "GBP"
    assert block("euro_gov_10y").datasets == ("yc_aaa_spot_9y", "yc_aaa_spot_10y")
    assert block("euro_gov_10y").construction == "model"
    assert block("german_gov_10y").datasets == ("bund_spot_9y", "bund_spot_10y")
    assert block("german_gov_10y").first_month == "1972-10"
    assert block("german_gov_20y").first_month == "1986-07"  # the 19-year rate starts 1986-06
    with pytest.raises(ValidationError, match="unknown building block 'gold'"):
        block("gold")
    with pytest.raises(ValidationError, match="us_equity: missing source data"):
        block("us_equity").returns({})


def test_the_data_a_request_needs() -> None:
    assert needed_datasets(["us_equity"], currency=NATIVE, real=False) == [
        "F-F_Research_Data_Factors"
    ]
    assert needed_datasets(["us_equity", "euro_cash"], currency="EUR", real=True) == sorted(
        ["F-F_Research_Data_Factors", "eonia", "estr", FX_DATASET, "hicp_euro_area"]
    )
    assert FX_DATASET not in needed_datasets(["euro_cash"], currency="EUR", real=False)


def test_us_equities_in_euros_and_real_terms_by_hand() -> None:
    history = block_returns(["us_equity", "euro_cash"], _data(), currency="EUR", real=True)
    returns = history.returns
    assert returns.index.name == "date"
    assert list(returns.columns) == ["us_equity", "euro_cash"]
    assert returns.index.tolist() == MONTHS.tolist()  # cash starts with January (its December)
    # February: 1.4 % in dollars; the dollar rose from 1/1.10 to 1/1.00 euro (+10 %);
    # prices rose 0.5 %.
    assert returns.loc["2024-02-29", "us_equity"] == pytest.approx(1.014 * 1.10 / 1.005 - 1)
    # January: 2.4 % in dollars, the rate unchanged, prices unchanged.
    assert returns.loc["2024-01-31", "us_equity"] == pytest.approx(0.024)
    assert history.first["us_equity"] == pd.Timestamp("2024-01-31")
    assert history.currency == "EUR"
    assert history.real


def test_euro_inflation_is_a_block_too() -> None:
    history = block_returns(["euro_inflation"], _data(), currency=NATIVE, real=False)
    # HICP 100, 100, 100.5, 100.5, 101 from December 2023.
    assert history.returns["euro_inflation"].tolist() == pytest.approx(
        [0.0, 0.005, 0.0, 101.0 / 100.5 - 1]
    )


def test_the_window_and_its_limits() -> None:
    data = _data()
    narrow = block_returns(
        ["us_equity"],
        data,
        currency=NATIVE,
        real=False,
        start=date(2024, 2, 10),
        end=date(2024, 3, 1),
    )
    assert narrow.returns.index.tolist() == MONTHS[1:3].tolist()
    assert narrow.returns["us_equity"].tolist() == pytest.approx([0.0140, -0.0260])
    with pytest.raises(
        ValidationError, match=r"start 2023-12 is before the data of \['us_equity'\]"
    ):
        block_returns(["us_equity"], data, currency=NATIVE, real=False, start=date(2023, 12, 1))
    with pytest.raises(ValidationError, match=r"end 2024-05 is after the data of \['us_equity'\]"):
        block_returns(["us_equity"], data, currency=NATIVE, real=False, end=date(2024, 5, 1))
    with pytest.raises(ValidationError, match="the window is empty"):
        block_returns(
            ["us_equity"], data, currency=NATIVE, real=False,
            start=date(2024, 4, 1), end=date(2024, 2, 1),
        )  # fmt: skip


def test_what_is_refused() -> None:
    data = _data()
    with pytest.raises(ValidationError, match="at least one"):
        block_returns([], data, currency="EUR", real=False)
    with pytest.raises(ValidationError, match="chosen twice"):
        block_returns(["us_equity", "us_equity"], data, currency="EUR", real=False)
    with pytest.raises(ValidationError, match="need returns in euros"):
        block_returns(["us_equity"], data, currency="USD", real=True)
    with pytest.raises(ValidationError, match="need returns in euros"):
        block_returns(["us_equity"], data, currency=NATIVE, real=True)
    real_native = block_returns(["euro_cash"], data, currency=NATIVE, real=True)
    assert real_native.real  # euro blocks kept in euros can be real
    without_fx = {k: v for k, v in data.items() if k != FX_DATASET}
    with pytest.raises(ValidationError, match=r"missing source data \['eurofxref-hist'\]"):
        block_returns(["us_equity"], without_fx, currency="EUR", real=False)


def test_a_month_missing_inside_the_window(monkeypatch: pytest.MonkeyPatch) -> None:
    def gappy(data: object) -> pd.Series:
        return pd.Series([0.01, 0.02], index=MONTHS[[0, 2]])

    fake = BuildingBlock(
        "gappy", "G", "G", "equity", "EUR", (), "published", "test", "2024-01", gappy
    )
    monkeypatch.setattr(catalogue_module, "CATALOGUE", MappingProxyType({"gappy": fake}))
    with pytest.raises(ValidationError, match="gappy: no value for 2024-02"):
        block_returns(["gappy"], {}, currency=NATIVE, real=False)


def _own(key: str = "gold", currency: str = "USD") -> BuildingBlock:
    returns = pd.Series([0.01, 0.02, -0.01], index=MONTHS[1:], name=key)
    return own_block(
        key, returns, name_en="Gold", name_it="Oro", asset_class="gold", currency=currency,
        method="the owner's file",
    )  # fmt: skip


def test_an_own_series_next_to_the_catalogue_by_hand() -> None:
    gold = _own()
    assert gold.construction == OWN
    assert gold.datasets == ()
    assert gold.first_month == "2024-02"
    assert needed_datasets(["euro_cash"], currency="EUR", real=False, own=[gold]) == sorted(
        ["eonia", "estr", FX_DATASET]
    )  # a dollar series in euros needs the FX rates
    history = block_returns(["euro_cash"], _data(), currency="EUR", real=False, own=[gold])
    assert list(history.returns.columns) == ["euro_cash", "gold"]
    assert history.returns.index.tolist() == MONTHS[1:].tolist()
    # February: 1 % in dollars, the dollar up from 1/1.10 to 1/1.00 euro.
    assert history.returns.loc["2024-02-29", "gold"] == pytest.approx(1.01 * 1.10 - 1)
    alone = block_returns([], _data(), currency=NATIVE, real=False, own=[gold])
    assert alone.returns["gold"].tolist() == pytest.approx([0.01, 0.02, -0.01])
    with pytest.raises(ValidationError, match="chosen twice"):
        block_returns([], _data(), currency=NATIVE, real=False, own=[gold, _own()])
    with pytest.raises(ValidationError, match="need returns in euros"):
        block_returns([], _data(), currency=NATIVE, real=True, own=[gold])


@pytest.mark.parametrize(
    ("key", "options", "message"),
    [
        ("Gold", {}, "lower-case letters"),
        ("x" * 41, {}, "lower-case letters"),
        ("us_equity", {}, "the name of a catalogue block"),
        ("gold", {"asset_class": "crypto"}, "asset_class must be one of"),
        ("gold", {"name_it": " "}, "in English and in Italian"),
    ],
)
def test_own_series_refusals(key: str, options: dict[str, str], message: str) -> None:
    fields = {"name_en": "Gold", "name_it": "Oro", "asset_class": "gold", **options}
    with pytest.raises(ValidationError, match=message):
        own_block(key, pd.Series([0.01], index=MONTHS[:1]), currency="EUR", method="m", **fields)
    with pytest.raises(ValidationError, match="has no returns"):
        own_block(
            "gold", pd.Series([], dtype=float), name_en="G", name_it="O", asset_class="gold",
            currency="EUR", method="m",
        )  # fmt: skip
    check_own_key("gold_etc_2")  # a plain name passes


def test_german_bonds_in_real_terms_start_with_the_hicp() -> None:
    """The Bundesbank curve starts in 1972, the HICP in 1996: real terms start with the HICP."""
    months = pd.date_range("1995-10-31", "1996-04-30", freq="ME")
    data = {
        f"bund_spot_{m}y": _dataset(
            f"bund_spot_{m}y",
            pd.DataFrame({f"R{m:02d}": [0.06] * len(months)}, index=months),
            Unit.RATE_PER_YEAR,
            Frequency.MONTHLY,
        )
        for m in (9, 10)
    }
    data["hicp_euro_area"] = _dataset(
        "hicp_euro_area",
        pd.DataFrame({"HICP": [100.0, 100.2, 100.4]}, index=months[-3:]),
        Unit.INDEX_LEVEL,
        Frequency.MONTHLY,
    )
    nominal = block_returns(["german_gov_10y"], data, currency="EUR", real=False)
    assert nominal.returns.index[0] == pd.Timestamp("1995-11-30")
    real = block_returns(["german_gov_10y"], data, currency="EUR", real=True)
    assert real.returns.index[0] == pd.Timestamp("1996-03-31")
    march = nominal.returns.loc[pd.Timestamp("1996-03-31")].to_numpy()[0]
    expected = (1 + march) / (100.2 / 100.0) - 1
    assert real.returns.iloc[0, 0] == pytest.approx(expected)
    with pytest.raises(ValidationError, match=r"start 1995-12 is before the data of \['german"):
        block_returns(["german_gov_10y"], data, currency="EUR", real=True, start=date(1995, 12, 1))


YEARS = pd.date_range("1900-12-31", periods=5, freq="YE")  # 1900 to 1904


def _jst() -> dict[str, Dataset]:
    """ITA: equities, bonds with no 1902 value, CPI 100, 102, 101, 103.02, 103.02."""
    frame = pd.DataFrame(
        {
            "ITA.eq_tr": [0.10, -0.05, 0.07, 0.02, 0.04],
            "ITA.bond_tr": [0.04, 0.02, np.nan, 0.03, 0.01],
            "ITA.bill_rate": [0.03] * 5,
            "ITA.inflation": [np.nan, 0.02, 101 / 102 - 1, 0.02, 0.0],
        },
        index=YEARS,
    )
    return {"JSTdatasetR6": _dataset("JSTdatasetR6", frame, Unit.RETURN, Frequency.ANNUAL)}


def test_annual_blocks_in_real_terms_with_their_own_cpi_by_hand() -> None:
    data = _jst()
    nominal = block_returns(["jst_equity_ita"], data, currency=NATIVE, real=False)
    assert nominal.frequency is Frequency.ANNUAL
    assert nominal.returns["jst_equity_ita"].tolist() == pytest.approx(
        [0.10, -0.05, 0.07, 0.02, 0.04]
    )
    real = block_returns(["jst_equity_ita"], data, currency=NATIVE, real=True)
    assert real.returns.index[0] == pd.Timestamp("1901-12-31")  # 1900 has no inflation
    # 1901: -5 % with prices up 2 %; 1902: 7 % with prices down from 102 to 101.
    assert real.returns["jst_equity_ita"].tolist()[:2] == pytest.approx(
        [0.95 / 1.02 - 1, 1.07 / (101 / 102) - 1]
    )
    assert needed_datasets(["jst_equity_ita"], currency=NATIVE, real=True) == ["JSTdatasetR6"]


def test_annual_windows_gaps_and_refusals() -> None:
    data = _jst()
    with pytest.raises(ValidationError, match="jst_bonds_ita: no value for 1902"):
        block_returns(["jst_bonds_ita"], data, currency=NATIVE, real=False)
    after = block_returns(
        ["jst_bonds_ita", "jst_bills_ita"], data, currency=NATIVE, real=False,
        start=date(1903, 6, 1),
    )  # fmt: skip
    assert after.returns.index.tolist() == YEARS[3:].tolist()
    with pytest.raises(ValidationError, match=r"start 1899 is before the data of \['jst_bills"):
        block_returns(["jst_bills_ita"], data, currency=NATIVE, real=False, start=date(1899, 1, 1))
    with pytest.raises(ValidationError, match="the window is empty: 1904 is after 1901"):
        block_returns(
            ["jst_bills_ita"], data, currency=NATIVE, real=False,
            start=date(1904, 1, 1), end=date(1901, 1, 1),
        )  # fmt: skip
    with pytest.raises(ValidationError, match="annual and monthly blocks cannot share a table"):
        block_returns(
            ["jst_bills_ita", "euro_cash"], {**data, **_data()}, currency=NATIVE, real=False
        )
    with pytest.raises(
        ValidationError, match='stay in their own currency: set currency = "native"'
    ):
        block_returns(["jst_bills_ita"], data, currency="EUR", real=False)
    with pytest.raises(ValidationError, match=r"the JST file has no FRA\.eq_tr"):
        block_returns(["jst_equity_fra"], data, currency=NATIVE, real=False)
    empty = {"JSTdatasetR6": _dataset(
        "JSTdatasetR6",
        pd.DataFrame(
            {"ITA.eq_tr": [0.1, np.nan], "ITA.inflation": [np.nan, 0.02]}, index=YEARS[:2]
        ),
        Unit.RETURN,
        Frequency.ANNUAL,
    )}  # fmt: skip
    with pytest.raises(ValidationError, match="no period has a value in the requested terms"):
        block_returns(["jst_equity_ita"], empty, currency=NATIVE, real=True)


def test_the_inflation_of_real_terms() -> None:
    hicp = request_inflation([block("euro_cash")], _data())
    assert hicp.tolist() == pytest.approx([0.0, 0.005, 0.0, 101.0 / 100.5 - 1])
    own = request_inflation([block("jst_equity_ita"), block("jst_bonds_ita")], _jst())
    assert own.tolist() == pytest.approx([0.02, 101 / 102 - 1, 0.02, 0.0])  # from 1901
    with pytest.raises(ValidationError, match=r"missing source data \['hicp_euro_area'\]"):
        request_inflation([block("euro_cash")], {})
