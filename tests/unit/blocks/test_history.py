"""The catalogue and the history of chosen blocks (design note 14.1)."""

from __future__ import annotations

import re
from datetime import UTC, date, datetime
from types import MappingProxyType

import pandas as pd
import pytest

from qrlab.blocks import (
    BOND_MATURITIES,
    CATALOGUE,
    NATIVE,
    BuildingBlock,
    block,
    block_returns,
    needed_datasets,
)
from qrlab.blocks import catalogue as catalogue_module
from qrlab.core.calendar import Frequency
from qrlab.core.errors import ValidationError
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
    known = set(KEN_FRENCH_DATASETS) | set(ECB_SERIES)
    assert sorted(CATALOGUE) == sorted(
        ["us_equity", "developed_equity", "europe_equity", "emerging_equity", "euro_cash",
         "euro_inflation", *(f"euro_gov_{m}y" for m in BOND_MATURITIES)]
    )  # fmt: skip
    for item in CATALOGUE.values():
        assert item.name_en.strip()
        assert item.name_it.strip()
        assert item.currency in ("USD", "EUR")
        assert item.construction in ("published", "model")
        assert re.fullmatch(r"\d{4}-\d{2}", item.first_month)
        assert set(item.datasets) <= known, item.id
    assert block("euro_gov_10y").datasets == ("yc_aaa_spot_9y", "yc_aaa_spot_10y")
    assert block("euro_gov_10y").construction == "model"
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
