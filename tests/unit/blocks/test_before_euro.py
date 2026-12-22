"""A currency for the euro before 1999 (design note 22.16, A1): worked by hand."""

from __future__ import annotations

from datetime import UTC, date, datetime

import numpy as np
import pandas as pd
import pytest

from qrlab.blocks import (
    NATIVE,
    NO_EURO_HISTORY,
    block_returns,
    check_euro_history,
    extend_fx,
    extend_hicp,
    needed_datasets,
    request_inflation,
    with_euro_history,
)
from qrlab.blocks.catalogue import block
from qrlab.core.calendar import Frequency
from qrlab.core.errors import ValidationError
from qrlab.core.returns import ReturnKind
from qrlab.data.bis import BIS_CPI_DATASET, BIS_FX_DATASET
from qrlab.data.ecb import FX_DATASET
from qrlab.data.provenance import Dataset, Provenance, Unit

US = "F-F_Research_Data_Factors"
HICP = "hicp_euro_area"
PAST = pd.date_range("1974-06-30", "1998-12-31", freq="ME")


def _dataset(name: str, frame: pd.DataFrame, unit: Unit, frequency: Frequency) -> Dataset:
    provenance = Provenance(
        source="test", dataset=name, url=f"file:{name}.csv",
        retrieved_at=datetime(2026, 12, 22, tzinfo=UTC), sha256="0" * 64, size_bytes=1,
        terms="test",
    )  # fmt: skip
    kind = ReturnKind.SIMPLE if unit is Unit.RETURN else None
    return Dataset(frame, provenance, frequency, unit, kind, None, "test")


def _bis() -> pd.DataFrame:
    """Per dollar: an ECU of 1.10 dollars, 1.12 from December 1998; marks and lire of their own."""
    frame = pd.DataFrame(index=pd.date_range("1974-05-31", "1999-02-28", freq="ME"))
    frame["XM"] = 1 / 1.10
    frame["DE"] = 0.90
    frame["IT"] = 0.80
    frame["BE"] = 0.90
    frame["GBP"] = 0.60
    frame.loc["1998-12-31":, ["XM", "DE", "IT", "BE"]] = 1 / 1.12
    frame.loc["1974-05-31", "XM"] = float("nan")
    return frame


def _ecb() -> pd.DataFrame:
    days = pd.bdate_range("1999-01-04", "1999-03-31")
    frame = pd.DataFrame({"USD": 1.12, "GBP": 0.70, "CYP": 0.58}, index=days)
    frame.loc["1999-01-29", "USD"] = 1.14
    return frame


def _data() -> dict[str, Dataset]:
    months = pd.date_range("1998-10-31", "1999-02-28", freq="ME")
    market = pd.DataFrame({"Mkt-RF": 0.015, "RF": 0.005}, index=months)  # 2 % a month
    years = pd.date_range("1995-11-30", "1999-03-31", freq="ME")
    prices = pd.DataFrame({"DE": 100.0, "IT": 200.0, "XM": 100.0}, index=years)
    prices.loc["1995-11-30"] = [98.0, 194.0, 97.0]
    prices.loc["1995-12-31"] = [99.0, 198.0, 98.0]
    hicp = pd.DataFrame({"HICP": 50.0}, index=years[2:])
    return {
        US: _dataset(US, market, Unit.RETURN, Frequency.MONTHLY),
        FX_DATASET: _dataset(FX_DATASET, _ecb(), Unit.FX_RATE, Frequency.DAILY),
        BIS_FX_DATASET: _dataset(BIS_FX_DATASET, _bis(), Unit.FX_RATE, Frequency.MONTHLY),
        BIS_CPI_DATASET: _dataset(BIS_CPI_DATASET, prices, Unit.INDEX_LEVEL, Frequency.MONTHLY),
        HICP: _dataset(HICP, hicp, Unit.INDEX_LEVEL, Frequency.MONTHLY),
    }


def test_a_dollar_fund_in_ecu_by_hand() -> None:
    """The note's example: +2 % in dollars while the euro goes from 1.10 to 1.12 dollars.

    1.02 * 1.10 / 1.12 - 1 = 0.17857 %. With the mark, a euro goes from 1 / 0.90 to 1.12 dollars:
    1.02 * (1 / 0.90) / 1.12 - 1 = 1.19048 %.
    """
    data = _data()
    for euro, expected in (("ecu", 0.0017857143), ("mark", 0.0119047619), ("lira", 0.1383928571)):
        found = block_returns(
            ["us_equity"], data, currency="EUR", real=False, euro_before_1999=euro
        )  # fmt: skip
        assert found.returns.loc["1998-12-31", "us_equity"] == pytest.approx(expected, abs=1e-10)
        # October and November 1998: the rate does not move.
        assert found.returns.loc["1998-11-30", "us_equity"] == pytest.approx(0.02)
        assert found.euro_before_1999 == euro


def test_the_months_from_1999_do_not_depend_on_the_choice() -> None:
    data = _data()
    today = block_returns(["us_equity"], data, currency="EUR", real=False)
    assert today.returns.index[0] == pd.Timestamp("1999-02-28")
    assert today.euro_before_1999 == NO_EURO_HISTORY
    for euro in ("ecu", "mark", "lira"):
        long = block_returns(
            ["us_equity"], data, currency="EUR", real=False, euro_before_1999=euro
        ).returns
        pd.testing.assert_frame_equal(
            long.loc["1999-02-28":], today.returns, check_exact=True, check_freq=False
        )
        # January 1999 joins the two files: 1.12 dollars in December, 1.12 on 31 January is a
        # Sunday, so the last ECB rate is Friday the 29th's, 1.14: 1.02 * 1.12 / 1.14 - 1.
        assert long.loc["1999-01-31", "us_equity"] == pytest.approx(0.0021052632, abs=1e-10)


def test_the_rates_in_front_by_hand() -> None:
    fx = extend_fx(_ecb(), _bis(), euro="ecu")
    assert fx.index[0] == pd.Timestamp("1974-06-30")
    november = fx.loc["1998-11-30"]
    assert november["USD"] == pytest.approx(1.10)
    assert november["GBP"] == pytest.approx(0.60 * 1.10)
    assert november["DEM"] == pytest.approx(1.95583 * 0.90 * 1.10)  # marks an ECU
    assert november["BEF"] == pytest.approx(40.3399 * 0.90 * 1.10)
    assert np.isnan(
        november[["CYP"]].to_numpy(dtype=float)[0]
    )  # not among the currencies read from the BIS
    assert (fx.loc["1999-01-04":, "DEM"] == 1.95583).all()
    assert "DEM" not in extend_fx(_ecb(), _bis(), euro="mark")
    pd.testing.assert_frame_equal(
        fx.loc["1999-01-04":, ["USD", "GBP", "CYP"]], _ecb(), check_freq=False
    )


def _bund_data() -> dict[str, Dataset]:
    """Return a flat curve of 0 %: the German two-year bond returns nothing, in marks."""
    data = _data()
    months = pd.date_range("1998-09-30", "1999-02-28", freq="ME")
    for years in (1, 2):
        name = f"bund_spot_{years}y"
        frame = pd.DataFrame({f"R{years:02d}": 0.0}, index=months)
        data[name] = _dataset(name, frame, Unit.RATE_PER_YEAR, Frequency.MONTHLY)
    return data


def test_german_bonds_are_in_marks_before_1999() -> None:
    """In December 1998 a mark goes from 1 / (0.90 * 1.10) = 1.0101 units of ECU to 1.

    The bond returns 0 in marks, so 0.99 - 1 = -1 % in ECU, and nothing with the mark as the euro.
    """
    data = _bund_data()
    ecu = block_returns(
        ["german_gov_2y"], data, currency="EUR", real=False, euro_before_1999="ecu"
    ).returns["german_gov_2y"]
    assert ecu.loc["1998-12-31"] == pytest.approx(-0.01)
    assert ecu.loc["1999-01-31":].tolist() == pytest.approx([0.0, 0.0])
    mark = block_returns(
        ["german_gov_2y"], data, currency="EUR", real=False, euro_before_1999="mark"
    ).returns["german_gov_2y"]
    assert (mark == 0.0).all()
    # In dollars the choice does not matter: a mark's dollars go from 1 / 0.90 to 1.12.
    for euro in ("ecu", "mark", "lira"):
        usd = block_returns(
            ["german_gov_2y"], data, currency="USD", real=False, euro_before_1999=euro
        ).returns["german_gov_2y"]
        assert usd.loc["1998-12-31"] == pytest.approx(0.90 * 1.12 - 1)


def test_prices_before_the_hicp_by_hand() -> None:
    """The choice's index is scaled to 50 in January 1996: 49 and 49.5 before it in Germany."""
    data = _data()
    prices = extend_hicp(data[HICP].data["HICP"], data[BIS_CPI_DATASET].data, euro="mark")
    assert prices.loc[:"1996-01-31"].tolist() == pytest.approx([49.0, 49.5, 50.0])
    inflation = request_inflation(
        [block("us_equity")], data, currency="EUR", euro_before_1999="lira"
    )
    assert inflation.loc["1995-12-31"] == pytest.approx(198 / 194 - 1)
    assert inflation.loc["1996-01-31"] == pytest.approx(200 / 198 - 1)
    assert (inflation.loc["1996-02-29":] == 0.0).all()
    plain = request_inflation([block("us_equity")], data, currency="EUR")
    assert plain.index[0] == pd.Timestamp("1996-02-29")


def test_the_files_the_choice_needs() -> None:
    def needs(ids: list[str], currency: str = "EUR", *, real: bool = False, euro: str) -> set[str]:
        found = needed_datasets(ids, currency=currency, real=real, euro_before_1999=euro)
        return set(found) & {FX_DATASET, BIS_FX_DATASET, HICP, BIS_CPI_DATASET}

    assert needs(["us_equity"], euro="none") == {FX_DATASET}
    assert needs(["us_equity"], euro="ecu") == {FX_DATASET, BIS_FX_DATASET}
    assert needs(["us_equity"], euro="lira", real=True) == {
        FX_DATASET, BIS_FX_DATASET, HICP, BIS_CPI_DATASET,
    }  # fmt: skip
    assert needs(["us_equity"], "USD", euro="ecu") == set()  # nothing to convert
    assert needs(["german_gov_10y"], euro="mark") == set()  # already in marks
    assert needs(["german_gov_10y"], euro="lira") == {FX_DATASET, BIS_FX_DATASET}
    assert needs(["belgium_gov_10y"], euro="mark") == {FX_DATASET, BIS_FX_DATASET}
    assert needs(["german_gov_10y"], NATIVE, euro="lira") == set()


def test_what_is_refused() -> None:
    data = _data()
    with pytest.raises(ValidationError, match=r"euro_before_1999 must be one of .*'franc'"):
        check_euro_history("franc")
    with pytest.raises(ValidationError, match="must start in January 1999"):
        extend_fx(_ecb().loc["1999-02-01":], _bis(), euro="ecu")
    with pytest.raises(ValidationError, match="lack a month from June 1974"):
        extend_fx(_ecb(), _bis().drop(pd.Timestamp("1980-01-31")), euro="ecu")
    with pytest.raises(ValidationError, match="no consumer prices of DE"):
        extend_hicp(data[HICP].data["HICP"], data[BIS_CPI_DATASET].data.iloc[:2], euro="mark")
    del data[BIS_FX_DATASET]
    with pytest.raises(ValidationError, match="missing source data"):
        block_returns(["us_equity"], data, currency="EUR", real=False, euro_before_1999="ecu")


def test_without_a_choice_nothing_is_touched() -> None:
    data = _data()
    assert with_euro_history(data, euro="none") is data
    longer = with_euro_history(data, euro="ecu")
    assert longer is not data
    assert len(data[FX_DATASET].data) == len(_ecb())  # the input is not changed
    found = block_returns(
        ["us_equity"],
        data,
        currency="EUR",
        real=False,
        euro_before_1999="ecu",
        start=date(1998, 11, 1),
        end=date(1998, 12, 31),
    )
    assert len(found.returns) == 2


def test_the_months_the_hicp_file_lists_without_a_value() -> None:
    """Regression: the real file starts in 1990, empty until 1996, and the join was made there."""
    months = pd.date_range("1995-10-31", "1996-02-29", freq="ME")
    hicp = pd.Series([np.nan, np.nan, np.nan, 50.0, 50.5], index=months, name="HICP")
    cpi = pd.DataFrame({"IT": [196.0, 198.0, 199.0, 200.0, 300.0]}, index=months)
    found = extend_hicp(hicp, cpi, euro="lira")
    assert found.tolist() == pytest.approx([49.0, 49.5, 49.75, 50.0, 50.5])  # quartered to join
