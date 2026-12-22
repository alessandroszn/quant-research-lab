"""The US Treasury's corporate bond curve (design note 22.16).

No library here writes ``.xls``, so the tests give the parser the cells of a sheet in the layout of
the files read on 2026-12-22.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from datetime import UTC, datetime

import pandas as pd
import pytest

from qrlab.core.calendar import Frequency
from qrlab.data import us_treasury
from qrlab.data.errors import ParseError
from qrlab.data.provenance import Dataset, Provenance, Unit
from qrlab.data.us_treasury import HQM_DATASETS, SOURCE, TERMS, combine_hqm, parse_hqm

DATASET = "hqm_end_of_month_2024_2028"
MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
Cells = list[list[object]]


def _cells(published: int = 2, rate: float = 5.0) -> Cells:
    """Rates of 5.00 % at every maturity in the first ``published`` months of 2024."""
    years: list[object] = ["", ""]
    for year in range(2024, 2029):
        years += [float(year), *[""] * 11]
    rates: Cells = [
        [half / 2, "", *[rate] * published, *[""] * (60 - published)] for half in range(1, 201)
    ]
    return [
        ["The Treasury High Quality Market (HQM) Corporate Bond Yield Curve"],
        ["End of Month Spot Rates, Percent"],
        [""],
        years,
        ["Maturity", "", *MONTHS * 5],
        [""],
        *rates,
    ]


def _provenance(dataset: str = DATASET, source: str = SOURCE) -> Provenance:
    return Provenance(
        source=source, dataset=dataset, url="https://example.org/x.xls",
        retrieved_at=datetime(2026, 12, 22, tzinfo=UTC), sha256=hashlib.sha256(b"x").hexdigest(),
        size_bytes=1, terms=TERMS,
    )  # fmt: skip


def _parse(monkeypatch: pytest.MonkeyPatch, cells: Sequence[Sequence[object]]) -> Dataset:
    monkeypatch.setattr(us_treasury, "_sheet", lambda content: cells)
    return parse_hqm(b"x", _provenance())


def test_the_semi_annual_rates_become_continuous(monkeypatch: pytest.MonkeyPatch) -> None:
    """By hand: 5.00 % twice a year is 2 ln(1.025) = 4.9385 % continuous."""
    dataset = _parse(monkeypatch, _cells())
    assert dataset.frequency is Frequency.MONTHLY
    assert dataset.unit is Unit.RATE_PER_YEAR
    assert dataset.currency is not None
    assert dataset.currency.code == "USD"
    assert list(dataset.data.columns) == ["HQM04", "HQM05", "HQM09", "HQM10", "HQM19", "HQM20"]
    assert [f"{d:%Y-%m-%d}" for d in dataset.data.index] == ["2024-01-31", "2024-02-29"]
    assert dataset.data["HQM10"].tolist() == pytest.approx([0.0493852] * 2, abs=1e-7)


def test_each_maturity_is_read_from_its_own_line(monkeypatch: pytest.MonkeyPatch) -> None:
    cells = _cells()
    cells[6 + 19][3] = 5.1  # 10 years, February
    frame = _parse(monkeypatch, cells).data
    assert frame.loc["2024-02-29", "HQM10"] == pytest.approx(0.050361, abs=1e-6)
    assert frame.loc["2024-02-29", "HQM09"] == pytest.approx(0.0493852, abs=1e-7)


def test_the_years_may_be_text(monkeypatch: pytest.MonkeyPatch) -> None:
    cells = _cells()
    cells[3] = [str(int(c)) if isinstance(c, float) else c for c in cells[3]]
    assert len(_parse(monkeypatch, cells).data) == 2


def test_a_changed_sheet_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    def refused(change: tuple[int, int, object], message: str) -> None:
        cells = _cells()
        row, column, value = change
        cells[row][column] = value
        with pytest.raises(ParseError, match=message):
            _parse(monkeypatch, cells)

    refused((1, 0, "Monthly Average Spot Rates, Percent"), "not the end-of-month HQM")
    refused((3, 2, 2019.0), "the years are")
    refused((4, 0, "Years"), "no line of months")
    refused((4, 5, "May"), "not the months of five years")
    refused((8, 0, 7.0), "not every half year")
    refused((6 + 19, 2, "n/a"), "10 years, 2024-01")
    refused((6 + 19, 2, ""), "no rate for 2024-01")
    with pytest.raises(ParseError, match="only 3 rows"):
        _parse(monkeypatch, _cells()[:3])
    with pytest.raises(ParseError, match=r"stop at 15\.0 years"):
        _parse(monkeypatch, _cells()[: 6 + 30])
    with pytest.raises(ParseError, match="no rate"):
        _parse(monkeypatch, _cells(published=0))


def test_what_is_not_a_workbook_or_not_this_file() -> None:
    with pytest.raises(ParseError, match=r"not an \.xls workbook"):
        parse_hqm(b"<html>", _provenance())
    with pytest.raises(ParseError, match="expected provenance us_treasury"):
        parse_hqm(b"x", _provenance(source="ecb"))


def test_the_files_must_follow_each_other() -> None:
    assert len(HQM_DATASETS) == 9
    assert HQM_DATASETS[0] == "hqm_end_of_month_1984_1988"
    first = pd.DataFrame({"HQM10": 0.05}, index=pd.date_range("2023-11-30", periods=2, freq="ME"))
    second = pd.DataFrame({"HQM10": 0.05}, index=pd.date_range("2024-01-31", periods=2, freq="ME"))
    assert len(combine_hqm([first, second])) == 4
    with pytest.raises(ParseError, match="do not follow each other"):
        combine_hqm([first, second.iloc[1:]])
