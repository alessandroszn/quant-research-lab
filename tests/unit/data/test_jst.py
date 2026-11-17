"""The JST Macrohistory Database, release 6 (design note 14.1c), on made-up workbooks."""

from __future__ import annotations

import hashlib
import io
from datetime import UTC, datetime
from pathlib import Path

import openpyxl
import pytest

from qrlab.core.calendar import Frequency
from qrlab.data.errors import ParseError
from qrlab.data.jst import DATASET, JST_HEADER, SOURCE, TERMS, import_jst, parse_jst
from qrlab.data.provenance import Provenance, Unit
from qrlab.data.store import RawStore
from qrlab.experiments.portfolios import import_downloaded_file

NOW = datetime(2026, 11, 17, tzinfo=UTC)
POS = {name: i for i, name in enumerate(JST_HEADER)}


def _row(year: object, iso: object, **values: object) -> list[object]:
    row: list[object] = [None] * len(JST_HEADER)
    row[POS["year"]], row[POS["iso"]] = year, iso
    for name, value in values.items():
        row[POS[name]] = value
    return row


ROWS = [
    _row(1900, "ITA", eq_tr=0.10, bond_tr=0.04, bill_rate=0.03, cpi=100.0),
    _row(1901, "ITA", eq_tr=-0.05, bond_tr=0.02, bill_rate=0.03, cpi=102.0, eq_tr_interp=1),
    _row(1902, "ITA", eq_tr=0.07, bond_tr=None, bill_rate=0.02, cpi=101.0),
    _row(1901, "USA", eq_tr=0.20, bond_tr=0.05, bill_rate=0.04, cpi=50.0, eq_dp_interp=1),
    _row(1902, "USA", eq_tr=0.01, bond_tr=0.03, bill_rate=0.04, cpi=None),
]


def _workbook(rows: list[list[object]], header: tuple[str, ...] = JST_HEADER) -> bytes:
    book = openpyxl.Workbook()
    sheet = book.active
    assert sheet is not None
    sheet.title = "Sheet1"
    sheet.append(list(header))
    for row in rows:
        sheet.append(row)
    buffer = io.BytesIO()
    book.save(buffer)
    return buffer.getvalue()


def _provenance(content: bytes, source: str = SOURCE, dataset: str = DATASET) -> Provenance:
    return Provenance(
        source=source,
        dataset=dataset,
        url="file:JSTdatasetR6.xlsx",
        retrieved_at=NOW,
        sha256=hashlib.sha256(content).hexdigest(),
        size_bytes=len(content),
        terms=TERMS,
    )


def test_returns_inflation_and_flags_by_hand() -> None:
    content = _workbook([*ROWS[:2], [None] * len(JST_HEADER), *ROWS[2:]])  # a blank row
    dataset = parse_jst(content, _provenance(content))
    assert dataset.frequency is Frequency.ANNUAL
    assert dataset.unit is Unit.RETURN
    data = dataset.data
    assert [f"{d:%Y-%m-%d}" for d in data.index] == ["1900-12-31", "1901-12-31", "1902-12-31"]
    assert sorted(data.columns) == sorted(
        f"{iso}.{name}"
        for iso in ("ITA", "USA")
        for name in ("eq_tr", "bond_tr", "bill_rate", "inflation")
    )
    assert data["ITA.eq_tr"].tolist() == pytest.approx([0.10, -0.05, 0.07])
    assert data["ITA.bond_tr"].isna().tolist() == [False, False, True]  # never filled
    # Inflation from the CPI: 102 / 100 - 1 = 2 %, then 101 / 102 - 1.
    assert data["ITA.inflation"].iloc[1:].tolist() == pytest.approx([0.02, 101 / 102 - 1])
    assert data["ITA.inflation"].isna().iloc[0]
    # USA has no 1900 row and no 1902 CPI: missing, not guessed.
    assert data["USA.eq_tr"].isna().iloc[0]
    assert data["USA.inflation"].isna().all()
    assert dataset.status is not None
    assert dataset.status.tolist() == ["", "ITA.eq_tr_interp USA.eq_dp_interp", ""]
    assert any("CC BY-NC-SA 4.0" in note for note in dataset.notes)


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ([_row("1900", "ITA")], "year '1900' and iso 'ITA' are not valid"),
        ([_row(1900, "IT")], "are not valid"),
        ([_row(1900, "ITA"), _row(1900, "ITA")], "line 3: ITA 1900 appears twice"),
        ([_row(1900, "ITA", eq_tr="n/a")], "line 2: eq_tr 'n/a' is not a number"),
        ([_row(1900, "ITA", eq_tr=True)], "is not a number"),
        ([_row(1900, "ITA", cpi="#NUM!")], "cpi '#NUM!' is not a number"),
        ([_row(1900, "ITA", eq_dp_interp=2)], "eq_dp_interp must be empty, 0 or 1"),
        ([], "no data rows"),
    ],
)
def test_what_is_refused(rows: list[list[object]], message: str) -> None:
    content = _workbook(rows)
    with pytest.raises(ParseError, match=message):
        parse_jst(content, _provenance(content))


def test_only_release_6_and_its_provenance() -> None:
    other = _workbook(ROWS, header=(*JST_HEADER, "new_variable"))
    with pytest.raises(ParseError, match="not release 6's 59 columns"):
        parse_jst(other, _provenance(other))
    content = _workbook(ROWS)
    with pytest.raises(ParseError, match="expected provenance jst/JSTdatasetR6"):
        parse_jst(content, _provenance(content, source="user"))


def test_importing_the_workbook_records_jst_and_its_licence(tmp_path: Path) -> None:
    download = tmp_path / "JSTdatasetR6.xlsx"
    download.write_bytes(_workbook(ROWS))
    stored = import_jst(download, RawStore(tmp_path / "store"), now=lambda: NOW)
    assert stored.provenance.source == SOURCE
    assert stored.provenance.terms == TERMS
    assert stored.provenance.url == "file:JSTdatasetR6.xlsx"
    # The Data screen's import (the library function behind it) does the same by name.
    path = import_downloaded_file(tmp_path / "ws", download, dataset=DATASET, now=lambda: NOW)
    assert path.parent == tmp_path / "ws" / "data" / "raw" / "jst" / DATASET
    other = import_downloaded_file(tmp_path / "ws", download, dataset="nav", now=lambda: NOW)
    assert other.parent == tmp_path / "ws" / "data" / "raw" / "user" / "nav"
