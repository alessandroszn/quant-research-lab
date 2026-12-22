"""The Bank of England's monthly nominal curve and SONIA (design note 22.2).

Synthetic files in the real layout, read on 2026-12-16: one zip of several workbooks, each with
the sheet ``4. spot curve``; the older ones have an empty line under the maturities, the newest
has none and labels a month by its last business day.
"""

from __future__ import annotations

import hashlib
import io
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import openpyxl
import pytest

from qrlab.core.calendar import Frequency
from qrlab.data.bank_of_england import (
    SONIA_DATASET,
    SONIA_TERMS,
    SONIA_URL,
    SOURCE,
    TERMS,
    UK_CURVE_DATASET,
    UK_CURVE_URL,
    UK_REAL_CURVE_DATASET,
    download_bank_of_england,
    parse_sonia,
    parse_uk_curve,
    parse_uk_real_curve,
)
from qrlab.data.errors import ParseError
from qrlab.data.provenance import Provenance, Unit
from qrlab.data.store import RawStore

HALF_YEARS: list[object] = [0.5, 1, 1.5, 2, 2.5]


def _book(
    rows: list[list[object]],
    *,
    title: str = "UK nominal spot curve",
    maturities: list[object] = HALF_YEARS,
    blank_line: bool = True,
    sheet: str = "4. spot curve",
) -> bytes:
    book = openpyxl.Workbook()
    info = book.active
    assert info is not None
    info.title = "info"
    spot = book.create_sheet(sheet)
    lines: list[list[object]] = [[None, title], [], ["Maturity"], ["years:", *maturities]]
    for number, line in enumerate([*lines, *([[]] if blank_line else []), *rows], start=1):
        for column, value in enumerate(line, start=1):
            if value is not None:
                spot.cell(row=number, column=column, value=value)
    buffer = io.BytesIO()
    book.save(buffer)
    return buffer.getvalue()


def _zip(**books: bytes) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, content in books.items():
            archive.writestr(f"{name}.xlsx", content)
    return buffer.getvalue()


OLD = _book(
    [
        [datetime(2024, 11, 30), None, 4.1, 4.2, 4.3, 4.4],
        [datetime(2024, 12, 31), 4.0, 4.1, 4.2, None, 4.4],
    ]
)
NEW = _book([[datetime(2025, 1, 30), 5.0, 5.1, 5.2, 5.3, 5.4]], blank_line=False)


def _provenance(content: bytes, dataset: str = UK_CURVE_DATASET) -> Provenance:
    return Provenance(
        source=SOURCE,
        dataset=dataset,
        url="https://example.org/x",
        retrieved_at=datetime(2026, 12, 16, tzinfo=UTC),
        sha256=hashlib.sha256(content).hexdigest(),
        size_bytes=len(content),
        terms=TERMS,
    )


def _curve(content: bytes) -> object:
    return parse_uk_curve(content, _provenance(content))


def test_the_workbooks_are_joined_and_labelled_by_calendar_month_end() -> None:
    content = _zip(new=NEW, old=OLD)  # the order in the zip does not matter
    dataset = parse_uk_curve(content, _provenance(content))
    assert dataset.frequency is Frequency.MONTHLY
    assert dataset.unit is Unit.RATE_PER_YEAR
    assert dataset.currency is not None
    assert dataset.currency.code == "GBP"
    assert list(dataset.data.columns) == ["GLC01", "GLC02"]  # whole years only
    assert [f"{d:%Y-%m-%d}" for d in dataset.data.index] == [
        "2024-11-30", "2024-12-31", "2025-01-31",
    ]  # fmt: skip
    assert dataset.data["GLC01"].tolist() == pytest.approx([0.041, 0.041, 0.051])
    assert dataset.data["GLC02"].isna().tolist() == [False, True, False]  # blank, as published


def test_the_real_curve_starts_at_two_years_and_a_half() -> None:
    """Design note 22.16: the whole years are 3 and 4, and the title is another."""
    book = _book(
        [[datetime(2025, 1, 31), 0.5, 0.6, 0.7, 0.8]],
        title="UK implied real spot curve",
        maturities=[2.5, 3, 3.5, 4],
    )
    content = _zip(new=book)
    dataset = parse_uk_real_curve(content, _provenance(content, UK_REAL_CURVE_DATASET))
    assert list(dataset.data.columns) == ["RLC03", "RLC04"]
    assert dataset.data.iloc[0].tolist() == pytest.approx([0.006, 0.008])
    nominal = _zip(new=NEW)
    with pytest.raises(ParseError, match="is not 'UK implied real spot curve'"):
        parse_uk_real_curve(nominal, _provenance(nominal, UK_REAL_CURVE_DATASET))
    with pytest.raises(ParseError, match="provenance"):
        parse_uk_real_curve(content, _provenance(content))


def test_a_changed_workbook_is_refused() -> None:
    row: list[list[object]] = [[datetime(2025, 1, 31), 5.0, 5.1, 5.2, 5.3, 5.4]]
    with pytest.raises(ParseError, match="title"):
        _curve(_zip(a=_book(row, title="UK real spot curve")))
    with pytest.raises(ParseError, match="no sheet"):
        _curve(_zip(a=_book(row, sheet="spot")))
    with pytest.raises(ParseError, match="maturities"):
        _curve(_zip(a=_book(row, maturities=[0.5, 1, 2, 2.5, 3])))
    with pytest.raises(ParseError, match="not a number"):
        _curve(_zip(a=_book([[datetime(2025, 1, 31), 5.0, "n/a", 5.2, 5.3, 5.4]])))
    with pytest.raises(ParseError, match="not a date"):
        _curve(_zip(a=_book([["January", 5.0, 5.1, 5.2, 5.3, 5.4]])))
    with pytest.raises(ParseError, match="2025-01 is there twice"):
        _curve(_zip(a=_book(row), b=NEW))
    with pytest.raises(ParseError, match="no monthly rows"):
        _curve(_zip(a=_book([])))
    with pytest.raises(ParseError, match="no workbook"):
        _curve(_zip())
    with pytest.raises(ParseError, match="valid zip"):
        _curve(b"not a zip")


SONIA = b"DATE,IUDSOIA\r\n02 Jan 1997,5.94\r\n03 Jan 1997,6.03\r\n06 Jan 1997,5.9\r\n"


def _sonia(content: bytes) -> object:
    return parse_sonia(content, _provenance(content, SONIA_DATASET))


def test_sonia_is_read_in_decimals_by_day() -> None:
    dataset = parse_sonia(SONIA, _provenance(SONIA, SONIA_DATASET))
    assert dataset.frequency is Frequency.DAILY
    assert dataset.unit is Unit.RATE_PER_YEAR
    assert dataset.data["SONIA"].tolist() == pytest.approx([0.0594, 0.0603, 0.059])
    assert f"{dataset.data.index[-1]:%Y-%m-%d}" == "1997-01-06"


def test_a_changed_sonia_file_is_refused() -> None:
    with pytest.raises(ParseError, match="not UTF-8"):
        _sonia(b"\xff\xfe")
    with pytest.raises(ParseError, match="first line"):
        _sonia(SONIA.replace(b"IUDSOIA", b"IUDBEDR"))
    with pytest.raises(ParseError, match="line 2"):
        _sonia(SONIA.replace(b"5.94", b""))
    with pytest.raises(ParseError, match="line 2"):
        _sonia(SONIA.replace(b"02 Jan 1997", b"1997-01-02"))
    with pytest.raises(ParseError, match="weekend"):
        _sonia(SONIA.replace(b"03 Jan", b"04 Jan"))
    with pytest.raises(ParseError, match="strictly increasing"):
        _sonia(SONIA.replace(b"03 Jan", b"02 Jan"))
    with pytest.raises(ParseError, match="no fixings"):
        _sonia(b"DATE,IUDSOIA\r\n")


def test_the_provenance_must_name_the_file() -> None:
    content = _zip(old=OLD)
    with pytest.raises(ParseError, match="expected provenance"):
        parse_uk_curve(content, _provenance(content, SONIA_DATASET))
    with pytest.raises(ParseError, match="expected provenance"):
        parse_sonia(SONIA, _provenance(SONIA))


def test_each_download_has_its_own_address_and_terms(tmp_path: Path) -> None:
    asked = []

    class Fake:
        def fetch(self, url: str) -> bytes:
            asked.append(url)
            return b"bytes"

    store = RawStore(tmp_path)
    now = datetime(2026, 12, 16, tzinfo=UTC)
    curve = download_bank_of_england(Fake(), store, UK_CURVE_DATASET, now=lambda: now)
    sonia = download_bank_of_england(Fake(), store, SONIA_DATASET, now=lambda: now)
    assert asked == [UK_CURVE_URL, SONIA_URL]
    assert curve.provenance.terms == TERMS
    assert sonia.provenance.terms == SONIA_TERMS
    assert "Open Government Licence v3.0" in SONIA_TERMS
    with pytest.raises(ParseError, match="unknown Bank of England dataset"):
        download_bank_of_england(Fake(), store, "glcreal", now=lambda: now)
