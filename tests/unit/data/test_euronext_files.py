"""Euronext price files as published (design 22.5c), read with the committed mapping, by hand.

A synthetic workbook with the layout of live.euronext.com's export (real files stay in data/):
one sheet "Sheet1", a title row, the header "Date, Open, High, Low, Close, Vol." and three
made-up days, newest first. Read oldest first, the closes are 99.75, 100.50 and 101.25.
"""

from __future__ import annotations

import hashlib
import io
from datetime import UTC, datetime
from pathlib import Path

import openpyxl
import pandas as pd
import pytest

from qrlab.data.errors import ParseError
from qrlab.data.hand_sources import HAND_SOURCES
from qrlab.data.provenance import Provenance
from qrlab.data.user_csv import load_csv_mapping, parse_price_csv

MAPPING = Path(__file__).parents[3] / "configs" / "csv_mappings" / "euronext_prices.toml"
FUND = "IE0000000012"  # the synthetic ISIN in the committed mapping
HEADER = ("Date", "Open", "High", "Low", "Close", "Vol.")


def _workbook(*days: tuple[object, ...]) -> bytes:
    book = openpyxl.Workbook()
    ws = book.active
    assert ws is not None
    ws.title = "Sheet1"
    ws.append(["TESTETFMI Historical price"])
    ws.append(list(HEADER))
    for day in days:
        ws.append(list(day))
    buffer = io.BytesIO()
    book.save(buffer)
    return buffer.getvalue()


DAYS = (
    ("12/11/2026", 100.9, 101.4, 100.6, 101.25, 1200),
    ("11/11/2026", 100.1, 100.7, 99.9, 100.5, 800),
    ("10/11/2026", 99.5, 99.9, 99.4, 99.75, 950),
)


def _read(content: bytes) -> pd.DataFrame:
    provenance = Provenance(
        source="test",
        dataset="euronext",
        url="file:synthetic.xlsx",
        retrieved_at=datetime(2026, 12, 19, tzinfo=UTC),
        sha256=hashlib.sha256(content).hexdigest(),
        size_bytes=len(content),
        terms="synthetic",
    )
    prices = parse_price_csv(content, provenance, load_csv_mapping(MAPPING))
    assert str(prices.dataset.currency) == "EUR"
    assert prices.price_types[FUND].value == "price"
    notes = " ".join(prices.dataset.notes)
    assert "Rows reversed" in notes
    assert "'Close'" in notes
    assert "Vol." in notes  # listed among the ignored columns
    return prices.dataset.data


def test_the_closes_are_read_oldest_first_by_hand() -> None:
    frame = _read(_workbook(*DAYS))
    days = pd.DatetimeIndex(["2026-11-10", "2026-11-11", "2026-11-12"])
    assert frame.index.equals(days)
    assert frame[FUND].tolist() == pytest.approx([99.75, 100.5, 101.25], abs=1e-12)


def test_the_mapping_names_euronext_as_its_source() -> None:
    assert load_csv_mapping(MAPPING).source is HAND_SOURCES["euronext"]


def test_a_day_without_a_close_number_stops_the_import() -> None:
    content = _workbook(DAYS[0], ("11/11/2026", "-", "-", "-", "-", 0), DAYS[2])
    with pytest.raises(ParseError, match="line 4"):
        _read(content)


def test_a_file_without_the_title_row_is_refused() -> None:
    book = openpyxl.load_workbook(io.BytesIO(_workbook(*DAYS)))
    book.active.delete_rows(1)  # type: ignore[union-attr]
    buffer = io.BytesIO()
    book.save(buffer)
    with pytest.raises(ParseError, match="column 'Date' not found"):
        _read(buffer.getvalue())
