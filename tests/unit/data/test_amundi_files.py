"""Amundi NAV files as published (design 22.5c), read with the committed mappings, by hand.

A synthetic workbook with the layout of amundietf.it's export (real files stay in data/), with
the same faulty stylesheet: sheet "NAV Storiche" (an ETF's), 26 preamble rows, the header in
row 27 (an empty cell, then "Data, NAV ufficiale, NAV ribilanciato, Attivi in gestione (mln)"),
three made-up days oldest first, a blank row, a source line and a notice.

    day          NAV ufficiale   NAV ribilanciato   ratio
    10/11/2026   100.00          200.00             2.00
    11/11/2026   100.50          201.00             2.00
    12/11/2026    99.80          203.592            2.04   (a distribution: 99.80 x 2.04)
"""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pytest

from qrlab.core.errors import ValidationError
from qrlab.data.errors import ParseError
from qrlab.data.hand_sources import HAND_SOURCES
from qrlab.data.provenance import Provenance
from qrlab.data.user_csv import PriceData, load_csv_mapping, parse_price_csv
from xlsx_by_hand import shared_strings, sheet, workbook

MAPPINGS = Path(__file__).parents[3] / "configs" / "csv_mappings"
FUND = "LU0000000013"  # the synthetic ISIN in the committed mappings
SHEET = "NAV Storiche"
DAYS = pd.DatetimeIndex(["2026-11-10", "2026-11-11", "2026-11-12"])

TEXTS = (
    "Amundi ETF", "SERIE STORICA DEI PREZZI", "Nome del fondo", "Example Fund UCITS ETF Acc",
    "Codice ISIN", "LU0000000013", "Valuta di riferimento", "EUR",
    "Data", "NAV ufficiale", "NAV ribilanciato", "Attivi in gestione (mln)",
    "10/11/2026", "11/11/2026", "12/11/2026",
    "Fonte : Amundi Asset Management", "I rendimenti passati non sono indicativi.",
)  # fmt: skip


def _s(ref: str, text: str) -> str:
    return f'<c r="{ref}" s="1" t="s"><v>{TEXTS.index(text)}</v></c>'


def _n(ref: str, value: str) -> str:
    return f'<c r="{ref}" s="1"><v>{value}</v></c>'


def _day(row: int, date: str, nav: str, rebased: str, assets: str) -> str:
    return (
        f'<row r="{row}"><c r="A{row}" s="1"/>{_s(f"B{row}", date)}'
        f"{_n(f'C{row}', nav)}{_n(f'D{row}', rebased)}{_n(f'E{row}', assets)}</row>"
    )


def _rows(date_cell: str | None = None) -> str:
    preamble = "".join(
        f'<row r="{r}"><c r="A{r}" s="1"/><c r="B{r}" s="1"/></row>' for r in range(1, 7)
    )
    preamble += f'<row r="7">{_s("B7", "Amundi ETF")}</row>'
    preamble += f'<row r="9">{_s("B9", "SERIE STORICA DEI PREZZI")}</row>'
    for row, (key, value) in enumerate(
        [("Nome del fondo", "Example Fund UCITS ETF Acc"), ("Codice ISIN", "LU0000000013"),
         ("Valuta di riferimento", "EUR")], start=11,
    ):  # fmt: skip
        preamble += f'<row r="{row}">{_s(f"B{row}", key)}{_s(f"C{row}", value)}</row>'
    header = (
        '<row r="27"><c r="A27" s="1"/>'
        + "".join(_s(f"{col}27", text) for col, text in zip("BCDE", TEXTS[8:12], strict=True))
        + "</row>"
    )
    first = _day(28, "10/11/2026", "100", "200", "50.1")
    if date_cell is not None:
        first = first.replace(_s("B28", "10/11/2026"), date_cell)
    days = first + _day(29, "11/11/2026", "100.5", "201", "50.2")
    days += _day(30, "12/11/2026", "99.8", "203.592", "50")
    trailer = f'<row r="32">{_s("B32", TEXTS[15])}</row><row r="34">{_s("B34", TEXTS[16])}</row>'
    return preamble + header + days + trailer


def _book(date_cell: str | None = None) -> bytes:
    return workbook({SHEET: sheet(_rows(date_cell)), "Performance": sheet("")},
                    strings=shared_strings(*TEXTS))  # fmt: skip


def _read(content: bytes, mapping: Path) -> PriceData:
    provenance = Provenance(
        source="test",
        dataset="amundi",
        url="file:synthetic.xlsx",
        retrieved_at=datetime(2026, 12, 19, tzinfo=UTC),
        sha256=hashlib.sha256(content).hexdigest(),
        size_bytes=len(content),
        terms="synthetic",
    )
    return parse_price_csv(content, provenance, load_csv_mapping(mapping))


def test_the_official_nav_by_hand() -> None:
    prices = _read(_book(), MAPPINGS / "amundi_nav.toml")
    frame = prices.dataset.data
    assert frame.index.equals(DAYS)
    assert frame[FUND].tolist() == pytest.approx([100.0, 100.5, 99.8], abs=1e-12)
    assert prices.price_types[FUND].value == "nav"
    assert str(prices.dataset.currency) == "EUR"
    notes = " ".join(prices.dataset.notes)
    assert "values only (styles ignored)" in notes
    assert "2 non-empty rows after the table's first blank row were ignored" in notes
    assert "Rows reversed" not in notes  # Amundi writes the oldest day first


def test_the_rebased_nav_with_distributions_reinvested_by_hand() -> None:
    prices = _read(_book(), MAPPINGS / "amundi_nav_reinvested.toml")
    values = prices.dataset.data[FUND].tolist()
    assert values == pytest.approx([200.0, 201.0, 203.592], abs=1e-12)
    assert prices.price_types[FUND].value == "total_return"
    # The day-3 return holds the distribution: 203.592 / 201 - 1 = 1.2896 %, against
    # 99.80 / 100.50 - 1 = -0.6965 % for the official NAV.
    assert values[2] / values[1] - 1 == pytest.approx(0.012895522, abs=1e-9)


@pytest.mark.parametrize("name", ["amundi_nav.toml", "amundi_nav_reinvested.toml"])
def test_the_mappings_name_amundi_as_their_source(name: str) -> None:
    assert load_csv_mapping(MAPPINGS / name).source is HAND_SOURCES["amundi"]


def _changed(tmp_path: Path, old: str, new: str) -> Path:
    text = (MAPPINGS / "amundi_nav.toml").read_text(encoding="utf-8")
    assert text.count(old) == 1, old
    path = tmp_path / "m.toml"
    path.write_text(text.replace(old, new), encoding="utf-8")
    return path


def test_without_the_end_rule_the_notice_is_read_as_a_row(tmp_path: Path) -> None:
    mapping = _changed(tmp_path, "end_at_blank_row = true", "end_at_blank_row = false")
    with pytest.raises(ParseError, match="line 32"):
        _read(_book(), mapping)


def test_end_at_blank_row_must_be_true_or_false(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="end_at_blank_row must be true or false"):
        load_csv_mapping(_changed(tmp_path, "end_at_blank_row = true", "end_at_blank_row = 1"))


def test_a_date_written_as_a_number_is_refused() -> None:
    # 46336 would be 10/11/2026 as an Excel serial number; without the styles it is a number.
    content = _book(date_cell='<c r="B28" s="1"><v>46336</v></c>')
    with pytest.raises(ParseError, match=r"line 28: the date 46336\.0 is a number"):
        _read(content, MAPPINGS / "amundi_nav.toml")


def test_a_csv_file_can_end_at_its_blank_row(tmp_path: Path) -> None:
    mapping = tmp_path / "csv.toml"
    mapping.write_text(
        'file_format = "csv"\ndelimiter = ","\nencoding = "utf-8"\nskip_rows = 0\n'
        'end_at_blank_row = true\ndate_column = "Date"\ndate_format = "%Y-%m-%d"\n'
        'decimal_separator = "."\nthousands_separator = ""\nvalue_affixes = []\n'
        'missing_tokens = []\ncurrency = "EUR"\nfrequency = "daily"\n'
        '[columns."Close"]\ninstrument = "X"\nprice_type = "price"\n',
        encoding="utf-8",
    )
    content = b"Date,Close\n2026-11-10,1.5\n2026-11-11,1.6\n,\nSource: me,\n"
    provenance = Provenance(
        source="test",
        dataset="x",
        url="file:x.csv",
        retrieved_at=datetime(2026, 12, 19, tzinfo=UTC),
        sha256=hashlib.sha256(content).hexdigest(),
        size_bytes=len(content),
        terms="synthetic",
    )
    prices = parse_price_csv(content, provenance, load_csv_mapping(mapping))
    assert prices.dataset.data["X"].tolist() == [1.5, 1.6]
    assert "1 non-empty row after the table's first blank row was ignored" in " ".join(
        prices.dataset.notes
    )
