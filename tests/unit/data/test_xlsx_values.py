"""The values-only xlsx reader (design note 22.5c), on workbooks written by hand.

The sheet below, as Excel would show it (rows 2 and 4 are absent from the XML):

    row 1:  "Date" (shared string 0) | "Close" (inline string) | TRUE
    row 3:  "10/11/2026" (shared 1)  | 99.75                  | (empty)  | "x" in D only
    row 5:  (B5 only) 1.5e2

so the reader must return five rows: the header, an empty row, the first day with C empty and
D "x", an empty row, and a row with A empty and B 150.0.
"""

from __future__ import annotations

import io
import zipfile

import pytest

import qrlab.data.sheets as sheets_module
from qrlab.data.errors import ParseError
from qrlab.data.sheets import read_xlsx_rows, read_xlsx_values_rows
from xlsx_by_hand import MAIN, shared_strings, sheet, workbook

ROWS = (
    '<row r="1"><c r="A1" t="s"><v>0</v></c>'
    '<c r="B1" t="inlineStr"><is><t>Close</t></is></c><c r="C1" t="b"><v>1</v></c></row>'
    '<row r="3"><c r="A3" t="s"><v>1</v></c><c r="B3"><v>99.75</v></c><c r="C3" s="0"/>'
    '<c r="D3" t="str"><v>x</v></c></row>'
    '<row r="5"><c r="B5" t="n"><v>1.5e2</v></c></row>'
)
BOOK = workbook({"Prices": sheet(ROWS)}, strings=shared_strings("Date", "10/11/2026"))


def test_the_rows_are_read_by_hand() -> None:
    rows = read_xlsx_values_rows(BOOK, sheet="Prices", skip_rows=0)
    # The header has three filled cells; row 3 keeps its fourth because D3 is filled.
    assert rows == [
        ["Date", "Close", True],
        [],
        ["10/11/2026", 99.75, None, "x"],
        [],
        [None, 150.0],
    ]


def test_skip_rows_counts_the_absent_rows() -> None:
    rows = read_xlsx_values_rows(BOOK, sheet="Prices", skip_rows=2)
    assert rows[0] == ["10/11/2026", 99.75, None, "x"]


def test_openpyxl_refuses_the_same_workbook() -> None:
    # The reason for the format: the stylesheet's colour 0xffffff is not an aRGB value.
    with pytest.raises(ParseError, match="not a valid xlsx workbook"):
        read_xlsx_rows(BOOK, sheet="Prices", skip_rows=0)


def test_rich_text_runs_are_joined() -> None:
    strings = (
        f'<sst xmlns="{MAIN}"><si><r><t>NAV </t></r><r><t>ufficiale</t></r>'
        "<rPh><t>ignored</t></rPh></si></sst>"
    )
    book = workbook({"S": sheet('<row r="1"><c r="A1" t="s"><v>0</v></c></row>')}, strings=strings)
    assert read_xlsx_values_rows(book, sheet="S", skip_rows=0) == [["NAV ufficiale"]]


def test_a_workbook_without_shared_strings_reads_its_numbers() -> None:
    book = workbook({"S": sheet('<row r="1"><c r="A1"><v>2</v></c></row>')})
    assert read_xlsx_values_rows(book, sheet="S", skip_rows=0) == [[2.0]]


def test_a_formula_keeps_its_cached_value() -> None:
    cell = '<row r="1"><c r="A1"><f>1+1</f><v>2</v></c></row>'
    book = workbook({"S": sheet(cell)})
    assert read_xlsx_values_rows(book, sheet="S", skip_rows=0) == [[2.0]]


@pytest.mark.parametrize(
    ("content", "sheet_name", "skip", "match"),
    [
        (b"not a zip", "Prices", 0, "not a valid xlsx workbook"),
        (BOOK, "Other", 0, "no sheet 'Other' in the workbook: \\['Prices'\\]"),
        (BOOK, "Prices", 5, "no header after skipping 5"),
    ],
)
def test_bad_workbooks_raise(content: bytes, sheet_name: str, skip: int, match: str) -> None:
    with pytest.raises(ParseError, match=match):
        read_xlsx_values_rows(content, sheet=sheet_name, skip_rows=skip)


@pytest.mark.parametrize(
    ("rows", "match"),
    [
        ('<row r="2"/><row r="1"/>', "row 1 comes after row 2"),
        ('<row r="1"><c r="B1"><v>1</v></c><c r="A1"><v>2</v></c></row>', "cell A1"),
        ('<row r="1"><c r="A1" t="s"><v>7</v></c></row>', "shared string 7"),
        ('<row r="1"><c r="A1"><v>abc</v></c></row>', "cell A1: 'abc' is not a number"),
        ('<row r="1"><c r="A1" t="e"><v>#N/A</v></c></row>', "cell A1 holds the error '#N/A'"),
    ],
)
def test_bad_cells_raise(rows: str, match: str) -> None:
    book = workbook({"S": sheet(rows)}, strings=shared_strings("only"))
    with pytest.raises(ParseError, match=match):
        read_xlsx_values_rows(book, sheet="S", skip_rows=0)


def test_a_doctype_is_refused() -> None:
    part = '<!DOCTYPE x [<!ENTITY e "boom">]>' + sheet('<row r="1"><c r="A1"><v>1</v></c></row>')
    with pytest.raises(ParseError, match="DOCTYPE or entity"):
        read_xlsx_values_rows(workbook({"S": part}), sheet="S", skip_rows=0)


def test_a_part_too_large_once_unpacked_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sheets_module, "MAX_PART_BYTES", 100)
    with pytest.raises(ParseError, match="larger than 100 bytes once unpacked"):
        read_xlsx_values_rows(BOOK, sheet="Prices", skip_rows=0)


def test_a_missing_part_is_reported() -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(BOOK)) as source, zipfile.ZipFile(buffer, "w") as target:
        for item in source.infolist():
            if item.filename != "xl/worksheets/sheet1.xml":
                target.writestr(item, source.read(item))
    with pytest.raises(ParseError, match=r"no part 'xl/worksheets/sheet1\.xml'"):
        read_xlsx_values_rows(buffer.getvalue(), sheet="Prices", skip_rows=0)
