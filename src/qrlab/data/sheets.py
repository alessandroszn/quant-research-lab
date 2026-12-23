"""Spreadsheet files as issuers publish them (phases 8.2b and 8.2c).

Excel workbooks (xlsx), read with openpyxl or, values only, with the standard library (design
note 22.5c), XML spreadsheets (SpreadsheetML 2003, which iShares serves as ``.xls``) and numbers
written with symbols.

Shared by the price parser (:mod:`qrlab.data.user_csv`) and the holdings parser
(:mod:`qrlab.instruments.io`).
"""

from __future__ import annotations

import io
import posixpath
import re
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Sequence
from enum import Enum

from qrlab.core.errors import ValidationError
from qrlab.data.errors import ParseError

__all__ = [
    "MAX_PART_BYTES",
    "FileFormat",
    "check_affixes",
    "read_spreadsheetml_rows",
    "read_xlsx_rows",
    "read_xlsx_values_rows",
    "strip_affixes",
]


class FileFormat(Enum):
    """The kind of file a mapping reads."""

    CSV = "csv"
    XLSX = "xlsx"  # an Excel workbook, read with openpyxl
    XLSX_VALUES = "xlsx_values"  # an Excel workbook, cell values only, styles ignored (22.5c)
    SPREADSHEETML = "spreadsheetml"  # an XML Spreadsheet 2003, read with the standard library


_SS = "urn:schemas-microsoft-com:office:spreadsheet"
_DECLARATION = re.compile(rb"<!(DOCTYPE|ENTITY)", re.IGNORECASE)
_MAIN = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_PACKAGE = "{http://schemas.openxmlformats.org/package/2006/relationships}"
_RELATION = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_CELL = re.compile(r"^([A-Z]{1,3})([0-9]+)$")

MAX_PART_BYTES = 100 * 1024 * 1024
"""Largest part of a workbook, once unpacked, that :func:`read_xlsx_values_rows` reads."""


def read_xlsx_rows(
    content: bytes, *, sheet: str, skip_rows: int, last_row: int | None = None
) -> list[list[object]]:
    """Return the header and the rows after the preamble of one sheet of an xlsx workbook.

    Rows are trimmed to the header's width (the first non-empty row after the preamble) when the
    cells beyond it are empty; a non-empty cell beyond it keeps the row longer, so that a
    field-count check reports it. Blank rows are kept, so positions still give line numbers.
    Cell values are as openpyxl reads them (text, numbers, dates or ``None``). With
    ``last_row`` the rows after it are not read (a date in the preamble, design note 20.6).
    """
    try:
        import openpyxl  # here, not at the top: it is slow to load (design note 22.13)

        book = openpyxl.load_workbook(io.BytesIO(content), read_only=True, data_only=True)
    except (zipfile.BadZipFile, OSError, KeyError, ValueError) as exc:
        raise ParseError("content is not a valid xlsx workbook") from exc
    try:
        if sheet not in book.sheetnames:
            raise ParseError(f"no sheet {sheet!r} in the workbook: {book.sheetnames}")
        rows = [
            list[object](row) for row in book[sheet].iter_rows(max_row=last_row, values_only=True)
        ]
    finally:
        book.close()
    if len(rows) <= skip_rows:
        raise ParseError(f"file has no header after skipping {skip_rows} line(s)")
    body = rows[skip_rows:]
    header = next((row for row in body if _filled_width(row)), body[0])
    width = _filled_width(header)
    return [row[: max(width, _filled_width(row))] for row in body]


def read_xlsx_values_rows(content: bytes, *, sheet: str, skip_rows: int) -> list[list[object]]:
    """Return the header and the rows after the preamble of one sheet, cell values only.

    The workbook is read with the standard library and its styles are never parsed, so a
    stylesheet that openpyxl refuses (Amundi writes colours as ``0xffffff``) does not matter.
    Shared and inline strings are text, booleans are ``True``/``False``, other values are
    floats; a formula gives its cached value. Rows are placed by their row number and cells by
    their column, so absent rows and cells are empty and positions still give line numbers.
    Rows are trimmed as in :func:`read_xlsx_rows`.

    Without the styles a date stored as a number cannot be told from a number: such a cell is
    returned as a float, and the price parser refuses it in a date column. A part with a DOCTYPE
    or an entity declaration, or larger than :data:`MAX_PART_BYTES` once unpacked, is refused.
    """
    try:
        archive = zipfile.ZipFile(io.BytesIO(content))
    except zipfile.BadZipFile as exc:
        raise ParseError("content is not a valid xlsx workbook") from exc
    with archive:
        book = _xml_part(archive, "xl/workbook.xml")
        targets = {
            relation.get("Id"): (relation.get("Type", ""), relation.get("Target", ""))
            for relation in _xml_part(archive, "xl/_rels/workbook.xml.rels").iter(
                f"{_PACKAGE}Relationship"
            )
        }
        names = {
            element.get("name"): element.get(f"{{{_RELATION}}}id")
            for element in book.iter(f"{_MAIN}sheet")
        }
        if sheet not in names:
            raise ParseError(f"no sheet {sheet!r} in the workbook: {list(names)}")
        if names[sheet] not in targets:
            raise ParseError(f"sheet {sheet!r} has no part in the workbook")
        strings: list[str] = []
        for kind, target in targets.values():
            if kind == f"{_RELATION}/sharedStrings":
                part = _xml_part(archive, _part_name(target))
                strings = [_text(item) for item in part.iter(f"{_MAIN}si")]
        worksheet = _xml_part(archive, _part_name(targets[names[sheet]][1]))
    rows: list[list[object]] = []
    for row in worksheet.iter(f"{_MAIN}row"):
        number = int(row.get("r", len(rows) + 1))
        if number <= len(rows):
            raise ParseError(f"row {number} comes after row {len(rows)}")
        rows.extend([] for _ in range(number - 1 - len(rows)))
        rows.append(_values_row(row, strings))
    if len(rows) <= skip_rows:
        raise ParseError(f"file has no header after skipping {skip_rows} line(s)")
    body = rows[skip_rows:]
    header = next((row for row in body if _filled_width(row)), body[0])
    width = _filled_width(header)
    return [row[: max(width, _filled_width(row))] for row in body]


def _part_name(target: str) -> str:
    """Return a part's name in the archive from a relationship target of the workbook."""
    if target.startswith("/"):
        return target[1:]
    return posixpath.normpath(posixpath.join("xl", target))


def _xml_part(archive: zipfile.ZipFile, name: str) -> ET.Element:
    """Return one XML part of a workbook, refusing declarations and oversized parts."""
    try:
        info = archive.getinfo(name)
    except KeyError:
        raise ParseError(f"content is not a valid xlsx workbook (no part {name!r})") from None
    if info.file_size > MAX_PART_BYTES:
        raise ParseError(f"part {name!r} is larger than {MAX_PART_BYTES} bytes once unpacked")
    try:
        data = archive.read(name)
    except (zipfile.BadZipFile, OSError) as exc:
        raise ParseError(f"content is not a valid xlsx workbook (part {name!r})") from exc
    if _DECLARATION.search(data):
        raise ParseError(f"DOCTYPE or entity declarations are refused in an xlsx part ({name})")
    try:
        return ET.fromstring(data)
    except ET.ParseError as exc:
        raise ParseError(f"content is not a valid xlsx workbook (part {name!r})") from exc


def _text(item: ET.Element) -> str:
    """Return a shared or inline string: its text, or its runs joined (phonetics left out)."""
    direct = item.find(f"{_MAIN}t")
    if direct is not None:
        return direct.text or ""
    return "".join(
        t.text or "" for run in item.findall(f"{_MAIN}r") for t in run.findall(f"{_MAIN}t")
    )


def _values_row(row: ET.Element, strings: Sequence[str]) -> list[object]:
    """Return one row's cell values, each placed in its column."""
    cells: list[object] = []
    for cell in row.findall(f"{_MAIN}c"):
        reference = cell.get("r")
        position = len(cells) + 1
        if reference is not None:
            match = _CELL.match(reference)
            if match is None:
                raise ParseError(f"cell reference {reference!r} is not valid")
            position = 0
            for letter in match.group(1):
                position = position * 26 + ord(letter) - ord("A") + 1
        shown = reference or f"#{position}"
        if position <= len(cells):
            raise ParseError(f"cell {shown} is out of order in its row")
        cells.extend([None] * (position - 1 - len(cells)))
        cells.append(_value(cell, strings, shown))
    return cells


def _value(cell: ET.Element, strings: Sequence[str], shown: str) -> object:
    """Return one cell's value as text, a boolean, a float or ``None``."""
    kind = cell.get("t", "n")
    if kind == "inlineStr":
        inline = cell.find(f"{_MAIN}is")
        return None if inline is None else _text(inline)
    element = cell.find(f"{_MAIN}v")
    if element is None or element.text is None:
        return None
    text = element.text
    if kind == "s":
        index = int(text)
        if not 0 <= index < len(strings):
            raise ParseError(f"cell {shown}: no shared string {index}")
        return strings[index]
    if kind == "str":
        return text
    if kind == "b":
        return text.strip() == "1"
    if kind == "e":
        raise ParseError(f"cell {shown} holds the error {text!r}")
    try:
        return float(text)
    except ValueError:
        raise ParseError(f"cell {shown}: {text!r} is not a number") from None


def read_spreadsheetml_rows(content: bytes, *, sheet: str, skip_rows: int) -> list[list[object]]:
    """Return the header and the rows after the preamble of one sheet of an XML spreadsheet.

    The format is Microsoft's XML Spreadsheet 2003 (``urn:schemas-microsoft-com:office:
    spreadsheet``). Leading byte-order marks are skipped. A file with a DOCTYPE or an entity
    declaration is refused before parsing, so no entity is ever expanded. Numeric cells are
    read as floats and the others as text; a cell placed with ``ss:Index`` lands in its column
    (the cells skipped are empty). Rows are trimmed as in :func:`read_xlsx_rows`.
    """
    body = content
    while body.startswith(b"\xef\xbb\xbf"):
        body = body[3:]
    if _DECLARATION.search(body):
        raise ParseError("DOCTYPE or entity declarations are refused in an XML spreadsheet")
    try:
        root = ET.fromstring(body)
    except ET.ParseError as exc:
        raise ParseError("content is not a valid XML spreadsheet") from exc
    if root.tag != f"{{{_SS}}}Workbook":
        raise ParseError("content is not a valid XML spreadsheet (no ss:Workbook)")
    sheets = {ws.get(f"{{{_SS}}}Name"): ws for ws in root.findall(f"{{{_SS}}}Worksheet")}
    if sheet not in sheets:
        raise ParseError(f"no sheet {sheet!r} in the workbook: {list(sheets)}")
    rows = [_xml_row(row) for row in sheets[sheet].iter(f"{{{_SS}}}Row")]
    if len(rows) <= skip_rows:
        raise ParseError(f"file has no header after skipping {skip_rows} line(s)")
    body_rows = rows[skip_rows:]
    header = next((row for row in body_rows if _filled_width(row)), body_rows[0])
    width = _filled_width(header)
    return [row[: max(width, _filled_width(row))] for row in body_rows]


def _xml_row(row: ET.Element) -> list[object]:
    """Return a row's cells, placed by ``ss:Index`` (1-based) when a cell gives one."""
    cells: list[object] = []
    for cell in row.findall(f"{{{_SS}}}Cell"):
        index = cell.get(f"{{{_SS}}}Index")
        if index is not None:
            cells.extend([None] * (int(index) - 1 - len(cells)))
        data = cell.find(f"{{{_SS}}}Data")
        if data is None:
            cells.append(None)
        elif data.get(f"{{{_SS}}}Type") == "Number":
            cells.append(float(data.text or "nan"))
        else:
            cells.append(data.text or "")
    return cells


def check_affixes(affixes: object) -> tuple[str, ...]:
    """Return declared number affixes (``%``, ``$``, ``€`` ...) or raise.

    An affix is non-empty text with no digit, sign, separator or space, so that removing it can
    never change the number.
    """
    if not isinstance(affixes, (list, tuple)) or not all(isinstance(a, str) for a in affixes):
        raise ValidationError(f"value_affixes must be a list of text, got {affixes!r}")
    for affix in affixes:
        if not affix or any(c.isdigit() or c in "-+.,' " for c in affix):
            raise ValidationError(
                f"value_affixes {affix!r}: an affix has no digit, sign, separator or space"
            )
    return tuple(affixes)


def strip_affixes(text: str, affixes: Sequence[str], line: int) -> str:
    """Remove one declared affix at the start (after a minus sign) and one at the end.

    ``"-$5.00"`` with ``("$",)`` gives ``"-5.00"``; an affix elsewhere is left in place, so the
    number parser rejects it. Text that is only an affix raises.
    """
    if not affixes:
        return text
    body = text.strip()
    sign = ""
    if body.startswith("-"):
        sign, body = "-", body[1:]
    stripped = False
    for affix in affixes:
        if body.startswith(affix):
            body, stripped = body[len(affix) :], True
            break
    for affix in affixes:
        if body.endswith(affix):
            body, stripped = body[: -len(affix)], True
            break
    if stripped and not body.strip():
        raise ParseError(f"line {line}: {text.strip()!r} has a symbol but no number")
    return sign + body


def _filled_width(row: Sequence[object]) -> int:
    """Return the position after the last non-empty cell."""
    for position in range(len(row), 0, -1):
        cell = row[position - 1]
        if cell is not None and str(cell).strip():
            return position
    return 0
