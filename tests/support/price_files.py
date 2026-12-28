"""Synthetic price files in the layouts qrlab recognises (design note 22.20).

Each maker takes the days and the prices, oldest first, and writes them as the issuer does:
Euronext, Vanguard and iShares newest first, Amundi oldest first with notices after a blank row.
"""

from __future__ import annotations

import io
import re
import zipfile
from collections.abc import Mapping
from datetime import date

import openpyxl
from openpyxl.worksheet.worksheet import Worksheet

from xlsx_by_hand import sheet, workbook

Prices = Mapping[str, float]
"""Prices by ISO day, oldest first."""


def _book(title: str) -> tuple[openpyxl.Workbook, Worksheet]:
    book = openpyxl.Workbook()
    page = book.active
    assert isinstance(page, Worksheet)
    page.title = title
    return book, page


def _bytes(book: openpyxl.Workbook) -> bytes:
    """Return the workbook's bytes, the same at every call: openpyxl writes the time of saving."""
    saved, fixed = io.BytesIO(), io.BytesIO()
    book.save(saved)
    with zipfile.ZipFile(saved) as before, zipfile.ZipFile(fixed, "w") as after:
        for name in before.namelist():
            if name != "docProps/core.xml":
                after.writestr(zipfile.ZipInfo(name), before.read(name))
                continue
            text = re.sub(rb"\d{4}-\d\d-\d\dT[\d:]+Z", b"2026-01-01T00:00:00Z", before.read(name))
            after.writestr(zipfile.ZipInfo(name), text)
    return fixed.getvalue()


def _day(text: str) -> str:
    return f"{date.fromisoformat(text):%d/%m/%Y}"


def euronext_prices(prices: Prices, *, code: str = "TESTETFMI", close: str = "Close") -> bytes:
    """Make a workbook as live.euronext.com does: it states neither the ISIN nor the currency."""
    book, page = _book("Sheet1")
    page.append([f"{code} Historical price"])
    page.append(["Date", "Open", "High", "Low", close, "Vol."])
    for day, price in reversed(list(prices.items())):
        page.append([_day(day), price, price + 1, price - 1, price, 100])
    return _bytes(book)


def vanguard_prices(euros: Prices, dollars: Prices, *, name: str = "Example World ETF") -> bytes:
    """Make a workbook as Vanguard does: the NAV in dollars and the market price in euros."""
    book, page = _book("Historical Prices")
    for row in (
        ["This file was downloaded on 15 Nov 2026"], ["Historical Prices"], [None], [name], [None],
        ["Inception date", "23 Jul 2019"], ["Listing date", "16 Feb 2023"], [None],
        ["Date", "NAV (USD)", "Market price (EUR)"],
    ):  # fmt: skip
        page.append(row)
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    for day in reversed(list(dollars)):
        at = date.fromisoformat(day)
        euro = f"\N{EURO SIGN}{euros[day]:.4f}" if day in euros else None
        shown = f"{at.day:02d} {months[at.month - 1]} {at.year}"
        page.append([shown, f"${dollars[day]:.4f}", euro])
    return _bytes(book)


def amundi_prices(
    prices: Prices, *, isin: str, currency: str = "EUR", name: str = "Example UCITS ETF Acc",
    tab: str = "NAV Storiche",
) -> bytes:  # fmt: skip
    """Make a workbook as amundietf.it does, with its faulty stylesheet and its notices."""

    def text(ref: str, value: str) -> str:
        return f'<c r="{ref}" s="1" t="inlineStr"><is><t>{value}</t></is></c>'

    def row(number: int, *cells: str) -> str:
        return f'<row r="{number}">{"".join(cells)}</row>'

    rows = row(7, text("B7", "Amundi ETF"))
    stated = (("Nome del fondo", name), ("Codice ISIN", isin), ("Indice", "Example Index"),
              ("Valuta di riferimento", currency))  # fmt: skip
    for number, (label, value) in enumerate(stated, start=11):
        rows += row(number, text(f"B{number}", label), text(f"C{number}", value))
    heads = ("Data", "NAV ufficiale", "NAV ribilanciato", "Attivi in gestione (mln)")
    rows += row(27, *(text(f"{c}27", h) for c, h in zip("BCDE", heads, strict=True)))
    at = 27
    for at, (day, price) in enumerate(prices.items(), start=28):
        numbers = zip("CDE", (price, 2 * price, 50), strict=True)
        rows += row(at, text(f"B{at}", _day(day)), *(f'<c r="{c}{at}"><v>{v}</v></c>'
                                                     for c, v in numbers))  # fmt: skip
    rows += row(at + 2, text(f"B{at + 2}", "Fonte : Amundi Asset Management"))
    return workbook({tab: sheet(rows), "Performance": sheet("")})


def ishares_prices(prices: Prices, *, isin: str, currency: str = "USD",
                   name: str = "Example World UCITS ETF") -> bytes:  # fmt: skip
    """Make an XML spreadsheet as ishares.com does, the facts of the fund in a sheet of theirs."""

    def row(*cells: str) -> str:
        inside = "".join(
            f'<ss:Cell><ss:Data ss:Type="String">{c}</ss:Data></ss:Cell>' for c in cells
        )
        return f"<ss:Row>{inside}</ss:Row>"

    facts = row(name) + row("Valuta della serie", currency) + row("ISIN", isin)
    days = row("Al", "Currency", "NAV", "Titoli in emissione") + "".join(
        row(_day(day), currency, repr(price), "1") for day, price in reversed(list(prices.items()))
    )
    text = (
        '<?xml version="1.0"?><ss:Workbook '
        'xmlns:ss="urn:schemas-microsoft-com:office:spreadsheet">'
        f'<ss:Worksheet ss:Name="Introduzione"><ss:Table>{facts}</ss:Table></ss:Worksheet>'
        f'<ss:Worksheet ss:Name="Storico"><ss:Table>{days}</ss:Table></ss:Worksheet></ss:Workbook>'
    )
    return text.encode("utf-8")
