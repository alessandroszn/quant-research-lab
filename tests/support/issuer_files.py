"""Synthetic holdings files in the layouts of the issuers qrlab recognises (note 20.6).

By hand: Vanguard's is dated 31 October 2026 and holds 70 % and 29.5 % (sum 99.5 %); iShares' is
dated 13 November 2026 and holds 60,00 and 39,90 % (sum 99.9 %).
"""

from __future__ import annotations

import io

import openpyxl


def vanguard_file(
    *, stated: object = "As at 31 Oct 2026", header: str = "Holding name", weight: str = "29.5%"
) -> bytes:
    """Make a workbook in Vanguard's layout."""
    book = openpyxl.Workbook()
    sheet = book.active
    assert sheet is not None
    sheet.title = "Holdings details"
    for row in (
        ("This file was downloaded on 15 Nov 2026",), (None,), ("Holdings details",),
        ("Example UCITS ETF",), (stated,), (None,),
        ("Ticker", header, "% of market value", "Sector", "Region", "Market value", "Shares"),
        ("AAA", "Alpha Corp", "70%", "Technology", "US", "$7.00", "7"),
        ("BBB", "Beta KK", weight, "Financials", "JP", "$2.95", "3"),
        (None,), ("Total allocation percentages may not equal 100%.",),
    ):  # fmt: skip
        sheet.append(list(row))
    buffer = io.BytesIO()
    book.save(buffer)
    return buffer.getvalue()


def ishares_file(*, stated: str = 'Al,"13/11/2026"', country: str = "Francia") -> bytes:
    """Make a CSV in the layout of iShares' Italian website."""
    lines = [
        stated, chr(0xA0),
        "Ticker dell'emittente,Nome,Settore,Asset Class,Valore di mercato,Ponderazione (%),"
        "Valore nozionale,Nominale,Prezzo,Area Geografica,Cambio,Valuta di mercato",
        f'"DDD","DELTA SA","Finanziari","Azionario","6,00","60,00","6,00","1","6","{country}",'
        '"X","EUR"',
        '"EEE","EPSILON SA","IT","Azionario","3,99","39,90","3,99","1","3,99","Stati Uniti",'
        '"X","USD"',
        chr(0xA0),
    ]  # fmt: skip
    return (chr(0xFEFF) + "\n".join(lines) + "\n").encode("utf-8")
