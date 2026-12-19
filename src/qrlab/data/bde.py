"""Banco de España: daily yields of Spanish State bonds on the secondary market (design note 22.4).

Terms (read 2026-12-19, "Terms of Use of Banco de España Statistics"): the statistics may be reused,
also automatically, without altering them and without implying endorsement. Raw data are cited
"Source: Banco de España website (www.bde.es)"; our own series "Source: own elaboration based on
data from the Banco de España website".

Source: table TI_1_3 of the Statistical Bulletin, ``ti_1_3.csv``, in Latin-1: six header lines (the
series' code, number, alias, description, unit and frequency), one line a calendar day with ``_``
for no value, then the source and notes lines. Each bond series is the **weighted average yield of
the day's outright spot trades** in non-stripped State bonds with a **residual** maturity in a
window around its term (2.5 to 3.5 years, 4.5 to 5.5, 9.5 to 10.5, in the series' metadata), all
traders but the Banco de España. A day without trades in the window has no value. The yields are
used as annually compounded (Spanish bonds pay annual coupons).
"""

from __future__ import annotations

import csv
import io
import math
import re
from collections.abc import Callable
from datetime import datetime

import pandas as pd

from qrlab.core.calendar import Frequency
from qrlab.core.money import Currency
from qrlab.data.errors import ParseError
from qrlab.data.fetch import Fetcher
from qrlab.data.provenance import Dataset, Provenance, Unit
from qrlab.data.store import RawStore, StoredFile, download

__all__ = [
    "SOURCE",
    "SPAIN_BOND_SERIES",
    "SPAIN_YIELDS_DATASET",
    "SPAIN_YIELDS_URL",
    "TERMS",
    "download_spain_yields",
    "parse_spain_yields",
]

SOURCE = "bde"
TERMS = (
    "Banco de España: may be reused without altering the data, citing the source "
    "(www.bde.es); derived series as own elaboration"
)
SPAIN_YIELDS_DATASET = "bde_ti_1_3"
SPAIN_YIELDS_URL = "https://www.bde.es/webbe/es/estadisticas/compartido/datos/csv/ti_1_3.csv"
SPAIN_BOND_SERIES = {
    "D_G0B1F0ZN": 3,
    "D_G0B1F0ZO": 5,
    "D_G0B1F0ZP": 10,
    "D_G0B1F0ZQ": 15,
}
"""Series code -> term in years, of the bonds (the table's bills are not read)."""
_LABELS = (
    "CÓDIGO DE LA SERIE",
    "NÚMERO SECUENCIAL",
    "ALIAS DE LA SERIE",
    "DESCRIPCIÓN DE LA SERIE",
    "DESCRIPCIÓN DE LAS UNIDADES",
    "FRECUENCIA",
)
_MONTHS = {
    "ENE": 1, "FEB": 2, "MAR": 3, "ABR": 4, "MAY": 5, "JUN": 6,
    "JUL": 7, "AGO": 8, "SEP": 9, "OCT": 10, "NOV": 11, "DIC": 12,
}  # fmt: skip
_DAY = re.compile(r"^(\d{2}) ([A-Z]{3}) (\d{4})$")
_TRAILERS = {"FUENTE", "NOTAS"}


def download_spain_yields(
    fetcher: Fetcher, store: RawStore, *, now: Callable[[], datetime]
) -> StoredFile:
    """Download table TI_1_3 into the raw store."""
    return download(
        fetcher, store, url=SPAIN_YIELDS_URL, source=SOURCE, dataset=SPAIN_YIELDS_DATASET,
        terms=TERMS, now=now,
    )  # fmt: skip


def parse_spain_yields(content: bytes, provenance: Provenance) -> Dataset:
    """Parse the bond yields of table TI_1_3: one column ``Y<nn>`` per term, in decimals.

    Days without any bond value are dropped. A header that differs, a bond series that is
    missing, not daily or not in percent, an unordered day and a value that is not a number raise.
    """
    if (provenance.source, provenance.dataset) != (SOURCE, SPAIN_YIELDS_DATASET):
        raise ParseError(
            f"expected provenance {SOURCE}/{SPAIN_YIELDS_DATASET}, "
            f"got {provenance.source}/{provenance.dataset}"
        )
    rows = list(csv.reader(io.StringIO(content.decode("latin-1"))))
    if len(rows) < len(_LABELS) or tuple(r[0] if r else "" for r in rows[:6]) != _LABELS:
        raise ParseError(f"not table TI_1_3: the header lines are not {list(_LABELS)}")
    codes = rows[0][1:]
    columns: dict[str, int] = {}
    for code, years in SPAIN_BOND_SERIES.items():
        if code not in codes:
            raise ParseError(f"the file lacks series {code} ({years} years)")
        j = codes.index(code) + 1
        if rows[4][j] != "Porcentaje" or rows[5][j] != "DIARIA":
            raise ParseError(f"series {code} is not a daily percentage: {rows[4][j]}, {rows[5][j]}")
        columns[f"Y{years:02d}"] = j
    days: list[pd.Timestamp] = []
    values: list[list[float]] = []
    for number, row in enumerate(rows[6:], start=7):
        if not row or row[0] in _TRAILERS:
            continue
        match = _DAY.match(row[0])
        if not match or match[2] not in _MONTHS:
            raise ParseError(f"line {number}: {row[0]!r} is not a day")
        if len(row) != len(rows[0]):
            raise ParseError(f"line {number}: expected {len(rows[0])} fields")
        day = pd.Timestamp(int(match[3]), _MONTHS[match[2]], int(match[1]))
        if days and day <= days[-1]:
            raise ParseError(f"line {number}: {row[0]} is not after the day before")
        rates = []
        for j in columns.values():
            cell = row[j].strip()
            if cell in ("_", ""):
                rates.append(math.nan)
                continue
            try:
                rate = float(cell) / 100.0
            except ValueError:
                raise ParseError(f"line {number}: {cell!r} is not a number") from None
            if not math.isfinite(rate):
                raise ParseError(f"line {number}: {cell!r} is not a number")
            rates.append(rate)
        days.append(day)
        values.append(rates)
    frame = pd.DataFrame(values, index=pd.DatetimeIndex(days), columns=list(columns))
    frame = frame.dropna(how="all")
    if frame.empty:
        raise ParseError("the file has no bond yield")
    return Dataset(
        data=frame,
        provenance=provenance,
        frequency=Frequency.DAILY,
        unit=Unit.RATE_PER_YEAR,
        return_kind=None,
        currency=Currency("EUR"),
        availability="Published with a lag of about two business days.",
        notes=(
            "Converted from percent per year to decimal (divided by 100).",
            "Weighted average yield of the day's outright spot trades in non-stripped State bonds "
            "of a residual maturity around each term; no value on a day without trades.",
            "Source: Banco de España website (www.bde.es).",
        ),
    )
