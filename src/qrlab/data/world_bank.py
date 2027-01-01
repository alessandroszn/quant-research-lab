"""World Bank: monthly commodity price indices, the *Pink Sheet* (design note 22.22, D2).

Terms (read 2026-12-31): the World Bank licenses its datasets under CC BY 4.0, except those marked
as belonging to others. Many single prices of this workbook come from others (Bloomberg, Platts,
exchanges), so **only the World Bank's own indices are read**: 2010 = 100, dollars, from 1960.

Each value is an **average of the month**: it moves less than a month-end price and a portfolio
could not have earned it. No building block is made of it.

The address carries a document number that changes when the World Bank publishes a new edition of
the page: when it stops working, the file can be downloaded by hand from the *Commodity Markets*
page and imported.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping
from datetime import datetime
from types import MappingProxyType

import pandas as pd

from qrlab.core.calendar import Frequency
from qrlab.core.money import Currency
from qrlab.data.errors import ParseError
from qrlab.data.fetch import Fetcher
from qrlab.data.provenance import Dataset, Provenance, Unit
from qrlab.data.sheets import read_xlsx_rows
from qrlab.data.store import RawStore, StoredFile, download

__all__ = [
    "COMMODITY_DATASET",
    "COMMODITY_INDICES",
    "COMMODITY_URL",
    "SOURCE",
    "TERMS",
    "download_commodities",
    "parse_commodities",
]

SOURCE = "world_bank"
TERMS = (
    "World Bank, Commodity Price Data (The Pink Sheet): CC BY 4.0, except data marked as "
    "belonging to others"
)
COMMODITY_DATASET = "pink_sheet"
COMMODITY_URL = (
    "https://thedocs.worldbank.org/en/doc/74e8be41ceb20fa0da750cda2f6b9e4e-0050012026/related/"
    "CMO-Historical-Data-Monthly.xlsx"
)
_SHEET = "Monthly Indices"
_BASE = "monthly indices based on nominal US dollars, 2010=100, 1960 to present"
COMMODITY_INDICES: Mapping[str, str] = MappingProxyType(
    {
        "commodities": "Total Index",
        "energy": "Energy",
        "non_energy": "Non-energy",
        "agriculture": "Agriculture",
        "beverages": "Beverages",
        "food": "Food",
        "raw_materials": "Raw Materials",
        "fertilizers": "Fertilizers",
        "metals": "Metals & Minerals",
        "precious_metals": "Precious Metals",
    }
)
"""Column -> the index's title in the workbook."""
_MONTH = re.compile(r"^(\d{4})M(\d{2})$")
_TITLE_ROWS = 6  # the titles stand on several rows under the preamble


def download_commodities(
    fetcher: Fetcher, store: RawStore, *, now: Callable[[], datetime]
) -> StoredFile:
    """Download the workbook into the raw store."""
    return download(
        fetcher,
        store,
        url=COMMODITY_URL,
        source=SOURCE,
        dataset=COMMODITY_DATASET,
        terms=TERMS,
        now=now,
    )


def parse_commodities(content: bytes, provenance: Provenance) -> Dataset:
    """Parse the monthly indices, one column for each key of :data:`COMMODITY_INDICES`."""
    if (provenance.source, provenance.dataset) != (SOURCE, COMMODITY_DATASET):
        raise ParseError(
            f"expected provenance {SOURCE}/{COMMODITY_DATASET}, got "
            f"{provenance.source}/{provenance.dataset}"
        )
    rows = read_xlsx_rows(content, sheet=_SHEET, skip_rows=0)
    first = next((i for i, row in enumerate(rows) if _month(row) is not None), None)
    if first is None:
        raise ParseError(f"{_SHEET}: no row starts with a month such as 1960M01")
    if not any(row and _clean(row[0]) == _BASE for row in rows[:first]):
        raise ParseError(f"{_SHEET}: the sheet no longer says {_BASE!r}")
    titles: dict[str, int] = {}
    for row in rows[max(0, first - _TITLE_ROWS) : first]:
        for column, cell in enumerate(row[1:], start=1):
            if title := _clean(cell):
                if title in titles:
                    raise ParseError(f"{_SHEET}: the title {title!r} is there twice")
                titles[title] = column
    if lacking := [t for t in COMMODITY_INDICES.values() if t not in titles]:
        raise ParseError(f"{_SHEET}: no index called {lacking}")
    months: list[pd.Period] = []
    values: list[list[float]] = []
    for row in rows[first:]:
        month = _month(row)
        if month is None:
            if any(_clean(cell) for cell in row):
                raise ParseError(f"{_SHEET}: unexpected row after {months[-1]}: {row[:4]}")
            continue
        if months and month != months[-1] + 1:
            raise ParseError(f"{_SHEET}: {month} comes after {months[-1]}")
        months.append(month)
        values.append([_level(row, titles[t], month) for t in COMMODITY_INDICES.values()])
    index = pd.PeriodIndex(months).to_timestamp(how="end").normalize()
    return Dataset(
        data=pd.DataFrame(values, index=index, columns=list(COMMODITY_INDICES)),
        provenance=provenance,
        frequency=Frequency.MONTHLY,
        unit=Unit.INDEX_LEVEL,
        return_kind=None,
        currency=Currency("USD"),
        availability="Published in the first days of the next month; recent months are revised.",
        notes=(
            "Averages of the month, in dollars, 2010 = 100: not something one could have held.",
            "Source: World Bank, Commodity Price Data (The Pink Sheet), CC BY 4.0.",
        ),
    )


def _clean(cell: object) -> str:
    """Return a cell's words without the marks of its footnotes and repeated blanks."""
    return "" if cell is None else " ".join(str(cell).replace("*", " ").split())


def _month(row: list[object]) -> pd.Period | None:
    found = _MONTH.match(str(row[0])) if row else None
    if found is None:
        return None
    if not 1 <= int(found[2]) <= 12:
        raise ParseError(f"{_SHEET}: {row[0]!r} is not a month")
    return pd.Period(year=int(found[1]), month=int(found[2]), freq="M")


def _level(row: list[object], column: int, month: pd.Period) -> float:
    cell = row[column] if column < len(row) else None
    if not isinstance(cell, int | float) or not math.isfinite(cell) or cell <= 0:
        raise ParseError(f"{_SHEET}, {month}: {cell!r} is not an index")
    return float(cell)
