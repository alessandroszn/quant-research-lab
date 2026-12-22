"""Bank of England: the monthly nominal gilt curve and SONIA (design note 22.2).

Terms (read 2026-12-16). **The yield curves** may be downloaded for personal use or internal
non-commercial use, and the Bank has no objection to storing them electronically under those
conditions. **SONIA** in the Bank's database is under the UK Open Government Licence v3.0, with the
attribution of :data:`SONIA_TERMS`.

The curve is one zip of workbooks, one per span of years. The sheet ``4. spot curve`` holds
zero-coupon gilt rates at every half year of maturity: percent a year, **continuously compounded**
(the Bank's notes), one row per month. Read on 2026-12-16 from January 1970:

- a month is labelled by its last calendar day to April 2024 and by its last business day after,
  so every label is moved to the calendar month end;
- **there are gaps**: the 1-year rate lacks October and November 1972, the 19-year rate August 1981
  to December 1984 and the 20-year rate 79 months between June 1979 and January 1992. They stay
  missing;
- the curve of 18 December 2026 is the first with another supplier of bond prices. The Bank
  measured average differences of 0.5 to 2 basis points.

SONIA is one CSV of daily fixings, in percent a year, from 2 January 1997.

**The real curve (design note 22.16)** has the same layout and terms, at every half year from 2.5
years, of gilts linked to the retail prices index. Gaps, read on 2026-12-22: before 1985; the 4-year
rate to December 1996 and the 20-year rate to January 1996.
"""

from __future__ import annotations

import io
import math
import zipfile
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
    "BANK_OF_ENGLAND_DATASETS",
    "SONIA_DATASET",
    "SONIA_TERMS",
    "SONIA_URL",
    "SOURCE",
    "TERMS",
    "UK_CURVE_DATASET",
    "UK_CURVE_URL",
    "UK_REAL_CURVE_DATASET",
    "UK_REAL_CURVE_URL",
    "download_bank_of_england",
    "parse_sonia",
    "parse_uk_curve",
    "parse_uk_real_curve",
]

SOURCE = "bank_of_england"
TERMS = (
    "Bank of England: personal use or internal non-commercial use, electronic storage allowed; "
    "source Bank of England"
)
SONIA_TERMS = (
    "SONIA data licensed under the Open Government Licence v3.0 and copyright the Governor and "
    "Company of the Bank of England"
)
UK_CURVE_DATASET = "glcnominalmonthedata"
"""The nominal government liability curve at month ends, named after its file."""
UK_CURVE_URL = (
    "https://www.bankofengland.co.uk/-/media/boe/files/statistics/yield-curves/"
    "glcnominalmonthedata.zip"
)
UK_REAL_CURVE_DATASET = "glcrealmonthedata"
"""The real curve of inflation-linked gilts at month ends, named after its file (22.16)."""
UK_REAL_CURVE_URL = (
    "https://www.bankofengland.co.uk/-/media/boe/files/statistics/yield-curves/"
    "glcrealmonthedata.zip"
)
SONIA_DATASET = "sonia"
SONIA_URL = (
    "https://www.bankofengland.co.uk/boeapps/database/_iadb-FromShowColumns.asp?csv.x=yes"
    "&Datefrom=01/Jan/1997&Dateto=now&SeriesCodes=IUDSOIA&CSVF=TN&UsingCodes=Y&VPD=Y&VFD=N"
)
BANK_OF_ENGLAND_DATASETS: Mapping[str, tuple[str, str]] = MappingProxyType(
    {
        UK_CURVE_DATASET: (UK_CURVE_URL, TERMS),
        UK_REAL_CURVE_DATASET: (UK_REAL_CURVE_URL, TERMS),
        SONIA_DATASET: (SONIA_URL, SONIA_TERMS),
    }
)
"""Dataset -> its address and its terms."""
_SHEET = "4. spot curve"
_TITLE = "UK nominal spot curve"
_REAL_TITLE = "UK implied real spot curve"
_SONIA_HEADER = "DATE,IUDSOIA"


def download_bank_of_england(
    fetcher: Fetcher, store: RawStore, dataset: str, *, now: Callable[[], datetime]
) -> StoredFile:
    """Download a supported dataset into the raw store."""
    if dataset not in BANK_OF_ENGLAND_DATASETS:
        raise ParseError(f"unknown Bank of England dataset {dataset!r}")
    url, terms = BANK_OF_ENGLAND_DATASETS[dataset]
    return download(fetcher, store, url=url, source=SOURCE, dataset=dataset, terms=terms, now=now)


def parse_uk_curve(content: bytes, provenance: Provenance) -> Dataset:
    """Parse the monthly spot rates, one column ``GLC<nn>`` per whole year, in decimals.

    Continuously compounded: a zero with maturity :math:`T` years is priced :math:`e^{-zT}`.
    Months are labelled by calendar month end; a month two workbooks hold raises.
    """
    _require(provenance, UK_CURVE_DATASET)
    return Dataset(
        data=_spot_curve(content, title=_TITLE, first=0.5, prefix="GLC"),
        provenance=provenance,
        frequency=Frequency.MONTHLY,
        unit=Unit.RATE_PER_YEAR,
        return_kind=None,
        currency=Currency("GBP"),
        availability="The month's last curve; the files are updated by the second working day.",
        notes=(
            "Converted from percent per year to decimal (divided by 100).",
            "Continuously compounded zero-coupon rate of UK government bonds (gilts).",
            "Months labelled by calendar month end; rates missing in the file stay missing. "
            "Source: Bank of England.",
        ),
    )


def parse_uk_real_curve(content: bytes, provenance: Provenance) -> Dataset:
    """Parse the monthly real spot rates, one column ``RLC<nn>`` per whole year from 3, in decimals.

    The curve of inflation-linked gilts, relative to the UK retail prices index they follow;
    continuously compounded, as :func:`parse_uk_curve`. Many early rates are missing.
    """
    _require(provenance, UK_REAL_CURVE_DATASET)
    return Dataset(
        data=_spot_curve(content, title=_REAL_TITLE, first=2.5, prefix="RLC"),
        provenance=provenance,
        frequency=Frequency.MONTHLY,
        unit=Unit.RATE_PER_YEAR,
        return_kind=None,
        currency=Currency("GBP"),
        availability="The month's last curve; the files are updated by the second working day.",
        notes=(
            "Converted from percent per year to decimal (divided by 100).",
            "Continuously compounded real zero-coupon rate of inflation-linked gilts, over the "
            "UK retail prices index.",
            "Months labelled by calendar month end; rates missing in the file stay missing. "
            "Source: Bank of England.",
        ),
    )


def _spot_curve(content: bytes, *, title: str, first: float, prefix: str) -> pd.DataFrame:
    """Return the spot rates of every workbook in the zip, at whole years, by month end."""
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            books = {n: archive.read(n) for n in archive.namelist() if n.endswith(".xlsx")}
    except zipfile.BadZipFile as exc:
        raise ParseError("content is not a valid zip file") from exc
    if not books:
        raise ParseError("the zip holds no workbook")
    months: dict[pd.Timestamp, dict[str, float]] = {}
    for name, book in books.items():
        for month, rates in _spot_rows(name, book, title=title, first=first, prefix=prefix):
            if month in months:
                raise ParseError(f"{name}: {month:%Y-%m} is there twice")
            months[month] = rates
    frame = pd.DataFrame.from_dict(months, orient="index").sort_index()
    return frame[sorted(frame.columns)]


def _spot_rows(
    name: str, book: bytes, *, title: str, first: float, prefix: str
) -> list[tuple[pd.Timestamp, dict[str, float]]]:
    """Return the months of one workbook, with the rates at whole years."""
    rows = read_xlsx_rows(book, sheet=_SHEET, skip_rows=0)
    if len(rows[0]) < 2 or rows[0][1] != title:
        raise ParseError(f"{name}: the title of {_SHEET!r} is not {title!r}: {rows[0]}")
    start = next((i for i, row in enumerate(rows) if row and row[0] == "years:"), None)
    if start is None:
        raise ParseError(f"{name}: no line 'years:' with the maturities")
    maturities = rows[start][1:]
    if maturities != [first + half / 2 for half in range(len(maturities))]:
        raise ParseError(f"{name}: the maturities are not every half year: {maturities}")
    out = []
    for number, row in enumerate(rows[start + 1 :], start=start + 2):
        if all(cell is None for cell in row):
            continue
        if len(row) > len(maturities) + 1:
            raise ParseError(f"{name}, line {number}: more rates than maturities")
        day = row[0]
        if not isinstance(day, datetime):
            raise ParseError(f"{name}, line {number}: {day!r} is not a date")
        rates = {
            f"{prefix}{int(first + 0.5) + position // 2 - 1:02d}": _cell(
                row, position, f"{name}, line {number}"
            )
            for position in range(2, len(maturities) + 1, 2)
        }
        out.append((pd.Timestamp(day).normalize() + pd.offsets.MonthEnd(0), rates))
    if not out:
        raise ParseError(f"{name}: the sheet has no monthly rows")
    return out


def _cell(row: list[object], position: int, where: str) -> float:
    cell = row[position] if position < len(row) else None
    if cell is None:
        return math.nan
    if isinstance(cell, bool) or not isinstance(cell, int | float):
        raise ParseError(f"{where}: {cell!r} is not a number")
    return float(cell) / 100.0


def parse_sonia(content: bytes, provenance: Provenance) -> Dataset:
    """Parse the daily SONIA fixings: one column ``SONIA`` in decimals, ACT/365."""
    _require(provenance, SONIA_DATASET)
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ParseError("content is not UTF-8 text") from exc
    lines = text.splitlines()
    if not lines or lines[0] != _SONIA_HEADER:
        raise ParseError(f"the first line is not {_SONIA_HEADER!r}: {lines[:1]}")
    days: list[pd.Timestamp] = []
    rates: list[float] = []
    for number, line in enumerate(lines[1:], start=2):
        if not line:
            continue
        try:
            day, rate = line.split(",")
            days.append(pd.Timestamp(datetime.strptime(day, "%d %b %Y")))
            rates.append(float(rate) / 100.0)
            if not math.isfinite(rates[-1]):
                raise ValueError
        except ValueError:
            raise ParseError(f"line {number}: expected 'DD Mon YYYY,rate', got {line!r}") from None
    if not days:
        raise ParseError("the file has no fixings")
    index = pd.DatetimeIndex(days)
    if not index.is_monotonic_increasing or index.has_duplicates:
        raise ParseError("days must be strictly increasing")
    if (index.day_of_week > 4).any():
        raise ParseError(f"a fixing on a weekend: {index[index.day_of_week > 4][0]:%Y-%m-%d}")
    return Dataset(
        data=pd.DataFrame({"SONIA": rates}, index=index),
        provenance=provenance,
        frequency=Frequency.DAILY,
        unit=Unit.RATE_PER_YEAR,
        return_kind=None,
        currency=Currency("GBP"),
        availability="Published at 9:00 London time on the next London business day.",
        notes=(
            "Converted from percent per year to decimal (divided by 100).",
            "Simple annual rate, ACT/365. " + SONIA_TERMS + ".",
        ),
    )


def _require(provenance: Provenance, dataset: str) -> None:
    if (provenance.source, provenance.dataset) != (SOURCE, dataset):
        raise ParseError(
            f"expected provenance {SOURCE}/{dataset}, got {provenance.source}/{provenance.dataset}"
        )
